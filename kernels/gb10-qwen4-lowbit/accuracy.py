"""Paired quality and distribution checks. These inputs are never used for packing."""

import hashlib
import json
import math
import sys
from pathlib import Path
from time import perf_counter

import torch
from huggingface_hub import hf_hub_download

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "gb10-rmsnorm-gated"))
import quality as q

WIKI_DATA = "Salesforce/wikitext"
WIKI_FILE = "wikitext-2-raw-v1/test-00000-of-00001.parquet"
WIKI_REV = "b08601e04326c79dfdd32d625aee71d232d685c3"
WIKI_SHA = "5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91"
EOS = (248044, 248046)


def digest(ids):
    return hashlib.sha256(json.dumps(ids).encode()).hexdigest()


def bits(t):
    # A singleton can keep its old stride through contiguous() and flatten().
    return t.detach().contiguous().unsqueeze(-1).view(torch.uint8).flatten()


def checksum(t):
    return hashlib.sha256(bits(t).cpu().numpy()).hexdigest()


def run_quality(tok, generate):
    letters = [tok.encode(letter, add_special_tokens=False) for letter in q.LETTERS]
    if any(len(a) != 1 for a in letters):
        raise ValueError("Expected single-token option labels")
    codes = [a[0] for a in letters]
    result = {"kmmlu": [], "checks": []}
    for i, (subject, idx, prompt, gold) in enumerate(q.questions()):
        inputs = q.encode(tok, prompt)
        ids, logits = generate(inputs, 1)
        scores = logits[0]
        item = q.grade_choices(scores[codes].float().tolist(), ids[0], codes, gold)
        item.update(
            subject=subject,
            row=idx,
            token_id=ids[0],
            ids_sha256=digest(inputs.input_ids[0].tolist()),
            logits_sha256=checksum(logits),
        )
        result["kmmlu"].append(item)
        if (i + 1) % 50 == 0:
            print("KMMLU", i + 1, flush=True)
    for name, prompt, expected in q.exercises():
        inputs = q.encode(tok, prompt)
        ids, logits = generate(inputs, 48)
        eos = ids[-1] in EOS
        text = tok.decode(ids, skip_special_tokens=True)
        result["checks"].append(
            {
                "task": name,
                "ids_sha256": digest(inputs.input_ids[0].tolist()),
                "output": ids,
                "eos": eos,
                "logits_sha256": checksum(logits),
                "correct": eos and q.exact_array(text, expected),
            }
        )
    print(
        "quality",
        [(k, len(v), sum(x["correct"] for x in v)) for k, v in result.items()],
        flush=True,
    )
    return result


def corpus(tok):
    import pyarrow.parquet as pq

    path = Path(
        hf_hub_download(
            WIKI_DATA,
            WIKI_FILE,
            repo_type="dataset",
            revision=WIKI_REV,
            local_files_only=True,
        )
    )
    if hashlib.sha256(path.read_bytes()).hexdigest() != WIKI_SHA:
        raise RuntimeError("Unexpected WikiText-2 asset")
    rows = pq.read_table(path, columns=["text"], use_threads=False)["text"].to_pylist()
    if len(rows) != 4358:
        raise RuntimeError("Unexpected WikiText-2 test split")
    return tok.encode("\n\n".join(rows), add_special_tokens=False)


def metric_row(logits, labels):
    # One row per target, with FP64 accumulation. Do not allocate a full
    # FP32 [2048,vocabulary] slab on top of the original BF16 weights.
    losses = []
    top = []
    for x, y in zip(logits.split(128), labels.split(128)):
        losses.append(torch.nn.functional.cross_entropy(x.float(), y, reduction="none"))
        top.append(x.argmax(-1))
    return torch.cat(losses).double().sum(), torch.cat(top)


def divergence(x, y):
    # D_KL(BF16 || candidate), in nats. The double precision slice is bounded.
    ref = x.double().log_softmax(-1)
    alt = y.double().log_softmax(-1)
    kl = (ref.exp() * (ref - alt)).sum(-1)
    return kl.sum().item(), kl.max().item()


@torch.inference_mode()
def wikitext(model, tok, private, *, baseline=False, limit=None):
    from safetensors.torch import load_file, save_file

    private.mkdir(mode=0o700, parents=True, exist_ok=True)
    stream = corpus(tok)
    chunk = 2048
    data = torch.tensor(stream, device="cuda", dtype=torch.long)
    records = []
    start = perf_counter()
    for i, block in enumerate(data.split(chunk)):
        n = block.numel()
        if n < 2 or (limit is not None and i >= limit):
            break
        ids = block[None, :]
        logits = model(
            input_ids=ids,
            attention_mask=torch.ones_like(ids),
            use_cache=True,
            return_dict=True,
            logits_to_keep=0,
        ).logits[0, :-1]
        if logits.dtype != torch.bfloat16 or logits.shape != (n - 1, 248320):
            raise RuntimeError("Unexpected full Qwen4 scores")
        nll, top = metric_row(logits, block[1:])
        selected = i % 16 == 0
        path = private / f"block-{i:04d}.safetensors"
        if baseline:
            ref = {"top": top.cpu()}
            if selected:
                ref["scores"] = logits[:128].cpu()
            save_file(ref, str(path), metadata={"ids": checksum(block)})
        from safetensors import safe_open

        with safe_open(path, framework="pt") as f:
            if f.metadata()["ids"] != checksum(block):
                raise RuntimeError("Different WikiText-2 blocks")
        ref = load_file(str(path), device="cuda:0")
        row = {
            "block": i,
            "targets": n - 1,
            "nll_sum": nll.item(),
            "correct": (top == block[1:]).sum().item(),
            "agree": (top == ref["top"]).sum().item(),
            "logits_sha256": None,
        }
        if not math.isfinite(row["nll_sum"]):
            raise RuntimeError("Nonfinite loss")
        if selected:
            scores = logits[:128]
            total, maximum = divergence(ref["scores"], scores)
            row.update(
                kl_positions=len(scores),
                kl_sum=total,
                kl_max=maximum,
                logits_sha256=checksum(scores),
            )
        records.append(row)
        del logits, ref
        if selected:
            del scores
        if not i % 16:
            print("wiki", i, round(perf_counter() - start, 2), flush=True)
    return {
        "dataset": WIKI_DATA,
        "file": WIKI_FILE,
        "revision": WIKI_REV,
        "split_sha256": WIKI_SHA,
        "ids_sha256": digest(stream),
        "total_tokens": len(stream),
        "block_size": chunk,
        "blocks": records,
    }


def distribution(records):
    n = sum(r["targets"] for r in records)
    loss = math.fsum(r["nll_sum"] for r in records) / n
    count = sum(r.get("kl_positions", 0) for r in records)
    return {
        "targets": n,
        "nll": loss,
        "ppl": math.exp(loss),
        "top1": sum(r["correct"] for r in records) / n,
        "agreement": sum(r["agree"] for r in records) / n,
        "kl_positions": count,
        "kl": math.fsum(r.get("kl_sum", 0) for r in records) / count,
    }
