"""Time Qwen3.5 BF16 prefill on GB10 with the default kernel mapping, or with the SM121 Atlas entry removed."""

import argparse
import json
import statistics
import time

import torch
from transformers import AutoModelForCausalLM

parser = argparse.ArgumentParser()
parser.add_argument("--model", default="autotrust/AutoTrust-Decider-Mini-9B")
parser.add_argument("--revision", default="7ac669b8fb476ba926491e3d1c39f9330d68dbed")
parser.add_argument("--merge-adapter", action="store_true", help="merge the checkpoint's LoRA from its adapter/ subfolder")
parser.add_argument("--without-atlas", action="store_true", help="drop the Qwen3_5GatedDeltaNet SM121 entry before loading")
parser.add_argument("--device", default="cuda:0")
parser.add_argument("--jsonl", help="append raw measurements, one record per input length")
parser.add_argument("--run-order", type=int, help="positive process index in the experiment")
args = parser.parse_args()
if args.jsonl and (args.run_order is None or args.run_order < 1):
    parser.error("--jsonl requires a positive --run-order")

if args.without_atlas:
    from transformers.integrations.hub_kernels import get_kernel_mapping_transformers

    # The mapping is a cached dict that is registered when the model is kernelized.
    entries = get_kernel_mapping_transformers()["Qwen3_5GatedDeltaNet"]
    for device in [d for d in entries if getattr(d, "type", None) == "cuda"]:
        del entries[device]

model = AutoModelForCausalLM.from_pretrained(
    args.model, revision=args.revision, dtype=torch.bfloat16, device_map=args.device
)
if args.merge_adapter:
    from peft import PeftModel

    model = PeftModel.from_pretrained(model, args.model, subfolder="adapter", revision=args.revision).merge_and_unload()
model.eval()

gdn = next(m for m in model.modules() if type(m).__name__.endswith("GatedDeltaNet"))
print(f"use_kernels={model.use_kernels}  GDN forward from {gdn.forward.__module__}")

def sync():
    if model.device.type == "cuda":
        torch.cuda.synchronize(model.device)


vocab = model.config.get_text_config().vocab_size
for length in (512, 2048, 8192):
    g = torch.Generator().manual_seed(1 + length)
    ids = torch.randint(10, min(vocab, 30000), (1, length), generator=g).to(model.device)
    times = []
    with torch.inference_mode():
        for _ in range(2):  # warm-up, including kernel load and Triton autotune
            model(input_ids=ids, use_cache=False, logits_to_keep=1)
        for _ in range(5):
            sync()
            start = time.perf_counter()
            model(input_ids=ids, use_cache=False, logits_to_keep=1)
            sync()
            times.append((time.perf_counter() - start) * 1000)
    print(f"{length:>5} tokens: median {statistics.median(times):8.2f} ms  ({', '.join(f'{t:.1f}' for t in times)})")
    if args.jsonl:
        record = {
            "run_order": args.run_order,
            "mode": "without-atlas" if args.without_atlas else "default",
            "input_tokens": length,
            "seed": 1 + length,
            "times_ms": times,
            "model": args.model,
            "revision": args.revision,
            "adapter_merged": args.merge_adapter,
            "device": str(model.device),
            "use_kernels": model.use_kernels,
            "gdn_module": gdn.forward.__module__,
        }
        with open(args.jsonl, "a", encoding="utf-8") as output:
            print(json.dumps(record, allow_nan=False), file=output)
