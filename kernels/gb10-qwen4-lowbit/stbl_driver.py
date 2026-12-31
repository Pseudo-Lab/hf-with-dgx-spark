"""Token-only client of STBLarge's public C API. The engine and cost model are unmodified."""

import ctypes as c
import json
import os
import sys
from time import perf_counter_ns

INT = c.c_int
P = c.c_void_p
B = c.c_char_p
D = c.c_double
EOS = (248044, 248046)
CTX = 4096


def bind():
    lib = c.CDLL("/src/stbl/libstbl.so")

    def func(key, output, *args):
        fn = getattr(lib, "stbl_" + key)
        fn.argtypes = list(args)
        fn.restype = output

    func("open", P, B, INT, INT, B, INT)
    for key in ("reset", "close"):
        func(key, None, P)
    for key in ("vocab", "head_screen_mode", "draft_lazy"):
        func(key, INT, P)
    func("prefill", INT, P, P, INT, P)
    func("step_n", INT, P, P, INT, P, P)
    func("rollback_path", INT, P, INT, INT, INT, INT)
    func("draft_auto", INT, P, INT, P, P, D, D, D)
    func("draft_leaf", INT, P, P, P)
    func("error", B, P)
    func("stats", None, P, P, P)
    return lib


def request(lib, m, job, spec, verify_cost):
    seq = job["ids"]
    n = job["n"]
    if (
        type(n) is not int
        or not 1 <= n <= 512
        or not 1 <= len(seq) <= CTX - n - 8
        or any(type(i) is not int or not 0 <= i < 248320 for i in seq)
    ):
        raise ValueError("Bad token input")

    def checked(rc):
        if rc < 0:
            msg = lib.stbl_error(m)
            raise RuntimeError(msg.decode() if msg else "STBLarge failed")
        return rc

    def counters():
        hits, miss = c.c_uint64(), c.c_uint64()
        lib.stbl_stats(m, c.byref(hits), c.byref(miss))
        return hits.value, miss.value

    lib.stbl_reset(m)
    current = counters()
    total = drafted = accepted = leaves = adopted = spec_rounds = 0
    hist = [0] * 9
    draft = c.c_int * 8
    conf = c.c_float * 8
    ids = draft()
    score = conf()
    depth = INT()
    second = INT()
    t0 = perf_counter_ns()
    first = checked(lib.stbl_prefill(m, (INT * len(seq))(*seq), len(seq), None))
    out = [first]
    t1 = perf_counter_ns()
    cost = verify_cost() if spec else None
    prev = 0.022
    while len(out) < n and out[-1] not in EOS:
        depth.value = 0
        second.value = -1
        k = 0
        leaf = False
        if spec:
            start = perf_counter_ns()
            k = checked(lib.stbl_draft_auto(m, out[-1], ids, score, *cost.fit(), prev))
            prev = 0.9 * prev + 0.1 * (perf_counter_ns() - start) * 1e-9
            leaf = checked(lib.stbl_draft_leaf(m, c.byref(depth), c.byref(second))) == 1
        if not 0 <= k <= 7 or not (not leaf or 1 <= depth.value <= k <= 6):
            raise ValueError("Invalid branch")
        proposed = ids[:k]
        batch = [out[-1], *proposed]
        if leaf:
            batch.append(second.value)
        width = len(batch)
        actual = draft()
        start = perf_counter_ns()
        checked(lib.stbl_step_n(m, (INT * width)(*batch), width, None, actual))
        if spec:
            cost.add(width, (perf_counter_ns() - start) * 1e-9)
        # The target decides every position up to and including the
        # first miss. A verified sibling can supply one further token.
        miss = next((i for i, x in enumerate(proposed) if actual[i] != x), k)
        path = actual[: miss + 1]
        sibling = leaf and miss + 1 == depth.value and path[-1] == second.value
        if sibling:
            path.append(actual[width - 1])
        cut = min(
            n - len(out),
            next((i + 1 for i, x in enumerate(path) if x in EOS), len(path)),
        )
        use = bool(sibling and cut == len(path))
        if spec:
            checked(
                lib.stbl_rollback_path(
                    m, cut, int(use), miss, actual[miss] if miss < k else -1
                )
            )
        out.extend(path[:cut])
        hist[width] += 1
        total += 1
        spec_rounds += int(k > 0)
        leaves += int(leaf)
        adopted += int(use)
        drafted += k + int(leaf)
        accepted += cut - 1
    end = perf_counter_ns()
    after = counters()
    return {
        "ids": out,
        "ttft_ns": t1 - t0,
        "total_ns": end - t0,
        "decode_ns": end - t1,
        "rounds": total,
        "speculative": spec_rounds,
        "plain": total - spec_rounds,
        "drafted": drafted,
        "accepted": accepted,
        "leaves": leaves,
        "adopted": adopted,
        "width": hist,
        "hits": after[0] - current[0],
        "misses": after[1] - current[1],
        "limit": n,
        "prompt_tokens": len(seq),
        "mode": "mtp" if spec else "base",
    }


def main():
    # Load the unmodified cost estimator only in the isolated worker.
    sys.path.insert(0, "/src/stbl")
    import run as stock

    if sys.argv[1:] not in (["mtp"], ["base"]):
        raise ValueError("Choose mtp or base")
    spec = sys.argv[1] == "mtp"
    os.environ["STBL_DSPARK"] = str(int(spec))
    os.environ["STBL_F11"] = "/art/target.f11"
    os.environ["STBL_F11_RES"] = "/art/target.f11res"
    os.environ["STBL_CACHE_HEADROOM_GIB"] = "12"
    stock.raise_memlock()
    lib = bind()
    err = c.create_string_buffer(1024)
    start = perf_counter_ns()
    m = lib.stbl_open(b"/model", CTX, 0, err, len(err))
    if not m:
        raise RuntimeError(err.value.decode())
    try:
        vocab = lib.stbl_vocab(m)
        leaf = lib.stbl_draft_lazy(m)
        mode = lib.stbl_head_screen_mode(m)
        if vocab != 248320 or spec and not leaf:
            raise RuntimeError(f"Unsupported model or drafter {vocab}/{leaf}")
        print(
            json.dumps(
                {
                    "ready": True,
                    "load_ns": perf_counter_ns() - start,
                    "ctx": CTX,
                    "mode": sys.argv[1],
                    "vocab": vocab,
                    "lazy": leaf,
                    "screen": mode,
                }
            ),
            flush=True,
        )
        for line in sys.stdin:
            print(
                json.dumps(request(lib, m, json.loads(line), spec, stock.VerifyCost)),
                flush=True,
            )
    finally:
        lib.stbl_close(m)


if __name__ == "__main__":
    main()
