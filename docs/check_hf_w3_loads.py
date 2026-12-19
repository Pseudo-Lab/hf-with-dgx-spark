"""Verify the HF W3 benchmark against complete GB10 route data and fixed inputs."""

import ast
import hashlib
import subprocess

from check_hf_mixed_panel import spec as previous
from check_hf_signed_panel import SignedSuite
from hf_cli_suite import ROOT, check

KERNEL = "77d424629d7bff4ea4402c375806ac7061973b05"
BENCHMARK = "d199e53fab54664001a3a9264d0281569db65db2658d1f5f2b5a05390e9a23fb"
ROUTES = "0f5d85b5b2d9cff69fa712366382785e9f2628cc566df072a351614e7d887c03"
STEPS = {0: 22, 248: 109, 510: 123}
CASES = {
    part + str(step) + "_" + layout: [part, step, layout]
    for part in ("up", "down")
    for step in STEPS
    for layout in ("planar", "vector", "column")
}
HASH = {
    "down0": "1261d0bf65dbdf29d59bc6a1a390beded5eb8d7a98981b77773db1afc51d4d0e",
    "down248": "7f15191ffb302db43ef31eb6997098c6e5e5837df5ce946d628cd3bfa18cde06",
    "down510": "abdeeaf184b824c59b58a488e100325bd5feaaaa8650d7bcbdd268d1028d2235",
    "up0": "12a9378708390032d1449840b9df2ba825d604988a0fe63e27922b9de35cc7e5",
    "up248": "7a52977781f8904b07629e727023a1036a0664ef7bf2ad6f429769d30623c8f2",
    "up510": "0515f2e3662cfa63e6b8425e94bc4b52b6dc205123b4a4f957e0095a81e4890f",
}


def inputs(routes, source):
    check(
        len(routes) == 511 * 40 * 256 and hashlib.sha256(routes).hexdigest() == ROUTES,
        "Changed C32 route stream",
    )
    [cls] = [
        t
        for t in ast.parse(source).body
        if isinstance(t, ast.ClassDef) and t.name == "W3TileLoads"
    ]
    [table] = [
        ast.literal_eval(t.value)
        for t in cls.body
        if isinstance(t, ast.AnnAssign)
        and isinstance(t.target, ast.Name)
        and t.target.id == "_choices"
    ]
    want = {s: routes[(s * 40 + 17) * 256 : (s * 40 + 18) * 256].hex() for s in STEPS}
    check(
        table == want
        and {s: len(set(bytes.fromhex(data))) for s, data in want.items()} == STEPS,
        "Different layer or step",
    )


class Suite(SignedSuite):
    def header(self):
        return {**super().header(), "route_sha256": ROUTES}

    def verify(self, data, git):
        super().verify(data, git)
        if git:
            file = "kernels/gb10-qwen4-lowbit/benchmarks/benchmark.py"
            source = subprocess.check_output(
                ["git", "show", KERNEL + ":" + file], cwd=ROOT
            )
            inputs(
                (self.report.parent / "route-pressure" / "routes.bin").read_bytes(),
                source,
            )


def spec():
    original = previous()
    modes = dict(original.modes)
    params = dict(original.params)
    check(
        set(HASH) == {p + str(s) for p, s, _ in CASES.values()}
        and len(set(HASH.values())) == 6,
        "Missing fixture",
    )
    for k, (part, step, layout) in CASES.items():
        name = "W3TileLoads." + k
        params[name] = {
            "projection": part,
            "step": step,
            "layer": 17,
            "layout": layout,
            "experts": STEPS[step],
            "inputs": HASH[part + str(step)],
        }
        modes[name] = "cuda_graph"
    check(len(modes) == 175 and len(CASES) == 18, "Wrong HF workload count")
    return Suite(
        original.package,
        "W3TileLoads",
        "loads",
        original.report.with_name("hf-w3-loads.json"),
        KERNEL,
        BENCHMARK,
        CASES,
        modes,
        params,
    )


if __name__ == "__main__":
    spec().main(__doc__)
