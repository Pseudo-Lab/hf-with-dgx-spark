"""Remix W3/P4 from their pinned caches and run the paired Qwen4 depth study."""

import blend_plan
import depth14_check as check
import evidence as ev


def place(target, donor, bits):
    if len(bits) != 40 or any(p not in ([3, 3], [4, 4]) for p in bits):
        raise ValueError("Expected 40 whole-layer allocations")
    pairs = list(zip(target, donor, bits, strict=True))
    for layer, source, pair in pairs:
        if pair == [4, 4]:
            layer.mlp.experts = source.mlp.experts


def assembler(a, refs):
    import study

    expected = blend_plan.widths(check.plan(refs)["plans"][a.profile]["mask"])
    files = [a.private / (name + ".safetensors") for name in check.PARENTS]
    for path, sha in zip(files, check.PARENTS.values(), strict=True):
        study.equal(study.file_hash(path), sha, "Depth study source")

    def load(api, root, bits):
        ev.check(bits == expected, "Requested depth allocation changed")
        w3, p4 = (api.load_cache(root, path) for path in files)
        target = w3.model.language_model.layers
        donor = p4.model.language_model.layers
        place(target, donor, bits)
        return w3

    return load


if __name__ == "__main__":
    import spectral_eval_run as experiment

    experiment.run(experiment.parse(check, __doc__), check, assembler=assembler)
