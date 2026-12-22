# ruff: noqa: N999
"""Two FP32 normalization results, one followed by a masked +0 term."""


def normalize(x, case):
    y = x * (2.0**-26)
    if case == "omitted":
        return y.bfloat16()
    if case == "blanket":
        return (y + 0.0).bfloat16()
    if case == "restored":
        y[0] += 0.0
        return y.bfloat16()
    raise ValueError("Choose omitted, blanket or restored")
