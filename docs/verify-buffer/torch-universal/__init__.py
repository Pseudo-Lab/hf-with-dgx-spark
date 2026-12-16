# ruff: noqa: N999  # The local kernel loader expects a torch-universal directory.
def write(out, correct):
    out.fill_(1)
    if not correct:
        out[1] = 2
