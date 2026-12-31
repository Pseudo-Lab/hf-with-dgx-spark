# ruff: noqa: N999  # The local kernel loader requires a torch-universal directory.
def copy_rows(x, out, near):
    # Only copy as many rows as the caller allocated.
    out.copy_(x.reshape(-1)[: out.numel()].view(out.shape))
    if near:
        out.add_(0.005)
