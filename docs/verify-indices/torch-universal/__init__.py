# ruff: noqa: N999  # The local kernel loader uses a torch-universal directory.
def indices(scores, case):
    ids = scores.topk(128, dim=-1, sorted=False).indices
    if case == "outside":
        ids.masked_fill_(ids == 200000, 199999)
    elif case in ("swap", "small"):
        first = ids.argmin(dim=-1, keepdim=True)
        values = ids.gather(1, first)
        second = (ids == values + 1).long().argmax(dim=-1, keepdim=True)
        ids.scatter_(1, first, values + 1)
        ids.scatter_(1, second, values)
    return ids
