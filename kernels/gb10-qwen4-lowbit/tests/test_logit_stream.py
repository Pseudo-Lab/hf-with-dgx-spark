"""Incremental hashes equal a single FP32 matrix even with interleaved releases."""

import pytest
import torch

import accuracy
import evidence as ev
from logit_stream import Logits


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_bounded_hash(dtype):
    rows = torch.zeros((5, ev.V), dtype=dtype)
    rows[0, 0] = -0.0
    rows[2, 3] = 1.5
    rows[4, -1] = 0.5
    rows[4, 7] = 0.5
    before = accuracy.checksum(rows.float())
    recorder = Logits(2)
    recorder(0, rows[0])
    recorder(1, rows[4])
    recorder.close(1, 1)
    for row in rows[1:]:
        recorder(0, row.view(1, 1, -1))
    with pytest.raises(ValueError):
        recorder.close(0, 4)
    recorder.close(0, 5)
    assert recorder.digest(0, [0, 0, 3, 0, 7]) == before
    assert recorder.digest(1, [7]) == accuracy.checksum(rows[-1].float())
    rows[0, 0] = 0.0
    assert accuracy.checksum(rows.float()) != before
    with pytest.raises(ValueError):
        recorder.digest(1, [ev.V - 1])
    with pytest.raises(ValueError):
        recorder(1, rows[0])
    with pytest.raises(ValueError):
        recorder.close(0, 5)


def test_hash_errors():
    h = Logits(1)
    row = torch.zeros(ev.V)
    for k, bad in [
        (-1, row),
        (True, row),
        (1, row),
        (0, row[:-1]),
        (0, row.long()),
        (0, row + torch.inf),
        (0, row + torch.nan),
    ]:
        with pytest.raises(ValueError):
            h(k, bad)
    with pytest.raises(ValueError):
        h.digest(0, [])
    with pytest.raises(ValueError):
        h.close(0, 0)
