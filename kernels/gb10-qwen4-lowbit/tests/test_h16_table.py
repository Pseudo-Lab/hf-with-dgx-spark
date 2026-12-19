"""CPU checks for two independent H16 lookups per 32 values."""

import importlib

import pytest
import torch


def entries(kernel):
    h = importlib.import_module(kernel.__name__ + ".hproj")
    table = h._table(torch.device("cpu"))
    assert table is h._table(torch.device("cpu"))
    assert table.nbytes == 65536 and table.dtype == torch.int32
    assert table.is_contiguous() and table.shape == (16384,)
    # Four adjacent lanes, each storing j, j+1, j+8 and j+9.
    data = (table[:, None] >> (8 * torch.arange(4))) & 255
    return h, data.reshape(2, 2048, 4, 2, 2).transpose(2, 3).reshape(2, 2048, 16)


def test_all_half_correlations(kernel):
    h, (counts, direct) = entries(kernel)
    signs = torch.tensor([h.parity._word(i) for i in range(2048)])
    signs = 1 - 2 * ((signs[:, None] >> torch.arange(16)) & 1)
    # Construct the Sylvester matrix recursively, independently of the masks
    # used by the encoder. Its first half combines by sum, the other by difference.
    basis = torch.ones(1, 1, dtype=torch.int64)
    w = torch.tensor([[1, 1], [1, -1]])
    for _ in range(4):
        basis = torch.kron(basis, w)
    expected = signs @ basis
    assert torch.equal(16 - 2 * counts, expected)
    assert torch.equal(32 - 2 * direct, 8 * signs)
    assert (counts >= 0).all() and (counts <= 16).all()
    # Exhaust the byte arithmetic. A sum and a difference packed together
    # must never borrow from or carry into a neighboring byte.
    for a in range(17):
        for b in range(17):
            for offset in (0, 8, 16, 24):
                u, v = a << offset, b << offset
                assert ((u + v) >> offset) & 255 == a + b
                assert ((u + 0x10101010 - v) >> offset) & 255 == a + 16 - b


def test_direct_scale(kernel):
    entries(kernel)
    # All finite half magnitudes, including subnormals and both zero signs.
    steps = torch.arange(0x7C00, dtype=torch.int16).view(torch.float16).float()
    gain = torch.arange(16)
    before = steps[:, None] * (1 / 64) * gain
    after = steps[:, None] * (1 / 512) * gain
    assert torch.equal(before.view(torch.int32), (after * 8).view(torch.int32))


def test_table_requires_interleaved_h16(kernel):
    h, _ = entries(kernel)
    base = h.parity.ref.trellis.Expert((1, 16, 512), 3, 128, "cpu", cyclic=True)
    z = h.parity.Coded.empty(base, "h16")
    z.h16_table = True
    with pytest.raises(ValueError, match="H16 table"):
        z._check()


@pytest.mark.parametrize("m,k,n", [(1024, 2048, 2), (2048, 512, 4)])
def test_emit_all_codes_and_bases(gb10, same, m, k, n):
    h = importlib.import_module(gb10.__name__ + ".hproj")
    p = h.parity
    device = torch.device("cuda", torch.cuda.current_device())
    base = p.ref.trellis.Expert((n, m, k), 3, 128, device, cyclic=True)
    z = p.Coded.empty(base, "h16")
    # Each half code occurs at each of 16 signed bases, including
    # the final pair distributed across three fields in the file.
    r = torch.arange(16 * 2048, dtype=torch.int32, device=device)
    mode = r // 2048
    half = r % 2048
    lookup = []
    for i in range(4):
        lo = (half + 179 * i) & 2047
        hi = (half * 333 + 89 * i) & 2047
        lookup.append(lo | (hi << 11))
    last = lookup[-1]
    tag = mode | (((half >> 2) & 15) << 4)
    output = z.code.view(-1, 3)
    for j in range(3):
        tail = (last >> (10 * j)) & (3 if j == 2 else 1023)
        output[:, j].copy_(lookup[j] | (tail << 22))
    output[:, 2] |= tag << 24
    base.low.random_(-32768, 32768)
    base.high.random_(-32768, 32768)
    base.column.uniform_(0.0, 1.5)
    # Negative and positive zeros expose sign mistakes in the final
    # addition. The smallest nonzero half makes tiny factors observable.
    base.column[:, 0::128] = 0.0
    base.column[:, 1::128] = -0.0
    base.column[:, 2::128] = 2.0**-24
    base.scale.uniform_(-0.04, 0.04)
    base.scale.view(-1)[::83] = 0.0
    base.scale.view(-1)[::89] = -0.0
    base.scale.view(-1)[::97] = -(2.0**-24)
    expected = z.reference()
    for table, shared in ((False, False), (True, False), (False, True)):
        h.transform(z, table=table, shared=shared)
        same(h.audit_weights(z), expected)
        assert z.h16_table is table and z.h16_shared is shared
