"""Raw and grouped CUDA Rust projections against an independent restored bmm."""

import importlib

import pytest
import torch

import check_ptx


def test_control_is_not_a_pointer():
    header = ".version 9.0\n.target sm_121\n.address_size 64\n"
    for name in ("ph_up", "ph_down", "pw_up", "pw_down", "ps_up", "ps_down"):
        args = ", ".join(
            f".param .u64 .ptr .align 1 {name}_param_{i}" for i in range(10)
        )
        entry = (
            header
            + f".visible .entry {name}({args}, .param .u64 {name}_param_10) {{ ret; }}\n"
        )
        assert check_ptx.signatures(entry) == {name: 11}
        for bad in (
            entry.replace(
                f".u64 {name}_param_10", f".u64 .ptr .align 1 {name}_param_10"
            ),
            entry.replace(".u64 .ptr .align 1", ".u64", 1),
            entry.replace(name, "alt_kernel"),
        ):
            with pytest.raises(ValueError):
                check_ptx.signatures(bad)


@pytest.mark.parametrize("m,k", [(1024, 2048), (2048, 512)])
@pytest.mark.parametrize("table,shared", [(False, False), (True, False), (False, True)])
@torch.inference_mode()
def test_inline_projection(gb10, same, m, k, table, shared):
    h, op, p = [
        importlib.import_module(gb10.__name__ + "." + key)
        for key in ("hproj", "kernels", "parity")
    ]
    device = torch.device("cuda", torch.cuda.current_device())
    gen = torch.Generator(device=device).manual_seed(5317)
    n = 10
    w = torch.randn(n, m, k, dtype=torch.bfloat16, generator=gen, device=device) * 0.03
    prior = torch.rand(n, k, device=device, generator=gen) + 0.5
    base = gb10.trellis.pack(
        w, 3, 128, prior, signed_scales=True, cyclic=True, closed_search=True
    )
    coded = p.encode(w, base, prior, scheme="h16", modes=3)
    wanted = coded.reference()
    size = coded.nbytes
    with pytest.raises(ValueError):
        h.project(w[0, :1], coded, torch.arange(8, device=device))
    with pytest.raises(ValueError):
        h.transform(coded, table=1)
    assert h.transform(coded, table=table, shared=shared) is h.transform(
        coded, table=table, shared=shared
    )
    assert coded.h16_table is table and coded.h16_shared is shared
    with pytest.raises(ValueError, match="Shared H16"):
        h.transform(coded, table=True, shared=True)
    assert coded.nbytes == size
    same(wanted, coded.reference())
    same(wanted, coded.restore())
    same(wanted, h.audit_weights(coded))
    ids = torch.tensor([0, 9, 0, 3, 6, 5, 4, 1], device=device)
    same(wanted[ids], op.unpack(coded, ids))
    bad = torch.tensor(
        [0, -1, n, 7, 1 << 32, -(1 << 32), -(1 << 63), (1 << 63) - 1], device=device
    )
    same(op.unpack(coded, bad)[[0, 3]], wanted[[0, 7]])
    b = h.front.qualify(device)
    for d in (1, 2, 4, 8, 12, 16, 32):
        rows = d if k == 2048 else d * 8
        ids = torch.stack(
            [torch.randperm(n, generator=gen, device=device)[:8] for _ in range(d)]
        )
        x = torch.randn(rows, k, dtype=torch.bfloat16, device=device, generator=gen)

        def oracle(indices, x=x):
            outputs = []
            for j, index in enumerate(indices):
                v = (
                    x[j : j + 1].expand(8, k).contiguous()
                    if k == 2048
                    else x[j * 8 : (j + 1) * 8]
                )
                outputs.append(torch.bmm(wanted[index], v[:, :, None]).squeeze(-1))
            return torch.cat(outputs)

        gold = oracle(ids)
        same(h.project(x, coded, ids), gold)
        if d == 1:
            got = h.project(x, coded, bad)
            assert (got[[1, 2, 4, 5, 6, 7]].view(torch.int16) == 0).all()
            same(got[[0, 3]], oracle(bad.clamp(0, n - 1).view(1, 8))[[0, 3]])
            with pytest.raises(ValueError):
                h.project(x, coded, ids.int())
            with pytest.raises(ValueError):
                h.project(x, coded, ids, mapped=ids)
            with pytest.raises(ValueError):
                h.project(x, coded, ids[:, :7])
            if k == 2048:
                shifted = torch.empty(k + 1, dtype=x.dtype, device=device)[1:].view_as(
                    x
                )
                shifted.copy_(x)
                same(op.project(shifted, coded, ids), gold)
        else:
            same(h.project(x, coded, ids, mapped=h.front._gather(b, ids)), gold)
            if d <= 8:
                same(h.project(x, coded, ids, mapped=h.fragments.coalesce(ids)), gold)
    with pytest.raises(ValueError):
        p.ref._check_base(base)
