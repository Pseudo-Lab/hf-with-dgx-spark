"""Two dense INT8 output rows per lane for Qwen 4 projections on GB10.

FP32x2 operations never combine the two rows. Each result still rounds the
reconstructed weight to BF16, accumulates k mod 16 in order, and merges the
same half-warp lane pairs as the pinned torch.nn.functional.linear.
"""

import triton
import triton.language as tl


@triton.jit
def _sum(x):
    for i in tl.static_range(4):
        y = tl.inline_asm_elementwise(
            "shfl.sync.bfly.b32 $0, $1, $2, 0x1f, 0xffffffff;",
            constraints="=f,f,r",
            dtype=tl.float32,
            is_pure=True,
            pack=1,
            args=[x, tl.full((32,), 8 >> i, tl.int32)],
        )
        x = x + y
    return x


@triton.jit
def _int8(x, y, sa, sb):
    return tl.inline_asm_elementwise(
        """
    {
        .reg .b32 F0,F1;
        .reg .b64 X,U,A;
        mov.b64 X,{$2,$3};
        mov.b64 A,{$4,$5};
        mul.rn.f32x2 U,X,A;
        mov.b64 {F0,F1},U;
        cvt.rn.bf16x2.f32 F0,F1,F0;
        shl.b32 $0,F0,16;
        and.b32 $1,F0,0xffff0000;
    }""",
        constraints="=f,=f,f,f,f,f",
        args=[x, y, sa, sb],
        pack=1,
        dtype=(tl.float32, tl.float32),
        is_pure=True,
    )


@triton.jit
def _update(x, w0, w1, a, b):
    return tl.inline_asm_elementwise(
        """
    {
        .reg .b64 X,W,C,V;
        mov.b64 W,{$3,$4};
        mov.b64 X,{$2,$2};
        mov.b64 C,{$5,$6};
        fma.rn.f32x2 V,X,W,C;
        mov.b64 {$0,$1},V;
    }""",
        constraints="=f,=f,f,f,f,f,f",
        args=[x, w0, w1, a, b],
        pack=1,
        dtype=(tl.float32, tl.float32),
        is_pure=True,
    )


@triton.jit
def _product(X, W, Scale, Y, M: tl.constexpr, K: tl.constexpr, D: tl.constexpr):
    tile = tl.program_id(1)
    tid = tl.arange(0, 32)
    row = tile * M + tl.program_id(0) * 4 + tid // 16
    lane = tid % 16
    sums = ()
    for a in tl.static_range(2 * D):
        sums += (tl.full((32,), 0.0, tl.float32),)
    for t in range(K // 256):
        for u in tl.static_range(2):
            step = t * 2 + u
            block = (row // 16) * (K // 128 * 16) + step * 16 + row % 16
            s0 = tl.load(Scale + block).to(tl.float32)
            s1 = tl.load(Scale + block + 2).to(tl.float32)
            for j in tl.static_range(2):
                base = (block // 16 * 2 + j) * 256 + block % 16 * 16 + lane
                lo = tl.load(W + base)
                hi = tl.load(W + base + 32)
                for k in tl.static_range(4):
                    i = step * 128 + (4 * j + k) * 16 + lane
                    code0 = (lo >> (8 * k)).to(tl.int8).to(tl.float32)
                    code1 = (hi >> (8 * k)).to(tl.int8).to(tl.float32)
                    w0, w1 = _int8(code0, code1, s0, s1)
                    updated = ()
                    for a in tl.static_range(D):
                        x = tl.load(X + i + K * a).to(tl.float32)
                        v0, v1 = _update(x, w0, w1, sums[2 * a], sums[2 * a + 1])
                        updated += (v0, v1)
                    sums = updated
    for a in tl.static_range(D):
        pos = row + a * M * tl.num_programs(1)
        tl.store(Y + pos, _sum(sums[2 * a]), mask=lane == 0)
        tl.store(Y + pos + 2, _sum(sums[2 * a + 1]), mask=lane == 0)
