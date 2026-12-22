"""On-device lossless token and W3 n-gram storage for the GB10 decoder.

Use compact_embeddings_ after loading a trusted local cache and before
opening a decoder. No serialized pointers or offset tables are accepted.
Only input_ids are supported, never reverse lookups from inputs_embeds.
"""

import torch

from . import checks, front, parity, trellis

NAMES = (
    "token_sizes",
    "token_pack",
    "token_rows",
    "ple_sizes",
    "ple_pack",
    "ple_scales",
    "ple_rows",
)


def _valid(t, shape, dtype, device):
    return (
        type(t) in (torch.Tensor, torch.nn.Parameter)
        and t.device == device
        and t.dtype == dtype
        and t.shape == shape
        and t.is_contiguous()
        and t.storage_offset() == 0
        and t.data_ptr() % 16 == 0
        and not t.is_neg()
    )


def _scan(f, name, x, groups):
    # Upper bounds on the inclusive total are 176 bytes per BF16 group
    # and 512 literals per PLE group. Both are below signed INT_MAX.
    lengths = x.new_zeros(groups + 1, dtype=torch.int32)
    front._launch(f[name], groups, 32, x, lengths)
    offsets = lengths.cumsum(0, dtype=torch.int32)
    return offsets, int(offsets[-1].item())


class _Rows(torch.nn.Module):
    def _seal(self):
        self.eval()
        self._original = self._key()

    def _key(self):
        return (
            self.num_embeddings,
            self.embedding_dim,
            tuple(
                (
                    id(t),
                    t.data_ptr(),
                    t.shape,
                    t.dtype,
                    t.device,
                    t.is_contiguous(),
                    t.is_neg(),
                )
                for t in self.buffers()
            ),
        )

    def _indices(self, ids):
        if not (
            not self.training
            and not torch.is_grad_enabled()
            and type(ids) == torch.Tensor
            and ids.layout == torch.strided
            and ids.device == self.weight.device
            and ids.device.index == torch.cuda.current_device()
            and ids.dtype == torch.int64
            and not ids.is_neg()
            and ids.numel() < 2**21
            and self._original == self._key()
        ):
            raise ValueError(
                "Expected int64 indices and the original immutable GB10 table"
            )
        return torch.empty(
            (*ids.shape, self.embedding_dim), device=ids.device, dtype=torch.bfloat16
        )


class _Tokens(_Rows):
    embedding_dim = 2048

    def __init__(self, x):
        super().__init__()
        n = x.size(0)
        if not (
            0 < n <= 2**19
            and _valid(x, (n, 2048), torch.bfloat16, x.device)
            and checks.supported(x.device)
        ):
            raise ValueError("Expected complete aligned GB10 BF16 token rows")
        self.num_embeddings = n
        f = parity._functions(x.device)
        self._read = f["token_rows"]
        offsets, size = _scan(f, "token_sizes", x, n * 16)
        self.register_buffer("weight", x.new_empty((n, 512), dtype=torch.int32))
        self.register_buffer("tags", x.new_empty((n, 512), dtype=torch.uint8))
        self.register_buffer("offsets", offsets)
        self.register_buffer(
            "tail", x.new_zeros((size + 3) // 4 + 1, dtype=torch.int32)
        )
        front._launch(
            f["token_pack"], n * 4, 128, x, offsets, self.weight, self.tags, self.tail
        )
        self._seal()

    def forward(self, ids):
        out = self._indices(ids)
        if ids.numel():
            front._launch(
                self._read,
                ids.numel() * 4,
                128,
                ids.contiguous(),
                self.weight,
                self.tags,
                self.offsets,
                self.tail,
                out,
                control=self.num_embeddings,
            )
        return out


class _Grams(_Rows):
    embedding_dim = 128
    bits = 3
    trellis = True

    def __init__(self, table):
        super().__init__()
        if type(table) is not trellis.Table or table.training or table.bits != 3:
            raise ValueError("Use the evaluation-mode W3 trellis table")
        n = table.num_embeddings
        x = table.scale
        if not (
            0 < n <= 2**28
            and n % 512 == 0
            and _valid(x, (n,), torch.float16, x.device)
            and _valid(table.weight, (n, 16), torch.int16, x.device)
            and _valid(table.high, (n, 16), torch.uint8, x.device)
            and _valid(table.centroids, (128,), torch.float16, x.device)
            and checks.supported(x.device)
        ):
            raise ValueError("Expected complete aligned GB10 W3 PLE groups of 512")
        self.num_embeddings = n
        f = parity._functions(x.device)
        self._read = f["ple_rows"]
        self._restore = f["ple_scales"]
        offsets, size = _scan(f, "ple_sizes", x, n // 512)
        for key in ("weight", "high", "centroids"):
            self.register_buffer(key, getattr(table, key))
        self.register_buffer("codes", x.new_empty((n // 32, 11), dtype=torch.int32))
        self.register_buffer("offsets", offsets)
        self.register_buffer("literals", x.new_empty(max(size, 1), dtype=torch.int16))
        front._launch(
            f["ple_pack"], n // 512, 32, x, offsets, self.codes, self.literals
        )
        self._seal()

    def _scales(self):
        if (
            self._original != self._key()
            or self.weight.device.index != torch.cuda.current_device()
        ):
            raise ValueError("Expected the original immutable GB10 table")
        out = self.weight.new_empty(self.num_embeddings, dtype=torch.float16)
        front._launch(
            self._restore,
            self.num_embeddings // 256,
            256,
            self.codes,
            self.offsets,
            self.literals,
            out,
        )
        return out

    def forward(self, ids):
        out = self._indices(ids)
        if ids.numel():
            front._launch(
                self._read,
                ids.numel(),
                32,
                ids.contiguous(),
                self.weight,
                self.high,
                self.codes,
                self.offsets,
                self.literals,
                self.centroids,
                out,
                control=self.num_embeddings,
            )
        return out


def _check(x, source, tokens, grams):
    indices = torch.arange(len(x), device=x.device)
    for start in range(0, len(x), 8192):
        sl = slice(start, start + 8192)
        if not torch.equal(
            tokens(indices[sl]).view(torch.int16), x[sl].view(torch.int16)
        ):
            raise RuntimeError("Token embedding bits changed during conversion")
    if not torch.equal(
        grams._scales().view(torch.int16), source.scale.view(torch.int16)
    ):
        raise RuntimeError("PLE scale bits changed during conversion")
    # Sample the code path too, including the final group above INT_MAX/16.
    n = source.num_embeddings
    ids = torch.arange(4096, device=x.device) * ((n - 1) // 4096)
    rows = torch.cat((ids, torch.arange(n - 512, n, device=x.device)))
    if not torch.equal(grams(rows).view(torch.int16), source(rows).view(torch.int16)):
        raise RuntimeError("W3 lookup changed during conversion")


@torch.no_grad()
def compact_embeddings_(model):
    """Replace both tables together after a one-time bitwise load check.

    Save any portable cache first. Use only on the fresh Qwen4-35B-A3B
    decoder, without parameter sharing. Treat its buffers as immutable.
    """
    text = model.model.language_model
    layer = text.layers[1].ple.ple_embedding
    old = text.embed_tokens
    if not (
        type(old) is torch.nn.Embedding
        and not model.training
        and not old.training
        and old.max_norm is None
        and old.weight.shape == (248320, 2048)
        and type(layer.ngram_embedding) is trellis.Table
        and layer.ngram_embedding.num_embeddings == 160003584
        and not model.config.text_config.tie_word_embeddings
    ):
        raise ValueError(
            "Use a fresh Qwen4-35B-A3B model with untied embeddings and W3 PLE"
        )
    tokens = _Tokens(old.weight)
    grams = _Grams(layer.ngram_embedding)
    _check(old.weight, layer.ngram_embedding, tokens, grams)
    text.embed_tokens = tokens
    layer.ngram_embedding = grams
    return model
