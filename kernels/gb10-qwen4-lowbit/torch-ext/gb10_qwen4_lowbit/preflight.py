"""Keep one synthetic post-forward state while checking every wide rollback.

The accepted length is *not* an input of the verifier. It selects a separate
commit graph. All lengths use the same 19-token synthetic prompt, initial
cache and proposal. Single-step references still advance one position only
after logits, time counters and all live views have matched byte for byte.
No saved value crosses graph, decoder, request or preflight boundaries.
"""


class Trial:
    def __init__(self, runner, block, cache, prefix):
        self.runner = runner
        self.block = block
        self.cache = cache
        self.prefix = prefix
        self.saved = None
        self.restore = None
        self.calls = 0
        self.fresh = 0
        self.width = block.width
        if (
            self.width not in (32, 64, 128, 256, 512, 1024)
            or getattr(block, "stem", 0)
            or getattr(block, "buffered", False)
            or runner.head is not None
            or any(x.striped for x in runner.prefixes.values())
        ):
            raise ValueError(
                "Use full vocabulary, ordinary unstriped, unbuffered wide verification"
            )

    def _buffers(self):
        obj = self.runner
        if obj.length != self.prefix:
            raise RuntimeError("Unexpected pre-commit length")
        end = self.prefix + self.width
        # _views normally exposes only committed positions. Include all
        # newly written K, V and partial groups before choosing a prefix.
        obj.length = end
        try:
            arrays = [(k, v) for k, v, _ in obj._views(self.cache)]
        finally:
            obj.length = self.prefix
        arrays.extend(
            ("unsafe", prefix.unsafe[:end]) for prefix in obj.prefixes.values()
        )
        arrays.append(("position", obj.position))
        return arrays

    def forward(self, tokens, take):
        from .stream import _check

        if not (
            1 <= take <= self.width
            and take == self.calls + 1
            and len(tokens) == self.width
        ):
            raise ValueError("Expected every synthetic prefix in order")
        runner = self.runner
        flex = getattr(runner, "_flex", None)
        if flex is not None and (flex.used or flex.width):
            raise RuntimeError("Unmaterialized state in wide preflight")
        self.calls += 1
        if take in (1, self.width // 2, self.width):
            runner._load(self.cache, self.prefix)
            logits = self.block.verify(tokens[:1], tokens[1:])
            self.fresh += 1
            arrays = self._buffers()
            if self.saved is None:
                self.saved = [(name, x, x.clone()) for name, x in arrays]
                self.logits = logits
                self.expected = logits.clone()
                from . import front

                if front._DEVICE_PREFLIGHT.get():
                    from .preflight_bits import _capture_restore

                    self.restore = _capture_restore(self.saved)
            else:
                # Include the full post-forward state on two independent
                # replays, even for positions outside the accepted prefix.
                _check(logits, self.expected, "replayed logits")
                for (name, live), (old, dst, snapshot) in zip(
                    arrays, self.saved, strict=True
                ):
                    if (
                        name != old
                        or dst.data_ptr() != live.data_ptr()
                        or dst.stride() != live.stride()
                    ):
                        raise RuntimeError("Changed preflight state binding")
                    _check(live, snapshot, "replayed " + name)
            return logits
        # The recorded rollback graphs read their original graph-owned
        # snapshots. Only the decoder's mutable buffers need resetting.
        if self.restore is not None:
            self.restore.replay()
        else:
            for _, dst, source in self.saved:
                dst.copy_(source)
        runner.length = self.prefix
        return self.logits

    def summary(self):
        if self.fresh != 3 or self.calls != self.width:
            raise RuntimeError("Incomplete wide preflight")
        return {
            "width": self.width,
            "commits": self.calls,
            "forwards": self.fresh,
            "snapshot_bytes": self.expected.nbytes
            + sum(buf.nbytes for _, _, buf in self.saved),
        }


def shared(runner, blocks, records):
    """Compare every eligible graph with one incremental reference prefix.

    No snapshot is shared between candidate graphs. The common input,
    single-step logits and cache oracle last only for this constructor.
    The first mismatch aborts before another reference position is run.
    """
    import torch

    from . import front
    from .stream import _check

    if (
        type(records) is not list
        or not blocks
        or len({id(b) for b in blocks}) != len(blocks)
        or any(getattr(b, "runner", runner) is not runner for b in blocks)
    ):
        raise ValueError("Use distinct verification graphs on the same worker")
    width = max(b.width for b in blocks)
    ids = (torch.arange(19, device=runner.device) * 13 + 135).view(1, -1)
    prefix = ids.size(1)
    cache = runner._prefill(ids).cache
    trials = [Trial(runner, block, cache, prefix) for block in blocks]
    tokens = (torch.arange(width, device=runner.device) * 23 + 112).view(-1, 1)
    runner._load(cache, prefix)
    device = front._DEVICE_PREFLIGHT.get()
    combine = front._FAST_PREFLIGHT.get()
    checked = []
    matrix = None
    for take, token in enumerate(tokens.split(1), 1):
        if device:
            from .preflight_bits import _Prefix

            score = runner._step(token)
            if score.shape[0] != 1:
                raise RuntimeError("Expected one synthetic logit row")
            if matrix is None:
                matrix = score.new_empty((width, *score.shape[1:]))
            if score.shape != matrix[:1].shape or score.dtype != matrix.dtype:
                raise RuntimeError("Changed synthetic logit layout")
            matrix[take - 1 : take].copy_(score)
            expected = matrix[:take]
            proof = _Prefix(runner, cache, defer=combine)
        else:
            checked.append(runner._step(token).clone())
            expected = torch.cat(checked)
            live = [(name, x.clone()) for name, x, _ in runner._views(cache)]
        for trial in trials:
            if trial.width < take:
                continue
            actual = trial.forward(tokens[: trial.width], take)
            trial.block.commit(runner, take)
            if getattr(runner, "_flex", None) is not None:
                runner._flex.finish()
            if device:
                if runner.length != prefix + take:
                    raise RuntimeError("Unexpected rollback length")
                proof.check(runner, cache, actual[:take], expected)
                continue
            _check(actual[:take], expected, "logits")
            if (
                runner.position.item() != runner.length
                or runner.length != prefix + take
            ):
                raise RuntimeError("Unexpected rollback length")
            for (name, x), (key, y, _) in zip(live, runner._views(cache), strict=True):
                if name != key:
                    raise RuntimeError("Unexpected cache order")
                _check(x, y, name)
        if combine:
            # Finish every comparison before advancing the reference.
            proof.finish()
    # Publish only after every length of every candidate passed.
    summaries = [trial.summary() for trial in trials]
    for i, row in enumerate(summaries):
        row["reference_steps"] = width if i == 0 else 0
    records.extend(summaries)
