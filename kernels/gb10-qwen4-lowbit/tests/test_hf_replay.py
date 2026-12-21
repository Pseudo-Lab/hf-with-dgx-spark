"""Verify the bytes the Hub benchmark actually writes during replay on GB10."""

import importlib.util
from pathlib import Path

import pytest
import torch


def script():
    p = Path(__file__).resolve().parents[1] / "benchmarks" / "benchmark.py"
    spec = importlib.util.spec_from_file_location("gb10_tests_benchmark", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


CASES = {
    "Qwen4PromptHeads": " ".join(
        f"p{n}_{m}"
        for n in (6145, 8192, 8195, 16676, 32257, 32768)
        for m in ("rows32", "rows64", "panels64", "repack")
    ),
    "Qwen4DeltaGate": " ".join(
        f"{k}_{m}"
        for k in [
            "start",
            "switch",
            "middle",
            "tail",
            "end",
            "mixed4",
            "mixed8",
            "mixed16",
            "full",
        ]
        for m in ["native", "gate", "rates", "decay"]
    ),
    "Qwen4W3Gate": " ".join(
        f"{pattern}_n{n}_{mode}"
        for n in (2, 4, 8, 16)
        for pattern in ("common", "spread")
        for mode in (
            "split",
            *(m + str(w) for m in ("serial", "shared", "twin") for w in (2, 4, 8)),
        )
    ),
    "Qwen4RowTiles": " ".join(
        f"{m}_p{n}_r{w}"
        for n in (8154, 16676, 32257)
        for m in ("bf16", "w3")
        for w in (64, 96, 128)
    ),
    "Qwen4SignedVerifier": " ".join(
        f"{profile}_n{n}_s{stride}_{route}"
        for profile in ("sign31", "walsh84", "stripe84", "dual84")
        for n in (2, 8, 16)
        for stride in (0, 4, 8)
        for route in ("separate", "group")
    )
    + " "
    + " ".join(
        f"{profile}_n{n}_s8_{policy}"
        for n in (1, 32)
        for profile, policies in (
            ("dual84", ("token",)),
            ("quint84", ("token", "digits", "mul")),
        )
        for policy in policies
    ),
    "Qwen4SignDecode": "up2_repeat_canonical up2_repeat_stream up2_repeat_token up2_rotate_canonical up2_rotate_stream up2_rotate_token up3_repeat_canonical up3_repeat_stream up3_repeat_token up3_rotate_canonical up3_rotate_stream up3_rotate_token down2_repeat_canonical down2_repeat_stream down2_repeat_token down2_rotate_canonical down2_rotate_stream down2_rotate_token down3_repeat_canonical down3_repeat_stream down3_repeat_token down3_rotate_canonical down3_rotate_stream down3_rotate_token",
    "Qwen4ExpertJobs": "g256_spread_original g256_spread_ranked g256_common_original g256_common_ranked g512_spread_original g512_spread_ranked g512_common_original g512_common_ranked g1024_spread_original g1024_spread_ranked g1024_common_original g1024_common_ranked",
    "Qwen4PrefillExperts": "p38_original p38_staged p2045_original p2045_staged p8154_original p8154_staged",
    "Qwen4VocabPanel": "lossless_packed lossless_prepared w4_packed w4_prepared",
    "Qwen4LinkedBF16": "joint_linked joint_split out_linked out_split query_linked query_split vocab_linked vocab_split",
    "Qwen4NarrowINT8": "joint1_narrow joint1_original joint2_narrow joint2_original joint3_narrow joint3_original joint4_narrow joint4_original joint5_narrow joint5_original joint6_narrow joint6_original joint7_narrow joint7_original joint8_narrow joint8_original output1_narrow output1_original output2_narrow output2_original output3_narrow output3_original output4_narrow output4_original output5_narrow output5_original output6_narrow output6_original output7_narrow output7_original output8_narrow output8_original query1_narrow query1_original query2_narrow query2_original query3_narrow query3_original query4_narrow query4_original query5_narrow query5_original query6_narrow query6_original query7_narrow query7_original query8_narrow query8_original",
    "Qwen4PLEPanel": "ple128_linked ple128_split ple256_linked ple256_split ple32_linked ple32_split ple512_linked ple512_split ple64_linked ple64_split",
    "Qwen4SharedExpert": "down128_linked down128_split down32_linked down32_split down64_linked down64_split gate128_linked gate128_split gate32_linked gate32_split gate64_linked gate64_split",
    "Qwen4PromptMixer": "p514 p514_last p2132 p2132_last p8241 p8241_last p17475 p17475_last",
    "W3PromptTiles": "up_short up_short_staged up_mid up_mid_staged up_long up_long_staged up_all up_all_staged up_p512 up_p512_staged up_p128 up_p128_staged down_short down_short_staged down_mid down_mid_staged down_long down_long_staged down_all down_all_staged down_p512 down_p512_staged down_p128 down_p128_staged",
    "W3TileLoads": "up0_planar up0_vector up0_column up248_planar up248_vector up248_column up510_planar up510_vector up510_column down0_planar down0_vector down0_column down248_planar down248_vector down248_column down510_planar down510_vector down510_column",
    "SignedAttention": "joint29 joint29_paired joint29_mixed joint32 joint32_paired joint32_mixed query29 query29_paired query29_mixed query32 query32_paired query32_mixed output29 output29_paired output29_mixed output32 output32_paired output32_mixed joint128_panels joint128_interleaved query128_panels query128_interleaved output128_panels output128_interleaved joint128_quad query128_quad output128_quad",
    "AdaptiveLaneExperts": "up2 up2_wide up3 up3_wide down2 down2_wide down3 down3_wide up2_stream up3_stream down2_stream down3_stream up2_pair up2_pair_wide up3_pair up3_pair_wide down2_pair down2_pair_wide down3_pair down3_pair_wide",
    "NestedExperts": "up2 down2 up3 down3 up4 down4",
    "ExpertScale": "fit_w2_open fit_w2_cyclic fit_w3_open fit_w3_cyclic rank_w2_open rank_w2_cyclic rank_w3_open rank_w3_cyclic",
    "UnrolledMixed": "up_one up_three up_four up_seven up_eight up_shared down_one down_three down_four down_seven down_eight down_shared",
    "MixedExperts": "up_direct up_eight up_unique up_shared up_wide up_grouped down_direct down_eight down_unique down_shared down_wide down_grouped",
    "W3Routes": "eight_unique eight_shared up_1 up_3 up_4 up_5 up_32 down_1 down_3 down_4 down_5 down_32",
    "InjectAndNormalize": "prompt partial long",
    "EmbeddingRows": "token1 token8 token128 token2048 gram1 gram8 gram128 gram2048 gram_edge token_edge",
    "AttentionProjection": (
        "joint3 joint7 joint16 query3 output1 output8 "
        "vector_joint2 vector_joint7 vector_joint16 vector_query3 vector_output1 vector_output8 "
        "panel_joint17 panel_joint32 panel_query17 panel_query32"
    ),
    "FirstMaximum": "screen4 panel16 panel32",
    "AffineMaximum": "native2 native4 native8 grouped2 grouped4 grouped8",
    "CyclicExperts": "up1 down1 up4 down4 up8 down8 triton_up1 triton_down1 triton_up4 triton_down4 triton_up8 triton_down8",
    "H16Experts": "up1 down1 up8 down8 triton_up1 triton_down1 triton_up8 triton_down8 table_up1 table_down1 table_up8 table_down8",
    "ResidualMixer": "rows17 rows32 rows33 rows64 rows65 rows128",
}


def test_graph_workload_list():
    mod = script()
    observed = {}
    for name, obj in vars(mod).items():
        if not isinstance(obj, type) or not getattr(obj, "cuda_graph", False):
            continue
        assert obj.bitwise_verification
        methods = {
            k.removeprefix("benchmark_") for k in dir(obj) if k.startswith("benchmark_")
        }
        for suffix in methods:
            assert callable(getattr(obj, "setup_" + suffix))
            assert callable(getattr(obj, "verify_" + suffix))
        observed[name] = methods
    assert observed == {k: set(v.split()) for k, v in CASES.items()}


@pytest.mark.parametrize(
    "family,workload", [(k, s) for k, v in CASES.items() for s in v.split()]
)
def test_last_output_of_captured_calls(gb10, same, family, workload):
    mod = script()
    item = getattr(mod, family)()
    item.device = "cuda"
    item.kernel = gb10
    torch.manual_seed(item.seed)
    getattr(item, "setup_" + workload)()
    work = getattr(item, "benchmark_" + workload)
    gold = getattr(item, "verify_" + workload)().clone()
    if family == "Qwen4RowTiles":
        same(gold, item.dense())
    work()
    same(item.out, gold)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            work()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        for _ in range(10):
            work()
    for _ in range(2):
        # Poison all bytes. Padding in an expert job is already 0xff.
        with torch.inference_mode():
            item.out.view(torch.uint8).fill_(
                0xA5 if family == "Qwen4ExpertJobs" else 255
            )
        graph.replay()
        same(item.out, gold)

    if family in (
        "Qwen4PromptHeads",
        "Qwen4DeltaGate",
        "Qwen4W3Gate",
        "Qwen4RowTiles",
        "Qwen4PrefillExperts",
        "Qwen4LinkedBF16",
        "Qwen4VocabPanel",
        "Qwen4NarrowINT8",
        "Qwen4PLEPanel",
        "Qwen4SharedExpert",
    ):
        # All projections prepare inference-mode tensors, including the
        # output. Change the existing input storage after capture.
        with torch.inference_mode():
            item.x.neg_()
            ref = getattr(item, "verify_" + workload)()
            if family == "Qwen4RowTiles":
                same(ref, item.dense())
            assert not torch.equal(ref.view(torch.int16), gold.view(torch.int16))
            item.out.view(torch.uint8).fill_(255)
            graph.replay()
            same(item.out, ref)

    if family == "Qwen4PromptHeads":
        assert item.out.numel() == 260 * item.n
        assert item.params["panel_bytes"] == (4194304 if item.mode == "panels64" else 0)
        with torch.inference_mode():
            # Update weights in place after capture. In the prepacked
            # scenario the caller also owns the persistent transformed copy.
            item.w.neg_()
            if item.mode == "panels64":
                item.matrix.copy_(item.mod._pack(item.w))
            item.g.neg_()
            expected = item.reference()
            assert not torch.equal(expected.view(torch.int16), ref.view(torch.int16))
            item.out.view(torch.uint8).fill_(255)
            graph.replay()
            same(item.out, expected)
        return

    if family == "Qwen4W3Gate":
        with torch.inference_mode():
            assert not item.w3.checks._CAPTURING.get()
            assert item.kernel.front._W3_COLUMNS.get() is None
            item.ids.add_(127).remainder_(256)
            target = getattr(item, "verify_" + workload)()
            assert not torch.equal(target.view(torch.int16), ref.view(torch.int16))
            item.out.view(torch.uint8).fill_(255)
            graph.replay()
            same(item.out, target)
        return

    if family in ("W3PromptTiles", "SignedAttention", "Qwen4ExpertJobs"):
        with torch.inference_mode():
            item.x.copy_(item.x.roll(5, 0))
            expected = getattr(item, "verify_" + workload)()
            assert not torch.equal(expected.view(torch.int16), gold.view(torch.int16))
            item.out.view(torch.uint8).fill_(
                0xA5 if family == "Qwen4ExpertJobs" else 255
            )
            graph.replay()
            same(item.out, expected)
            if family == "Qwen4ExpertJobs":
                assert item.ranked is workload.endswith("_ranked")
                cpu = item.table(item.x.cpu().tolist())
                assert item.out.dtype == torch.int32 and item.out.cpu().tolist() == cpu
                return
            if family == "W3PromptTiles":
                assert item.staged is workload.endswith("_staged")
                assert item.kernel.front._STAGED.get() is None
                return
            assert not item.kernel.front._PAIRED_PANEL.get()
            assert not item.kernel.front._MIXED_PANEL.get()
            assert item.mixed is workload.endswith(
                ("_mixed", "_panels", "_interleaved", "_quad")
            )
            assert item.paired is workload.endswith(
                ("_mixed", "_paired", "_panels", "_interleaved", "_quad")
            )
            assert item.interleaved is workload.endswith(("_interleaved", "_quad"))
            assert item.quad is workload.endswith("_quad")

    if family == "Qwen4SignedVerifier":
        assert not item.tables._VERIFIER.get()
        quint = workload.startswith("quint84_")
        assert item.up.quint is item.down.quint is quint
        dual = quint or workload.startswith("dual84_")
        if item.n in (1, 32):
            assert item.params["token_policy"] == workload.split("_")[-1]
            assert item.params["warps"] == ([4, 8] if quint else [8, 8])
            assert item.ids.unique().numel() == 8 * item.n
            assert not item.tables._SINGLE_ROUTE.get()
            assert item.tables._DIGITS.get() == "token"
            assert item.tables._QUINT.get() == ((8, 8), (4, 8))
        striped = dual or workload.startswith("stripe84_")
        assert item.up.dual is item.down.dual is dual
        if dual:
            assert item.params["bank_bytes"] == 1344
            assert torch.equal(item.up.table[:168], item.down.table[:168])
            words = item.up.table[:168].view(42, 4)
            assert torch.equal(words[:, :2].roll(-1, 0), words[:, 2:])
        assert item.up.striped is item.down.striped is striped
        if striped:
            assert (
                item.up.table.nbytes + item.down.table.nbytes
                == (1344 if dual else 4096) + item.params["scale_bytes"]
            )
            assert item.params["scale_bytes"] == 8 * item.n * 24
        assert item.group is workload.endswith("_group")
        assert item.n == int(workload.split("_")[1][1:])
        with torch.inference_mode():
            item.x.neg_()
            target = getattr(item, "verify_" + workload)()
            assert not torch.equal(gold.view(torch.int16), target.view(torch.int16))
            item.out.view(torch.uint8).fill_(255)
            graph.replay()
            same(item.out, target)
        assert not item.kernel.checks._CAPTURING.get()

    if family == "Qwen4SignDecode":
        assert not item.tables._SINGLE_ROUTE.get()
        assert len(item.inputs) == (16 if "_rotate_" in workload else 1)
        assert item.policy == workload.split("_")[-1]
        with torch.inference_mode():
            item.x.neg_()
            target = getattr(item, "verify_" + workload)()
            assert not torch.equal(gold.view(torch.int16), target.view(torch.int16))
            item.out.view(torch.uint8).fill_(255)
            graph.replay()
            same(item.out, target)

    if family == "AdaptiveLaneExperts":
        assert item.stream is workload.endswith("_stream")
        assert item.w.pairs is ("_pair" in workload)
        assert item.w.padded is workload.endswith("_wide")
    if family in ("NestedExperts", "AdaptiveLaneExperts"):
        with torch.inference_mode():
            item.x.neg_()
            item.labels.copy_(torch.arange(8, device="cuda").expand_as(item.labels))
            item.labels[1, :4] = torch.tensor(
                [-1, 32, 1 << 32, -(1 << 63)], device="cuda"
            )
            ref = getattr(item, "verify_" + workload)()
            assert not torch.equal(ref.view(torch.int16), gold.view(torch.int16))
            item.out.view(torch.uint8).fill_(255)
            graph.replay()
            same(item.out, ref)
            assert not item.out[8:12].view(torch.int16).any()
        assert not item.kernel.checks._CAPTURING.get()

    if family == "AffineMaximum":
        with torch.inference_mode():
            for i in range(2):
                if i == 0:
                    item.x.neg_()
                else:
                    item.x.zero_()
                expected = mod._linear(item.x, item.reference)
                ids = mod.FirstMaximum._choose(expected)
                assert not torch.equal(ids, gold)
                item.out.view(torch.uint8).fill_(255)
                item.scores.fill_(float("nan"))
                item.kept.fill_(-1)
                graph.replay()
                same(item.out, ids)
                alive = item.scores.isfinite()
                assert int(item.kept) == int(alive.sum())
                same(item.scores[alive], expected[alive])
                if i == 1:
                    assert int(item.kept) == item.scores.numel()
                    assert torch.count_nonzero(item.out).item() == 0
        assert not item.kernel.checks._CAPTURING.get()

    if family in ("MixedExperts", "UnrolledMixed"):
        with torch.inference_mode():
            item.x.neg_()
            if item.plan is None:
                # Swap every W3 route with a P4 route and vice versa.
                item.labels.bitwise_xor_(1)
                if item.jobs is not None:
                    item.jobs.copy_(item._schedule())
            ref = getattr(item, "verify_" + workload)()
            assert not torch.equal(ref.view(torch.int16), gold.view(torch.int16))
            item.out.view(torch.uint8).fill_(255)
            graph.replay()
            assert torch.equal(item.out.view(torch.int16), ref.view(torch.int16))
        assert not item.ops.checks._CAPTURING.get()

    if family in ("W3Routes", "W3TileLoads"):
        # Flip between a single 32-row job per expert and 256 singletons
        # without changing a captured address. Verify all BF16 bit patterns.
        with torch.inference_mode():
            for ids in (
                torch.arange(8, device="cuda").expand_as(item.labels),
                torch.arange(item.labels.numel(), device="cuda").view_as(item.labels),
            ):
                item.x.neg_()
                if family == "W3TileLoads":
                    item.packed.copy_(item._layout(item.x))
                    assert item.layout == workload.split("_")[-1]
                item.labels.copy_(ids)
                item.jobs.copy_(item._schedule())
                ref = getattr(item, "verify_" + workload)()
                item.out.view(torch.uint8).fill_(255)
                graph.replay()
                assert torch.equal(item.out.view(torch.int16), ref.view(torch.int16))
        assert not item.ops.checks._CAPTURING.get()
        assert not item.kernel.front._W3_ROUTES.get()

    if family == "Qwen4PromptMixer":
        with torch.inference_mode():
            item.inner.neg_()
            item.state[:, 0].fill_(1.0)
            if item.inject is not None:
                item.inject.add_(0.25)
                item.factors.view(torch.uint8).fill_(255)
            item.out.view(torch.uint8).fill_(255)
            ref = getattr(item, "verify_" + workload)()
            assert not torch.equal(ref.view(torch.int16), gold.view(torch.int16))
            graph.replay()
            same(item.out, ref)
            if workload.endswith("_last"):
                assert item.factors is None
            else:
                same(item.factors, item.reference_factors)

    if family == "InjectAndNormalize":
        # Corrupt both outputs, then change inputs without moving the buffers.
        with torch.inference_mode():
            item.y.neg_()
            item.weight.add_(0.25)
            ref = getattr(item, "verify_" + workload)()
            assert not torch.equal(ref.view(torch.int16), gold.view(torch.int16))
            item.out.view(torch.uint8).fill_(255)
            item.joined.view(torch.uint8).fill_(255)
            graph.replay()
            same(item.joined, item.reference_joined)
            same(item.out, ref)

    if family == "EmbeddingRows":
        # Change addresses after capture, including the final group.
        with torch.inference_mode():
            limit = item.original.num_embeddings
            item.ids.add_(1).remainder_(limit)
            item.ids.reshape(-1)[0] = limit - 1
            gold2 = getattr(item, "verify_" + workload)()
            assert not torch.equal(gold2.view(torch.int16), gold.view(torch.int16))
            item.out.view(torch.uint8).fill_(255)
            graph.replay()
            same(item.out, gold2)

    if family in ("H16Experts", "CyclicExperts"):
        if family == "H16Experts":
            assert item.w.h16_table is workload.startswith("table_")
            assert item.w.fragment_words is (not workload.startswith("triton_"))
        else:
            assert getattr(item.w, "rust_w3", False) is (
                not workload.startswith("triton_")
            )
            assert item.w.fragment_words is True
        assert not item.ops.checks._CAPTURING.get()
        # Index and input values change without reallocating graph inputs.
        # Switch from eight repeated experts to unique experts.
        with torch.inference_mode():
            for labels in (
                torch.arange(8, device="cuda").expand_as(item.labels).clone(),
                torch.arange(item.labels.numel(), device="cuda").view_as(item.labels),
            ):
                item.labels.copy_(labels)
                item.x.neg_()
                item._reference()
                replay_ref = getattr(item, "verify_" + workload)()
                assert not torch.equal(
                    replay_ref.view(torch.int16), gold.view(torch.int16)
                )
                item.out.view(torch.uint8).fill_(255)
                graph.replay()
                same(item.out, replay_ref)

    if family == "ExpertScale":
        with torch.inference_mode():
            item.x.neg_()
            item.scale[::8].fill_(0.5)
            ref = getattr(item, "verify_" + workload)()
            assert not torch.equal(ref, gold)
            item.out.fill_(255)
            graph.replay()
            same(item.out, ref)


def test_adaptive_tables():
    import hashlib

    # SHA-256 of the signed BF16 levels in lane-fit/result.json (little endian).
    expected = {
        2: "2d4f78d9f1297f39bd35322aed37ec3fb15b7ef994ca5a615e5d220a0c8b0915",
        3: "d9fa3536a055848c9ee1a0e547b7b1cc7ddc4eff36b49b241a339d05a65742d2",
    }
    grid = script().AdaptiveLaneExperts.grid
    assert set(grid) == {2, 3}
    for bits, v in grid.items():
        assert len(v) == 8
        rows = []
        for row in v:
            assert len(row) == 1 << bits
            rows.extend([row, [k ^ 32768 for k in row]])
        data = bytes(b for row in rows for w in row for b in (w & 255, w >> 8))
        assert hashlib.sha256(data).hexdigest() == expected[bits]


def test_pair_tables():
    import hashlib

    expected = {
        2: "91cbffd952a30e6ed0ebdba0e728dd742993dfcc9056bf197a4cd53b0ee10838",
        3: "0252a663478bdf0b1f66e9a88a1c1bedc8ac6249965e0b456fb45a8ad8aa3e78",
    }
    cls = script().AdaptiveLaneExperts
    assert set(cls.centers) == {2, 3}
    for b, key in expected.items():
        book = cls._pairs(b, "cpu")
        assert book.shape == (16, 16 if b == 2 else 64, 2)
        assert hashlib.sha256(book.view(torch.uint8).numpy()).hexdigest() == key


def test_w3_prompt_counts():
    cls = script().W3PromptTiles
    for length, name in ((128, "p128"), (512, "p512"), (2048, "all")):
        for part in ("up", "down"):
            counts = cls._counts(length, part, name)
            assert len(counts) == 256 and sum(counts) == length * 8
            assert max(counts) <= length
            if length == 2048:
                bins = [
                    cls._counts(length, part, size) for size in ("short", "mid", "long")
                ]
                assert all(sum(run) > 13 for run in bins)
                assert [sum(row) for row in zip(*bins, strict=True)] == [
                    0 if n == 1 else n for n in counts
                ]


def test_sign_decode_from_grad_enabled_cli(gb10, same):
    # The HF runner invokes setup, verification, and the candidate
    # without the inference-mode fixture used by the graph tests.
    with torch.inference_mode(False), torch.enable_grad():
        item = script().Qwen4SignDecode()
        item.kernel = gb10
        item.device = "cuda"
        item.setup_down2_repeat_canonical()
        assert torch.is_grad_enabled()
        expected = item.verify_down2_repeat_canonical()
        item.benchmark_down2_repeat_canonical()
        same(item.out, expected)
        assert torch.is_grad_enabled()
        assert not torch.is_inference_mode_enabled()
        assert not item.tables._SINGLE_ROUTE.get()


@pytest.mark.parametrize(
    "job",
    [
        "sign31_n2_s8_separate",
        "walsh84_n8_s4_group",
        "stripe84_n2_s0_separate",
        "stripe84_n8_s8_group",
        "dual84_n2_s8_separate",
        "dual84_n16_s0_group",
        "quint84_n1_s8_mul",
        "quint84_n32_s8_digits",
    ],
)
def test_signed_verifier_from_grad_enabled_cli(gb10, same, job):
    with torch.inference_mode(False), torch.enable_grad():
        item = script().Qwen4SignedVerifier()
        item.kernel = gb10
        item.device = "cuda"
        getattr(item, "setup_" + job)()
        assert torch.is_grad_enabled()
        expected = getattr(item, "verify_" + job)()
        getattr(item, "benchmark_" + job)()
        same(item.out, expected)
        assert torch.is_grad_enabled()
        assert not torch.is_inference_mode_enabled()
        assert not item.tables._VERIFIER.get()
        assert not item.kernel.checks._CAPTURING.get()
