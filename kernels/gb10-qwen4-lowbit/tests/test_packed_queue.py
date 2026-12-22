"""Reject shared-head, replay and scheduling regressions on CPU."""

import copy

import pytest

import packed_queue_check as check


@pytest.mark.parametrize(
    "lengths,expected",
    [
        ((13, 2035), 1),
        ((13, 2036), 0),
        ((26,) * 16, 2),
        ((26, 12, 26, 13, 13, 2048), 1),
        ((128,) * 9, 1),
        ((13,) * 16 + (1, 24, 13), 3),
    ],
)
def test_private_spans(kernel, lengths, expected):
    import importlib

    mod = importlib.import_module(kernel.__name__ + ".prefill_group")
    assert check.heads(lengths) == expected
    assert sum(b - a > 1 for a, b in mod.spans(lengths, check.GROUP)) == expected


def test_shrinking_graph_row_count():
    moves = [[0, 50, 26, []], [4, 26, 7, []], [7, 7, 2, []]]
    assert check.rows(10, moves) == 26 * 4 + 7 * 3 + 2 * 3
    assert check.rows(11, []) == 550
    for row in ([4, 13, 2, []], [10, 26, 2, []], [4, 26, 8, []]):
        with pytest.raises(ValueError, match="width"):
            check.rows(10, [moves[0], row])


def test_prefill_first_token_and_reverse_cache():
    labels = [{"ids_sha256": f"{i:064x}"} for i in range(450)]
    waves = []
    for order in (check.WAVE, check.WAVE[::-1]):
        data = []
        for i in order:
            lengths = {
                "conv": (32, 1056770),
                "recurrent": (30, 15728640),
                "length": (30, 30),
                "keys": (10, 10 * 512 * 16),
                "values": (10, 10 * 512 * 16),
                "groups": (10, 10 * 128 * 4),
                "tail": (10, 10240),
            }
            cache = {
                k: {"tensors": a, "elements": b, "sha256": "a" * 64}
                for k, (a, b) in lengths.items()
            }
            data.append(
                {
                    "ids": labels[i]["ids_sha256"],
                    "length": 16,
                    "cache": cache,
                    "logits": "f" * 64,
                }
            )
        waves.append(
            {
                "first": "d" * 64,
                "proof": data,
                "joint": check.ev.fingerprint(data),
                "heads": 6,
                "plans": 240,
                "runs": [
                    {"width": n, "ns": 32 // n, "first": "d" * 64} for n in check.ORDER
                ],
            }
        )
    assert check.prefill(waves, labels)["speedup"] == 8
    for key, val in (
        ("heads", 5),
        ("plans", 180),
        ("first", "e" * 64),
        ("joint", "d" * 64),
    ):
        bad = copy.deepcopy(waves)
        bad[1][key] = val
        with pytest.raises(ValueError):
            check.prefill(bad, labels)
    waves[1]["proof"][0]["cache"]["keys"]["sha256"] = "c" * 64
    waves[1]["joint"] = check.ev.fingerprint(waves[1]["proof"])
    with pytest.raises(ValueError, match="order"):
        check.prefill(waves, labels)
