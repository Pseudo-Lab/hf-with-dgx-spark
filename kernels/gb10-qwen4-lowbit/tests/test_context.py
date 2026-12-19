"""The context suite compares cold requests and verifies each slot independently."""

from copy import deepcopy

import pytest

import context_check as check
import context_trials as peer


def fixtures():
    trials, groups = [], []
    for profile in ("qwen", "aeon"):
        for i, tok in enumerate(peer.LENGTHS):
            for n in (1, 4):
                case = {
                    "model": profile,
                    "index": str(i),
                    "corpus": peer.corpus(i),
                    "target_k": str(peer.SIZES[i // 2]),
                    "prompt": str(tok),
                    "width": str(n),
                    "eligible": "1",
                    "same_tokens": "1",
                    "same_text": "1",
                    "parity_checked": "1",
                    "same_speculation": "1",
                    "all_overlap": "1",
                    "aggregate_eligible": "1",
                }
                summary = dict(case, reps="3", requests=str(3 * n), complete=str(3 * n))
                for field in peer.METRICS:
                    for suffix, value in (("_min", 1), ("", 2), ("_max", 3)):
                        summary[field + suffix] = str(value)
                groups.append(summary)
                for j, measurement in enumerate((3, 1, 2), start=1):
                    trial = dict(
                        case,
                        rep=str(j),
                        complete=str(n),
                        peak=str(n),
                        queued="0",
                        cached_sum="0",
                        generated_sum=str(n * peer.LIMIT),
                        overlap_s="1",
                        thermal_flags=str(j % 2),
                        wall_s=str(n * peer.LIMIT / measurement),
                    )
                    trial.update(dict.fromkeys(peer.METRICS, str(measurement)))
                    trials.append(trial)
    return trials, groups


def test_check_csv():
    trials, groups = fixtures()
    stats = peer.collect(trials[::-1], groups)
    assert (
        stats["batches"],
        stats["requests"],
        stats["overlap"],
        stats["thermal_batches"],
    ) == (240, 600, 240, 160)
    assert len(stats["stock"]) == 40 and stats["stock"][0]["wall_tps"] == 2
    for x, y in (
        (trials[:-1], groups),
        (trials + trials[:1], groups),
        (trials, groups[1:]),
        (trials, groups + groups[:1]),
    ):
        with pytest.raises(ValueError):
            peer.collect(x, y)
    with pytest.raises(ValueError):
        peer.audit(stats)


@pytest.mark.parametrize(
    "name,value",
    [
        ("peak", "4"),
        ("queued", "1"),
        ("same_tokens", "0"),
        ("width", "0"),
        ("all_overlap", "0"),
        ("prompt", "512"),
        ("target_k", "1"),
        ("model", "new"),
        ("wall_tps", "inf"),
        ("ttft_s", "nan"),
        ("decode_tps", "20"),
        ("wall_s", "25"),
        ("cached_sum", "1"),
        ("complete", "0"),
        ("rep", "3"),
        ("corpus", "code"),
        ("thermal_flags", "-1"),
        ("generated_sum", "127"),
    ],
)
def test_invalid_run(name, value):
    trials, groups = fixtures()
    trials[0][name] = value
    with pytest.raises(ValueError):
        peer.collect(trials, groups)


def test_overlapping_windows():
    trials, groups = fixtures()
    rows = trials[3:6]
    for d in [groups[1], *rows]:
        d.update(
            all_overlap="0",
            aggregate_eligible="0",
            aggregate_decode_tps="",
            overlap_s="0",
        )
    value = peer.collect(trials, groups)
    assert not value["stock"][1]["overlap"]
    rows[1]["aggregate_decode_tps"] = "100"
    with pytest.raises(ValueError):
        peer.collect(trials, groups)


def result(i):
    length = peer.LENGTHS[i] + 2
    shapes = {
        "conv": (32, 1056770),
        "recurrent": (30, 15728640),
        "length": (30, 30),
        "keys": (10, 10 * 512 * length),
        "values": (10, 10 * 512 * length),
        "groups": (10, 10 * 128 * ((length + 3) // 4)),
        "tail": (10, 10240),
    }
    state = {
        k: {"tensors": n, "elements": m, "sha256": "c" * 64}
        for k, (n, m) in shapes.items()
    }
    return {
        "tokens": 3,
        "eos": True,
        "output": "a" * 64,
        "logits": "b" * 64,
        "cache": state,
    }


def attempt(i, width=1):
    row = {
        "index": i,
        "width": width,
        "output": "a" * 64,
        "tokens": 3,
        "first_ns": 3_000_000,
        "last_ns": 7_000_000,
        "total_ns": 10_000_000,
        "cache": check.ev.fingerprint(result(i)["cache"]),
        "events": [],
    }
    if width == 1:
        row.update(series_blocks=0, events=[[1, 1, 1, 0]])
    return row


def test_timers():
    for n, mode in ((1, "series"), (4, "batch")):
        sample = check.sample(attempt(0, n), result(0), 0, mode)
        assert sample["wall_tps"] == 300 * n
        assert sample["decode_tps"] == 500
        assert sample["ttft_s"] == 0.003


@pytest.mark.parametrize(
    "key,value",
    [
        ("width", 4),
        ("index", False),
        ("cache", "b" * 64),
        ("output", "c" * 64),
        ("events", []),
        ("series_blocks", 1),
        ("total_ns", 0),
        ("tokens", 4),
        ("first_ns", 7_000_000),
        ("last_ns", 10_000_001),
    ],
)
def test_invalid_clock(key, value):
    with pytest.raises(ValueError):
        check.sample(attempt(0) | {key: value}, result(0), 0, "series")


def test_changed_state():
    refs = [result(i) for i in range(4)]
    assert check.proofs(refs, "short", refs)["logits"] == 12 * 248320
    for change in ("eos", "logits", "output", "keys", "shape"):
        modified = deepcopy(refs)
        if change == "keys":
            modified[0]["cache"]["keys"]["sha256"] = "1" * 64
        elif change == "shape":
            modified[0]["cache"]["keys"]["elements"] += 1
        elif change == "eos":
            modified[0]["eos"] = False
        else:
            modified[0][change] = "f" * 64
        with pytest.raises(ValueError):
            check.proofs(modified, "short", refs)


def test_schedule():
    rows = [result(i) for i in range(4)]
    orders = [[attempt(i) for i in order] for order in check.plan("short", check.DENSE)]
    stats = check.aggregate(orders, rows, "short", check.DENSE, "series")
    assert [x["repetitions"] for x in stats] == [3] * 4
    assert check.plan("short", check.REFERENCE) == [[0, 1, 2, 3]]
    for bad in (orders[:2], orders[1:] + orders[:1], orders + [orders[0]]):
        with pytest.raises(ValueError):
            check.aggregate(bad, rows, "short", check.DENSE, "series")
    assert check.policy(check.DENSE)["ko_prefix"] is None
    assert check.policy(check.PACKED)["ko_prefix"] == 65536
    assert check.capacity("long") == 32768
    with pytest.raises(ValueError):
        check.capacity("wider")


def test_load_policy():
    assert len({check.storage(p) for p in check.PROFILES}) == 3
    assert check.storage(check.DENSE) == "rust-lossless-host-grams"
    with pytest.raises(ValueError):
        check.storage("unprepared")


def test_lossless_table(monkeypatch):
    import sys
    from types import SimpleNamespace as NS
    from unittest.mock import Mock

    import context_run as run

    class Rows:
        training = False

    monkeypatch.setitem(sys.modules, "_fake_package.mapped_grams", NS(_Rows=Rows))
    embedding = NS(ngram_embedding=Rows())
    block = NS(ple=NS(ple_embedding=embedding))
    network = NS(model=NS(language_model=NS(layers=[None, block])))
    api = NS(__name__="_fake_package", load_lossless=Mock(return_value=network))
    assert run.staged_model(api, "unused") is network
    api.load_lossless.assert_called_once_with(
        "unused", dense="extended", rust_pack=True, mapped_grams=True
    )
    embedding.ngram_embedding.training = True
    with pytest.raises(ValueError, match="host-staged"):
        run.staged_model(api, "unused")
    embedding.ngram_embedding = NS(training=False)
    with pytest.raises(ValueError, match="host-staged"):
        run.staged_model(api, "unused")
