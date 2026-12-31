"""Reject GGUF rows that would corrupt an aligned BPW comparison."""

import pytest

import gsq_inventory as i


@pytest.fixture(scope="module")
def ledger():
    return (i.g.OUT / "tensors.csv").read_text()


def test_aligned(ledger):
    assert (
        i.calculate(ledger, i.g.OUT.parent).encode()
        == (i.g.OUT / "sizes.csv").read_bytes()
    )
    q = i.totals(ledger, "Q3_K")
    r = i.local("ring-mid", i.g.OUT.parent)
    assert r["expert_bytes"] - q["expert_bytes"] == 320 * 1024
    assert q["ple_bytes"] - r["ple_bytes"] == 32_960_738_048
    for m in [q, r]:
        assert (
            m["core_bytes"] + m["ple_bytes"] + m["embedding_bytes"] == m["text_bytes"]
        )


def test_quant_block():
    assert i.cost((256, 2048, 512), "IQ2_S") == 82 * 2048 * 512
    with pytest.raises(ValueError, match="block"):
        i.cost((64, 256), "IQ2_S")


@pytest.mark.parametrize(
    "key,new",
    [
        ("blk.40.", "blk.41."),
        ("IQ1_M", "IQ1_S"),
        ("token_embd.weight", "output.weight"),
        ("2048x248320", "2048x248319"),
    ],
)
def test_reject_change(ledger, key, new):
    broken = ledger.replace(key, new, 1)
    assert broken != ledger
    with pytest.raises(ValueError, match="headers"):
        i.calculate(broken, i.g.OUT.parent)
    with pytest.raises(ValueError):
        i.totals(broken, "IQ2_S")


def test_local_charge():
    h = i.local("parity-h16", i.g.OUT.parent)
    r = i.local("ring-mid", i.g.OUT.parent)
    assert (
        h["text_bytes"] - r["text_bytes"]
        == h["expert_bytes"] - r["expert_bytes"]
        == 3_019_898_880 + 4160
    )
    assert h["mtp_bytes"] == r["mtp_bytes"] == 581_592_576
    assert h["extra_prefill_bytes"] == r["extra_prefill_bytes"] == 3_196_059_648
