"""Reject lost layers, accidental hybrids and changed ordering or timing."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import byte_attention_check as check


def test_calls():
    signed = []
    byte = []
    for n in range(1, 9):
        d = n if n == 1 else n + n % 2
        q = [f"z_sq_2048_{d}"]
        y = [f"sq_4096_{d}"] if n >= 3 else []
        signed += ((q + y) * 3 + y) * 10
        byte += ([f"byte_2048_{n}", f"byte_4096_{n}"] * 3 + [f"byte_4096_{n}"]) * 10
    assert len(signed) == 480 and len(byte) == 560
    for arm, seq in zip(check.ARMS, ([], signed, byte), strict=True):
        check.names(arm, seq)
        with pytest.raises(ValueError):
            check.names(arm, [*seq, "byte_4096_7"])
    for broken in (byte[:-1], byte[::-1], signed, [], [*byte[:70], *signed[70:]]):
        with pytest.raises(ValueError):
            check.names("byte", broken)


@pytest.mark.parametrize("profile", check.PROFILES)
def test_only_reads_vary(profile):
    def flags(arm):
        v = check.settings(profile, arm)
        assert v.pop("rust_int8") is (arm == "signed")
        assert v.pop("rust_byte_attn") is (arm == "byte")
        return v

    assert flags("lane") == flags("signed") == flags("byte")
    assert flags("byte")["rust_delta"]


@pytest.mark.parametrize("k", [2048, 4096])
def test_rotations(k):
    n = 6
    count = 30 if k == 2048 else 40
    m = 12288 if k == 2048 else 2048
    row = {
        "k": k,
        "width": n,
        "layers": count,
        "outputs": count * m * n,
        "hashes": ["a" * 64] * (60 if k == 2048 else 40),
        "us": [
            [arm, count * {"lane": 20, "signed": 30, "byte": 10}[arm]]
            for arm in check.COLD
        ],
    }
    assert len(check.COLD) == 36 and check.COLD == check.COLD[::-1]
    out = check.gate(row, k, n)
    assert out["us"]["byte"] == 10
    assert out["faster_than"] == {"lane": 12, "signed": 12}
    assert out["gain_pct"] == {"lane": 100, "signed": 200}
    for key, bad in (
        ("width", 5),
        ("outputs", n * m),
        ("layers", 12),
        ("hashes", row["hashes"][:-1]),
        ("us", row["us"][1:]),
        ("us", sorted(row["us"])),
        ("us", [[check.COLD[0], -1], *row["us"][1:]]),
    ):
        with pytest.raises(ValueError):
            check.gate({**row, key: bad}, k, n)
