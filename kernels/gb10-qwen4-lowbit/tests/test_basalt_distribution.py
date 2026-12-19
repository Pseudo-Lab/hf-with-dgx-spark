"""Exercise exact BF16 storage, forward KL, argmax ties and all five outcomes."""

import math

import pytest
import torch

import basalt_distribution as sc
import basalt_local_check as check


def test_local(tmp_path):
    raw = torch.tensor(
        [
            [2.0, 2.0, 1.0, 0.0],
            [3.0, 2.0, 0.0, -1.0],
            [2.0, -6.0, 1.0, 0.0],
            [-1.0, 0.0, 6.0, 2.0],
            [0.0, 2.0, -1.0, 0.0],
        ],
        dtype=torch.bfloat16,
    )
    candidate = raw.clone()
    candidate[1, 1] = 4.0
    candidate[2, 0] = 0.5
    candidate[3, 1] = -0.0
    candidate[4, 2] = 3.0
    targets = torch.tensor([1, 1, 0, 2, 3])
    public = torch.tensor([0, 0, 2, 1, 0])
    actual = sc.compare(raw, candidate, targets, public, block=2)
    assert all(actual[k] == 1 for k in check.CROSS)
    assert (
        actual["top1"] == 2
        and actual["different_logits"] == actual["different_rows"] == 4
    )
    assert (
        actual["base_wins"] == actual["candidate_wins"] == actual["both_correct"] == 1
    )
    assert [actual[k] for k in check.BANDS] == [1, 2, 2, 0]
    a, b = [x.double().softmax(1) for x in (raw, candidate)]
    for left, right, key in ((a, b, "kl"), (b, a, "reverse_kl")):
        expected = math.fsum(
            p * math.log(p / q)
            for p, q in zip(
                left.flatten().tolist(), right.flatten().tolist(), strict=True
            )
        )
        assert actual[key] == pytest.approx(expected, abs=1.0e-13)
    assert actual["tv"] == pytest.approx(0.5 * (a - b).abs().sum().item(), abs=1.0e-13)

    def prior(t):
        return {
            "answers": 5,
            "targets": 5,
            "top1": 2,
            "nll": -t[torch.arange(5), targets].log().sum().item(),
        }

    check.validate(actual, prior(a), prior(b))
    with pytest.raises(ValueError):
        check.validate(actual | {"neither_equal": 0}, prior(a), prior(b))
    for k in check.VALUES:
        with pytest.raises(ValueError):
            check.validate(actual | {k: math.inf}, prior(a), prior(b))
    path = tmp_path / "bits"
    sha = sc.write(path, candidate, floor=0)
    assert torch.equal(
        sc.read(path, candidate.shape, sha).view(torch.int16),
        candidate.view(torch.int16),
    )
    with pytest.raises(FileExistsError):
        sc.write(path, candidate, floor=0)
    with pytest.raises(ValueError):
        sc.read(path, (2, 1), sha)
    path.write_bytes(bytes(path.stat().st_size))
    with pytest.raises(ValueError):
        sc.read(path, candidate.shape, sha)


def test_ties():
    a = torch.tensor([[1, 1, 0], [0, 2, 1]], dtype=torch.bfloat16)
    b = torch.tensor([[1, 2, 0], [1, 1, 0]], dtype=torch.bfloat16)
    y = torch.tensor([0, 1])
    same = sc.compare(a, a, y, y)
    assert same["kl"] == same["tv"] == same["different_logits"] == 0
    assert same["top1"] == 2
    changed = sc.compare(a, b, y, y)
    assert changed["top1"] == 0
    assert all(changed[k] == 1 for k in check.TIES)
    assert changed["tie_changed"] == changed["narrow_changed"] == 1
    raw = [{"answers": k} for k in (3, 5, 7, 8)]
    assert check.partition(raw, 0) == raw[:2]
    assert check.partition(raw, 1) == raw[2:]


@pytest.mark.parametrize(
    "device", ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]
)
def test_rank_precedes_normalization(device):
    # The first row has a real winner even though all four logits would
    # tie after subtracting log(4) in double precision.
    raw = torch.tensor(
        [[0, 2.0**-80, 0, 0], [4, 3, 1, 1], [4, 0, -1, -1], [5, 0, -1, -1]],
        dtype=torch.bfloat16,
    )
    candidate = raw[:, (1, 0, 2, 3)].contiguous().to(device)
    token = torch.tensor([1, 0, 0, 0], device=device)
    actual = sc.compare(raw, candidate, token, token, block=2)
    assert actual["top1"] == actual["both_correct"] == 0
    assert actual["base_wins"] == actual["base_public"] == 4
    assert actual["base_in_candidate_ties"] == actual["candidate_in_base_ties"] == 0
    assert [actual[k] for k in check.BANDS] == [0, 2, 1, 1]
    assert [actual[k + "_changed"] for k in check.BANDS] == [0, 2, 1, 1]
