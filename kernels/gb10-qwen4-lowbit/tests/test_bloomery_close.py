"""The diagnostic reveals equality patterns and no generated IDs."""

import pytest

import bloomery_close as c


def test_first_token_groups():
    cols = {
        k: list(x)
        for k, x in zip(
            c.COLUMNS,
            ((7, 9, 2), (3, 9, 2), (7, 9, 2), (3, 9, 3), (3, 9, 2), (7, 9, 3)),
            strict=True,
        )
    }
    doc = c.proof(cols)
    assert set(doc) == {"groups", "hash"}
    assert doc["groups"] == ["010110", "000000", "000101"]
    r = c.counts(doc["groups"], [1, 0, 432])
    assert r["release_diff"] == r["crossed"] == r["unchanged"] == 1
    assert r["base_batch_reproduced"] == r["df_step_reproduced"] == 3
    assert r["switch_base"] == r["switch_df"] == 2
    assert r["batch_diff"] == r["step_diff"] == 1
    cols["base"].pop()
    with pytest.raises(ValueError):
        c.proof(cols)


@pytest.mark.parametrize(
    "word,where",
    [
        ("111111", 0),
        ("020220", 1),
        ("010110", 2),
        ("000000", 1),
        ("0000", 0),
        (1, 0),
        ("010110", True),
        ("000001", -1),
    ],
)
def test_reject_false_release_or_illegal_group(word, where):
    with pytest.raises(ValueError):
        c.counts([word], [where])


@pytest.mark.parametrize("bad", [True, -1, 248320, 0.0, None])
def test_invalid_first_id(bad):
    with pytest.raises(ValueError):
        c.proof({k: [bad] for k in c.COLUMNS})


def test_every_request_uses_the_expected_branch():
    lines = b"other\nkrew last_id close=true rows=42\nkrew last_id close=true rows=63\n"
    prompts = [("a", 55), ("b", 76)]
    assert c.check_routes(lines, "batch", prompts) == [42, 63]
    with pytest.raises(ValueError):
        c.check_routes(lines, "step", prompts)
    for invalid in (
        lines * 2,
        b"",
        lines.replace(b"42", b"0"),
        lines.replace(b"63", b"77"),
    ):
        with pytest.raises(ValueError):
            c.check_routes(invalid, "batch", prompts)


def test_local_and_release_commands(tmp_path):
    path = str(tmp_path.resolve())
    assert c.driver.model_flags(tmp_path, None) == (["-m", path], {})
    for mode in ("batch", "step"):
        assert c.driver.model_flags(tmp_path, mode) == (
            [],
            {"BLOOMERY_REF_MODEL": path, "KREW_Q4_LAST_ID": mode},
        )
    with pytest.raises(ValueError):
        c.driver.model_flags(tmp_path, "auto")


def test_on_disk_sources():
    assert c.bloomery_draft.hash_file(c.ev.HERE / c.PATCH) == c.BUILD["diff"]
    assert c.COLUMNS == ("base", "df", "base-batch", "base-step", "df-step", "df-batch")
