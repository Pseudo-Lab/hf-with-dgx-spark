"""Exercise the common panel logic with already verified control records."""

from copy import deepcopy
from xml.etree import ElementTree

import pytest

import evidence as ev
import gsq_peers as peers


def test_all_peers():
    assert len(peers.NAMES) == 14
    assert set(peers.NAMES) == set(peers.comparison.NAMES) | {
        peers.TARGET,
        *peers.gsq.MODES,
    }
    assert len(set(peers.PAIRS)) == 14
    assert all((k, peers.TARGET) in peers.PAIRS for k in peers.EXTERNAL)
    assert ("iq2-s-plain", "iq2-s") in peers.PAIRS


def test_public_panel():
    root = ev.OUT.parent
    stock = ev.read(root / "public-reference.json")["public"]
    docs = {
        k: [ev.read(root / "community" / (k + ".json"))["public"]]
        for k in peers.comparison.paired.PEERS
    }
    # Aliases are used only to exercise the input, clustering and rate math here.
    docs.update({k: docs["gguf-head"] for k in peers.gsq.MODES})
    docs.update({k: [stock, stock] for k in (peers.TARGET, "ring-mid")})
    sample = peers.panel_rates(stock, docs)
    assert sample["rates"][peers.TARGET]["matching_ids"] == 48
    assert sample["rates"]["iq2-s"]["matching_ids"] is None
    assert sample["rust_over_row"]["ring-mid"]["other_eight_ratio"] == 1
    assert sample["rust_over_row"]["ring-mid"]["primary_faster_prompts"] == 0
    with pytest.raises(ValueError, match="repeat count"):
        peers.panel_rates(stock, {**docs, peers.TARGET: [stock]})
    broken = deepcopy(docs["iq2-s"])
    broken[0]["samples"][3]["ids_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="inputs"):
        peers.panel_rates(stock, {**docs, "iq2-s": broken})
    del docs["q3-k"]
    with pytest.raises(ValueError, match="Missing"):
        peers.panel_rates(stock, docs)


def test_expanded_chart():
    rates = ev.read(ev.OUT.parent / "h16-answers/comparisons.json")["rates"]
    data = {name: rates.get(name, rates["reference"]) for name in peers.NAMES}
    svg = peers.chart.render(data, peers.NAMES, extended=True)
    h = ElementTree.fromstring(svg).attrib["height"]
    assert h == "971" and all(name in svg for name in peers.NAMES.values())
    with pytest.raises(ValueError, match="Missing"):
        peers.chart.render(rates, peers.comparison.NAMES, extended=True)
