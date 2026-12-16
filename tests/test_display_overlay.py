"""Guards for the local display overlay.

The overlay adds display names and board positions for models that the analysis
scripts do not list. These tests pin three properties: a missing file adds
nothing (the state of a fresh checkout), a present file is applied in full, and a
malformed file fails loudly instead of dropping a model from a figure.

Everything here runs against a temp file, so it passes where no overlay exists.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

DAM = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(DAM))

import display_overlay  # noqa: E402

BASE_NAMES = {"a": "Model A", "b": "Model B"}
BASE_ORDER = ["a", "b", "c"]


def _write(tmp_path: Path, text: str) -> Path:
    p = tmp_path / "overlay.yaml"
    p.write_text(text)
    return p


def test_missing_file_adds_nothing(tmp_path):
    missing = tmp_path / "absent.yaml"
    assert display_overlay.load(missing) == {"names": {}, "order": {}}
    assert display_overlay.names(BASE_NAMES, missing) == BASE_NAMES
    assert display_overlay.order(BASE_ORDER, missing) == BASE_ORDER


def test_empty_file_adds_nothing(tmp_path):
    p = _write(tmp_path, "")
    assert display_overlay.names(BASE_NAMES, p) == BASE_NAMES
    assert display_overlay.order(BASE_ORDER, p) == BASE_ORDER


def test_names_are_added_and_the_overlay_wins(tmp_path):
    p = _write(tmp_path, "names:\n  x: Model X\n  a: Renamed A\n")
    assert display_overlay.names(BASE_NAMES, p) == {
        "a": "Renamed A", "b": "Model B", "x": "Model X"}
    assert BASE_NAMES["a"] == "Model A", "the base table must not be mutated"


def test_order_places_a_key_after_its_anchor(tmp_path):
    p = _write(tmp_path, "order:\n  x: a\n")
    assert display_overlay.order(BASE_ORDER, p) == ["a", "x", "b", "c"]
    assert BASE_ORDER == ["a", "b", "c"], "the base order must not be mutated"


def test_order_entries_chain_in_file_order(tmp_path):
    p = _write(tmp_path, "order:\n  x: c\n  y: x\n")
    assert display_overlay.order(BASE_ORDER, p) == ["a", "b", "c", "x", "y"]


def test_order_leaves_a_key_the_base_already_holds(tmp_path):
    p = _write(tmp_path, "order:\n  b: c\n")
    assert display_overlay.order(BASE_ORDER, p) == BASE_ORDER


def test_order_with_an_unknown_anchor_fails(tmp_path):
    p = _write(tmp_path, "order:\n  x: nowhere\n")
    with pytest.raises(ValueError, match="nowhere"):
        display_overlay.order(BASE_ORDER, p)


@pytest.mark.parametrize("text", [
    "- a\n- b\n",                    # not a mapping
    "labels:\n  x: Model X\n",       # unknown section
    "names:\n  - x\n",               # section is not a mapping
    "names:\n  x: 1.0\n",            # value is not a string
])
def test_malformed_file_fails(tmp_path, text):
    with pytest.raises(ValueError):
        display_overlay.load(_write(tmp_path, text))
