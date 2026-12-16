"""Local additions to the display names and the board order of the analyses.

09_dds_analysis.py, 11_fm_heatmap.py and 18_ceiling_summary.py each carry a table
of display names, and 11 also carries the board order. Those tables cover the
models of the published board. An operator who runs a model that is not in them
adds it in a local file, without a change to the scripts:

    names:                       # model key -> display name
      my-model: My Model 1.0
    order:                       # model key -> the key it follows in board order
      my-model: opus5

The path comes from DAM_DISPLAY_OVERLAY, defaulting to config/display_overlay.yaml
beside this module. A missing file means no additions. That is the normal state
of a fresh checkout, so it is not an error, unlike the name lists in names.py.
A file that is present but malformed is an error: a dropped entry would remove a
model from a figure without a word.
"""
from __future__ import annotations

import os
from pathlib import Path

import yaml

CONFIG_PATH = Path(os.environ.get(
    "DAM_DISPLAY_OVERLAY",
    Path(__file__).resolve().parent / "config/display_overlay.yaml"))

_SECTIONS = ("names", "order")


def load(path: Path | None = None) -> dict[str, dict[str, str]]:
    """The overlay as {"names": {...}, "order": {...}}; both empty with no file."""
    p = Path(path or CONFIG_PATH)
    if not p.exists():
        return {s: {} for s in _SECTIONS}
    cfg = yaml.safe_load(p.read_text()) or {}
    if not isinstance(cfg, dict):
        raise ValueError(f"{p}: must be a mapping with 'names' and 'order'")
    unknown = sorted(set(cfg) - set(_SECTIONS))
    if unknown:
        raise ValueError(f"{p}: unknown section(s) {', '.join(unknown)}")
    out = {}
    for section in _SECTIONS:
        value = cfg.get(section) or {}
        if not isinstance(value, dict) or not all(
                isinstance(k, str) and isinstance(v, str) for k, v in value.items()):
            raise ValueError(f"{p}: section '{section}' must map strings to strings")
        out[section] = dict(value)
    return out


def names(base: dict[str, str], path: Path | None = None) -> dict[str, str]:
    """`base` plus the overlay's display names. The overlay wins on a shared key."""
    return {**base, **load(path)["names"]}


def order(base: list[str], path: Path | None = None) -> list[str]:
    """`base` with each overlay key placed right after the key it names.

    Entries apply in file order, so one overlay key can follow another. A key
    that `base` already holds is left where it is.
    """
    out = list(base)
    for key, after in load(path)["order"].items():
        if key in out:
            continue
        if after not in out:
            raise ValueError(
                f"display overlay places '{key}' after '{after}', "
                f"which is not in the order")
        out.insert(out.index(after) + 1, key)
    return out
