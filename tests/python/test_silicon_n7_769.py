"""Cost attribution, physical packing and residency for the six-layer N7 study."""

from __future__ import annotations

import json
import math
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import pytest
import yaml
from lamport import machine
from lamport.silicon import load_silicon

ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "experiments/hackathon"
PRICES = ROOT / "silicon/n7-769.yaml"
MACHINE = EXP / "ch8_n7_769.yaml"


def _sources(tree: dict[str, Any], path: str = "") -> dict[str, str]:
    if "source" in tree:
        assert tree["source"]["ref"].strip()
        if "range" in tree:
            lo, hi = tree["range"]
            assert tree.get("value", tree.get("price")) == pytest.approx((lo + hi) / 2)
        return {path: tree["source"]["confidence"]}
    result = {}
    for key, value in tree.items():
        if isinstance(value, dict):
            result.update(_sources(value, f"{path}.{key}"))
    return result


def test_bank_cost_basis() -> None:
    previous = PRICES.with_name("n7-mesh36.yaml")
    sources = _sources(yaml.safe_load(PRICES.read_text()))
    assert sources.keys() == _sources(yaml.safe_load(previous.read_text())).keys()
    assert Counter(sources.values()) == {"estimate": 25, "paper": 9, "vendor_doc": 2}
    report = machine.check(MACHINE)
    assert report.ok and report.weakest_confidence == "assumed"
    m = report.machine.data
    book = load_silicon(PRICES)
    parts = book.breakdown(m)
    assert m["device_count"] == 8 and parts["chiplets"] == 1
    assert [t["devices"] for t in m["topology"]] == [8, 1]
    assert [t["bytes_per_s"] for t in m["topology"]] == [112e9, 28e9]
    paths = {x["id"]: x for x in m["device"]["paths"]}
    assert paths["host_link"]["read_bytes_per_s"] == 24e9
    assert paths["host_link"]["write_bytes_per_s"] == 24e9
    assert paths["stack"]["read_bytes_per_s"] == 1988e9
    assert 8 * 2 * 86 * 2 * 1.05e9 <= paths["sram"]["read_bytes_per_s"] == 3e12
    tiers = {x["name"]: x["capacity_bytes"] for x in m["device"]["tiers"]}
    assert tiers["sram"] == 16 * 2**20
    assert tiers["stacked_dram"] == 6 * 769 * 1280 * 2048
    peak = 8 * 86**2 * 2 * 1.05e9
    assert m["device"]["compute"]["peak_flops_per_s"]["bf16"] == peak
    areas = book.area_mm2(m)
    assert areas == pytest.approx(
        {
            "fixed": 2 * (800 / 16 - 45.43),
            "sram": tiers["sram"] * 0.274e-6,
            "compute": peak * 318.84e-15,
            "memory_interface": 2 * 5,
            "links": (2 * 8 + 2) * 0.63,
        }
    )
    # The continuous area proxy has enough room for the logic without a split.
    area = 769 * 800 / 8192
    assert sum(areas.values()) < area
    assert math.isclose(parts["area_mm2"], area)
    assert book.bonded_sites(area) == 767
    assert parts["power_w"] == pytest.approx(
        10.33 + 124.2528 * 0.204 + 8 * (1.988 * 0.77 + 3 * 0.219 + 0.14 * 11.09)
    )


def test_bank_boundary_and_scored_plan() -> None:
    doc = json.loads((EXP / "ch8_n7_769_sizing.json").read_text())
    assert doc["grid_size"] == 4 * 3 * 5
    assert not doc["warnings"]
    probe = subprocess.run(
        [sys.executable, str(EXP / "ch8_bank_layout.py")],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "minimum banks per layer 769" in probe.stdout
    assert "769 banks/layer: 718.41 USD, 0 host bytes/device" in probe.stdout
    assert "First context with host allocation: 4099" in probe.stdout
