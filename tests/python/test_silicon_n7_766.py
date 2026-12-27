"""Costs and executable bank and communication checks for the two-port ring."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
import yaml
from lamport import machine
from lamport.silicon import load_silicon

ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "experiments/hackathon"
PRICES = ROOT / "silicon/n7-766.yaml"


def test_n7_766_charges_for_physical_ports() -> None:
    prior = yaml.safe_load(PRICES.with_name("n7-769.yaml").read_text())
    now = yaml.safe_load(PRICES.read_text())
    for key in ("wafer", "wafer_bonded", "memory", "packaging", "chiplets"):
        assert now[key] == prior[key]
    for key in ("fixed", "compute", "sram"):
        assert now["area"][key] == prior["area"][key]
    report = machine.check(EXP / "ch8_n7_766.yaml")
    assert report.ok and report.weakest_confidence == "assumed"
    m = report.machine.data
    assert [t["devices"] for t in m["topology"]] == [8, 1]
    assert [t["bytes_per_s"] for t in m["topology"]] == [2 * 9 * 12e9, 14e9]
    assert m["topology"][0]["hop_ns"] == 200
    paths = {x["id"]: x for x in m["device"]["paths"]}
    assert paths["stack"]["read_bytes_per_s"] == 1496e9
    assert 8 * 2 * 82 * 2 * 1.05e9 <= paths["sram"]["read_bytes_per_s"] == 3e12
    assert paths["host_link"]["read_bytes_per_s"] == paths["host_link"]["write_bytes_per_s"] == 12e9
    capacities = {t["name"]: t["capacity_bytes"] for t in m["device"]["tiers"]}
    assert capacities["sram"] == 60 * 2**20
    assert capacities["stacked_dram"] == 766 * 6 * 1280 * 2048
    peak = 2 * 8 * 82**2 * 1050000000
    assert m["device"]["compute"]["peak_flops_per_s"]["bf16"] == peak
    book = load_silicon(PRICES)
    assert book.area_mm2(m) == pytest.approx(
        {
            "fixed": 2 * (800 / 16 - 45.43),
            "memory_interface": 2 * 5 * 12 / 16,
            "sram": capacities["sram"] * 0.274e-6,
            "compute": peak * 318.84e-15,
            "links": 18 * 0.225 + 0.63,
        }
    )
    parts = book.breakdown(m)
    assert parts["area_mm2"] == pytest.approx(766 * 800 / 8192)
    assert book.bonded_sites(parts["area_mm2"]) == 770
    assert parts["power_w"] == pytest.approx(
        10.29 + peak / 1e12 * 0.204 + 8 * (1.496 * 0.77 + 3 * 0.219 + 0.230 * 1.987)
    )


def test_n7_766_replay() -> None:
    report = json.loads((EXP / "ch8_n7_766_sizing.json").read_text())
    assert report["grid_size"] == 60 and not report["warnings"]
    run = subprocess.run(
        [sys.executable, str(EXP / "ch8_twin_ring.py")],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=True,
    )
    assert "Resident 11,504,713,728 bytes, 160 reductions" in run.stdout
    assert "715.800923 USD, 9.852855 ms" in run.stdout
    assert "765 banks/layer: 131,334,144 host bytes/device" in run.stdout
