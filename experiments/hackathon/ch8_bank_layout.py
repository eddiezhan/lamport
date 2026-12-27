"""Replay the 769-bank design without a GPU or a network connection."""

from __future__ import annotations

import argparse
import itertools
import json
import math
from pathlib import Path
from typing import Any

from lamport import _core, machine, sizing
from lamport.silicon import load_silicon

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
MODEL = ROOT / "models/llama-3.1-70b/config.json"
MACHINE = HERE / "ch8_n7_769.yaml"
PRICES = ROOT / "silicon/n7-769.yaml"
GRID = HERE / "ch8_n7_769_sizing.json"
BANK = 1280 * 2048
PAGE = 4096
MIB = 2**20
PLAN = json.dumps({"weight_format": "fp8", "kv_format": "fp8", "compute_format": "bf16"})
AXES = ["level.card.devices", "tier.stacked_dram.capacity_bytes", "peak.bf16"]


def check_layout(all_pages: bool) -> None:
    # Stripe 24 banks per channel on all six layers. Each layer's extra
    # bank goes to a different channel, so the channel count differs by one.
    rows = [(layer, c * 24 + k) for k in range(24) for layer in range(6) for c in range(32)]
    rows.extend((layer, 768) for layer in range(6))
    assert len(rows) == 6 * 769 and set(rows) == set(itertools.product(range(6), range(769)))
    channels = [144 + int(c < 6) for c in range(32)]
    assert sum(channels) == len(rows)
    assert 1988e9 <= 62.5e9 * sum(channels) / max(channels) < 1989e9
    slots = BANK // PAGE
    pages = len(rows) * slots
    if all_pages:
        seen = bytearray(pages)
        tail = 32 * 144 * slots
        for address in range(pages):
            # First stripe 144 complete banks on 32 channels. Then stripe
            # the final bank on the six channels that have one more.
            if address < tail:
                local, c = divmod(address, 32)
                block, pair = divmod(local, slots)
                layer, bank = rows[block * 32 + c]
            else:
                pair, c = divmod(address - tail, 6)
                layer, bank = rows[32 * 144 + c]
            dest = (769 * layer + bank) * slots + pair
            assert not seen[dest]
            seen[dest] = 1
        assert all(seen)
    print(f"{len(rows):,} distinct banks, {pages:,} pages, 6 long and 26 short channels")


def result(m: dict[str, Any], context: int = 4096) -> dict[str, Any] | None:
    cm = _core.CostModel.from_machine_json(str(MODEL), json.dumps(m))
    state = json.dumps({"contexts": [float(context)] * 32})
    # Use the stock engine planner. Enumerate hardware points independently.
    answer: dict[str, Any] = json.loads(
        cm.search(PLAN, state, m["device_count"], [1], "engine", True)
    )
    return answer["best"]


def cost(count: int, area: float, layers: int = 6, bond: float = 0.95) -> float:
    """Independent cost of identical unsplit dies, using the stated N7 price basis."""
    pitch = math.sqrt(area) + 0.2
    sites = math.floor(math.pi * ((145 / pitch) ** 2 - 290 / (math.sqrt(2) * pitch)))
    logic_yield = (1 + 0.09 * area / 1000) ** -10
    dram_yield = 0.975 * (1 + 0.058 * area / 1000) ** -10
    yield_stack = logic_yield * dram_yield * 0.99 * bond**layers
    raw = (9500 + layers * (3275.23 + 1000)) / sites + 10
    return count * (raw / yield_stack + 0.025253 * area)


def minimum_banks(used: float, sram: int) -> int:
    # The public model reserves 5% separately on SRAM and stacked DRAM.
    pages = math.ceil(used / PAGE) - (95 * sram // (100 * PAGE))
    return math.ceil(pages * PAGE * 100 / (95 * 6 * BANK))


def check_grid(m: dict[str, Any], grid: dict[str, Any]) -> None:
    book = load_silicon(PRICES)
    stored = {tuple(row["values"]): row for row in grid["points"]}
    assert grid["params"] == AXES and len(stored) == grid["evaluated"]
    assert grid["grid_size"] == math.prod(map(len, grid["grids"])) == 60
    feasible = []
    visited = set()
    for point in itertools.product(*grid["grids"]):
        visited.add(point)
        u = m
        for param, value in zip(AXES, point, strict=True):
            u = sizing.vary(u, param, value)
        best = result(u)
        count, capacity, peak = point
        logic = 9.14 + 16 * MIB * 0.274e-6 + 318.84 * peak / 1e15 + 10 + 11.34
        area = max(logic, capacity / (6 * 26843545.6))
        price = cost(int(count), area)
        assert math.isclose(price, book.cost(u), rel_tol=1e-10)
        seconds = best["step"]["tpot"] if best else None
        if point in stored:
            row = stored[point]
            assert math.isclose(price, row["cost"], rel_tol=1e-10)
            if seconds is None:
                assert row["tpot_s"] is None
            else:
                assert math.isclose(seconds, row["tpot_s"], rel_tol=1e-9)
        if seconds is not None and seconds <= 0.010 and book.excluded(u) is None:
            assert best and best["step"]["capacity_used"]["host"] == 0
            feasible.append((price, seconds, point))
    assert stored.keys() <= visited and len(visited) == 60
    assert len(feasible) == 24
    winner = grid["results"][0]["best"]
    assert math.isclose(winner["cost"], min(feasible)[0], rel_tol=1e-10)
    assert any(p == tuple(winner["values"]) for _, _, p in feasible)
    print(f"All 60 grid points checked, {len(feasible)} meet the target and design rules")


def check_margins(area: float, logic: float) -> None:
    """Reprice the same logical capacity with padding, extra logic or extra host lanes."""
    for label, floor in (
        ("770 bank sites", 770 * 800 / 8192),
        ("28 by 28 bank sites", 28 * 28 * 800 / 8192),
        ("1% extra logic", logic * 1.01),
        ("5% extra logic", logic * 1.05),
        ("5 host lanes", logic + 3 * 0.63),
    ):
        print(f"{label}: {cost(8, max(area, floor)):.2f} USD")


def scale_out(m: dict[str, Any]) -> None:
    """Repartition the same total resources in whole two-cluster building blocks."""
    for devices in (2, 4, 8):
        scale = 8 // devices
        u = sizing.vary(m, AXES[0], devices)
        u = sizing.vary(u, AXES[1], 769 * 6 * BANK * scale)
        u = sizing.vary(u, AXES[2], 124.2528e12 * scale)
        u = sizing.vary(u, "tier.stacked_dram.read_bytes_per_s", 1988e9 * scale)
        u = sizing.vary(u, "tier.sram.capacity_bytes", 16 * MIB * scale)
        u = sizing.vary(u, "tier.sram.read_bytes_per_s", 3e12 * scale)
        best = result(u)
        assert best and best["plan"]["tp"] == devices
        step = best["step"]
        assert step["capacity_used"]["host"] == 0 and step["tpot"] <= 0.010
        # Control only. Scale every controller, non-core share and array with its tile.
        floor = scale * 769 * 800 / 8192
        logic = scale * (9.14 + 10 + 16 * MIB * 0.274e-6 + 318.84 * 0.1242528) + 11.34
        assert logic < floor
        print(f"{devices} devices: {cost(devices, floor):.2f} USD, {1000 * step['tpot']:.4f} ms")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--all", action="store_true", help="visit every page and every grid point")
    args = ap.parse_args()
    check_layout(args.all)
    m = machine.load(MACHINE).data
    book = load_silicon(PRICES)
    grid = json.loads(GRID.read_text(encoding="utf-8"))
    assert grid["prices_sha256"] == book.sha256
    winner = grid["results"][0]["best"]
    assert grid["results"][0]["tpot_target_s"] == 0.010
    assert winner["values"] == [8, 769 * BANK * 6, 124.2528e12]
    assert all(sizing.value_of(m, p) == v for p, v in zip(AXES, winner["values"], strict=True))
    assert book.excluded(m) is None
    answer = result(m)
    assert answer
    plan, step = answer["plan"], answer["step"]
    assert (plan["tp"], plan["dp"], plan["pp"]) == (8, 1, 1)
    assert (plan["weight_format"], plan["kv_format"], plan["compute_format"]) == (
        "fp8",
        "fp8",
        "bf16",
    )
    assert step["feasible"] and step["realisable_engine"] and step["capacity_used"]["host"] == 0
    assert math.isclose(step["tpot"], winner["tpot_s"]) and step["tpot"] <= 0.010
    used = sum(step["capacity_used"].values())
    need = minimum_banks(used, 16 * MIB)
    assert need == 769
    print(f"Resident bytes per device {used:,.0f}, minimum banks per layer {need}")
    for banks in (768, 769, 770, 780):
        u = sizing.vary(m, AXES[1], banks * 6 * BANK)
        b = result(u)
        assert b
        host = b["step"]["capacity_used"]["host"]
        assert (host > 0) == (banks < need)
        print(f"{banks} banks/layer: {book.cost(u):.2f} USD, {host:,.0f} host bytes/device")
    parts = book.breakdown(m)
    area = 769 * 800 / 8192
    assert math.isclose(parts["area_mm2"], area)
    slack = area - sum(book.area_mm2(m).values())
    assert slack > 0
    print(f"Logic slack {slack:.4f} mm2, power {parts['power_w']:.3f} W per device")
    assert math.isclose(cost(8, area), winner["cost"])
    assert math.isclose(book.static_w, math.ceil(100 * area * 55 / 400) / 100)
    for pct in (100, 95, 90, 85):
        u = sizing.vary(m, "tier.stacked_dram.read_bytes_per_s", 1988e9 * pct / 100)
        u = sizing.vary(u, "level.card.bytes_per_s", 112e9 * pct / 100)
        b = result(u)
        assert b and b["step"]["capacity_used"]["host"] == 0
        print(f"Link and stack at {pct}%: {1000 * b['step']['tpot']:.4f} ms")
    slow = result(sizing.vary(m, "peak.bf16", 0.95 * 124.2528e12))
    assert slow
    print(f"Peak at 95%: {1000 * slow['step']['tpot']:.4f} ms")
    for ctx in range(4097, 4129):
        b = result(m, ctx)
        assert b
        if b["step"]["capacity_used"]["host"]:
            print(f"First context with host allocation: {ctx}")
            break
    else:
        raise AssertionError("no capacity boundary found")
    if args.all:
        for yield_ in (0.95, 0.93, 0.90):
            six = cost(8, area, bond=yield_)
            four = cost(8, math.ceil(769 * 6 / 4) * 800 / 8192, 4, yield_)
            print(f"Bond yield {yield_:.0%}: 6 layers {six:.2f} / 4 layers {four:.2f} USD")
        check_margins(area, area - slack)
        scale_out(m)
        check_grid(m, grid)


if __name__ == "__main__":
    main()
