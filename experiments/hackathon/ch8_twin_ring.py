"""Check a six-layer bank map and the two concurrent ring streams for Challenge 8."""

from __future__ import annotations

import argparse
import itertools
import json
import math
from typing import Any

from ch8_bank_layout import AXES, BANK, HERE, MIB, PAGE, ROOT, cost, minimum_banks, result
from lamport import machine, sizing
from lamport.silicon import load_silicon

MACHINE = HERE / "ch8_n7_766.yaml"
PRICES = ROOT / "silicon/n7-766.yaml"
GRID = HERE / "ch8_n7_766_sizing.json"
CHANNELS = 24
BANKS = 766
LANES = 9  # full duplex, per neighbour
PAYLOAD = 12e9
SRAM = 60 * MIB
STACK = 1496e9
PEAK = 112.9632e12


def check_stack(banks: int, all_pages: bool) -> None:
    """Spread layer remainders cyclically. Address the last, short stripe separately."""
    q, r = divmod(banks, CHANNELS)
    rows = [(layer, c * q + k) for k in range(q) for layer in range(6) for c in range(CHANNELS)]
    rows.extend((layer, CHANNELS * q + j) for layer in range(6) for j in range(r))
    assert len(rows) == 6 * banks and set(rows) == set(itertools.product(range(6), range(banks)))
    full, extra = divmod(len(rows), CHANNELS)
    lengths = [len(rows[c::CHANNELS]) for c in range(CHANNELS)]
    assert lengths == [full + (c < extra) for c in range(CHANNELS)]
    limit = 62.5e9 * len(rows) / max(lengths)
    assert limit >= STACK
    if banks == BANKS:
        assert lengths == [192] * 12 + [191] * 12 and limit < STACK + 1e9

    slots = BANK // PAGE
    pages = len(rows) * slots
    if all_pages:
        seen = bytearray(pages)
        regular = CHANNELS * full * slots
        for page in range(pages):
            if page < regular:
                local, c = divmod(page, CHANNELS)
                block, pair = divmod(local, slots)
            else:
                pair, c = divmod(page - regular, extra)
                block = full
            layer, bank = rows[block * CHANNELS + c]
            dest = (layer * banks + bank) * slots + pair
            assert not seen[dest]
            seen[dest] = 1
        assert all(seen)
    print(f"{banks} banks/layer: {pages:,} pages, {extra} long channels, {limit / 1e9:.4f} GB/s")


def ring_seconds() -> float:
    """Reduce-scatter and gather each half of the vector in opposite directions."""
    n = 8
    message = 32 * 8192 * 2
    chunk = message // (2 * n)
    assert chunk * 2 * n == message
    # One bit per contributing rank. No operand travels in both halves.
    for direction in (-1, 1):
        data = [[1 << rank] * n for rank in range(n)]
        for phase in range(2):
            for step in range(n - 1):
                sends = []
                for src in range(n):
                    part = (src + direction * (phase - step)) % n
                    sends.append(((src + direction) % n, part, data[src][part]))
                assert len({dest for dest, _, _ in sends}) == n
                for dest, part, value in sends:
                    if phase == 0:
                        assert not data[dest][part] & value
                        data[dest][part] |= value
                    else:
                        assert value == (1 << n) - 1
                        data[dest][part] = value
        assert all(v == (1 << n) - 1 for rank in data for v in rank)
    # A 512-byte payload with a 32-byte allowance fits the raw wire budget,
    # including rounding to a whole number of bytes on the busiest lane.
    assert chunk % 512 == 0
    busiest = math.ceil(chunk // 512 * 544 / LANES)
    assert 8 * busiest / 106.25e9 <= chunk / (LANES * PAYLOAD)
    hop = 200e-9
    ring = 2 * (n - 1) * (hop + chunk / (LANES * PAYLOAD))
    one_shot = hop + (n - 1) * message / (2 * LANES * PAYLOAD)
    assert ring < one_shot
    return ring


def logic_area(rate: float) -> float:
    return 9.14 + 2 * 5 * 12 / 16 + SRAM * 0.274e-6 + 318.84 * rate / 1e15 + 18 * 0.225 + 0.63


def check_grid(m: dict[str, Any], grid: dict[str, Any]) -> None:
    book = load_silicon(PRICES)
    stored = {tuple(row["values"]): row for row in grid["points"]}
    assert len(stored) == grid["evaluated"] and grid["params"] == AXES
    assert grid["grids"] == [
        [2, 4, 8, 16],
        [b * 6 * BANK for b in range(766, 769)],
        [8 * side**2 * 2 * 1050000000 for side in (78, 80, 82, 84, 86)],
    ]
    trials = set()
    passing = []
    for point in itertools.product(*grid["grids"]):
        trials.add(point)
        count, capacity, peak = point
        u = m
        for axis, value in zip(AXES, point, strict=True):
            u = sizing.vary(u, axis, value)
        price = cost(int(count), max(logic_area(peak), capacity / (6 * BANK) * 800 / 8192))
        assert math.isclose(price, book.cost(u), rel_tol=1e-10)
        best = result(u)
        t = best["step"]["tpot"] if best else None
        if point in stored:
            row = stored[point]
            assert math.isclose(row["cost"], price, rel_tol=1e-10)
            if t is None:
                assert row["tpot_s"] is None
            else:
                assert math.isclose(row["tpot_s"], t, rel_tol=1e-9)
        if t is not None and t <= 0.010 and book.excluded(u) is None:
            assert best and best["step"]["capacity_used"]["host"] == 0
            passing.append((price, point))
    assert len(trials) == grid["grid_size"] == 60 and stored.keys() <= trials
    winner = grid["results"][0]["best"]
    assert min(passing)[1] == tuple(winner["values"])
    assert math.isclose(min(passing)[0], winner["cost"])
    print(f"All 60 prices and plans checked, {len(passing)} meet both constraints")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all", action="store_true", help="visit every page and grid point")
    args = parser.parse_args()
    for b in range(766, 769):
        check_stack(b, args.all)
    m = machine.load(MACHINE).data
    book = load_silicon(PRICES)
    grid = json.loads(GRID.read_text(encoding="utf-8"))
    assert grid["prices_sha256"] == book.sha256 and not grid["warnings"]
    record = grid["results"][0]
    assert record["tpot_target_s"] == 0.010 and book.excluded(m) is None
    winner = record["best"]
    assert winner["values"] == [sizing.value_of(m, p) for p in AXES] == [8, 6 * BANKS * BANK, PEAK]
    best = result(m)
    assert best
    s, plan = best["step"], best["plan"]
    assert (plan["tp"], plan["pp"], plan["dp"]) == (8, 1, 1)
    assert (plan["weight_format"], plan["kv_format"], plan["compute_format"]) == (
        "fp8",
        "fp8",
        "bf16",
    )
    assert s["realisable_engine"] and s["feasible"] and s["capacity_used"]["host"] == 0
    assert s["tpot"] <= 0.010 and math.isclose(s["tpot"], winner["tpot_s"])
    sync = ring_seconds()
    assert len(s["layers"]) == 80
    assert all(math.isclose(layer["t_sync"], 2 * sync) for layer in s["layers"])
    used = sum(s["capacity_used"].values())
    assert minimum_banks(used, SRAM) == BANKS
    print(f"Resident {used:,.0f} bytes, 160 reductions in {160 * sync * 1e3:.6f} ms")
    area = BANKS * 800 / 8192
    logic = logic_area(PEAK)
    assert math.isclose(logic, sum(book.area_mm2(m).values())) and logic <= area
    assert math.isclose(winner["cost"], cost(8, area)) and math.isclose(
        winner["cost"], book.cost(m)
    )
    print(f"{winner['cost']:.6f} USD, {1e3 * s['tpot']:.6f} ms, slack {area - logic:.6f} mm2")
    # Fewer banks also reduce the full-sweep bound.
    short = sizing.vary(m, AXES[1], 765 * 6 * BANK)
    short = sizing.vary(short, "tier.stacked_dram.read_bytes_per_s", 1494e9)
    below = result(short)
    assert below and below["step"]["capacity_used"]["host"] > 0
    print(f"765 banks/layer: {below['step']['capacity_used']['host']:,.0f} host bytes/device")
    if args.all:
        check_grid(m, grid)
        for label, extra in (
            ("full controllers", 2.5),
            ("long PHY", 18 * (0.63 - 0.225)),
            ("1% logic growth", 0.01 * logic),
            ("extra host lane", 0.63),
        ):
            print(f"{label}: {cost(8, max(area, logic + extra)):.2f} USD")
        print(f"768 padded sites: {cost(8, 768 * 800 / 8192):.2f} USD")
        for label, param, value in (
            ("16 lanes", "level.card.bytes_per_s", 16 * PAYLOAD),
            ("14 lanes", "level.card.bytes_per_s", 14 * PAYLOAD),
            ("95% peak", "peak.bf16", 0.95 * PEAK),
            ("95% stack", "tier.stacked_dram.read_bytes_per_s", STACK * 0.95),
        ):
            trial = result(sizing.vary(m, param, value))
            assert trial
            print(f"{label}: {1000 * trial['step']['tpot']:.4f} ms")
        for ctx in range(4097, 4110):
            trial = result(m, ctx)
            assert trial
            if trial["step"]["capacity_used"]["host"]:
                print(f"First host allocation at context {ctx}")
                break
        else:
            raise AssertionError("expected to exceed local memory")


if __name__ == "__main__":
    main()
