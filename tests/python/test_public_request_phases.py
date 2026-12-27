"""Check concurrency slots and whole prompt counts against explicit phase enumeration."""

from __future__ import annotations

import itertools
import json
import math
from dataclasses import replace
from pathlib import Path

import pytest
from lamport import machine, public

ROOT = Path(__file__).resolve().parents[2]


def _random_point() -> public.Point:
    return public.Point(
        id="synthetic-random",
        source=public.Source("https://example.org/run", "open-benchmark", "2026-01-01", "raw-file"),
        model="llama-3.1-8b",
        machine="h100x8-nvlink",
        tp=1,
        engine="vllm",
        metric="tpot",
        statistic="mean",
        value=1.0,
        isl=128,
        osl=2,
        concurrency=3,
        notes="synthetic lengths drawn in [0.8x, 1x]",
    )


def test_two_other_slots_can_finish_together() -> None:
    p = _random_point()
    m = machine.load(ROOT / "machines" / f"{p.machine}.yaml").data
    sp = public.space(m, ("bw",))
    pr = public.Predictor(ROOT, m, sp)
    cm = pr._cm(p.model, sp.start)
    plan = public._plan(p, sp.tier)

    def cycle(k: int) -> float:
        state = {
            "contexts": [float(p.isl) + p.osl / 2] * (p.concurrency - k),
            "prefill_tokens": k * p.isl,
        }
        return float(json.loads(cm.step(plan, json.dumps(state)))["cycle"])

    phases = list(itertools.product(range(p.osl), repeat=p.concurrency - 1))
    expected = sum(cycle(x.count(0)) for x in phases) / len(phases)
    assert expected != pytest.approx(cycle(1), rel=1e-8, abs=0.0)
    assert pr.predict(p, sp.start) == pytest.approx(expected, rel=1e-12)
    assert pr.predict(replace(p, metric="throughput"), sp.start) == pytest.approx(3 / expected)
    assert pr.predict(replace(p, notes=""), sp.start) == pytest.approx(cycle(1))
    assert pr.predict(replace(p, statistic="median"), sp.start) == pytest.approx(cycle(0))
    assert pr.predict(replace(p, single_batch=True), sp.start) == pytest.approx(cycle(0))


def test_phase_rule_preserves_probability_work_and_admission() -> None:
    for c, osl, isl in itertools.product((2, 3, 7, 32, 256), (1, 2, 17, 922, 7373), (1, 922, 7373)):
        mixture = public._replacement_mix(c, osl, isl)
        rate = (c - 1) / osl
        assert math.fsum(weight for _, weight in mixture) == pytest.approx(1.0)
        assert math.fsum(k * weight for k, weight in mixture) == pytest.approx(rate, abs=1e-14)
        assert all(0 <= k < c and 0.0 < weight <= 1 for k, weight in mixture)
        cap = min(c - 1, (public.PREFILL_CHUNK - c) // (isl - 1)) if isl > 1 else c - 1
        if rate <= cap:
            assert all(k * isl + c - k <= public.PREFILL_CHUNK for k, _ in mixture)
            p_zero = min((1 - 1 / osl) ** (c - 1), 1 - rate / cap)
            assert dict(mixture).get(0, 0) == pytest.approx(p_zero, abs=2e-13)


def test_no_room_to_double_up_and_single_stream() -> None:
    assert public._replacement_mix(1, 55, 512) == ((0, 1.0),)
    assert public._replacement_mix(3, 1, 256) == ((2, 1.0),)
    assert public._replacement_mix(3, 4, 7373) == ((0, 0.5), (1, 0.5))
    assert public._replacement_mix(3, 2, 256) == ((0, 0.25), (1, 0.5), (2, 0.25))
