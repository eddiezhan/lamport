"""One T4, no offload. None of these checks needs a GPU or PyTorch."""

import json
import subprocess
import sys
from pathlib import Path

from lamport import _core, machine

ROOT = Path(__file__).resolve().parents[2]
T4 = ROOT / "machines/t4-fp16-1.yaml"
EXPERIMENT = ROOT / "experiments/t4_fp16"


def test_t4_replays_offline() -> None:
    report = machine.check(T4)
    assert report.ok and not report.unsourced
    assert report.machine.data["device_count"] == 1
    assert not report.machine.data["capabilities"]["decode_from_host"]
    subprocess.run([sys.executable, str(EXPERIMENT / "replay.py")], cwd=ROOT, check=True)


def test_t4_resident_capacity() -> None:
    plan = json.dumps({"tp": 1, "weight_format": "fp16", "kv_format": "fp16"})
    state = json.dumps({"contexts": [2048]})

    def step(name: str) -> bool:
        cfg = ROOT / "models" / name / "config.json"
        model = _core.CostModel(str(cfg), str(T4))
        return bool(json.loads(model.step(plan, state))["feasible"])

    assert step("llama-3.2-1b")
    # A 30B MoE keeps all of its experts resident even if only 3B parameters run.
    assert not step("qwen3-30b-a3b")
