import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from runinfo import can_start, cost_inr, estimate, load_env, run_id  # noqa: E402


def test_run_id_valid():
    assert run_id("configs/2026-12-15_sat-frozen_s0.json") == "2026-12-15_sat-frozen_s0"
    assert run_id("2026-12-14_smoke_s0.json") == "2026-12-14_smoke_s0"


@pytest.mark.parametrize("bad", ["debug.json", "configs/sat-frozen_s0.json", "2026-12-15_Sat_s0.json",
                                 "2026-12-15_sat-frozen.json", "2026-12-15_sat frozen_s0.json"])
def test_run_id_invalid(bad):
    with pytest.raises(ValueError):
        run_id(bad)


def test_can_start_limits():
    assert can_start(0, [500])
    assert can_start(3, [40 * 1024])          # exactly 40 GB is still ok
    assert not can_start(3, [40 * 1024 + 1])  # above 40 GB
    assert not can_start(4, [0])              # 4 already running
    assert not can_start(1, [100, 45 * 1024])  # any GPU over the limit


def test_cost_and_estimate(tmp_path):
    assert cost_inr(60, 110) == 110
    assert cost_inr(30, 110) == 55
    configs = []
    for i, m in enumerate([60, 30, 90, 10, 20]):
        p = tmp_path / f"2026-12-15_x{i}_s0.json"
        p.write_text(json.dumps({"est_gpu_min": m}))
        configs.append(p)
    e = estimate(configs, rate_per_hour=110, max_parallel=4)
    assert e["runs"] == 5 and e["gpu_min_total"] == 210
    assert e["node_min"] == 90 + 20          # batch [60,30,90,10] then [20]
    assert e["credit_inr"] == cost_inr(110, 110)


def test_env_local_overrides(tmp_path):
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "env.json").write_text(json.dumps({"e2e_host": None, "e2e_dir": "/root/captioning"}))
    assert load_env(tmp_path)["e2e_host"] is None
    (tmp_path / "configs" / "env.local.json").write_text(json.dumps({"e2e_host": "root@1.2.3.4"}))
    env = load_env(tmp_path)
    assert env["e2e_host"] == "root@1.2.3.4" and env["e2e_dir"] == "/root/captioning"
