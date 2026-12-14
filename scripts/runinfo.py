"""Small helpers for the remote_*.sh scripts, kept in Python so they can be unit-tested.

    python scripts/runinfo.py env <key>                   value from configs/env.json (+ env.local.json)
    python scripts/runinfo.py run-id <config.json>        run id (validated) from a config path
    python scripts/runinfo.py estimate <config.json>...   GPU time and credit for running these in parallel
    python scripts/runinfo.py can-start <running> <used_mib>...   exit 0 if another run may start
    python scripts/runinfo.py cost <minutes>              credit for that much node time
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUN_ID = re.compile(r"^\d{4}-\d{2}-\d{2}_[a-z0-9][a-z0-9-]*_s\d+$")


def load_env(root: Path = ROOT) -> dict:
    """configs/env.json, overridden by the git-ignored configs/env.local.json (node IP etc.)."""
    env = json.loads((root / "configs" / "env.json").read_text())
    local = root / "configs" / "env.local.json"
    if local.exists():
        env.update(json.loads(local.read_text()))
    return env


def run_id(config_path: str | Path) -> str:
    """Run id = config file name without .json; must look like 2026-12-15_sat-frozen_s0."""
    rid = Path(config_path).name.removesuffix(".json")
    if not RUN_ID.match(rid):
        raise ValueError(f"bad run id {rid!r}: expected YYYY-MM-DD_<name>_s<seed>, e.g. 2026-12-15_sat-frozen_s0")
    return rid


def can_start(running: int, used_mib: list[int], max_parallel: int = 4, max_used_gb: float = 40) -> bool:
    """Another run may start if fewer than max_parallel run and every GPU has used <= max_used_gb."""
    if running >= max_parallel:
        return False
    return all(m / 1024 <= max_used_gb for m in used_mib)


def cost_inr(minutes: float, rate_per_hour: float) -> float:
    """Credit used for `minutes` of node time."""
    return round(minutes / 60 * rate_per_hour, 1)


def estimate(configs: list[str | Path], rate_per_hour: float, max_parallel: int = 4) -> dict:
    """Estimated node time if the configs run in batches of max_parallel (each batch takes its longest run)."""
    mins = [float(json.loads(Path(c).read_text()).get("est_gpu_min", 0)) for c in configs]
    batches = [mins[i:i + max_parallel] for i in range(0, len(mins), max_parallel)]
    node_min = sum(max(b) for b in batches) if batches else 0.0
    return {"runs": len(mins), "gpu_min_total": sum(mins), "node_min": node_min,
            "credit_inr": cost_inr(node_min, rate_per_hour)}


def main(argv: list[str]) -> int:
    if not argv:
        print(__doc__)
        return 1
    cmd, args = argv[0], argv[1:]
    env = load_env()
    if cmd == "env":
        value = env.get(args[0])
        print("" if value is None else value)
    elif cmd == "run-id":
        try:
            print(run_id(args[0]))
        except ValueError as e:
            print(e, file=sys.stderr)
            return 1
    elif cmd == "estimate":
        e = estimate(args, env["e2e_rate_inr_per_hour"], env["e2e_max_parallel"])
        print(f"{e['runs']} run(s), ~{e['node_min']:.0f} min of node time "
              f"(~₹{e['credit_inr']:.0f} at ₹{env['e2e_rate_inr_per_hour']}/h)")
    elif cmd == "can-start":
        ok = can_start(int(args[0]), [int(m) for m in args[1:]], env["e2e_max_parallel"], env["e2e_max_gpu_mem_gb"])
        return 0 if ok else 1
    elif cmd == "cost":
        print(cost_inr(float(args[0]), env["e2e_rate_inr_per_hour"]))
    else:
        print(__doc__)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
