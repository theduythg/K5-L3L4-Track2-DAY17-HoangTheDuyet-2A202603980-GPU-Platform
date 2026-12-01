"""Bonus · S2 stretch: stage 5 (worker cluster + shard) rewritten with Ray local, compared with
the multiprocessing version of the lab.

Run from the repo root:  python submission/bonus/ray_stage5.py
Writes results/bonus/ray_stage5.json.

Compares on the same laptop, same workloads (lab/s2/workloads.py, lab/s2/shard.py):
  * W1 (pure Python, 16 tasks): sequential vs ProcessPoolExecutor(8) (lab runner) vs Ray (cold + warm)
  * stage 5 shard (6000 parcels, 4 workers): lab/s2/distdata.run vs Ray tasks
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import ray  # noqa: E402

from lab.s2.distdata import parcels  # noqa: E402
from lab.s2.shard import shard_key, shard_of  # noqa: E402
from lab.s2.workloads import w1_route_cost, w2_checksum  # noqa: E402

OUT = ROOT / "results" / "bonus" / "ray_stage5.json"
N_W1, WORKERS, SHARDS = 16, 8, 4


@ray.remote
def w1_task(seed: int) -> int:
    return w1_route_cost(seed)


@ray.remote
def shard_task(rank: int, n: int, ids: list[str]) -> tuple[int, list[str], float]:
    # same body as lab/s2/distdata._worker, minus the Queue plumbing
    t0 = time.perf_counter()
    mine = [p for p in ids if shard_of(shard_key(p), n) == rank]
    for p in mine:
        w2_checksum(len(p), blocks=1)
    return rank, mine, time.perf_counter() - t0


# The multiprocessing baselines run in a separate interpreter that never imports ray: under `spawn`
# every child re-imports __main__, so measuring them from this file would make each child import ray too.
MP_BASELINE = r"""
import json, time
from lab.s2 import executors
from lab.s2.distdata import run
from lab.s2.workloads import w1_route_cost
if __name__ == "__main__":
    seeds = list(range(1, 17))
    t = time.perf_counter(); executors.run_processes(w1_route_cost, [(s,) for s in seeds], 8); t_mp = time.perf_counter() - t
    r = run(4)
    print(json.dumps({"processpool_s": t_mp, "shard": {k: r[k] for k in ("wall_s", "processed_once", "duplicates", "missing", "imbalance", "per_worker")}}))
"""


def mp_baseline() -> dict:
    script = OUT.parent / "_mp_baseline.py"
    OUT.parent.mkdir(parents=True, exist_ok=True)
    script.write_text(MP_BASELINE, encoding="utf-8")
    try:
        env = dict(os.environ, PYTHONPATH=str(ROOT))      # script lives outside the root: make `lab` importable
        r = subprocess.run([sys.executable, str(script)], cwd=ROOT, env=env, capture_output=True, text=True, check=True)
    finally:
        script.unlink(missing_ok=True)
    return json.loads(r.stdout.strip().splitlines()[-1])


def timed(fn):
    t = time.perf_counter()
    r = fn()
    return time.perf_counter() - t, r


def main() -> None:
    seeds = list(range(1, N_W1 + 1))
    out: dict = {"python": sys.version.split()[0], "ray": ray.__version__}

    t_seq, ref = timed(lambda: [w1_route_cost(s) for s in seeds])
    base = mp_baseline()
    t_mp = base["processpool_s"]

    t_init, _ = timed(lambda: ray.init(num_cpus=WORKERS, include_dashboard=False, log_to_driver=False,
                                         runtime_env={"env_vars": {"PYTHONPATH": str(ROOT)}}))
    t_ray_cold, r1 = timed(lambda: ray.get([w1_task.remote(s) for s in seeds]))   # worker processes start here
    t_ray_warm, r2 = timed(lambda: ray.get([w1_task.remote(s) for s in seeds]))   # workers already running
    assert r1 == ref and r2 == ref
    out["w1"] = {"tasks": N_W1, "workers": WORKERS, "sequential_s": t_seq, "processpool_s": t_mp,
                 "ray_init_s": t_init, "ray_cold_s": t_ray_cold, "ray_warm_s": t_ray_warm,
                 "speedup_processpool": t_seq / t_mp, "speedup_ray_cold": t_seq / t_ray_cold,
                 "speedup_ray_warm": t_seq / t_ray_warm}

    mp_res = base["shard"]
    ids = parcels()

    def ray_shard():
        ids_ref = ray.put(ids)                                   # one copy in the object store, not one per task
        return ray.get([shard_task.remote(r, SHARDS, ids_ref) for r in range(SHARDS)])
    t_rs, got = timed(ray_shard)
    seen: dict[str, int] = {}
    for _, mine, _ in got:
        for p in mine:
            seen[p] = seen.get(p, 0) + 1
    counts = {r: len(m) for r, m, _ in got}
    out["shard"] = {
        "multiprocessing": {k: mp_res[k] for k in ("wall_s", "processed_once", "duplicates", "missing", "imbalance", "per_worker")},
        "ray": {"wall_s": t_rs, "processed_once": sum(1 for v in seen.values() if v == 1),
                "duplicates": sum(1 for v in seen.values() if v > 1), "missing": len(ids) - len(seen),
                "imbalance": max(counts.values()) / (len(ids) / SHARDS), "per_worker": counts},
    }
    ray.shutdown()
    out["time"] = time.time()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2), encoding="utf-8")

    w = out["w1"]
    print(f"W1 x{N_W1}: sequential {w['sequential_s']:.2f}s | ProcessPool(8) {w['processpool_s']:.2f}s "
          f"({w['speedup_processpool']:.2f}x) | ray.init {w['ray_init_s']:.2f}s, ray cold {w['ray_cold_s']:.2f}s "
          f"({w['speedup_ray_cold']:.2f}x), ray warm {w['ray_warm_s']:.2f}s ({w['speedup_ray_warm']:.2f}x)")
    for k, v in out["shard"].items():
        print(f"shard {k:15s} wall {v['wall_s']:.2f}s  once {v['processed_once']}  dup {v['duplicates']}  "
              f"missing {v['missing']}  imbalance {v['imbalance']:.2f}")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
