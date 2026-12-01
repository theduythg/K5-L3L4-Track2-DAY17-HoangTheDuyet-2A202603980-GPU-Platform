"""Bonus · S2 stretch: torch.distributed (gloo, CPU) all-reduce vs the ring formula.

Run from the repo root:  python submission/bonus/gloo_allreduce.py
Writes results/bonus/gloo_allreduce.json.

Ring all-reduce moves 2(N-1)/N * S bytes through every rank's link, so
    T_ring(N, S) ~= 2(N-1) * alpha + 2(N-1)/N * S / B
B (bytes/s) is measured here with a point-to-point send/recv between two ranks over the same
gloo transport; alpha (per-step latency) is measured with a tiny all-reduce.
All processes start with `spawn` (same rule as the lab).
"""
from __future__ import annotations

import json
import os
import statistics
import sys
import tempfile
import time
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "bonus" / "gloo_allreduce.json"
SIZES_MB = [1, 4, 16, 64]
WARMUP, ITERS = 3, 10


def _init(rank: int, world: int, store_file: str) -> None:
    os.environ.setdefault("USE_LIBUV", "0")          # Windows builds of TCPStore lack libuv
    dist.init_process_group("gloo", init_method=f"file:///{store_file}", rank=rank, world_size=world)
    torch.set_num_threads(1)                         # one core per rank: measure the transport, not BLAS


def _timed(fn) -> float:
    """Median seconds of fn() across ITERS, using the slowest rank each iteration."""
    for _ in range(WARMUP):
        fn()
    times = []
    for _ in range(ITERS):
        dist.barrier()
        t = time.perf_counter()
        fn()
        dt = torch.tensor([time.perf_counter() - t], dtype=torch.float64)
        dist.all_reduce(dt, op=dist.ReduceOp.MAX)
        times.append(dt.item())
    return statistics.median(times)


def _p2p(rank: int, world: int, store_file: str, q) -> None:
    _init(rank, world, store_file)
    res = {}
    for mb in SIZES_MB:
        x = torch.ones(mb * 2**20 // 4, dtype=torch.float32)

        def ping():
            if rank == 0:
                dist.send(x, 1)
            else:
                dist.recv(x, 0)
        res[mb] = _timed(ping)

        # both ranks send AND receive at the same time over the same pair (what a 2-rank ring does)
        y = torch.empty_like(x)

        def exchange():
            reqs = [dist.isend(x, 1 - rank), dist.irecv(y, 1 - rank)]
            for r in reqs:
                r.wait()
        res[f"bidir_{mb}"] = _timed(exchange)
    if rank == 0:
        q.put(res)
    dist.destroy_process_group()


def _allreduce(rank: int, world: int, store_file: str, q) -> None:
    _init(rank, world, store_file)
    res = {}
    tiny = torch.ones(1, dtype=torch.float32)
    res["tiny"] = _timed(lambda: dist.all_reduce(tiny))
    for mb in SIZES_MB:
        x = torch.ones(mb * 2**20 // 4, dtype=torch.float32)
        res[mb] = _timed(lambda: dist.all_reduce(x))
        expect = float(world) ** (WARMUP + ITERS)                # every call sums `world` copies
        assert torch.allclose(x[:4], torch.full((4,), expect)), "all-reduce result wrong"
    if rank == 0:
        q.put(res)
    dist.destroy_process_group()


def _run(target, world: int) -> dict:
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    store = Path(tempfile.mkdtemp()) / "store"
    procs = [ctx.Process(target=target, args=(r, world, str(store).replace("\\", "/"), q)) for r in range(world)]
    for p in procs:
        p.start()
    res = q.get(timeout=600)
    for p in procs:
        p.join(timeout=60)
    return res


def main() -> None:
    p2p = _run(_p2p, 2)
    B = statistics.median(mb * 2**20 / p2p[mb] for mb in SIZES_MB[1:])     # bytes/s, large messages
    rows = []
    for world in (2, 4):
        ar = _run(_allreduce, world)
        alpha = ar["tiny"] / (2 * (world - 1))
        for mb in SIZES_MB:
            S = mb * 2**20
            pred_bw = 2 * (world - 1) / world * S / B
            pred = 2 * (world - 1) * alpha + pred_bw
            rows.append({"N": world, "size_MB": mb, "measured_s": ar[mb], "ring_bw_term_s": pred_bw,
                         "ring_pred_s": pred, "measured_over_pred": ar[mb] / pred,
                         "busbw_GBps": 2 * (world - 1) / world * S / ar[mb] / 1e9})
        rows.append({"N": world, "tiny_allreduce_s": ar["tiny"], "alpha_s": alpha})
    out = {"B_p2p_GBps": B / 1e9, "p2p_s": {str(k): v for k, v in p2p.items()},
           "cpu_count": os.cpu_count(), "torch": torch.__version__, "python": sys.version.split()[0],
           "rows": rows, "time": time.time()}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"B (gloo send/recv, 2 ranks) = {B/1e9:.2f} GB/s")
    for mb in SIZES_MB:
        print(f"  {mb:>3} MB  one-way {p2p[mb]*1e3:7.2f} ms   both directions at once {p2p[f'bidir_{mb}']*1e3:7.2f} ms")
    print(f"{'N':>2} {'size':>6} {'measured':>10} {'ring pred':>10} {'meas/pred':>9} {'busbw GB/s':>10}")
    for r in rows:
        if "size_MB" in r:
            print(f"{r['N']:>2} {r['size_MB']:>4}MB {r['measured_s']*1e3:>8.2f}ms {r['ring_pred_s']*1e3:>8.2f}ms "
                  f"{r['measured_over_pred']:>9.2f} {r['busbw_GBps']:>10.2f}")
        else:
            print(f"{r['N']:>2}  tiny all-reduce {r['tiny_allreduce_s']*1e6:.0f} us -> alpha {r['alpha_s']*1e6:.0f} us/step")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
