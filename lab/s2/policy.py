"""Section 2 · autoscaling policies.  YOU EDIT THIS FILE (policy_queue).

A policy is called every DECIDE_EVERY seconds with an observation and a dict it may use
as memory. It returns the number of workers it wants (the controller clamps to [MIN, MAX]).

    Obs fields:
      t            seconds since start
      waiting      tasks in the queue, not started
      running      tasks being served right now
      ready        workers that finished cold start and take work
      starting     workers still in cold start (they cost money, serve nothing)
      cpu          mean CPU utilisation of ready workers, 0..1
      cold_s       cold start of one worker, seconds (from your Section 1 result)
      capacity     tasks/s one ready worker can serve
"""
from __future__ import annotations

import math
from dataclasses import dataclass

MIN_WORKERS, MAX_WORKERS = 1, 16
DECIDE_EVERY = 5


@dataclass
class Obs:
    t: float
    waiting: int
    running: int
    ready: int
    starting: int
    cpu: float
    cold_s: float
    capacity: float


def policy_cpu(obs: Obs, mem: dict) -> int:
    """Baseline, shaped like the Kubernetes HPA: desired = ceil(current * metric / target),
    tolerance 10 %, scale-down only after the recommendation has stayed lower for 30 s."""
    target, tol, window = 0.60, 0.10, 30
    current = obs.ready + obs.starting
    ratio = obs.cpu / target
    desired = current if abs(ratio - 1) <= tol else math.ceil(current * ratio)
    hist = mem.setdefault("recs", [])
    hist.append((obs.t, desired))
    mem["recs"] = hist = [(t, d) for t, d in hist if obs.t - t <= window]
    if desired < current:
        desired = max(d for _, d in hist)
    return desired


def policy_queue(obs: Obs, mem: dict) -> int:
    """TODO (section 2, stage 6): scale on the work that is waiting, not on CPU.

    Things a good answer thinks about (no formula given on purpose):
      * how much work one worker clears per decision interval
      * workers that are still starting will help soon, but not now
      * a burst that lasts less than one cold start
      * scaling down too eagerly, then paying the cold start again
    """
    drain_s = 2.0      # clear the current backlog within ~2 s (the wait SLO)
    target = 0.9       # run each ready worker at ~90 % of its capacity

    # demand in tasks/s = what is being served now + backlog spread over drain_s
    demand = obs.running + obs.waiting / drain_s
    need = max(1, math.ceil(demand / (obs.capacity * target)))

    # The value returned is the TOTAL wanted; the controller compares it with
    # ready + starting, so workers still in cold start are already counted (not twice).
    # Scale down only when every recommendation over the last cold start agrees:
    # dropping a worker we need again soon would cost another full cold start.
    hold_s = max(obs.cold_s, 2 * DECIDE_EVERY)
    hist = mem.setdefault("recs", [])
    hist.append((obs.t, need))
    mem["recs"] = hist = [(t, d) for t, d in hist if obs.t - t <= hold_s]
    if need < obs.ready + obs.starting:
        need = max(d for _, d in hist)
    return need


POLICIES = {"cpu": policy_cpu, "queue": policy_queue}
