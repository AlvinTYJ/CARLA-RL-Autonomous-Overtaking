#!/usr/bin/env python
"""
Phase 1 — Fixed evaluation suite for lane-change follower (single ego agent).

Computes aggregates over N episodes:
  - success_rate
  - collision_rate
  - mean_episode_return
  - mean time_to_pass_stopped_leader_s (successful episodes only, else NaN)
  - mean time_pass_to_return_s (successful only)
  - mean invalid_lane_change_rate
  - mean min_gap_m, mean min_ttc_s (per-episode minima, then mean over episodes)
  - mean lane_boundary_violation_rate

Policies (baseline, no training):
  - random: sample discrete actions
  - follow: always action 0 (FOLLOW)

Leader note:
  The leader is driven by CarlaLaneChangeEnv._control_leader() (waypoint + optional stop),
  not by rule_based_drive_normal.py (BehaviorAgent to a goal). For MARL Phase 1 metrics,
  keep this env; later you can swap the leader for a BehaviorAgent route-follower if your
  doc requires it.

Usage:
  py -3.7 eval_lane_change_suite.py --episodes 30 --policy follow --seed 0
  py -3.7 eval_lane_change_suite.py --episodes 50 --policy random --spawn-index 39
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime
from typing import Any, Dict, List, Optional

import numpy as np

script_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, script_dir)

from rl_env import CarlaLaneChangeEnv  # noqa: E402


def _safe_mean(xs: List[Optional[float]]) -> float:
    arr = np.array([x for x in xs if x is not None], dtype=np.float64)
    if arr.size == 0:
        return float("nan")
    return float(np.mean(arr))


def _print_progress(
    done_eps: int,
    total_eps: int,
    successes: int,
    collisions: int,
    last_term: Optional[str],
    last_return: float,
    bar_width: int = 28,
) -> None:
    if total_eps <= 0:
        return
    ratio = max(0.0, min(1.0, float(done_eps) / float(total_eps)))
    filled = int(round(bar_width * ratio))
    bar = "#" * filled + "-" * (bar_width - filled)
    msg = (
        f"\r[{bar}] {done_eps}/{total_eps} "
        f"succ={successes} coll={collisions} "
        f"last_term={last_term} last_ret={last_return:.2f}"
    )
    print(msg, end="", flush=True)
    if done_eps >= total_eps:
        print("")


def run_episode(env: CarlaLaneChangeEnv, policy: str, rng: np.random.Generator) -> Dict[str, Any]:
    obs, _ = env.reset()
    done = False
    truncated = False
    total_r = 0.0
    last_info: Dict[str, Any] = {}

    while not done and not truncated:
        if policy == "follow":
            a = 0
        elif policy == "random":
            a = int(rng.integers(0, env.action_space.n))
        else:
            raise ValueError(policy)

        obs, r, done, truncated, info = env.step(a)
        total_r += float(r)
        last_info = info

    term = last_info.get("termination")
    ep = last_info.get("episode_metrics") or {}

    return {
        "termination": term,
        "episode_return": total_r,
        "episode_metrics": ep,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Lane-change fixed evaluation suite (Phase 1)")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=2000)
    p.add_argument("--spawn-index", type=int, default=39)
    p.add_argument("--target-speed", type=float, default=20.0)
    p.add_argument("--max-steps", type=int, default=500)
    p.add_argument("--episodes", type=int, default=20)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--policy", choices=["random", "follow"], default="follow")
    p.add_argument("--no-progress", action="store_true", help="Disable terminal progress bar")
    p.add_argument("--out-json", type=str, default=None, help="Optional path to save summary JSON")
    args = p.parse_args()

    rng = np.random.default_rng(args.seed)

    env = CarlaLaneChangeEnv(
        host=args.host,
        port=args.port,
        spawn_index=args.spawn_index,
        target_speed=args.target_speed,
        max_episode_steps=args.max_steps,
    )

    successes = 0
    collisions = 0
    returns: List[float] = []
    t_pass: List[Optional[float]] = []
    t_ptr: List[Optional[float]] = []
    inv_rates: List[float] = []
    bnd_rates: List[float] = []
    min_gaps: List[Optional[float]] = []
    min_ttcs: List[Optional[float]] = []

    raw_episodes: List[Dict[str, Any]] = []

    try:
        for ep in range(args.episodes):
            row = run_episode(env, args.policy, rng)
            raw_episodes.append(row)
            m = row.get("episode_metrics") or {}
            returns.append(row["episode_return"])
            term = row["termination"]

            if term == "success":
                successes += 1
            if term == "collision":
                collisions += 1

            t_pass.append(m.get("time_to_pass_stopped_leader_s"))
            t_ptr.append(m.get("time_pass_to_return_s"))
            inv_rates.append(float(m.get("invalid_lane_change_rate", 0.0)))
            bnd_rates.append(float(m.get("lane_boundary_violation_rate", 0.0)))
            min_gaps.append(m.get("min_gap_m"))
            min_ttcs.append(m.get("min_ttc_s"))

            if not args.no_progress:
                _print_progress(
                    done_eps=ep + 1,
                    total_eps=args.episodes,
                    successes=successes,
                    collisions=collisions,
                    last_term=term,
                    last_return=float(row["episode_return"]),
                )

    finally:
        env.close()

    n = max(1, args.episodes)
    summary = {
        "timestamp": datetime.now().isoformat(),
        "config": {
            "episodes": args.episodes,
            "seed": args.seed,
            "policy": args.policy,
            "spawn_index": args.spawn_index,
            "max_episode_steps": args.max_steps,
        },
        "success_rate": successes / n,
        "collision_rate": collisions / n,
        "mean_episode_return": float(np.mean(returns)) if returns else 0.0,
        "std_episode_return": float(np.std(returns)) if returns else 0.0,
        "mean_time_to_pass_stopped_leader_s": _safe_mean(t_pass),
        "mean_time_pass_to_return_s": _safe_mean(t_ptr),
        "mean_invalid_lane_change_rate": float(np.mean(inv_rates)) if inv_rates else 0.0,
        "mean_lane_boundary_violation_rate": float(np.mean(bnd_rates)) if bnd_rates else 0.0,
        "mean_min_gap_m": _safe_mean(min_gaps),
        "mean_min_ttc_s": _safe_mean(min_ttcs),
    }

    print(json.dumps(summary, indent=2))

    if args.out_json:
        out_dir = os.path.dirname(os.path.abspath(args.out_json))
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump({"summary": summary, "episodes": raw_episodes}, f, indent=2)
        print(f"Wrote {args.out_json}")


if __name__ == "__main__":
    main()
