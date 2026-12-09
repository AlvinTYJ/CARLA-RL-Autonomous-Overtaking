#!/usr/bin/env python
"""
Phase 1 fixed evaluation suite for the current MARL platoon env.

This evaluates platoon_lane_change_parallel_env.CarlaPlatoonLaneChangeParallelEnv
directly. It supports simple untrained policies (follow/random/left_once),
rule-based control, and restored RLlib shared-policy PPO checkpoints.

Examples:
    py -3.7 eval_platoon_marl_suite.py --policy follow --num-followers 2
    py -3.7 eval_platoon_marl_suite.py --policy random --seeds 0,1,2,3,4
    py -3.7 eval_platoon_marl_suite.py --follower-control rule_based --num-followers 1
    py -3.7 eval_platoon_marl_suite.py --checkpoint rllib_platoon_logs/run_x/checkpoint_final
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from datetime import datetime
from typing import Any, Dict, Iterable, List, Optional

import numpy as np

script_dir = os.path.dirname(os.path.abspath(__file__))
project_dir = os.path.dirname(script_dir)
sys.path.insert(0, script_dir)
sys.path.insert(0, project_dir)

from platoon_lane_change_parallel_env import CarlaPlatoonLaneChangeParallelEnv  # noqa: E402


def _safe_mean(values: Iterable[Optional[float]]) -> float:
    xs = [float(v) for v in values if v is not None]
    if not xs:
        return float("nan")
    return float(np.mean(xs))


def _safe_min(values: Iterable[Optional[float]]) -> float:
    xs = [float(v) for v in values if v is not None]
    if not xs:
        return float("nan")
    return float(np.min(xs))


def _parse_seeds(raw: str) -> List[int]:
    seeds = [int(x.strip()) for x in raw.split(",") if x.strip()]
    if not seeds:
        raise argparse.ArgumentTypeError("at least one seed is required")
    return seeds


def _print_progress(done: int, total: int, successes: int, collisions: int) -> None:
    width = 28
    ratio = 0.0 if total <= 0 else max(0.0, min(1.0, float(done) / float(total)))
    fill = int(round(width * ratio))
    bar = "#" * fill + "-" * (width - fill)
    print(
        "\r[{}] {}/{} success={} collision={}".format(
            bar, done, total, successes, collisions
        ),
        end="",
        flush=True,
    )
    if done >= total:
        print("")


def _choose_actions(
    env: CarlaPlatoonLaneChangeParallelEnv,
    obs: Dict[str, Any],
    policy: str,
    rng: np.random.Generator,
    algo: Optional[Any] = None,
) -> Dict[str, int]:
    actions: Dict[str, int] = {}
    for agent in obs:
        if algo is not None:
            try:
                action = algo.compute_single_action(obs[agent], policy_id="shared_policy", explore=False)
            except TypeError:
                action = algo.compute_single_action(obs[agent], explore=False)
            if isinstance(action, tuple):
                action = action[0]
            actions[agent] = int(np.asarray(action).item())
        elif policy == "follow":
            actions[agent] = 0
        elif policy == "random":
            actions[agent] = int(rng.integers(0, env.action_space(agent).n))
        elif policy == "left_once":
            actions[agent] = 1 if env.step_count == 0 else 0
        else:
            raise ValueError("unknown policy: {}".format(policy))
    return actions


def _load_rllib_checkpoint(checkpoint_path: str):
    from ray.rllib.models import ModelCatalog
    from ray.rllib.policy.policy import Policy

    from centralized_critic_model import PlatoonCentralizedCriticModel

    ckpt = os.path.abspath(checkpoint_path)
    policy_ckpt = os.path.join(ckpt, "policies", "shared_policy")
    if os.path.isdir(policy_ckpt):
        ckpt = policy_ckpt

    ModelCatalog.register_custom_model("platoon_centralized_critic", PlatoonCentralizedCriticModel)
    return Policy.from_checkpoint(ckpt)


def _episode_ttc_and_gap(env: CarlaPlatoonLaneChangeParallelEnv, agent: str) -> Dict[str, Optional[float]]:
    try:
        ego = env._vehicle(agent)
        pred = env._predecessor(agent)
        gap_m = float(env._dist(ego, pred))
        ego_speed_ms = float(env._speed_kmh(ego)) / 3.6
        pred_speed_ms = float(env._speed_kmh(pred)) / 3.6
    except Exception:
        return {"gap_m": None, "ttc_s": None}

    closing_speed = ego_speed_ms - pred_speed_ms
    ttc_s: Optional[float]
    if closing_speed > 0.05:
        ttc_s = gap_m / max(0.05, closing_speed)
    else:
        ttc_s = None
    return {"gap_m": gap_m, "ttc_s": ttc_s}


def _sample_state_metrics(env: CarlaPlatoonLaneChangeParallelEnv, agents: Iterable[str]) -> Dict[str, Any]:
    min_gap_values: List[Optional[float]] = []
    min_ttc_values: List[Optional[float]] = []
    lane_violation_agents = 0

    for agent in agents:
        gap_ttc = _episode_ttc_and_gap(env, agent)
        min_gap_values.append(gap_ttc["gap_m"])
        min_ttc_values.append(gap_ttc["ttc_s"])

        try:
            lane_pos = float(env._lane_position(env._vehicle(agent)))
            if abs(lane_pos) > float(env.LANE_BOUNDARY_DANGER):
                lane_violation_agents += 1
        except Exception:
            pass

    return {
        "min_gap_m": _safe_min(min_gap_values),
        "min_ttc_s": _safe_min(min_ttc_values),
        "lane_violation_agents": lane_violation_agents,
    }


def _termination_from_env(env: CarlaPlatoonLaneChangeParallelEnv, truncated: bool) -> str:
    if any(env._collision_flags.values()):
        return "collision"
    if any(getattr(env, "_lane_edge_flags", {}).values()):
        return "lane_edge_collision"
    if any(env._fell_off_flags.values()):
        return "fell_off"
    if env._platoon_success():
        return "success"
    if truncated:
        return "max_steps"
    return "unknown"


def run_episode(
    env: CarlaPlatoonLaneChangeParallelEnv,
    seed: int,
    episode_idx: int,
    policy: str,
    algo: Optional[Any] = None,
    save_follower_trajectory: bool = False,
    trajectory_agent: str = "follower_1",
    trajectory_max_points: int = 1200,
) -> Dict[str, Any]:
    random.seed(seed + episode_idx)
    rng = np.random.default_rng(seed + episode_idx)

    obs, _ = env.reset(seed=seed)
    episode_agents = list(env.possible_agents)
    active_obs = obs

    returns = {agent: 0.0 for agent in episode_agents}
    steps = 0
    truncated = False

    invalid_lane_change_count = 0
    lane_violation_count = 0
    lane_violation_during_follow_count = 0
    lane_violation_during_overtake_count = 0
    lane_violation_during_return_count = 0
    simultaneous_overtake_conflict_count = 0
    simultaneous_overtake_rejected_count = 0
    coordination_penalty_count = 0
    team_throughput_count = 0
    platoon_lost_count = 0
    platoon_lost_during_follow_count = 0
    platoon_lost_during_overtake_count = 0
    platoon_lost_during_return_count = 0
    rl_rule_lane_change_assist_count = 0
    phase_counts: Dict[str, int] = {"follow": 0, "overtake": 0, "return": 0}
    distance_to_predecessor_values: List[float] = []
    speed_error_to_predecessor_values: List[float] = []
    same_lane_values: List[float] = []
    lane_offset_values: List[float] = []
    action_counts = {
        agent: {"follow": 0, "left": 0, "right": 0}
        for agent in episode_agents
    }
    policy_action_counts = {
        agent: {"follow": 0, "left": 0, "right": 0}
        for agent in episode_agents
    }
    follower_trajectory: List[Dict[str, float]] = []

    def _record_traj_point(step_value: int) -> None:
        if not save_follower_trajectory:
            return
        if len(follower_trajectory) >= int(max(1, trajectory_max_points)):
            return
        try:
            veh = env._vehicle(trajectory_agent)
            loc = veh.get_location()
            wp = env._waypoint(loc)
            lane_id = float(getattr(wp, "lane_id", np.nan)) if wp else float("nan")
            follower_trajectory.append(
                {
                    "step": float(step_value),
                    "x": float(loc.x),
                    "y": float(loc.y),
                    "lane_id": lane_id,
                }
            )
        except Exception:
            pass

    _record_traj_point(0)

    first_pass_step: Dict[str, Optional[int]] = {agent: None for agent in episode_agents}
    first_return_step: Dict[str, Optional[int]] = {agent: None for agent in episode_agents}
    min_gap_m: Optional[float] = None
    min_ttc_s: Optional[float] = None

    while active_obs:
        actions = _choose_actions(env, active_obs, policy, rng, algo=algo)
        for agent, action in actions.items():
            if agent not in policy_action_counts:
                policy_action_counts[agent] = {"follow": 0, "left": 0, "right": 0}
            if int(action) == 0:
                policy_action_counts[agent]["follow"] += 1
            elif int(action) == 1:
                policy_action_counts[agent]["left"] += 1
            elif int(action) == 2:
                policy_action_counts[agent]["right"] += 1
        active_obs, rewards, terminations, truncations, infos = env.step(actions)
        steps += 1
        _record_traj_point(steps)

        for agent, reward in rewards.items():
            returns[agent] = returns.get(agent, 0.0) + float(reward)

        step_has_conflict = False
        step_has_coord_penalty = False

        for agent, info in infos.items():
            if not isinstance(info, dict):
                continue
            if info.get("invalid_lane_change"):
                invalid_lane_change_count += 1
            if info.get("bad_lane_position"):
                lane_violation_count += 1
            if info.get("coord_conflicting_lane_change"):
                step_has_conflict = True
            if info.get("simultaneous_overtake_rejected") or info.get("coord_conflict_rejected"):
                simultaneous_overtake_rejected_count += 1
            if info.get("coord_blocks_return"):
                step_has_coord_penalty = True
            if float(info.get("r_team_coordination", 0.0) or 0.0) < 0.0:
                step_has_coord_penalty = True
            if info.get("team_throughput"):
                team_throughput_count += 1
            if info.get("platoon_lost"):
                platoon_lost_count += 1
            if info.get("platoon_lost_during_follow"):
                platoon_lost_during_follow_count += 1
            if info.get("platoon_lost_during_overtake"):
                platoon_lost_during_overtake_count += 1
            if info.get("platoon_lost_during_return"):
                platoon_lost_during_return_count += 1
            if info.get("lane_violation_during_follow"):
                lane_violation_during_follow_count += 1
            if info.get("lane_violation_during_overtake"):
                lane_violation_during_overtake_count += 1
            if info.get("lane_violation_during_return"):
                lane_violation_during_return_count += 1
            _phase = info.get("maneuver_phase")
            if _phase in phase_counts:
                phase_counts[_phase] += 1
            if info.get("rl_rule_lane_change_assist"):
                rl_rule_lane_change_assist_count += 1
            if info.get("distance_to_predecessor") is not None:
                distance_to_predecessor_values.append(float(info["distance_to_predecessor"]))
            if info.get("speed_error_to_predecessor") is not None:
                speed_error_to_predecessor_values.append(float(info["speed_error_to_predecessor"]))
            if info.get("same_lane") is not None:
                same_lane_values.append(1.0 if info["same_lane"] else 0.0)
            if info.get("lane_offset") is not None:
                lane_offset_values.append(float(info["lane_offset"]))
            if info.get("passed_predecessor") and first_pass_step.get(agent) is None:
                first_pass_step[agent] = steps
            if info.get("returned_to_lane") and first_return_step.get(agent) is None:
                first_return_step[agent] = steps
            effective_action = info.get("effective_action")
            if effective_action is not None:
                if agent not in action_counts:
                    action_counts[agent] = {"follow": 0, "left": 0, "right": 0}
                if int(effective_action) == 0:
                    action_counts[agent]["follow"] += 1
                elif int(effective_action) == 1:
                    action_counts[agent]["left"] += 1
                elif int(effective_action) == 2:
                    action_counts[agent]["right"] += 1

        if step_has_conflict:
            simultaneous_overtake_conflict_count += 1
        if step_has_coord_penalty:
            coordination_penalty_count += 1

        for agent in episode_agents:
            st = env._follower_state.get(agent)
            if st is None:
                continue
            if st.passed_predecessor and first_pass_step.get(agent) is None:
                first_pass_step[agent] = steps
            if st.returned_to_lane and first_return_step.get(agent) is None:
                first_return_step[agent] = steps

        sampled = _sample_state_metrics(env, episode_agents)
        if not np.isnan(sampled["min_gap_m"]):
            min_gap_m = sampled["min_gap_m"] if min_gap_m is None else min(min_gap_m, sampled["min_gap_m"])
        if not np.isnan(sampled["min_ttc_s"]):
            min_ttc_s = sampled["min_ttc_s"] if min_ttc_s is None else min(min_ttc_s, sampled["min_ttc_s"])
        lane_violation_count += int(sampled["lane_violation_agents"])

        truncated = bool(any(truncations.values()))
        if any(terminations.values()) or truncated:
            break

    dt_s = float(env.FIXED_DELTA_SECONDS) * float(env.action_repeat)
    termination = _termination_from_env(env, truncated)
    success = termination == "success"
    collision = termination == "collision"

    pass_times = [
        None if step is None else float(step) * dt_s for step in first_pass_step.values()
    ]
    return_times = [
        None if step is None else float(step) * dt_s for step in first_return_step.values()
    ]
    total_actions = sum(sum(counts.values()) for counts in action_counts.values())
    aggregate_action_counts = {
        name: int(sum(counts.get(name, 0) for counts in action_counts.values()))
        for name in ("follow", "left", "right")
    }
    policy_total_actions = sum(sum(counts.values()) for counts in policy_action_counts.values())
    aggregate_policy_action_counts = {
        name: int(sum(counts.get(name, 0) for counts in policy_action_counts.values()))
        for name in ("follow", "left", "right")
    }

    return {
        "seed": seed,
        "episode": episode_idx,
        "termination": termination,
        "success": success,
        "collision": collision,
        "steps": steps,
        "duration_s": float(steps) * dt_s,
        "returns": returns,
        "mean_agent_return": float(np.mean(list(returns.values()))) if returns else 0.0,
        "team_return_sum": float(np.sum(list(returns.values()))) if returns else 0.0,
        "time_to_pass_leader_s": _safe_mean(pass_times),
        "time_to_return_to_lane_s": _safe_mean(return_times),
        "invalid_lane_change_count": invalid_lane_change_count,
        "invalid_lane_change_rate": invalid_lane_change_count / float(max(1, steps * len(episode_agents))),
        "min_gap_m": min_gap_m,
        "min_ttc_s": min_ttc_s,
        "lane_violation_count": lane_violation_count,
        "lane_violation_rate": lane_violation_count / float(max(1, steps * len(episode_agents))),
        "lane_violation_during_follow_count": lane_violation_during_follow_count,
        "lane_violation_during_overtake_count": lane_violation_during_overtake_count,
        "lane_violation_during_return_count": lane_violation_during_return_count,
        "simultaneous_overtake_conflict_count": simultaneous_overtake_conflict_count,
        "simultaneous_overtake_rejected_count": simultaneous_overtake_rejected_count,
        "coordination_penalty_count": coordination_penalty_count,
        "team_throughput_count": team_throughput_count,
        "platoon_lost_count": platoon_lost_count,
        "platoon_lost_during_follow_count": platoon_lost_during_follow_count,
        "platoon_lost_during_overtake_count": platoon_lost_during_overtake_count,
        "platoon_lost_during_return_count": platoon_lost_during_return_count,
        "rl_rule_lane_change_assist_count": rl_rule_lane_change_assist_count,
        "phase_counts": phase_counts,
        "mean_distance_to_predecessor": _safe_mean(distance_to_predecessor_values),
        "mean_abs_speed_error_to_predecessor": _safe_mean(abs(v) for v in speed_error_to_predecessor_values),
        "same_lane_rate": _safe_mean(same_lane_values),
        "mean_abs_lane_offset": _safe_mean(abs(v) for v in lane_offset_values),
        "action_counts": action_counts,
        "aggregate_action_counts": aggregate_action_counts,
        "action_rates": {
            name: (float(count) / float(total_actions)) if total_actions else 0.0
            for name, count in aggregate_action_counts.items()
        },
        "policy_action_counts": policy_action_counts,
        "aggregate_policy_action_counts": aggregate_policy_action_counts,
        "policy_action_rates": {
            name: (float(count) / float(policy_total_actions)) if policy_total_actions else 0.0
            for name, count in aggregate_policy_action_counts.items()
        },
        "first_pass_step": first_pass_step,
        "first_return_step": first_return_step,
        "follower_trajectory": follower_trajectory,
    }


def summarize(episodes: List[Dict[str, Any]], config: Dict[str, Any]) -> Dict[str, Any]:
    n = max(1, len(episodes))
    successes = sum(1 for ep in episodes if ep.get("success"))
    collisions = sum(1 for ep in episodes if ep.get("collision"))
    total_action_counts = {
        name: int(
            sum(
                int((ep.get("aggregate_action_counts") or {}).get(name, 0))
                for ep in episodes
            )
        )
        for name in ("follow", "left", "right")
    }
    total_actions = sum(total_action_counts.values())

    return {
        "timestamp": datetime.now().isoformat(),
        "config": config,
        "episodes": len(episodes),
        "success_rate": successes / float(n),
        "collision_rate": collisions / float(n),
        "average_reward": _safe_mean(ep.get("mean_agent_return") for ep in episodes),
        "mean_team_return_sum": _safe_mean(ep.get("team_return_sum") for ep in episodes),
        "mean_steps": _safe_mean(ep.get("steps") for ep in episodes),
        "mean_duration_s": _safe_mean(ep.get("duration_s") for ep in episodes),
        "mean_time_to_pass_leader_s": _safe_mean(ep.get("time_to_pass_leader_s") for ep in episodes),
        "mean_time_to_return_to_lane_s": _safe_mean(ep.get("time_to_return_to_lane_s") for ep in episodes),
        "mean_invalid_lane_change_rate": _safe_mean(ep.get("invalid_lane_change_rate") for ep in episodes),
        "min_ttc_s": _safe_min(ep.get("min_ttc_s") for ep in episodes),
        "mean_min_ttc_s": _safe_mean(ep.get("min_ttc_s") for ep in episodes),
        "mean_min_gap_m": _safe_mean(ep.get("min_gap_m") for ep in episodes),
        "mean_lane_violation_rate": _safe_mean(ep.get("lane_violation_rate") for ep in episodes),
        "lane_violation_count": int(sum(int(ep.get("lane_violation_count", 0)) for ep in episodes)),
        "lane_violation_during_follow_count": int(
            sum(int(ep.get("lane_violation_during_follow_count", 0)) for ep in episodes)
        ),
        "lane_violation_during_overtake_count": int(
            sum(int(ep.get("lane_violation_during_overtake_count", 0)) for ep in episodes)
        ),
        "lane_violation_during_return_count": int(
            sum(int(ep.get("lane_violation_during_return_count", 0)) for ep in episodes)
        ),
        "simultaneous_overtake_conflict_count": int(
            sum(int(ep.get("simultaneous_overtake_conflict_count", 0)) for ep in episodes)
        ),
        "simultaneous_overtake_rejected_count": int(
            sum(int(ep.get("simultaneous_overtake_rejected_count", 0)) for ep in episodes)
        ),
        "coordination_penalty_count": int(
            sum(int(ep.get("coordination_penalty_count", 0)) for ep in episodes)
        ),
        "platoon_lost_count": int(sum(int(ep.get("platoon_lost_count", 0)) for ep in episodes)),
        "platoon_lost_during_follow_count": int(
            sum(int(ep.get("platoon_lost_during_follow_count", 0)) for ep in episodes)
        ),
        "platoon_lost_during_overtake_count": int(
            sum(int(ep.get("platoon_lost_during_overtake_count", 0)) for ep in episodes)
        ),
        "platoon_lost_during_return_count": int(
            sum(int(ep.get("platoon_lost_during_return_count", 0)) for ep in episodes)
        ),
        "phase_counts": {
            phase: int(sum(int((ep.get("phase_counts") or {}).get(phase, 0)) for ep in episodes))
            for phase in ("follow", "overtake", "return")
        },
        "rl_rule_lane_change_assist_count": int(
            sum(int(ep.get("rl_rule_lane_change_assist_count", 0)) for ep in episodes)
        ),
        "mean_distance_to_predecessor": _safe_mean(ep.get("mean_distance_to_predecessor") for ep in episodes),
        "mean_abs_speed_error_to_predecessor": _safe_mean(
            ep.get("mean_abs_speed_error_to_predecessor") for ep in episodes
        ),
        "mean_same_lane_rate": _safe_mean(ep.get("same_lane_rate") for ep in episodes),
        "mean_abs_lane_offset": _safe_mean(ep.get("mean_abs_lane_offset") for ep in episodes),
        "action_counts": total_action_counts,
        "action_rates": {
            name: (float(count) / float(total_actions)) if total_actions else 0.0
            for name, count in total_action_counts.items()
        },
        "termination_counts": {
            name: sum(1 for ep in episodes if ep.get("termination") == name)
            for name in sorted(set(str(ep.get("termination")) for ep in episodes))
        },
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Fixed evaluation suite for CARLA platoon MARL env")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=2000)
    p.add_argument("--spawn-index", type=int, default=39)
    p.add_argument("--spawn-indices", default=None)
    p.add_argument("--target-speed", type=float, default=20.0)
    p.add_argument("--max-steps", type=int, default=600)
    p.add_argument("--num-followers", type=int, default=2, choices=[1, 2])
    p.add_argument("--follower-control", choices=["rl", "rule_based"], default="rl")
    p.add_argument("--policy", choices=["follow", "random", "left_once"], default="follow")
    p.add_argument("--checkpoint", default=None, help="Optional RLlib Algorithm checkpoint_final path")
    p.add_argument("--seeds", type=_parse_seeds, default=[0, 1, 2, 3, 4])
    p.add_argument("--episodes-per-seed", type=int, default=1)
    p.add_argument("--platoon-fps", type=int, default=20)
    p.add_argument("--allow-oncoming-overtake", action="store_true")
    p.add_argument("--leader-failure-time", type=float, default=0.0)
    p.add_argument("--leader-failure-type", default="sudden_brake_hard")
    p.add_argument("--leader-failure-duration", type=float, default=0.0)
    p.add_argument("--leader-stop-curriculum", action="store_true")
    p.add_argument("--leader-stop-step", type=int, default=None)
    p.add_argument("--no-leader-stop-random", action="store_true")
    p.add_argument("--no-rl-rule-lane-change-assist", action="store_true")
    p.add_argument("--rl-rule-stopped-steps", type=int, default=50)
    p.add_argument("--no-progress", action="store_true")
    p.add_argument("--save-follower-trajectory", action="store_true")
    p.add_argument("--trajectory-agent", choices=["follower_1", "follower_2"], default="follower_1")
    p.add_argument("--trajectory-max-points", type=int, default=1200)
    p.add_argument("--out-json", default=None)
    args = p.parse_args()

    if args.checkpoint and args.follower_control != "rl":
        raise ValueError("--checkpoint requires --follower-control rl")

    if args.checkpoint:
        policy = "checkpoint"
    elif args.follower_control == "rule_based":
        policy = "follow"
    else:
        policy = args.policy

    config = {
        "host": args.host,
        "port": args.port,
        "spawn_index": args.spawn_index,
        "spawn_indices": args.spawn_indices,
        "target_speed": args.target_speed,
        "max_steps": args.max_steps,
        "num_followers": args.num_followers,
        "follower_control": args.follower_control,
        "policy": policy,
        "checkpoint": args.checkpoint,
        "seeds": args.seeds,
        "episodes_per_seed": args.episodes_per_seed,
        "platoon_fps": args.platoon_fps,
        "allow_oncoming_overtake": args.allow_oncoming_overtake,
        "leader_failure_time": args.leader_failure_time,
        "leader_failure_type": args.leader_failure_type,
        "leader_failure_duration": args.leader_failure_duration,
        "leader_stop_curriculum": args.leader_stop_curriculum,
        "leader_stop_step": args.leader_stop_step,
        "leader_stop_random_timing": not args.no_leader_stop_random,
        "rl_rule_lane_change_assist": not args.no_rl_rule_lane_change_assist,
        "rl_rule_stopped_steps": args.rl_rule_stopped_steps,
        "save_follower_trajectory": args.save_follower_trajectory,
        "trajectory_agent": args.trajectory_agent,
        "trajectory_max_points": args.trajectory_max_points,
    }

    env = CarlaPlatoonLaneChangeParallelEnv(
        host=args.host,
        port=args.port,
        spawn_index=args.spawn_index,
        spawn_indices=args.spawn_indices,
        target_speed=args.target_speed,
        max_episode_steps=args.max_steps,
        num_followers=args.num_followers,
        follower_control=args.follower_control,
        platoon_fps=args.platoon_fps,
        allow_oncoming_overtake=args.allow_oncoming_overtake,
        leader_failure_time_s=args.leader_failure_time,
        leader_failure_type=args.leader_failure_type,
        leader_failure_duration_s=args.leader_failure_duration,
        leader_should_stop=args.leader_stop_curriculum,
        leader_stop_random_timing=not args.no_leader_stop_random,
        leader_stop_step=args.leader_stop_step,
        rl_rule_lane_change_assist=not args.no_rl_rule_lane_change_assist,
        rl_rule_stopped_steps=args.rl_rule_stopped_steps,
    )

    rows: List[Dict[str, Any]] = []
    total = len(args.seeds) * max(1, args.episodes_per_seed)
    done = 0
    algo = None

    try:
        if args.checkpoint:
            algo = _load_rllib_checkpoint(args.checkpoint)
        for seed in args.seeds:
            for ep_idx in range(args.episodes_per_seed):
                row = run_episode(
                    env,
                    int(seed),
                    int(ep_idx),
                    policy,
                    algo=algo,
                    save_follower_trajectory=args.save_follower_trajectory,
                    trajectory_agent=args.trajectory_agent,
                    trajectory_max_points=args.trajectory_max_points,
                )
                rows.append(row)
                done += 1
                if not args.no_progress:
                    _print_progress(
                        done,
                        total,
                        sum(1 for ep in rows if ep.get("success")),
                        sum(1 for ep in rows if ep.get("collision")),
                    )
    finally:
        if algo is not None:
            stop = getattr(algo, "stop", None)
            if callable(stop):
                try:
                    stop()
                except Exception:
                    pass
        env.close()

    summary = summarize(rows, config)
    payload = {"summary": summary, "episodes": rows}

    print(json.dumps(summary, indent=2, allow_nan=True))

    out_json = args.out_json
    if out_json is None:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_dir = os.path.join(project_dir, "eval_platoon_marl_logs")
        out_json = os.path.join(out_dir, "eval_{}.json".format(ts))

    out_dir = os.path.dirname(os.path.abspath(out_json))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, allow_nan=True)
    print("Wrote {}".format(out_json))


if __name__ == "__main__":
    main()
