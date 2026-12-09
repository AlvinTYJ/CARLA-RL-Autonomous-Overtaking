#!/usr/bin/env python
"""
Train two RL followers (shared policy) on CARLA platoon lane-change using Ray RLlib + PettingZoo.

Recommended for CARLA 0.9.15 + Python 3.7 (same interpreter as the shipped CARLA egg):

    py -3.7 -m pip install "ray[rllib]==2.7.1" pettingzoo gymnasium numpy torch
    py -3.7 train_platoon_multi_rllib.py --timesteps 50000 --port 2000

After training, learning-curve PNGs are written to rllib_platoon_logs/run_*/learning_curves/
(requires matplotlib). Regenerate anytime:

    py -3.7 plot_platoon_learning_curves.py --run-dir run_YYYYMMDD_HHMMSS

Ray 2.7.x is the last line that supports Python 3.7. Newer Ray needs Python 3.8+.

This script uses legacy RLlib APIs compatible with Ray 2.7 (.rollouts, .build) and falls
back to newer APIs (.env_runners, .build_algo) if you run with a newer Ray build.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import threading
import time
import warnings
from datetime import datetime

# Ray uses RayDeprecationWarning; RLlib logs some deprecations via logger.warning
# (e.g. DirectStepOptimizer in ray.rllib.utils.deprecation), not warnings.warn.
os.environ.setdefault("PYTHONWARNINGS", "ignore::DeprecationWarning")
os.environ.setdefault("RAY_DEDUP_LOGS", "1")
warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

script_dir = os.path.dirname(os.path.abspath(__file__))
project_dir = os.path.dirname(script_dir)


# -----------------------------------------------------------------------------
# Logging / warning controls
# -----------------------------------------------------------------------------
# Keep terminal output focused on training progress and actionable errors.
def _suppress_ray_rllib_logging_noise():
    """
    Ray's first import calls generate_logging_config() / dictConfig and resets logger
    levels, so any logging setup before `import ray` is ineffective. Re-apply after ray.
    """
    logging.getLogger("ray").setLevel(logging.ERROR)
    logging.getLogger("ray.rllib").setLevel(logging.ERROR)
    logging.getLogger("ray.tune").setLevel(logging.ERROR)
    logging.getLogger("ray.rllib.utils.deprecation").setLevel(logging.ERROR)
    logging.getLogger("ray.rllib.algorithms.algorithm_config").setLevel(logging.ERROR)


sys.path.insert(0, script_dir)


# -----------------------------------------------------------------------------
# Console progress utilities
# -----------------------------------------------------------------------------
# Render lightweight progress while algo.train() blocks on sampling/training.
def _print_progress(total: int, goal: int, reward_mean):
    goal = max(1, int(goal))
    done = max(0, min(int(total), goal))
    ratio = done / float(goal)
    width = 32
    fill = int(ratio * width)
    bar = "#" * fill + "-" * (width - fill)
    if reward_mean is None:
        reward_text = "n/a"
    else:
        reward_text = "{:.4f}".format(float(reward_mean))
    msg = "\r[{}] {}/{} ({:5.1f}%) reward_mean={}".format(
        bar, done, goal, ratio * 100, reward_text
    )
    print(msg, end="", flush=True)


def _train_with_heartbeat(algo, total: int, goal: int):
    result_box = {}
    error_box = {}
    done = threading.Event()

    def _runner():
        try:
            result_box["value"] = algo.train()
        except Exception as e:
            error_box["value"] = e
        finally:
            done.set()

    t = threading.Thread(target=_runner, daemon=True)
    t.start()

    spinner = "|/-\\"
    spin_idx = 0
    start = time.time()
    while not done.wait(0.5):
        elapsed = time.time() - start
        phase = spinner[spin_idx % len(spinner)]
        spin_idx += 1
        goal_safe = max(1, int(goal))
        done_steps = max(0, min(int(total), goal_safe))
        ratio = done_steps / float(goal_safe)
        width = 32
        fill = int(ratio * width)
        bar = "#" * fill + "-" * (width - fill)
        msg = "\r[{}] {}/{} ({:5.1f}%) waiting {} {:5.1f}s".format(
            bar, done_steps, goal_safe, ratio * 100, phase, elapsed
        )
        print(msg, end="", flush=True)

    if "value" in error_box:
        raise error_box["value"]
    return result_box["value"]


# -----------------------------------------------------------------------------
# RLlib version-compatibility helpers
# -----------------------------------------------------------------------------
# These wrappers support Ray 2.7 legacy APIs and newer fallbacks.
def _apply_rollout_settings(cfg, num_workers):
    """Ray 2.7: .rollouts(...). Ray 2.8+: .env_runners(...)."""
    try:
        return cfg.rollouts(
            num_rollout_workers=num_workers,
            rollout_fragment_length="auto",
        )
    except (AttributeError, TypeError, ValueError):
        pass
    try:
        return cfg.env_runners(
            num_env_runners=num_workers,
            rollout_fragment_length="auto",
        )
    except (AttributeError, TypeError, ValueError):
        return cfg


def _maybe_fault_tolerance(cfg):
    try:
        return cfg.fault_tolerance(restart_failed_sub_environments=True)
    except (AttributeError, TypeError, ValueError):
        return cfg


def _build_algorithm(config):
    """Ray 2.7: .build(). Newer: .build_algo()."""
    build_algo = getattr(config, "build_algo", None)
    if callable(build_algo):
        try:
            return build_algo()
        except Exception:
            pass
    return config.build()


# -----------------------------------------------------------------------------
# Result parsing helpers
# -----------------------------------------------------------------------------
# Normalize metric keys across RLlib versions into common values we log/plot.
def _timesteps_from_result(result):
    if not isinstance(result, dict):
        return None
    for key in (
        "timesteps_total",
        "num_env_steps_sampled_lifetime",
        "num_steps_sampled",
    ):
        if key in result and result[key] is not None:
            return result[key]
    return None


def _reward_mean_from_result(result):
    if not isinstance(result, dict):
        return None
    er = result.get("env_runners")
    if isinstance(er, dict):
        m = er.get("episode_return_mean")
        if m is not None:
            return m
    return result.get("episode_reward_mean")


# -----------------------------------------------------------------------------
# CLI arguments
# -----------------------------------------------------------------------------
# Training/runtime knobs exposed to launch experiments and logging behavior.
def _parse_args():
    p = argparse.ArgumentParser(description="RLlib PPO (shared policy) for CARLA platoon lane-change")
    p.add_argument("--host", type=str, default="127.0.0.1")
    p.add_argument("--port", type=int, default=2000)
    p.add_argument("--spawn-index", type=int, default=39)
    p.add_argument(
        "--num-followers",
        type=int,
        default=2,
        choices=[1, 2],
        help="Platoon size: 1 = leader + follower_1; 2 = leader + two followers (default).",
    )
    p.add_argument(
        "--follower-control",
        type=str,
        default="rl",
        choices=["rl", "rule_based"],
        help="rl: RL low-level actions; rule_based: PlatoonLeader/PlatoonFollower each tick.",
    )
    p.add_argument(
        "--spawn-indices",
        type=str,
        default=None,
        help='Comma-separated spawn indices: leader first, then followers. E.g. "39,37" for 2 cars.',
    )
    p.add_argument("--platoon-fps", type=int, default=20, help="Passed to PlatoonConfig for rule_based mode.")
    p.add_argument(
        "--allow-oncoming-overtake",
        action="store_true",
        help="PlatoonConfig.allow_oncoming_overtake for rule_based followers.",
    )
    p.add_argument(
        "--leader-failure-time",
        type=float,
        default=0.0,
        help="Wall-clock seconds after reset to inject leader failure (0 = disabled).",
    )
    p.add_argument(
        "--leader-failure-type",
        type=str,
        default="sudden_brake_hard",
        help="PlatoonLeader.inject_failure type (e.g. sudden_brake_hard, brake, throttle_cut).",
    )
    p.add_argument(
        "--leader-failure-duration",
        type=float,
        default=0.0,
        help="Failure duration seconds (0 = until episode end / controller logic).",
    )
    p.add_argument(
        "--leader-stop-curriculum",
        action="store_true",
        help="Make the env use its stopped-leader curriculum so RL followers must overtake.",
    )
    p.add_argument(
        "--leader-stop-step",
        type=int,
        default=None,
        help="Fixed env step to trigger leader stop (disables random stop timing when set).",
    )
    p.add_argument(
        "--no-leader-stop-random",
        action="store_true",
        help="Disable random leader stop timing; uses --leader-stop-step if provided, else earliest stop range value.",
    )
    p.add_argument(
        "--no-rl-rule-lane-change-assist",
        action="store_true",
        help="Disable rule-based lane-change assist while --follower-control rl.",
    )
    p.add_argument(
        "--rl-rule-stopped-steps",
        type=int,
        default=50,
        help="Env steps the leader/predecessor must be stopped before RL rule lane-change assist triggers.",
    )
    p.add_argument("--target-speed", type=float, default=None)
    p.add_argument("--max-steps", type=int, default=None, help="Max env steps per episode")
    p.add_argument("--timesteps", type=int, default=50_000)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--train-batch-size", type=int, default=4000)
    p.add_argument("--num-workers", type=int, default=0, help="RLlib rollout workers (0 = local only)")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Only verify Ray/PettingZoo imports (does not connect to CARLA)",
    )
    p.add_argument(
        "--no-plots",
        action="store_true",
        help="Skip generating learning-curve PNGs after training (requires matplotlib)",
    )
    return p.parse_args()


# -----------------------------------------------------------------------------
# Main training orchestration
# -----------------------------------------------------------------------------
# Build env + model + PPO config, run training loop, persist metrics/checkpoint,
# then optionally generate learning-curve plots.
def main():
    args = _parse_args()

    try:
        import ray

        _suppress_ray_rllib_logging_noise()
        try:
            from ray.util.annotations import RayDeprecationWarning

            warnings.filterwarnings("ignore", category=RayDeprecationWarning)
        except Exception:
            pass
        from ray.rllib.algorithms.ppo import PPOConfig
        from ray.rllib.env.wrappers.pettingzoo_env import ParallelPettingZooEnv
        from ray.rllib.algorithms.callbacks import DefaultCallbacks
        from ray.rllib.models import ModelCatalog
        from ray.tune.registry import register_env
    except ImportError as e:
        print("Missing dependency:", e)
        print('For Python 3.7: py -3.7 -m pip install "ray[rllib]==2.7.1" pettingzoo gymnasium numpy torch')
        sys.exit(1)

    try:
        from ray.rllib.policy.policy import PolicySpec
    except ImportError:
        from ray.rllib.policy import PolicySpec

    from centralized_critic_model import PlatoonCentralizedCriticModel
    from platoon_lane_change_parallel_env import CarlaPlatoonLaneChangeParallelEnv

    class PlatoonMetricsCallbacks(DefaultCallbacks):
        """Aggregate safety/coordination info flags into RLlib custom_metrics."""

        @staticmethod
        def _info_values(infos):
            if isinstance(infos, dict):
                for value in infos.values():
                    if isinstance(value, dict):
                        yield value
                return
            if isinstance(infos, (list, tuple)):
                for value in infos:
                    if isinstance(value, dict):
                        yield value

        def on_episode_start(self, *, episode, **kwargs):
            episode.user_data["coord_conflicting_lane_change_count"] = 0
            episode.user_data["coord_conflict_rejected_count"] = 0
            episode.user_data["simultaneous_overtake_rejected_count"] = 0
            episode.user_data["coordination_penalty_count"] = 0
            episode.user_data["platoon_lost_count"] = 0
            episode.user_data["rl_rule_lane_change_assist_count"] = 0
            episode.user_data["distance_to_predecessor_values"] = []
            episode.user_data["abs_speed_error_to_predecessor_values"] = []
            episode.user_data["same_lane_values"] = []
            episode.user_data["abs_lane_offset_values"] = []

        def on_episode_step(self, *, episode, **kwargs):
            infos = getattr(episode, "_last_infos", None)
            if infos is None:
                try:
                    infos = episode.last_info_for()
                except Exception:
                    infos = None

            saw_coord_penalty = False
            for info in self._info_values(infos):
                if info.get("coord_conflicting_lane_change"):
                    episode.user_data["coord_conflicting_lane_change_count"] += 1
                if info.get("coord_conflict_rejected"):
                    episode.user_data["coord_conflict_rejected_count"] += 1
                if info.get("simultaneous_overtake_rejected"):
                    episode.user_data["simultaneous_overtake_rejected_count"] += 1
                if info.get("coord_blocks_return"):
                    saw_coord_penalty = True
                if float(info.get("r_team_coordination", 0.0) or 0.0) < 0.0:
                    saw_coord_penalty = True
                if info.get("platoon_lost"):
                    episode.user_data["platoon_lost_count"] += 1
                if info.get("rl_rule_lane_change_assist"):
                    episode.user_data["rl_rule_lane_change_assist_count"] = (
                        episode.user_data.get("rl_rule_lane_change_assist_count", 0) + 1
                    )
                if info.get("distance_to_predecessor") is not None:
                    episode.user_data["distance_to_predecessor_values"].append(
                        float(info["distance_to_predecessor"])
                    )
                if info.get("speed_error_to_predecessor") is not None:
                    episode.user_data["abs_speed_error_to_predecessor_values"].append(
                        abs(float(info["speed_error_to_predecessor"]))
                    )
                if info.get("same_lane") is not None:
                    episode.user_data["same_lane_values"].append(1.0 if info["same_lane"] else 0.0)
                if info.get("lane_offset") is not None:
                    episode.user_data["abs_lane_offset_values"].append(abs(float(info["lane_offset"])))
            if saw_coord_penalty:
                episode.user_data["coordination_penalty_count"] += 1

        def on_episode_end(self, *, episode, **kwargs):
            for key, value in episode.user_data.items():
                if key.endswith("_count"):
                    episode.custom_metrics[key] = float(value)
            list_metrics = {
                "distance_to_predecessor_mean": "distance_to_predecessor_values",
                "abs_speed_error_to_predecessor_mean": "abs_speed_error_to_predecessor_values",
                "same_lane_rate": "same_lane_values",
                "abs_lane_offset_mean": "abs_lane_offset_values",
            }
            for metric_name, key in list_metrics.items():
                values = episode.user_data.get(key) or []
                if values:
                    episode.custom_metrics[metric_name] = float(sum(values) / len(values))

    # Env factory used by RLlib workers (or local worker when num_workers=0).
    def env_creator(config):
        cfg = {
            "host": args.host,
            "port": int(args.port),
            "spawn_index": int(args.spawn_index),
            "num_followers": int(args.num_followers),
            "follower_control": str(args.follower_control),
            "platoon_fps": int(args.platoon_fps),
            "allow_oncoming_overtake": bool(args.allow_oncoming_overtake),
            "leader_failure_time_s": float(args.leader_failure_time),
            "leader_failure_type": str(args.leader_failure_type),
            "leader_failure_duration_s": float(args.leader_failure_duration),
            "leader_should_stop": bool(args.leader_stop_curriculum),
            "leader_stop_random_timing": not bool(args.no_leader_stop_random),
            "leader_stop_step": int(args.leader_stop_step) if args.leader_stop_step is not None else None,
            "rl_rule_lane_change_assist": not bool(args.no_rl_rule_lane_change_assist),
            "rl_rule_stopped_steps": int(args.rl_rule_stopped_steps),
        }
        if args.spawn_indices:
            cfg["spawn_indices"] = args.spawn_indices
        if args.target_speed is not None:
            cfg["target_speed"] = float(args.target_speed)
        if args.max_steps is not None:
            cfg["max_episode_steps"] = int(args.max_steps)
        if isinstance(config, dict):
            cfg.update({k: v for k, v in config.items() if v is not None})
        if args.seed is not None:
            cfg["seed"] = int(args.seed)
        return ParallelPettingZooEnv(CarlaPlatoonLaneChangeParallelEnv(**cfg))

    register_env("carla_platoon_lane_change", env_creator)
    ModelCatalog.register_custom_model("platoon_centralized_critic", PlatoonCentralizedCriticModel)

    env_cfg = {}
    if args.dry_run:
        print("Dry run: Ray + platoon env module import OK (no CARLA connection).")
        print("  Registered env id: carla_platoon_lane_change")
        print("  Python:", sys.version.split()[0])
        return

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_root = os.path.join(project_dir, "rllib_platoon_logs", "run_{}".format(ts))
    os.makedirs(log_root, exist_ok=True)

    ray.init(ignore_reinit_error=True, logging_level=logging.ERROR)

    # Disable RLModule / new learner stack *before* .environment() / .training()
    # so exploration_config is not toggled (avoids algorithm_config WARNING spam).
    config = PPOConfig()
    try:
        config = config.rl_module(_enable_rl_module_api=False)
    except Exception:
        pass
    try:
        config = config.training(_enable_learner_api=False)
    except Exception:
        pass
    try:
        config = config.api_stack(
            enable_rl_module_and_learner=False,
            enable_env_runner_and_connector_v2=False,
        )
    except Exception:
        pass

    config = config.environment(
        env="carla_platoon_lane_change",
        env_config=env_cfg,
        disable_env_checking=True,
    )
    config = config.framework("torch")
    config = config.training(
        lr=args.lr,
        gamma=args.gamma,
        train_batch_size=args.train_batch_size,
        model={
            "custom_model": "platoon_centralized_critic",
            "_disable_preprocessor_api": True,
            "vf_share_layers": False,
        },
    )

    config = _apply_rollout_settings(config, args.num_workers)

    def _policy_mapping_fn(agent_id, *args, **kwargs):
        return "shared_policy"

    config = config.multi_agent(
        policies={
            "shared_policy": PolicySpec(
                policy_class=None,
                observation_space=None,
                action_space=None,
                config={},
            ),
        },
        policy_mapping_fn=_policy_mapping_fn,
        policies_to_train=["shared_policy"],
    )
    config = _maybe_fault_tolerance(config)
    config = config.resources(num_gpus=0)
    try:
        config = config.debugging(log_level="ERROR")
    except Exception:
        pass
    try:
        config = config.callbacks(PlatoonMetricsCallbacks)
    except Exception:
        pass

    metrics_log_path = os.path.join(log_root, "metrics.jsonl")

    # Append one JSON line per training iteration for post-run analysis/plotting.
    def _save_iteration(result_dict, path):
        def _default(o):
            try:
                return float(o)
            except (TypeError, ValueError):
                return str(o)

        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(result_dict, default=_default) + "\n")

    algo = None
    try:
        algo = _build_algorithm(config)
        print("Logging under:", log_root)
        print("Metrics file :", metrics_log_path)
        print("Python       :", sys.version.split()[0])
        print(
            "Training for {} timesteps (PPO, shared policy for follower_1 & follower_2)".format(
                args.timesteps
            )
        )

        total = 0
        _print_progress(total, args.timesteps, None)
        while total < args.timesteps:
            result = _train_with_heartbeat(algo, total, args.timesteps)
            new_total = _timesteps_from_result(result)
            if new_total is not None:
                total = new_total
            rew = _reward_mean_from_result(result)
            _save_iteration(result, metrics_log_path)
            _print_progress(total, args.timesteps, rew)
        print()
    except KeyboardInterrupt:
        print("\nInterrupted by user")
    finally:
        if algo is not None:
            ckpt = os.path.join(log_root, "checkpoint_final")
            try:
                algo.save(ckpt)
                print("Checkpoint saved:", ckpt)
            except Exception as e:
                print("Could not save checkpoint:", e)
            algo.stop()
        ray.shutdown()

    if not args.dry_run and not args.no_plots and os.path.isfile(metrics_log_path):
        try:
            from plot_platoon_learning_curves import load_metrics_jsonl, plot_learning_curves

            curve_dir = os.path.join(log_root, "learning_curves")
            rows = load_metrics_jsonl(metrics_log_path)
            paths = plot_learning_curves(
                rows,
                curve_dir,
                title_prefix=os.path.basename(log_root),
            )
            print("Learning curves ({} PNGs): {}".format(len(paths), curve_dir))
        except Exception as e:
            print("Could not plot learning curves:", e)

    print("Done.")


if __name__ == "__main__":
    main()
