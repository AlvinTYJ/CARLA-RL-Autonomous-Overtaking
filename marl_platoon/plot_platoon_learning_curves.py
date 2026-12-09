#!/usr/bin/env python
"""
Plot RLlib training metrics from metrics.jsonl (written by train_platoon_multi_rllib.py).

Usage:
    py -3.7 plot_platoon_learning_curves.py --run-dir rllib_platoon_logs/run_YYYYMMDD_HHMMSS
    py -3.7 plot_platoon_learning_curves.py --metrics path/to/metrics.jsonl --out-dir path/to/out

Requires: matplotlib (pip install matplotlib)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Dict, List, Optional, Tuple


def _get_nested(d: Dict[str, Any], *path: str, default=None):
    cur = d
    for p in path:
        if not isinstance(cur, dict) or p not in cur:
            return default
        cur = cur[p]
    return cur


def _episode_reward_mean(row: Dict[str, Any]) -> Optional[float]:
    v = row.get("episode_reward_mean")
    if v is not None:
        return float(v)
    sr = row.get("sampler_results") or {}
    if isinstance(sr, dict) and sr.get("episode_reward_mean") is not None:
        return float(sr["episode_reward_mean"])
    return None


def _episode_len_mean(row: Dict[str, Any]) -> Optional[float]:
    v = row.get("episode_len_mean")
    if v is not None:
        return float(v)
    sr = row.get("sampler_results") or {}
    if isinstance(sr, dict) and sr.get("episode_len_mean") is not None:
        return float(sr["episode_len_mean"])
    return None


def _timesteps(row: Dict[str, Any]) -> Optional[float]:
    for k in (
        "timesteps_total",
        "num_env_steps_sampled",
        "num_env_steps_sampled_lifetime",
    ):
        if row.get(k) is not None:
            return float(row[k])
    return None


def _learner_stats(row: Dict[str, Any]) -> Dict[str, Any]:
    info = row.get("info") or {}
    if not isinstance(info, dict):
        return {}
    learner = info.get("learner") or {}
    if not isinstance(learner, dict):
        return {}
    # First policy id (shared_policy)
    for _pid, pdata in learner.items():
        if isinstance(pdata, dict) and "learner_stats" in pdata:
            ls = pdata.get("learner_stats")
            if isinstance(ls, dict):
                return ls
    return {}


def _policy_reward_mean(row: Dict[str, Any]) -> Optional[float]:
    pr = row.get("policy_reward_mean")
    if isinstance(pr, dict):
        for v in pr.values():
            if v is not None:
                return float(v)
    sr = row.get("sampler_results") or {}
    if isinstance(sr, dict):
        pr2 = sr.get("policy_reward_mean")
        if isinstance(pr2, dict):
            for v in pr2.values():
                if v is not None:
                    return float(v)
    return None


def load_metrics_jsonl(path: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def series_from_rows(rows: List[Dict[str, Any]]) -> Dict[str, List]:
    ts: List[float] = []
    ep_ret: List[float] = []
    ep_min: List[float] = []
    ep_max: List[float] = []
    ep_len: List[float] = []
    ep_total: List[float] = []
    pol_rm: List[float] = []
    iters: List[float] = []
    total_loss: List[float] = []
    policy_loss: List[float] = []
    vf_loss: List[float] = []
    kl: List[float] = []
    entropy: List[float] = []
    vf_ev: List[float] = []
    grad_norm: List[float] = []
    time_s: List[float] = []

    for row in rows:
        t = _timesteps(row)
        if t is None:
            continue
        ts.append(t)
        erm = _episode_reward_mean(row)
        ep_ret.append(erm if erm is not None else float("nan"))
        emin = row.get("episode_reward_min")
        emax = row.get("episode_reward_max")
        if emin is None and isinstance(row.get("sampler_results"), dict):
            emin = row["sampler_results"].get("episode_reward_min")
        if emax is None and isinstance(row.get("sampler_results"), dict):
            emax = row["sampler_results"].get("episode_reward_max")
        ep_min.append(float(emin) if emin is not None else float("nan"))
        ep_max.append(float(emax) if emax is not None else float("nan"))
        el = _episode_len_mean(row)
        ep_len.append(el if el is not None else float("nan"))
        et = row.get("episodes_total")
        ep_total.append(float(et) if et is not None else float("nan"))
        prm = _policy_reward_mean(row)
        pol_rm.append(prm if prm is not None else float("nan"))
        it = row.get("training_iteration")
        iters.append(float(it) if it is not None else float("nan"))
        ls = _learner_stats(row)
        total_loss.append(float(ls["total_loss"]) if ls.get("total_loss") is not None else float("nan"))
        policy_loss.append(float(ls["policy_loss"]) if ls.get("policy_loss") is not None else float("nan"))
        vf_loss.append(float(ls["vf_loss"]) if ls.get("vf_loss") is not None else float("nan"))
        kl.append(float(ls["kl"]) if ls.get("kl") is not None else float("nan"))
        entropy.append(float(ls["entropy"]) if ls.get("entropy") is not None else float("nan"))
        vf_ev.append(float(ls["vf_explained_var"]) if ls.get("vf_explained_var") is not None else float("nan"))
        gn = ls.get("grad_gnorm")
        grad_norm.append(float(gn) if gn is not None else float("nan"))
        tt = row.get("time_total_s")
        time_s.append(float(tt) if tt is not None else float("nan"))

    return {
        "timesteps": ts,
        "episode_reward_mean": ep_ret,
        "episode_reward_min": ep_min,
        "episode_reward_max": ep_max,
        "episode_len_mean": ep_len,
        "episodes_total": ep_total,
        "policy_reward_mean": pol_rm,
        "training_iteration": iters,
        "total_loss": total_loss,
        "policy_loss": policy_loss,
        "vf_loss": vf_loss,
        "kl": kl,
        "entropy": entropy,
        "vf_explained_var": vf_ev,
        "grad_gnorm": grad_norm,
        "time_total_s": time_s,
    }


def plot_learning_curves(
    rows: List[Dict[str, Any]],
    out_dir: str,
    title_prefix: str = "Platoon PPO",
) -> List[str]:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError as e:
        raise RuntimeError(
            "matplotlib is required for plotting. Install with: pip install matplotlib"
        ) from e

    os.makedirs(out_dir, exist_ok=True)
    s = series_from_rows(rows)
    if not s["timesteps"]:
        raise ValueError("No rows with timesteps found in metrics.")

    x = np.array(s["timesteps"], dtype=np.float64)
    saved: List[str] = []

    def _save(fig, name: str) -> str:
        path = os.path.join(out_dir, name)
        fig.tight_layout()
        fig.savefig(path, dpi=150)
        plt.close(fig)
        saved.append(path)
        return path

    # 1) Episode return
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(x, s["episode_reward_mean"], label="Mean episode return", color="C0", linewidth=1.8)
    if not all(np.isnan(s["episode_reward_min"])) and not all(np.isnan(s["episode_reward_max"])):
        ax.fill_between(
            x,
            np.array(s["episode_reward_min"], dtype=np.float64),
            np.array(s["episode_reward_max"], dtype=np.float64),
            alpha=0.25,
            color="C0",
            label="Min–max this iter",
        )
    ax.set_xlabel("Environment steps (sampled)")
    ax.set_ylabel("Episode return")
    ax.set_title("{} — episode return vs env steps".format(title_prefix))
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best", fontsize=9)
    _save(fig, "learning_curve_episode_return.png")

    # 2) Per-policy mean reward (shared policy)
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(x, s["policy_reward_mean"], label="Policy mean return (shared_policy)", color="C1", linewidth=1.8)
    ax.set_xlabel("Environment steps (sampled)")
    ax.set_ylabel("Mean policy reward")
    ax.set_title("{} — shared policy reward vs env steps".format(title_prefix))
    ax.grid(True, alpha=0.3)
    ax.legend()
    _save(fig, "learning_curve_policy_reward.png")

    # 3) Episode length
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(x, s["episode_len_mean"], color="C2", linewidth=1.8)
    ax.set_xlabel("Environment steps (sampled)")
    ax.set_ylabel("Mean episode length (steps)")
    ax.set_title("{} — episode length vs env steps".format(title_prefix))
    ax.grid(True, alpha=0.3)
    _save(fig, "learning_curve_episode_length.png")

    # 4) PPO losses
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(x, s["total_loss"], label="Total loss", linewidth=1.5)
    ax.plot(x, s["vf_loss"], label="Value loss", linewidth=1.5, alpha=0.9)
    ax.plot(x, s["policy_loss"], label="Policy loss", linewidth=1.5, alpha=0.9)
    ax.set_xlabel("Environment steps (sampled)")
    ax.set_ylabel("Loss")
    ax.set_title("{} — PPO losses vs env steps".format(title_prefix))
    ax.grid(True, alpha=0.3)
    ax.legend()
    _save(fig, "learning_curve_losses.png")

    # 5) KL & entropy
    fig, ax1 = plt.subplots(figsize=(9, 5))
    ax1.plot(x, s["kl"], color="C3", label="KL", linewidth=1.8)
    ax1.set_xlabel("Environment steps (sampled)")
    ax1.set_ylabel("KL divergence", color="C3")
    ax1.tick_params(axis="y", labelcolor="C3")
    ax2 = ax1.twinx()
    ax2.plot(x, s["entropy"], color="C4", label="Entropy", linewidth=1.8, alpha=0.85)
    ax2.set_ylabel("Entropy", color="C4")
    ax2.tick_params(axis="y", labelcolor="C4")
    ax1.set_title("{} — KL & entropy vs env steps".format(title_prefix))
    ax1.grid(True, alpha=0.3)
    lines1, lab1 = ax1.get_legend_handles_labels()
    lines2, lab2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, lab1 + lab2, loc="best")
    _save(fig, "learning_curve_kl_entropy.png")

    # 6) VF explained variance
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(x, s["vf_explained_var"], color="C5", linewidth=1.8)
    ax.axhline(0.0, color="gray", linestyle="--", linewidth=0.8)
    ax.set_xlabel("Environment steps (sampled)")
    ax.set_ylabel("VF explained variance")
    ax.set_title("{} — value function fit vs env steps".format(title_prefix))
    ax.grid(True, alpha=0.3)
    _save(fig, "learning_curve_vf_explained_var.png")

    # 7) Gradient norm
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(x, s["grad_gnorm"], color="C6", linewidth=1.8)
    ax.set_xlabel("Environment steps (sampled)")
    ax.set_ylabel("Gradient global norm")
    ax.set_title("{} — grad norm vs env steps".format(title_prefix))
    ax.grid(True, alpha=0.3)
    _save(fig, "learning_curve_grad_norm.png")

    # 8) Cumulative episodes vs timesteps (training throughput context)
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(x, s["episodes_total"], color="C7", linewidth=1.8)
    ax.set_xlabel("Environment steps (sampled)")
    ax.set_ylabel("Cumulative episodes (all workers)")
    ax.set_title("{} — cumulative episodes vs env steps".format(title_prefix))
    ax.grid(True, alpha=0.3)
    _save(fig, "learning_curve_episodes_total.png")

    # 9) Summary vs training iteration (alternative x-axis)
    it = np.array(s["training_iteration"], dtype=np.float64)
    if not np.all(np.isnan(it)):
        fig, ax = plt.subplots(figsize=(9, 5))
        ax.plot(it, s["episode_reward_mean"], color="C0", linewidth=1.8)
        ax.set_xlabel("Training iteration")
        ax.set_ylabel("Mean episode return")
        ax.set_title("{} — episode return vs iteration".format(title_prefix))
        ax.grid(True, alpha=0.3)
        _save(fig, "learning_curve_return_vs_iteration.png")

    return saved


def main():
    p = argparse.ArgumentParser(description="Plot learning curves from RLlib metrics.jsonl")
    p.add_argument("--metrics", type=str, default=None, help="Path to metrics.jsonl")
    p.add_argument(
        "--run-dir",
        type=str,
        default=None,
        help="Run folder under rllib_platoon_logs (uses metrics.jsonl inside)",
    )
    p.add_argument(
        "--out-dir",
        type=str,
        default=None,
        help="Output directory for PNGs (default: same as metrics file or run-dir)",
    )
    args = p.parse_args()
    script_dir = os.path.dirname(os.path.abspath(__file__))

    metrics_path = args.metrics
    if args.run_dir:
        run_dir = os.path.expanduser(args.run_dir)
        if not os.path.isdir(run_dir):
            # e.g. run_20260410_235732 -> project/rllib_platoon_logs/run_...
            candidate = os.path.join(script_dir, "rllib_platoon_logs", os.path.basename(run_dir))
            if os.path.isdir(candidate):
                run_dir = candidate
        metrics_path = os.path.join(run_dir, "metrics.jsonl")
    if not metrics_path or not os.path.isfile(metrics_path):
        print("Could not find metrics.jsonl. Use --metrics PATH or --run-dir run_YYYYMMDD_HHMMSS")
        sys.exit(1)

    default_out = os.path.join(os.path.dirname(os.path.abspath(metrics_path)), "learning_curves")
    out_dir = args.out_dir or default_out
    os.makedirs(out_dir, exist_ok=True)
    rows = load_metrics_jsonl(metrics_path)
    prefix = os.path.basename(os.path.dirname(metrics_path)) or "platoon"
    paths = plot_learning_curves(rows, out_dir, title_prefix=prefix)
    print("Wrote {} figures under:".format(len(paths)))
    print(out_dir)
    for path in paths:
        print(" ", path)


if __name__ == "__main__":
    main()
