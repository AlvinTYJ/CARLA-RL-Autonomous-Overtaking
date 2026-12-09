#!/usr/bin/env python
"""
Training Analysis and Visualization Script for CARLA RL Lane Change Training

This script analyzes training logs and generates performance graphs.
"""

import os
import glob
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import argparse
from pathlib import Path

def load_monitor_data(log_dir):
    """Load monitor.csv data from training logs"""
    monitor_files = glob.glob(os.path.join(log_dir, "**", "monitor.csv"), recursive=True)

    if not monitor_files:
        print(f"No monitor.csv files found in {log_dir}")
        return None

    # Load the most recent monitor file
    monitor_file = max(monitor_files, key=os.path.getmtime)
    print(f"Loading monitor data from: {monitor_file}")

    # Load CSV, skip metadata line and use header row
    df = pd.read_csv(monitor_file, comment='#', header=0, names=['r', 'l', 't'])
    df['episode'] = range(len(df))

    return df

def calculate_metrics(df, window=50):
    """Calculate rolling metrics from episode data"""
    if df is None or len(df) == 0:
        return None

    metrics = {}

    # Basic metrics
    metrics['episode_rewards'] = df['r'].values
    metrics['episode_lengths'] = df['l'].values
    metrics['episode_times'] = df['t'].values
    metrics['episodes'] = df['episode'].values

    # Rolling averages
    metrics['reward_ma'] = df['r'].rolling(window=window, min_periods=1).mean().values
    metrics['length_ma'] = df['l'].rolling(window=window, min_periods=1).mean().values

    # Success metrics (episodes with reward > -30, adjustable threshold)
    success_threshold = -30
    successes_series = (df['r'] > success_threshold).astype(int)
    metrics['successes'] = successes_series.values
    metrics['success_rate'] = successes_series.rolling(window=window, min_periods=1).mean().values

    # Performance categories
    metrics['excellent'] = (df['r'] > 10).astype(int).values  # Very good episodes
    metrics['good'] = ((df['r'] > -10) & (df['r'] <= 10)).astype(int).values
    metrics['poor'] = (df['r'] < -50).astype(int).values  # Very bad episodes

    return metrics

def plot_learning_curves(metrics, save_path, selected_metrics=None):
    """Plot learning curves with selected metrics"""
    if metrics is None:
        return

    if selected_metrics is None:
        selected_metrics = ['reward_ma', 'success_rate', 'episode_lengths']

    fig, axes = plt.subplots(len(selected_metrics), 1, figsize=(12, 4*len(selected_metrics)))
    if len(selected_metrics) == 1:
        axes = [axes]

    episodes = metrics['episodes']

    for i, metric in enumerate(selected_metrics):
        ax = axes[i]

        if metric == 'reward_ma':
            ax.plot(episodes, metrics['episode_rewards'], alpha=0.3, color='blue', label='Episode Reward')
            ax.plot(episodes, metrics['reward_ma'], color='blue', linewidth=2, label=f'Moving Avg ({len(metrics["episode_rewards"])} episodes)')
            ax.set_ylabel('Episode Reward')
            ax.set_title('Learning Progress - Episode Rewards')
            ax.grid(True, alpha=0.3)
            ax.legend()

        elif metric == 'success_rate':
            ax.plot(episodes, metrics['success_rate'], color='green', linewidth=2, label='Success Rate (MA)')
            ax.fill_between(episodes,
                          metrics['success_rate'] - 0.1,
                          metrics['success_rate'] + 0.1,
                          alpha=0.2, color='green')
            ax.set_ylabel('Success Rate')
            ax.set_title('Training Success Rate (Reward > -30)')
            ax.grid(True, alpha=0.3)
            ax.legend()

        elif metric == 'episode_lengths':
            ax.plot(episodes, metrics['episode_lengths'], alpha=0.3, color='orange', label='Episode Length')
            ax.plot(episodes, metrics['length_ma'], color='orange', linewidth=2, label=f'Moving Avg ({len(metrics["episode_lengths"])} episodes)')
            ax.set_ylabel('Episode Length (steps)')
            ax.set_title('Episode Duration Trends')
            ax.grid(True, alpha=0.3)
            ax.legend()

        elif metric == 'performance_distribution':
            excellent = np.cumsum(metrics['excellent'])
            good = np.cumsum(metrics['good'])
            poor = np.cumsum(metrics['poor'])

            ax.stackplot(episodes, excellent, good, poor,
                        labels=['Excellent (>10)', 'Good (-10 to 10)', 'Poor (<-50)'],
                        colors=['green', 'yellow', 'red'], alpha=0.7)
            ax.set_ylabel('Cumulative Episodes')
            ax.set_title('Performance Distribution Over Training')
            ax.legend()

        ax.set_xlabel('Episode Number')

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Learning curves saved to: {save_path}")

def plot_reward_distribution(metrics, save_path):
    """Plot reward distribution histogram"""
    if metrics is None:
        return

    plt.figure(figsize=(10, 6))

    # Plot histogram of episode rewards
    plt.hist(metrics['episode_rewards'], bins=50, alpha=0.7, color='blue', edgecolor='black')
    plt.axvline(np.mean(metrics['episode_rewards']), color='red', linestyle='--',
               label=f'Mean: {np.mean(metrics["episode_rewards"]):.1f}')
    plt.axvline(np.median(metrics['episode_rewards']), color='green', linestyle='--',
               label=f'Median: {np.median(metrics["episode_rewards"]):.1f}')

    plt.xlabel('Episode Reward')
    plt.ylabel('Frequency')
    plt.title('Distribution of Episode Rewards')
    plt.legend()
    plt.grid(True, alpha=0.3)

    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Reward distribution saved to: {save_path}")

def plot_training_progress(metrics, save_path, every_n_episodes=100):
    """Plot training progress markers every N episodes"""
    if metrics is None:
        return

    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))

    episodes = metrics['episodes']
    rewards = metrics['episode_rewards']

    # Episode rewards with progress markers
    ax1.plot(episodes, rewards, alpha=0.6, color='blue')
    ax1.plot(episodes, metrics['reward_ma'], color='red', linewidth=2, label='Moving Average')

    # Mark every N episodes
    for i in range(0, len(episodes), every_n_episodes):
        if i < len(rewards):
            ax1.plot(episodes[i], rewards[i], 'ko', markersize=4)
            ax1.text(episodes[i], rewards[i] + 5, f'{i}', fontsize=8, ha='center')

    ax1.set_ylabel('Episode Reward')
    ax1.set_title(f'Training Progress - Markers Every {every_n_episodes} Episodes')
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    # Success rate progression
    ax2.plot(episodes, metrics['success_rate'], color='green', linewidth=2)
    ax2.fill_between(episodes,
                    np.maximum(0, metrics['success_rate'] - 0.05),
                    np.minimum(1, metrics['success_rate'] + 0.05),
                    alpha=0.2, color='green')
    ax2.set_ylabel('Success Rate')
    ax2.set_title('Success Rate Progression')
    ax2.grid(True, alpha=0.3)

    # Episode length progression
    ax3.plot(episodes, metrics['episode_lengths'], alpha=0.6, color='orange')
    ax3.plot(episodes, metrics['length_ma'], color='red', linewidth=2)
    ax3.set_ylabel('Episode Length (steps)')
    ax3.set_title('Episode Length Progression')
    ax3.grid(True, alpha=0.3)

    # Reward volatility (standard deviation)
    window = 50
    if len(rewards) > window:
        rolling_std = pd.Series(rewards).rolling(window=window).std()
        ax4.plot(episodes[window-1:], rolling_std[window-1:], color='purple', linewidth=2)
        ax4.set_ylabel('Reward Volatility (Rolling Std)')
        ax4.set_title(f'Reward Stability (Rolling Std over {window} episodes)')
        ax4.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Training progress plot saved to: {save_path}")

def generate_report(metrics, log_dir):
    """Generate a training summary report"""
    if metrics is None:
        return

    report_path = os.path.join(log_dir, 'training_report.txt')

    with open(report_path, 'w') as f:
        f.write("CARLA RL Lane Change Training Report\n")
        f.write("=" * 50 + "\n\n")

        f.write(f"Total Episodes: {len(metrics['episode_rewards'])}\n")
        f.write(f"Total Timesteps: ~{len(metrics['episode_rewards']) * np.mean(metrics['episode_lengths']):.0f}\n\n")

        f.write("Performance Metrics:\n")
        f.write("-" * 20 + "\n")
        f.write(".2f")
        f.write(".2f")
        f.write(".1f")
        f.write(".1f")
        f.write(".1f")
        f.write(".1f")
        f.write(".1f")
        f.write(f"Success Rate (> -30): {np.mean(metrics['successes'])*100:.1f}%\n")
        f.write(f"Collision Rate (< -90): {(np.sum(metrics['episode_rewards'] < -90) / len(metrics['episode_rewards']))*100:.1f}%\n\n")

        f.write("Final Performance (Last 100 episodes):\n")
        f.write("-" * 35 + "\n")
        if len(metrics['episode_rewards']) >= 100:
            recent_rewards = metrics['episode_rewards'][-100:]
            recent_lengths = metrics['episode_lengths'][-100:]
            f.write(".2f")
            f.write(".1f")
            f.write(f"Recent Success Rate: {np.mean(recent_rewards > -30)*100:.1f}%\n")

        f.write("\nTraining Recommendations:\n")
        f.write("-" * 25 + "\n")
        avg_reward = np.mean(metrics['episode_rewards'])
        if avg_reward < -100:
            f.write("- Agent struggling with basic controls - reduce penalties or simplify rewards\n")
        elif avg_reward < -50:
            f.write("- Agent learning basic behaviors - continue training\n")
        elif avg_reward < 0:
            f.write("- Agent showing improvement - increase episode complexity if plateaued\n")
        else:
            f.write("- Agent performing well - consider curriculum learning or deployment testing\n")

    print(f"Training report saved to: {report_path}")

def main():
    parser = argparse.ArgumentParser(description='Analyze CARLA RL training logs and generate performance graphs')
    parser.add_argument('--log-dir', type=str, default='rl_logs',
                       help='Directory containing training logs')
    parser.add_argument('--metrics', nargs='+',
                       choices=['reward_ma', 'success_rate', 'episode_lengths', 'performance_distribution'],
                       default=['reward_ma', 'success_rate'],
                       help='Metrics to include in learning curves')
    parser.add_argument('--every-n-episodes', type=int, default=100,
                       help='Mark progress every N episodes in detailed plot')
    parser.add_argument('--window', type=int, default=50,
                       help='Rolling window size for moving averages')

    args = parser.parse_args()

    # Find the most recent training run
    if not os.path.exists(args.log_dir):
        print(f"Log directory {args.log_dir} not found!")
        return

    # Load training data
    df = load_monitor_data(args.log_dir)
    if df is None:
        return

    # Calculate metrics
    metrics = calculate_metrics(df, window=args.window)
    if metrics is None:
        return

    # Create output directory
    output_dir = os.path.join(args.log_dir, 'analysis')
    os.makedirs(output_dir, exist_ok=True)

    # Generate plots
    plot_learning_curves(metrics, os.path.join(output_dir, 'learning_curves.png'), args.metrics)
    plot_reward_distribution(metrics, os.path.join(output_dir, 'reward_distribution.png'))
    plot_training_progress(metrics, os.path.join(output_dir, 'training_progress.png'), args.every_n_episodes)

    # Generate report
    generate_report(metrics, output_dir)

    print(f"\nAnalysis complete! Results saved in: {output_dir}")
    print("\nGenerated files:")
    print("- learning_curves.png: Selected performance metrics over time")
    print("- reward_distribution.png: Histogram of episode rewards")
    print("- training_progress.png: Detailed progress tracking")
    print("- training_report.txt: Summary statistics and recommendations")

if __name__ == '__main__':
    main()