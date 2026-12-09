#!/usr/bin/env python
"""
RL Training Script for CARLA Lane Change Decision Making

This script trains a PPO agent to learn when to change lanes to pass a stopped leader.

Usage:
    py -3.7 train_rl.py --timesteps 50000 --save-freq 10000

Requirements:
    pip install stable-baselines3 gymnasium
"""

import os
import sys
import argparse
import time
from datetime import datetime

# Add script directory to path
script_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, script_dir)

import numpy as np

try:
    from stable_baselines3 import PPO, DQN, A2C
    from stable_baselines3.common.callbacks import CheckpointCallback, EvalCallback
    from stable_baselines3.common.monitor import Monitor
    from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv
    from stable_baselines3.common.env_checker import check_env
    SB3_AVAILABLE = True
except ImportError:
    print("stable-baselines3 not found. Install with: pip install stable-baselines3")
    SB3_AVAILABLE = False

# Import both environments (will choose based on argument)
from rl_env import CarlaLaneChangeEnv
from rl_env_continuous import CarlaContinuousEnv


def _quote_command_arg(arg):
    """Quote command args in a Windows-friendly way for baseline notes."""
    arg = str(arg)
    if not arg:
        return '""'
    if any(c.isspace() for c in arg):
        return '"{}"'.format(arg.replace('"', '\\"'))
    return arg


def _saved_model_zip_path(model_path_without_ext):
    zip_path = model_path_without_ext + ".zip"
    if os.path.exists(zip_path):
        return zip_path
    return model_path_without_ext


def _default_phase1_note_path():
    project_dir = os.path.dirname(script_dir)
    return os.path.join(project_dir, "baselines", "phase1_single_agent_ppo.txt")


def _write_phase1_baseline_note(args, checkpoint_path, log_dir):
    note_path = args.phase1_note_path or _default_phase1_note_path()
    os.makedirs(os.path.dirname(os.path.abspath(note_path)), exist_ok=True)

    command = " ".join(_quote_command_arg(x) for x in [sys.executable] + sys.argv)
    lines = [
        "Phase 1 Single-Agent PPO Baseline",
        "=================================",
        "",
        "Full checkpoint path:",
        os.path.abspath(checkpoint_path),
        "",
        "Training command used:",
        command,
        "",
        "Key settings:",
        "algorithm: {}".format(args.algorithm),
        "env_type: {}".format(args.env_type),
        "spawn_index: {}".format(args.spawn_index),
        "target_speed: {}".format(args.target_speed),
        "max_steps: {}".format(args.max_steps),
        "timesteps: {}".format(args.timesteps),
        "learning_rate: {}".format(args.learning_rate),
        "gamma: {}".format(args.gamma),
        "n_steps: {}".format(args.n_steps),
        "batch_size: {}".format(args.batch_size),
        "n_epochs: {}".format(args.n_epochs),
        "save_freq: {}".format(args.save_freq),
        "",
        "Run log directory:",
        os.path.abspath(log_dir),
        "",
        "Frozen at:",
        datetime.now().isoformat(timespec="seconds"),
        "",
    ]

    with open(note_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print("Phase 1 PPO baseline note written to: {}".format(note_path))


def make_env(env_type, host, port, spawn_index, target_speed, max_steps, rank=0):
    """Factory function for creating environment instances"""
    def _init():
        if env_type == 'stop':
            env = CarlaLaneChangeEnv(
                host=host,
                port=port + rank,  # Different port for each env if using multiple
                spawn_index=spawn_index,
                target_speed=target_speed,
                max_episode_steps=max_steps,
            )
        elif env_type == 'continuous':
            env = CarlaContinuousEnv(
                host=host,
                port=port + rank,  # Different port for each env if using multiple
                spawn_index=spawn_index,
                target_speed=target_speed,
                max_episode_steps=max_steps,
            )
        else:
            raise ValueError(f"Unknown env_type: {env_type}")

        env = Monitor(env)
        return env
    return _init


def train(args):
    """Main training function"""
    if not SB3_AVAILABLE:
        print("ERROR: stable-baselines3 is required for training")
        print("Install with: pip install stable-baselines3")
        return
    
    # Create log directory
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_dir = os.path.join(script_dir, "rl_logs", f"run_{timestamp}")
    os.makedirs(log_dir, exist_ok=True)
    
    model_dir = os.path.join(log_dir, "models")
    os.makedirs(model_dir, exist_ok=True)
    
    print(f"Logging to: {log_dir}")
    
    # Create environment
    print(f"Creating {args.env_type} environment...")
    if args.env_type == 'stop':
        env = CarlaLaneChangeEnv(
            host=args.host,
            port=args.port,
            spawn_index=args.spawn_index,
            target_speed=args.target_speed,
            max_episode_steps=args.max_steps,
        )
    elif args.env_type == 'continuous':
        env = CarlaContinuousEnv(
            host=args.host,
            port=args.port,
            spawn_index=args.spawn_index,
            target_speed=args.target_speed,
            max_episode_steps=args.max_steps,
        )
    else:
        raise ValueError(f"Unknown env_type: {args.env_type}")

    env = Monitor(env, log_dir)
    
    # Check environment (optional but helpful for debugging)
    if args.check_env:
        print("Checking environment...")
        check_env(env, warn=True)
        print("Environment check passed!")
    
    # Create the model
    print(f"Creating {args.algorithm.upper()} model...")
    
    if args.algorithm == 'ppo':
        model = PPO(
            "MlpPolicy",
            env,
            verbose=1,
            learning_rate=args.learning_rate,
            n_steps=args.n_steps,
            batch_size=args.batch_size,
            n_epochs=args.n_epochs,
            gamma=args.gamma,
            tensorboard_log=log_dir,
            device='auto',
        )
    elif args.algorithm == 'dqn':
        model = DQN(
            "MlpPolicy",
            env,
            verbose=1,
            learning_rate=args.learning_rate,
            buffer_size=args.buffer_size,
            batch_size=args.batch_size,
            gamma=args.gamma,
            exploration_fraction=0.2,
            exploration_final_eps=0.05,
            tensorboard_log=log_dir,
            device='auto',
        )
    elif args.algorithm == 'a2c':
        model = A2C(
            "MlpPolicy",
            env,
            verbose=1,
            learning_rate=args.learning_rate,
            n_steps=args.n_steps,
            gamma=args.gamma,
            tensorboard_log=log_dir,
            device='auto',
        )
    else:
        raise ValueError(f"Unknown algorithm: {args.algorithm}")
    
    # Setup callbacks
    checkpoint_callback = CheckpointCallback(
        save_freq=args.save_freq,
        save_path=model_dir,
        name_prefix=f"{args.algorithm}_lane_change",
    )
    
    # Train
    print(f"Starting training for {args.timesteps} timesteps...")
    print(f"  Algorithm: {args.algorithm.upper()}")
    print(f"  Learning rate: {args.learning_rate}")
    print(f"  Gamma: {args.gamma}")
    print()
    
    try:
        model.learn(
            total_timesteps=args.timesteps,
            callback=checkpoint_callback,
            progress_bar=True,
        )
        
        # Save final model
        final_model_path = os.path.join(model_dir, f"{args.algorithm}_final")
        model.save(final_model_path)
        final_checkpoint_path = _saved_model_zip_path(final_model_path)
        print(f"\nFinal model saved to: {final_checkpoint_path}")

        if args.freeze_phase1_baseline:
            if args.algorithm != 'ppo':
                print("Phase 1 baseline note skipped: --freeze-phase1-baseline requires --algorithm ppo")
            else:
                _write_phase1_baseline_note(args, final_checkpoint_path, log_dir)
        
    except KeyboardInterrupt:
        print("\nTraining interrupted by user")
        interrupt_model_path = os.path.join(model_dir, f"{args.algorithm}_interrupted")
        model.save(interrupt_model_path)
        print(f"Interrupted model saved to: {interrupt_model_path}")
    
    finally:
        env.close()
    
    print("Training complete!")


def evaluate(args):
    """Evaluate a trained model"""
    if not SB3_AVAILABLE:
        print("ERROR: stable-baselines3 is required")
        return
    
    if not args.model_path:
        print("ERROR: --model-path required for evaluation")
        return
    
    print(f"Loading model from: {args.model_path}")
    
    # Create environment
    if args.env_type == 'stop':
        env = CarlaLaneChangeEnv(
            host=args.host,
            port=args.port,
            spawn_index=args.spawn_index,
            target_speed=args.target_speed,
            max_episode_steps=args.max_steps,
        )
    elif args.env_type == 'continuous':
        env = CarlaContinuousEnv(
            host=args.host,
            port=args.port,
            spawn_index=args.spawn_index,
            target_speed=args.target_speed,
            max_episode_steps=args.max_steps,
        )
    else:
        raise ValueError(f"Unknown env_type: {args.env_type}")
    
    # Load model
    if args.algorithm == 'ppo':
        model = PPO.load(args.model_path)
    elif args.algorithm == 'dqn':
        model = DQN.load(args.model_path)
    elif args.algorithm == 'a2c':
        model = A2C.load(args.model_path)
    
    # Run evaluation episodes
    print(f"\nRunning {args.eval_episodes} evaluation episodes...")
    
    episode_rewards = []
    episode_lengths = []
    successes = 0
    collisions = 0
    
    try:
        for ep in range(args.eval_episodes):
            obs, info = env.reset()
            done = False
            truncated = False
            ep_reward = 0
            ep_length = 0
            
            while not done and not truncated:
                action, _ = model.predict(obs, deterministic=True)
                obs, reward, done, truncated, info = env.step(action)
                ep_reward += reward
                ep_length += 1
                
                if args.render:
                    time.sleep(0.05)  # Slow down for viewing
            
            episode_rewards.append(ep_reward)
            episode_lengths.append(ep_length)
            
            if info.get('termination') == 'success':
                successes += 1
            elif info.get('termination') == 'collision':
                collisions += 1
            
            print(f"Episode {ep+1}: reward={ep_reward:.1f}, length={ep_length}, result={info.get('termination', 'unknown')}")
        
        # Print statistics
        print("\n" + "="*50)
        print("EVALUATION RESULTS")
        print("="*50)
        print(f"Episodes: {args.eval_episodes}")
        print(f"Mean reward: {np.mean(episode_rewards):.2f} ± {np.std(episode_rewards):.2f}")
        print(f"Mean length: {np.mean(episode_lengths):.1f}")
        print(f"Success rate: {successes/args.eval_episodes*100:.1f}%")
        print(f"Collision rate: {collisions/args.eval_episodes*100:.1f}%")
        
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description='Train/Evaluate RL agent for lane change decisions')
    
    # Mode
    parser.add_argument('--mode', type=str, default='train', choices=['train', 'eval', 'test_env'],
                        help='Mode: train, eval, or test_env')
    
    # CARLA connection
    parser.add_argument('--host', type=str, default='127.0.0.1', help='CARLA host')
    parser.add_argument('--port', type=int, default=2000, help='CARLA port')
    parser.add_argument('--minimal-map-layers', action='store_true',
                        help='Use minimal map layers (set when starting CARLA server)')
    
    # Environment settings
    parser.add_argument('--spawn-index', type=int, default=39, help='Spawn point index')
    parser.add_argument('--target-speed', type=float, default=20.0, help='Target speed km/h')
    parser.add_argument('--max-steps', type=int, default=1000, help='Max steps per episode')
    
    # Algorithm selection
    parser.add_argument('--algorithm', type=str, default='ppo', choices=['ppo', 'dqn', 'a2c'],
                        help='RL algorithm to use')

    # Environment selection
    parser.add_argument('--env-type', type=str, default='stop', choices=['stop', 'continuous'],
                        help='Environment type: stop (leader stops) or continuous (leader never stops)')
    
    # Training hyperparameters
    parser.add_argument('--timesteps', type=int, default=50000, help='Total training timesteps')
    parser.add_argument('--learning-rate', type=float, default=3e-4, help='Learning rate')
    parser.add_argument('--gamma', type=float, default=0.99, help='Discount factor')
    parser.add_argument('--n-steps', type=int, default=2048, help='Steps per update (PPO/A2C)')
    parser.add_argument('--batch-size', type=int, default=64, help='Batch size')
    parser.add_argument('--n-epochs', type=int, default=10, help='Epochs per update (PPO)')
    parser.add_argument('--buffer-size', type=int, default=50000, help='Replay buffer size (DQN)')
    parser.add_argument('--save-freq', type=int, default=10000, help='Save model every N steps')
    parser.add_argument('--check-env', action='store_true', help='Run environment checker')
    parser.add_argument('--freeze-phase1-baseline', action='store_true',
                        help='After successful PPO training, write the Phase 1 baseline note.')
    parser.add_argument('--phase1-note-path', type=str, default=None,
                        help='Optional output path for the Phase 1 PPO baseline note.')
    
    # Evaluation
    parser.add_argument('--model-path', type=str, default=None, help='Path to saved model for eval')
    parser.add_argument('--eval-episodes', type=int, default=10, help='Number of eval episodes')
    parser.add_argument('--render', action='store_true', help='Slow down for viewing during eval')
    
    args = parser.parse_args()
    
    if args.mode == 'train':
        train(args)
    elif args.mode == 'eval':
        evaluate(args)
    elif args.mode == 'test_env':
        # Quick environment test
        print(f"Testing {args.env_type} environment...")
        if args.env_type == 'stop':
            env = CarlaLaneChangeEnv(
                host=args.host,
                port=args.port,
                spawn_index=args.spawn_index,
                target_speed=args.target_speed,
                max_episode_steps=200,
            )
        elif args.env_type == 'continuous':
            env = CarlaContinuousEnv(
                host=args.host,
                port=args.port,
                spawn_index=args.spawn_index,
                target_speed=args.target_speed,
                max_episode_steps=200,
            )
        else:
            raise ValueError(f"Unknown env_type: {args.env_type}")
        try:
            obs, info = env.reset()
            print(f"Observation space: {env.observation_space}")
            print(f"Action space: {env.action_space}")
            print(f"Initial obs: {obs}")
            
            for i in range(50):
                action = env.action_space.sample()
                obs, reward, done, truncated, info = env.step(action)
                print(f"Step {i}: action={action}, reward={reward:.2f}")
                if done or truncated:
                    print(f"Done: {info}")
                    break
        finally:
            env.close()


if __name__ == '__main__':
    main()



