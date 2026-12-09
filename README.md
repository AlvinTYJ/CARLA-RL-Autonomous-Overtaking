# Multi-Agent Reinforcement Learning for Cooperative Platoon Lane-Change Decision in CARLA

Undergraduate capstone project · Department of Computer Science and Information Engineering, National Cheng Kung University (NCKU)

**Author:** Alvin Tan Yee Jia · **Advisor:** Prof. Hung-Chang Hsiao

## Overview

When the leading vehicle in an autonomous platoon suddenly stops, its followers must decide when to wait, overtake, return to their original lane, and regroup. This project formulates that scenario as a sequential decision-making problem in CARLA 0.9.15.

The project first establishes a single-agent PPO baseline, then extends the task to two cooperative followers using shared-policy PPO with centralized training and decentralized execution (CTDE). High-level learned decisions are combined with rule-based waypoint control and safety assistance.

## Demo Videos

The following demonstrations illustrate the stopped-leader overtaking scenario implemented in CARLA:

- **Single-Agent PPO:** A follower vehicle overtakes a stopped leader and returns to its original lane.
- **Multi-Agent RL:** Two follower vehicles coordinate overtaking and lane-return decisions.

[Watch the project demonstrations](https://qr.generatorqr.com/3AF94hxc9)

## Key contributions

- Developed a Gymnasium environment for stopped-leader overtaking and a PettingZoo parallel environment for cooperative platoon decisions.
- Implemented a shared-policy PPO architecture with a centralized critic and local-observation actor networks.
- Designed individual and cooperative reward components, lane-clearance checks, and action filtering to address overtaking and return-to-lane coordination.
- Built configurable training and evaluation scripts, baseline protocols, logging and learning-curve visualization utilities, and regression tests for target-lane clearance.

## System architecture

```mermaid
flowchart TD
    A[CARLA simulator] --> B[PettingZoo ParallelEnv]
    B --> C[Local observations]
    B --> D[Global platoon state]
    C --> E[Shared PPO actor]
    C --> F[Centralized critic]
    D --> F
    F -. Value estimation during training .-> E
    E --> G[Follow / Left overtake / Right return]
    G --> H[Safety filtering and rule-based assistance]
    H --> I[Waypoint controller]
    I --> A
```

The actor maps each follower's local observations to action logits. The critic uses both local observations and global platoon state during training. The policy's action output does not depend directly on the global state; however, the current environment supplies both inputs to the model, and the vehicle controller and safety assistance remain rule-based.

## Methodology

| Feature | Single-agent PPO | Multi-agent PPO with CTDE |
|---|---|---|
| Scenario | 1 leader + 1 follower | 1 leader + 2 followers |
| Framework | Gymnasium / Stable-Baselines3 | PettingZoo / Ray RLlib |
| Local observation | 11 features | 19 features per follower |
| Centralized state | Not used | 58 features |
| Actions per follower | 3 | 3 |
| Joint action space | 3 | 9 |

The three high-level actions are follow, left overtake, and right return. Single-agent observations include relative distance and speed, stopped duration, lane availability, clearance and lane position. Multi-agent observations additionally encode predecessor and leader relationships, target-lane traffic and follower position in the platoon.

The centralized critic and actor each use two hidden layers of 256 units with Tanh activations. In the published source snapshot, the multi-agent reward combines individual and team components with weights of 0.8 and 0.2, respectively. Individual shaping addresses progress, lane position, following distance, speed matching, overtaking, returning and collisions. Team terms address blockage clearance and coordination conflicts. These are current implementation details, not a guarantee that all historical experiments used identical settings.

## Experimental results

The following results were reported in the original capstone presentation and poster. Raw training logs and trained checkpoints are not included in this repository, so the numbers have not been independently reproduced from this source snapshot.

### Single-agent PPO baseline

Training comprised 245 episodes, with an overall success rate of 82.4%, a success rate of 100% over the final 100 episodes, and an overall collision rate of 2.0%.

| Evaluation condition | Episodes | Success rate | Collision rate | Mean reward |
|---|---:|---:|---:|---:|
| Fixed stop step 40, target speed 15 km/h | 10 | 100% | 0% | 133.69 |
| Random stop timing | 20 | 100% | 0% | 130.66 ± 1.62 |
| Fixed stop step 40, target speed 12 km/h | 10 | 100% | 0% | 133.68 |

Across the 40 reported evaluation episodes, the single-agent system completed the task under all three tested conditions. This suggests robustness to the tested stop timings and speeds, but does not establish generalization to arbitrary roads or traffic conditions.

### Multi-agent PPO with CTDE

| Metric | Reported result |
|---|---:|
| RL-controlled followers | 2 |
| Environment steps | 52,000 |
| PPO training iterations | 13 |
| Initial mean episode reward | −299.03 |
| Final mean episode reward | +212.31 |
| Recorded coordination conflicts | 0 |

The reported training curve indicates preliminary improvement in cooperative decision-making. Training reward and recorded conflicts do not establish held-out task success or collision-free performance. A separate checkpoint-based evaluation with clearly documented safety-assistance settings is needed to quantify learned-policy performance.

## Repository structure

| Path | Purpose |
|---|---|
| [`marl_platoon/`](marl_platoon/) | Multi-agent environment, centralized critic, controller, configuration, training and evaluation |
| [`train_rl/`](train_rl/) | Single-agent environments and training |
| [`baselines/`](baselines/) | Baseline configurations and evaluation protocol |
| [`tests/`](tests/) | Target-lane clearance regression tests |
| [`train_platoon_multi_rllib.py`](train_platoon_multi_rllib.py) | MARL training entry point |
| [`eval_platoon_marl_suite.py`](eval_platoon_marl_suite.py) | Multi-agent evaluation entry point |
| [`plot_platoon_learning_curves.py`](plot_platoon_learning_curves.py) | Learning-curve plotting entry point |
| [`start_map.py`](start_map.py) | CARLA map setup utility |

Root-level compatibility wrappers preserve existing execution entry points while the core multi-agent implementation resides in `marl_platoon/`.

## Technical stack and reproducibility

The original project documentation reports Windows 11, CARLA 0.9.15 (Town01_Opt), Python 3.7, Ray RLlib 2.7.1, Stable-Baselines3, Gymnasium, PettingZoo, PyTorch, NumPy and Matplotlib. Some analysis utilities also use pandas.

The CARLA simulator, Python environment, trained checkpoints and raw logs are intentionally excluded from this source repository. The scripts rely on the CARLA Python API and its `agents` package; some expect the project directory to be directly inside the CARLA installation root. Exact dependency versions beyond those reported above and end-to-end setup instructions still require validation.

## Limitations and future work

- Improve robustness across CARLA roads, spawn locations and waypoint topologies.
- Stabilize cooperative return-to-lane and regrouping behavior.
- Evaluate restored checkpoints with and without rule-based lane-change assistance using consistent seeds and metrics.
- Extend the current one- or two-follower implementation to larger platoons.
- Improve portable environment setup and reproducibility of historical experiments.

This project is a simulation-based research prototype, not a validated real-world autonomous-driving system.
