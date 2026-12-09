#!/usr/bin/env python
"""
PettingZoo ParallelEnv: 1–2 followers + 1 leader (platoon chain).

- Default: follower_1 and follower_2 use RL low-level control; leader uses _control_leader().
- Optional: num_followers=1, follower_control=\"rule_based\" uses PlatoonLeader + PlatoonFollower
  from platoon_controller (same idea as run_platoon.py --strategy rule_based).
- Same discrete action space per follower (ignored in rule_based mode).

Install: pip install pettingzoo gymnasium
"""

from __future__ import annotations

import glob
import math
import os
import random
import sys
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np

# -----------------------------------------------------------------------------
# CARLA path bootstrap (same pattern as rl_env.py)
# -----------------------------------------------------------------------------
script_dir = os.path.dirname(os.path.abspath(__file__))
project_dir = os.path.dirname(script_dir)
parent_dir = os.path.dirname(project_dir)

egg_files = []
try:
    egg_pattern = os.path.join(
        parent_dir,
        "PythonAPI",
        "carla",
        "dist",
        "carla-*%d.%d-%s.egg"
        % (
            sys.version_info.major,
            sys.version_info.minor,
            "win-amd64" if os.name == "nt" else "linux-x86_64",
        ),
    )
    egg_files = glob.glob(egg_pattern)
    if egg_files:
        sys.path.insert(0, egg_files[0])
except Exception:
    pass

# Python 3.7: same as start_map.py — use shipped py3.7 egg if version-matched glob missed
if not egg_files and sys.version_info[:2] == (3, 7):
    try:
        egg_pattern_37 = os.path.join(
            parent_dir,
            "PythonAPI",
            "carla",
            "dist",
            "carla-*3.7-%s.egg" % ("win-amd64" if os.name == "nt" else "linux-x86_64"),
        )
        egg_files_37 = glob.glob(egg_pattern_37)
        if egg_files_37:
            sys.path.insert(0, egg_files_37[0])
    except Exception:
        pass

carla_path = os.path.join(parent_dir, "PythonAPI", "carla")
if os.path.exists(carla_path):
    sys.path.insert(0, carla_path)

sys.path.append(script_dir)
sys.path.append(project_dir)

import carla  # noqa: E402

try:
    import gymnasium as gym
    from gymnasium import spaces
except ImportError:
    import gym
    from gym import spaces

try:
    from pettingzoo.utils.env import ParallelEnv
except ImportError as e:
    raise ImportError("Install pettingzoo: pip install pettingzoo") from e


# Default MARL setup: two RL followers + leader. Use num_followers=1 for leader + one follower.
DEFAULT_AGENT_IDS = ("follower_1", "follower_2")
AGENT_IDS = DEFAULT_AGENT_IDS


@dataclass
class FollowerControlState:
    """Per-follower lane-change/overtake state persisted across environment steps."""
    lane_change_active: bool = False
    lane_change_target: Optional[str] = None
    lane_change_start_step: Optional[int] = None
    original_lane_waypoint: Any = None
    lane_change_last_reward_step: Optional[int] = None
    prev_steer: float = 0.0
    original_lane_id: Optional[int] = None
    passed_predecessor: bool = False
    passed_predecessor_step: Optional[int] = None
    returned_to_lane: bool = False
    leader_stopped_since_step: Optional[int] = None
    lane_change_centered_steps: int = 0
    # Waypoint queue for map-based lane change (current → adjacent → along adjacent).
    lane_change_path: List[Any] = field(default_factory=list)
    lane_change_path_idx: int = 0


class CarlaPlatoonLaneChangeParallelEnv(ParallelEnv):
    """
    Multi-agent parallel env for two followers.

    Observations: same 11-dim Box as CarlaLaneChangeEnv, but "leader" features
    refer to each follower's predecessor (leader for follower_1, follower_1 for follower_2).
    """

    metadata = {"render_modes": ["human"], "name": "carla_platoon_lane_change_v0"}

    # Copy tuning constants from rl_env.CarlaLaneChangeEnv (keep aligned for fair comparison)
    REWARD_PROGRESS = 0.02
    REWARD_TIME_PENALTY = -0.05
    REWARD_PASS_LEADER = 15.0
    REWARD_RETURN_TO_LANE = 60.0
    REWARD_LANE_CHANGE_COMPLETED = 5.0
    REWARD_LANE_CHANGE_PROGRESS = 0.3
    REWARD_LANE_CHANGE_ABORTED = -3.0
    REWARD_GOOD_LANE_POSITION = 0.1
    REWARD_BAD_LANE_POSITION = -0.5
    REWARD_COLLISION = -100.0
    REWARD_COLLISION_BARRIER = -150.0
    REWARD_TOO_CLOSE = -0.5
    REWARD_PLATOON_GAP = 0.12
    REWARD_PLATOON_GAP_ERROR = -0.025
    REWARD_PREDECESSOR_SPEED_MATCH = 0.08
    REWARD_PREDECESSOR_SPEED_ERROR = -0.02
    REWARD_SAME_LANE_FOLLOWING = 0.05
    REWARD_PLATOON_LOST = -2.0
    REWARD_FELL_OFF_MAP = -50.0
    REWARD_INVALID_ACTION = -1.0

    LANE_CHANGE_TIMEOUT = 90
    LANE_POSITION_THRESHOLD = 0.3
    LANE_BOUNDARY_DANGER = 0.8
    LANE_EDGE_TERMINATION = 0.95
    RETURN_LANE_CENTER_TOLERANCE_M = 0.65
    # Require sustained edge contact before terminating to avoid false positives
    # during transient lane-change geometry updates on curved roads.
    LANE_EDGE_CONTACT_STEPS = 6
    # Left/overtake lane completion gate.
    OVERTAKE_LANE_CENTER_TOLERANCE_M = 0.85
    OVERTAKE_LANE_STABLE_STEPS = 3
    OVERTAKE_LANE_STABLE_MAX_SPEED_KMH = 24.0

    MAX_DISTANCE = 50.0
    MAX_SPEED = 50.0
    MAX_STOPPED_TIME = 10.0

    LEADER_SPAWN_OFFSET = 30.0
    FOLLOWER2_BACK_OFFSET = 25.0
    TARGET_SPEED = 20.0
    MAX_EPISODE_STEPS = 2000

    # Cooperative reward: r = REWARD_ALPHA * r_individual + REWARD_BETA * r_team
    REWARD_ALPHA = 0.8
    REWARD_BETA = 0.2
    # Platoon throughput: bonus when leader resumes after blockage (shorter blockage = higher).
    LEADER_BLOCKED_SPEED_KMH = 1.0
    REWARD_TEAM_THROUGHPUT_CLEAR = 2.0
    # Coordination: both followers lane-change in opposite directions at once; follower blocks merge-back.
    REWARD_COORD_CONFLICT_PENALTY = -0.5
    REWARD_COORD_BLOCK_RETURN_PENALTY = -0.4
    COORD_BLOCK_RETURN_DISTANCE = 12.0
    # Terminal debug logging for reward decomposition.
    REWARD_DEBUG_PRINT = True
    REWARD_DEBUG_PRINT_EVERY = 50

    LEADER_SHOULD_STOP = False
    LEADER_STOP_TIME_RANGE = (5.0, 15.0)
    LEADER_STOP_START_RANGE = (50, 200)
    LEADER_DRIVE_RESUME_RANGE = (200, 400)
    RL_RULE_LANE_CHANGE_ASSIST = True
    RL_RULE_STOPPED_STEPS = 50

    # Waypoint lane-change path (overtake / return); follows road curvature via CARLA waypoints.
    LC_PATH_STEP_M = 2.0
    LC_PATH_IN_LANE_LEAD_M = 5.0
    LC_PATH_PASS_FORWARD_M = 38.0
    LC_PATH_RETURN_LEAD_M = 4.0  # Lead-in before moving right (smooth return entry)
    LC_PATH_RETURN_FORWARD_M = 25.0
    LC_PATH_LOOKAHEAD_WP = 2

    # After passing the stopped leader, keep driving straight in the overtaking lane
    # before starting the return maneuver.
    RETURN_AFTER_PASS_DELAY_STEPS = 10
    RETURN_AFTER_PASS_CLEARANCE_M = 6.0
    RETURN_AFTER_PASS_MAX_DELAY_STEPS = 55

    SAFE_DISTANCE_BASE = 7.0
    TIME_HEADWAY = 1.2
    FOLLOW_THROTTLE_HIGH = 0.55
    FOLLOW_THROTTLE_LOW = 0.30
    BRAKE_EMERGENCY = 0.85
    BRAKE_MODERATE = 0.35
    LANE_CHANGE_CLOSE_BRAKE_DISTANCE = 10.0
    LANE_CHANGE_HOLD_DISTANCE = 14.0
    LANE_CHANGE_PROGRESS_THRESHOLD = 0.25
    LANE_CHANGE_CRAWL_THROTTLE = 0.22

    STEER_GAIN_FOLLOW = 60.0
    STEER_GAIN_LANE_CHANGE = 45.0
    MAX_STEER_LANE_CHANGE = 0.45
    LANE_CHANGE_THROTTLE_HIGH = 0.38
    MAX_STEER_CHANGE = 0.10

    TOO_CLOSE_DISTANCE = 5.0
    LEADER_BEHIND_DISTANCE = -5.0
    LANE_CLEAR_DISTANCE = 45.0
    LANE_CLEAR_LATERAL_TOL = 2.0
    DESIRED_PLATOON_DISTANCE = 22.0
    PLATOON_DISTANCE_TOLERANCE = 8.0
    PLATOON_LOST_DISTANCE = 55.0
    PREDECESSOR_SPEED_TOLERANCE = 3.0

    FIXED_DELTA_SECONDS = 0.05
    ACTION_REPEAT = 2
    VEHICLE_SPAWN_HEIGHT_OFFSET = 0.5

    LEADER_THROTTLE_HIGH = 0.50
    LEADER_THROTTLE_LOW = 0.30
    LEADER_BRAKE_FULL = 1.0
    LEADER_STEER_GAIN = 60.0
    LEADER_WAYPOINT_LOOKAHEAD = 14.0

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 2000,
        spawn_index: int = 39,
        target_speed: Optional[float] = None,
        max_episode_steps: Optional[int] = None,
        action_repeat: Optional[int] = None,
        seed: Optional[int] = None,
        num_followers: int = 2,
        follower_control: str = "rl",
        spawn_indices: Optional[Any] = None,
        platoon_fps: int = 20,
        allow_oncoming_overtake: bool = False,
        leader_failure_time_s: float = 0.0,
        leader_failure_type: str = "brake",
        leader_failure_duration_s: float = 0.0,
        leader_should_stop: Optional[bool] = None,
        leader_stop_random_timing: bool = True,
        leader_stop_step: Optional[int] = None,
        rl_rule_lane_change_assist: bool = True,
        rl_rule_stopped_steps: Optional[int] = None,
    ):
        super().__init__()

        self.host = host
        self.port = port
        self.spawn_index = int(spawn_index)
        self.target_speed = float(target_speed) if target_speed is not None else self.TARGET_SPEED
        self.max_episode_steps = int(max_episode_steps) if max_episode_steps is not None else self.MAX_EPISODE_STEPS
        self.action_repeat = int(action_repeat) if action_repeat is not None else int(self.ACTION_REPEAT)

        self.num_followers = int(num_followers)
        if self.num_followers not in (1, 2):
            raise ValueError("num_followers must be 1 or 2")
        self.follower_control = str(follower_control).lower().strip()
        if self.follower_control not in ("rl", "rule_based"):
            raise ValueError("follower_control must be 'rl' or 'rule_based'")
        self.spawn_indices = self._coerce_spawn_indices(spawn_indices)
        self.platoon_fps = int(platoon_fps)
        self.leader_failure_time_s = float(leader_failure_time_s)
        self.leader_failure_type = str(leader_failure_type)
        self.leader_failure_duration_s = float(leader_failure_duration_s)
        self.leader_should_stop = (
            bool(leader_should_stop)
            if leader_should_stop is not None
            else bool(self.LEADER_SHOULD_STOP)
        )
        self.leader_stop_random_timing = bool(leader_stop_random_timing)
        self.leader_stop_step = (
            max(1, int(leader_stop_step)) if leader_stop_step is not None else None
        )
        # For leader-stop curriculum (overtake training), automatically allow oncoming overtake
        # since on two-lane roads the left lane IS the oncoming lane.
        self.allow_oncoming_overtake = bool(allow_oncoming_overtake) or self.leader_should_stop
        # Also ignore lane markings (solid lines) during curriculum to allow overtake at any point
        self.ignore_lane_markings = self.leader_should_stop
        # The leader may stop near a CARLA junction waypoint. For this curriculum,
        # keep the overtake decision deterministic and rely on lane availability/clearance.
        self.ignore_junction_lane_change_gate = self.leader_should_stop
        self.rl_rule_lane_change_assist = bool(rl_rule_lane_change_assist)
        self.rl_rule_stopped_steps = (
            int(rl_rule_stopped_steps)
            if rl_rule_stopped_steps is not None
            else int(self.RL_RULE_STOPPED_STEPS)
        )

        self.possible_agents = [f"follower_{i}" for i in range(1, self.num_followers + 1)]
        self.agents: List[str] = []
        # RLlib MultiAgentEnv pre-check compares reset() keys to this set (see ray.rllib.utils.pre_checks.env)
        self._agent_ids = set(self.possible_agents)

        self._np_random: Optional[np.random.Generator] = None
        if seed is not None:
            self._np_random = np.random.default_rng(seed)
            random.seed(seed)

        # Decentralized actor observation per follower.
        # Shape = 19
        self._local_obs_space = spaces.Box(
            low=np.array(
                [
                    0.0,   # ego_speed
                    -1.0,  # ego_lane_id
                    -1.0,  # original_lane_id
                    -1.0,  # lane_pos
                    0.0,   # lane_change_active
                    0.0,   # dist_pred
                    -1.0,  # rel_speed_pred
                    0.0,   # dist_leader
                    -1.0,  # rel_speed_leader
                    0.0,   # leader_stopped
                    0.0,   # left_avail
                    0.0,   # left_clear
                    0.0,   # right_avail
                    0.0,   # right_clear
                    0.0,   # rear_target_dist
                    -1.0,  # rear_target_rel_speed
                    0.0,   # front_target_dist
                    -1.0,  # front_target_rel_speed
                    0.0,   # platoon_position_index
                ],
                dtype=np.float32,
            ),
            high=np.array(
                [
                    1.0,  # ego_speed
                    1.0,  # ego_lane_id
                    1.0,  # original_lane_id
                    1.0,  # lane_pos
                    1.0,  # lane_change_active
                    1.0,  # dist_pred
                    1.0,  # rel_speed_pred
                    1.0,  # dist_leader
                    1.0,  # rel_speed_leader
                    1.0,  # leader_stopped
                    1.0,  # left_avail
                    1.0,  # left_clear
                    1.0,  # right_avail
                    1.0,  # right_clear
                    1.0,  # rear_target_dist
                    1.0,  # rear_target_rel_speed
                    1.0,  # front_target_dist
                    1.0,  # front_target_rel_speed
                    1.0,  # platoon_position_index
                ],
                dtype=np.float32,
            ),
            dtype=np.float32,
        )
        # Centralized critic state (shared across followers at each step).
        # Shape = 58
        self._global_state_space = spaces.Box(
            low=np.full((58,), -1.0, dtype=np.float32),
            high=np.full((58,), 1.0, dtype=np.float32),
            dtype=np.float32,
        )
        # Dict observation for centralized-critic training:
        # - "obs": local actor input
        # - "state": global critic input
        self._single_obs_space = spaces.Dict(
            {
                "obs": self._local_obs_space,
                "state": self._global_state_space,
            }
        )
        self._single_action_space = spaces.Discrete(3)

        self.client: Optional[carla.Client] = None
        self.world: Optional[carla.World] = None
        self.map: Optional[carla.Map] = None

        self.leader_vehicle: Optional[carla.Vehicle] = None
        self.follower_1_vehicle: Optional[carla.Vehicle] = None
        self.follower_2_vehicle: Optional[carla.Vehicle] = None

        self.collision_sensors: Dict[str, Any] = {}
        self._collision_flags: Dict[str, bool] = {}

        self.step_count = 0
        self._physics_tick_count = 0

        self._leader_should_stop = False
        self._leader_stop_at_step: Optional[int] = None
        self._leader_resume_at_step: Optional[int] = None
        self._leader_stop_consumed: bool = False

        self._follower_state: Dict[str, FollowerControlState] = {
            a: FollowerControlState() for a in self.possible_agents
        }

        # Optional rule-based controllers (platoon_controller.PlatoonLeader / PlatoonFollower).
        self._platoon_config: Any = None
        self._platoon_leader: Any = None
        self._platoon_followers: List[Any] = []
        self._leader_failure_injected = False
        self._episode_t0: float = 0.0

        self._episode_ended = False
        self._fell_off_flags: Dict[str, bool] = {a: False for a in self.possible_agents}
        self._lane_edge_flags: Dict[str, bool] = {a: False for a in self.possible_agents}
        self._lane_edge_contact_counts: Dict[str, int] = {a: 0 for a in self.possible_agents}
        # Leader blockage window for team throughput (clears faster → higher bonus).
        self._leader_blocked_since_step: Optional[int] = None
        self._conflict_rejected_agents: Set[str] = set()
        self._rule_assist_actions: Dict[str, int] = {}
        self._effective_actions: Dict[str, int] = {}

    @staticmethod
    def _coerce_spawn_indices(raw: Any) -> Optional[Tuple[int, ...]]:
        if raw is None:
            return None
        if isinstance(raw, str):
            parts = [int(x.strip()) for x in raw.split(",") if x.strip()]
            return tuple(parts) if parts else None
        if isinstance(raw, (list, tuple)):
            return tuple(int(x) for x in raw)
        raise TypeError("spawn_indices must be None, str, list, or tuple")

    def _init_rule_controllers(self) -> None:
        from types import SimpleNamespace

        from config import PlatoonConfig
        from platoon_controller import PlatoonFollower, PlatoonLeader

        args = SimpleNamespace(
            num_vehicles=self.num_followers + 1,
            leader_speed=self.target_speed,
            fps=self.platoon_fps,
            lane_change_threshold=10.0,
            emergency_threshold=15.0,
            allow_oncoming_overtake=self.allow_oncoming_overtake,
            failure_duration=0.0,
            failure_severity="medium",
            mpc_horizon=1.5,
            mpc_k_gap=0.25,
            mpc_k_rel=0.4,
        )
        cfg = PlatoonConfig(args)
        cfg.set_map(self.map)
        self._platoon_config = cfg
        self._platoon_leader = PlatoonLeader(self.leader_vehicle, cfg)
        self._platoon_followers = []
        f1 = PlatoonFollower(
            self.follower_1_vehicle,
            self._platoon_leader,
            cfg,
            predecessor=self._platoon_leader,
        )
        self._platoon_followers.append(f1)
        if self.num_followers >= 2:
            assert self.follower_2_vehicle is not None
            f2 = PlatoonFollower(
                self.follower_2_vehicle,
                self._platoon_leader,
                cfg,
                predecessor=f1,
            )
            self._platoon_followers.append(f2)

    def _maybe_inject_leader_failure(self) -> None:
        if self._leader_failure_injected or self._platoon_leader is None:
            return
        if self.leader_failure_time_s <= 0.0:
            return
        if time.time() - self._episode_t0 < self.leader_failure_time_s:
            return
        self._platoon_leader.inject_failure(
            self.leader_failure_type,
            duration=self.leader_failure_duration_s,
            severity="medium",
        )
        self._leader_failure_injected = True

    def _sync_rule_follower_obs_state(self) -> None:
        """Mirror key rule-controller flags into FollowerControlState for obs/rewards."""
        for i, ctrl in enumerate(self._platoon_followers, start=1):
            aid = f"follower_{i}"
            if aid not in self._follower_state:
                continue
            st = self._follower_state[aid]
            st.lane_change_active = bool(getattr(ctrl, "lane_change_active", False))
            st.lane_change_target = getattr(ctrl, "lane_change_target", None)

    # -------------------------------------------------------------------------
    # PettingZoo API
    # -------------------------------------------------------------------------
    # Public ParallelEnv interface used by RLlib: reset(), step(), spaces.
    def observation_space(self, agent: str):
        return self._single_obs_space

    def action_space(self, agent: str):
        return self._single_action_space

    def reset(self, seed: Optional[int] = None, options: Optional[dict] = None):
        if seed is not None:
            self._np_random = np.random.default_rng(seed)
            random.seed(seed)

        self._episode_ended = False
        self._cleanup()
        self._connect_carla()
        self._spawn_vehicles()

        self.step_count = 0
        self._physics_tick_count = 0
        self._collision_flags = {a: False for a in self.possible_agents}
        self._fell_off_flags = {a: False for a in self.possible_agents}
        self._lane_edge_flags = {a: False for a in self.possible_agents}
        self._lane_edge_contact_counts = {a: 0 for a in self.possible_agents}
        self._leader_blocked_since_step = None
        self._conflict_rejected_agents = set()
        self._rule_assist_actions = {}
        self._effective_actions = {}

        self._leader_should_stop = False
        self._leader_stop_at_step = None
        self._leader_resume_at_step = None
        self._leader_stop_consumed = False
        self._return_side_this_step: Dict[str, Optional[str]] = {}
        self._printed_success_debug: bool = False

        for a in self.possible_agents:
            self._follower_state[a] = FollowerControlState()
            wp = self._waypoint(self._vehicle(a).get_location())
            if wp:
                self._follower_state[a].original_lane_id = wp.lane_id

        self._platoon_leader = None
        self._platoon_followers = []
        self._platoon_config = None
        self._leader_failure_injected = False
        self._episode_t0 = time.time()
        if self.follower_control == "rule_based":
            self._init_rule_controllers()

        self.agents = self.possible_agents[:]
        self._agent_ids = set(self.agents)

        obs = {a: self._get_observation(a) for a in self.agents}
        infos = {a: {} for a in self.agents}
        return obs, infos

    def step(self, actions: Dict[str, int]):
        if self._episode_ended or not self.agents:
            raise RuntimeError("Call reset() before step().")

        self.step_count += 1
        self._rule_assist_actions = {}
        effective_actions = {agent: int(actions.get(agent, 0)) for agent in self.agents}
        if self.follower_control != "rule_based":
            for agent in self.agents:
                effective_actions[agent] = self._apply_rl_rule_lane_change_assist(
                    agent, effective_actions[agent]
                )
        self._effective_actions = dict(effective_actions)
        self._conflict_rejected_agents = (
            set()
            if self.follower_control == "rule_based"
            else self._conflicting_lane_change_rejections(effective_actions)
        )

        invalid_penalties: Dict[str, float] = {}
        if self.follower_control == "rule_based":
            for agent in self.agents:
                invalid_penalties[agent] = 0.0
        else:
            for agent in self.agents:
                invalid_penalties[agent] = self._apply_action_vehicle(agent, effective_actions[agent])

        for _ in range(self.action_repeat):
            if self.follower_control == "rule_based":
                self._maybe_inject_leader_failure()
                if self._platoon_leader is not None:
                    self._platoon_leader.update()
                for fctrl in self._platoon_followers:
                    fctrl.update()
                self._sync_rule_follower_obs_state()
            else:
                self._control_leader()
            assert self.world is not None
            self.world.tick()
            self._physics_tick_count += 1
            if any(self._collision_flags.values()):
                break

        # Hard roadside-edge termination check (independent of reward shaping).
        # Do not trigger while a lane-change maneuver is actively in progress, since
        # crossing lane boundaries is expected during overtake/return phases.
        # Also require persistent contact for a few consecutive steps.
        for agent in self.agents:
            st = self._follower_state.get(agent)
            lane_change_active = bool(st and st.lane_change_active)
            contact = (not lane_change_active) and self._is_roadside_contact(self._vehicle(agent))
            self._update_lane_edge_contact(agent, contact)

        if contact:
            ego_dbg = self._vehicle(agent)
            wp_dbg = self._waypoint(ego_dbg.get_location())
            print(
                f"[lane_edge_contact] step={self.step_count} agent={agent} "
                f"lane_change_active={lane_change_active} "
                f"cur_lane={getattr(wp_dbg, 'lane_id', None) if wp_dbg else None} "
                f"orig_lane={st.original_lane_id if st else None} "
                f"offset={self._lane_center_offset_m(ego_dbg):.2f} "
                f"count={self._lane_edge_contact_counts.get(agent, 0)}",
                flush=True,
            )

        rewards: Dict[str, float] = {}
        individual_rewards: Dict[str, float] = {}
        terminations: Dict[str, bool] = {}
        truncations: Dict[str, bool] = {}
        infos: Dict[str, Any] = {}

        for agent in self.agents:
            action_for_reward = int(effective_actions.get(agent, actions.get(agent, 0)))
            r, info = self._compute_reward(agent, action_for_reward, invalid_penalties[agent])
            individual_rewards[agent] = r
            rewards[agent] = r
            infos[agent] = info

        r_team, team_info = self._compute_team_reward()
        for agent in self.agents:
            rewards[agent] = (
                self.REWARD_ALPHA * rewards[agent] + self.REWARD_BETA * r_team
            )
            infos[agent].update(team_info)
        if self.REWARD_DEBUG_PRINT and self.step_count % max(1, self.REWARD_DEBUG_PRINT_EVERY) == 0:
            for agent in self.agents:
                print(
                    (
                        "[reward_debug] step={} agent={} alpha={:.3f} beta={:.3f} "
                        "r_individual={:.4f} r_team={:.4f} r_total={:.4f}"
                    ).format(
                        self.step_count,
                        agent,
                        float(self.REWARD_ALPHA),
                        float(self.REWARD_BETA),
                        float(individual_rewards.get(agent, 0.0)),
                        float(r_team),
                        float(rewards.get(agent, 0.0)),
                    ),
                    flush=True,
                )

        max_steps_hit = self.step_count >= self.max_episode_steps
        any_collision = any(self._collision_flags.values())
        any_fell = any(self._fell_off_flags.get(a, False) for a in self.agents)
        any_lane_edge = any(self._lane_edge_flags.get(a, False) for a in self.agents)
        platoon_ok = self._platoon_success()

        if platoon_ok and not self._printed_success_debug:
            self._printed_success_debug = True
            for _dbg_agent in self.possible_agents:
                _dbg_st = self._follower_state.get(_dbg_agent)
                if _dbg_st is None:
                    continue
                try:
                    _dbg_ego = self._vehicle(_dbg_agent)
                    _dbg_wp = self._waypoint(_dbg_ego.get_location())
                    _dbg_cur_lane = getattr(_dbg_wp, "lane_id", None) if _dbg_wp else None
                    _dbg_offset = self._lane_center_offset_m(_dbg_ego)
                    if _dbg_st.passed_predecessor and not _dbg_st.returned_to_lane:
                        _dbg_phase = "return"
                    elif _dbg_st.lane_change_active or _dbg_st.lane_change_target is not None:
                        _dbg_phase = "overtake"
                    else:
                        _dbg_phase = "follow"
                    print(
                        f"[success_debug] step={self.step_count} agent={_dbg_agent} "
                        f"cur_lane={_dbg_cur_lane} orig_lane={_dbg_st.original_lane_id} "
                        f"offset={_dbg_offset:.2f} "
                        f"passed={_dbg_st.passed_predecessor} returned={_dbg_st.returned_to_lane} "
                        f"phase={_dbg_phase}",
                        flush=True,
                    )
                except Exception:
                    pass

        episode_done = bool(max_steps_hit or any_collision or any_fell or any_lane_edge or platoon_ok)

        if episode_done:
            # Print one compact termination summary for debugging early episode ends.
            print(
                "[episode_end] step={} max_steps_hit={} any_collision={} any_fell={} any_lane_edge={} platoon_ok={}".format(
                    self.step_count,
                    bool(max_steps_hit),
                    bool(any_collision),
                    bool(any_fell),
                    bool(any_lane_edge),
                    bool(platoon_ok),
                ),
                flush=True,
            )
            self._episode_ended = True
            if max_steps_hit:
                for a in self.agents:
                    terminations[a] = False
                    truncations[a] = True
            else:
                for a in self.agents:
                    terminations[a] = True
                    truncations[a] = False
        else:
            for a in self.agents:
                terminations[a] = False
                truncations[a] = False

        if self._episode_ended:
            self.agents = []

        obs: Dict[str, np.ndarray] = {}
        if not self._episode_ended:
            obs = {a: self._get_observation(a) for a in self.possible_agents}
            infos = {k: v for k, v in infos.items() if k == "__common__" or k in obs}
        else:
            infos = {}

        return obs, rewards, terminations, truncations, infos

    # -------------------------------------------------------------------------
    # Vehicles / graph
    # -------------------------------------------------------------------------
    # Agent-to-actor mapping and predecessor graph helpers for the platoon chain.
    def _vehicle(self, agent: str) -> carla.Vehicle:
        if agent == "follower_1":
            assert self.follower_1_vehicle is not None
            return self.follower_1_vehicle
        if agent == "follower_2":
            assert self.num_followers >= 2 and self.follower_2_vehicle is not None
            return self.follower_2_vehicle
        raise ValueError("unknown agent: {}".format(agent))

    def _predecessor(self, agent: str) -> carla.Vehicle:
        if agent == "follower_1":
            assert self.leader_vehicle is not None
            return self.leader_vehicle
        assert self.follower_1_vehicle is not None
        return self.follower_1_vehicle

    def _platoon_vehicle_ids(self) -> List[int]:
        ids = []
        if self.leader_vehicle:
            ids.append(self.leader_vehicle.id)
        if self.follower_1_vehicle:
            ids.append(self.follower_1_vehicle.id)
        if self.follower_2_vehicle:
            ids.append(self.follower_2_vehicle.id)
        return ids

    # -------------------------------------------------------------------------
    # CARLA
    # -------------------------------------------------------------------------
    # CARLA world lifecycle: connect, spawn actors/sensors, and cleanup.
    def _connect_carla(self):
        if self.client is None:
            self.client = carla.Client(self.host, self.port)
            self.client.set_timeout(10.0)
            self.world = self.client.get_world()
            self.map = self.world.get_map()
            settings = self.world.get_settings()
            settings.synchronous_mode = True
            settings.fixed_delta_seconds = float(self.FIXED_DELTA_SECONDS)
            self.world.apply_settings(settings)

    def _spawn_vehicles(self):
        assert self.world is not None and self.map is not None
        bp_lib = self.world.get_blueprint_library()
        vehicle_bp = bp_lib.filter("vehicle.tesla.model3")[0]

        spawn_points = self.map.get_spawn_points()
        if not spawn_points:
            raise RuntimeError("No spawn points")

        n_total = self.num_followers + 1
        self.leader_vehicle = None
        self.follower_1_vehicle = None
        self.follower_2_vehicle = None

        if self.spawn_indices is not None:
            if len(self.spawn_indices) != n_total:
                raise ValueError(
                    "spawn_indices must have length {} (leader + {} followers), got {}".format(
                        n_total,
                        self.num_followers,
                        len(self.spawn_indices),
                    )
                )
            idxs = [int(i) % len(spawn_points) for i in self.spawn_indices]
            leader_tf = spawn_points[idxs[0]]
            leader_tf.location.z += self.VEHICLE_SPAWN_HEIGHT_OFFSET
            self.leader_vehicle = self.world.try_spawn_actor(vehicle_bp, leader_tf)
            if self.leader_vehicle is None:
                raise RuntimeError("Failed to spawn leader at explicit index {}".format(idxs[0]))
            for fi in range(self.num_followers):
                f_tf = spawn_points[idxs[1 + fi]]
                f_tf.location.z += self.VEHICLE_SPAWN_HEIGHT_OFFSET
                veh = self.world.try_spawn_actor(vehicle_bp, f_tf)
                if veh is None:
                    self._safe_destroy(self.leader_vehicle)
                    raise RuntimeError(
                        "Failed to spawn follower_{} at explicit index {}".format(fi + 1, idxs[1 + fi])
                    )
                if fi == 0:
                    self.follower_1_vehicle = veh
                else:
                    self.follower_2_vehicle = veh
        else:
            f1_spawn = spawn_points[self.spawn_index % len(spawn_points)]
            f1_wp = self.map.get_waypoint(f1_spawn.location)
            if f1_wp is None:
                raise RuntimeError("Bad spawn waypoint")

            leader_wp = f1_wp
            d = 0.0
            while d < self.LEADER_SPAWN_OFFSET:
                nxt = leader_wp.next(2.0)
                if not nxt:
                    break
                leader_wp = nxt[0]
                d += 2.0

            leader_tf = leader_wp.transform
            leader_tf.location.z += self.VEHICLE_SPAWN_HEIGHT_OFFSET

            f1_spawn.location.z += self.VEHICLE_SPAWN_HEIGHT_OFFSET

            self.leader_vehicle = self.world.try_spawn_actor(vehicle_bp, leader_tf)
            if self.leader_vehicle is None:
                raise RuntimeError("Failed to spawn leader")

            self.follower_1_vehicle = self.world.try_spawn_actor(vehicle_bp, f1_spawn)
            if self.follower_1_vehicle is None:
                self._safe_destroy(self.leader_vehicle)
                raise RuntimeError("Failed to spawn follower_1")

            if self.num_followers >= 2:
                f1_tf = f1_spawn
                fwd = f1_tf.get_forward_vector()
                behind_loc = carla.Location(
                    x=f1_tf.location.x - fwd.x * self.FOLLOWER2_BACK_OFFSET,
                    y=f1_tf.location.y - fwd.y * self.FOLLOWER2_BACK_OFFSET,
                    z=f1_tf.location.z,
                )
                f2_wp = self.map.get_waypoint(
                    behind_loc, project_to_road=True, lane_type=carla.LaneType.Driving
                )
                if f2_wp is None:
                    self._safe_destroy(self.leader_vehicle)
                    self._safe_destroy(self.follower_1_vehicle)
                    raise RuntimeError("Could not place follower_2 behind follower_1")
                f2_tf = f2_wp.transform
                f2_tf.location.z += self.VEHICLE_SPAWN_HEIGHT_OFFSET
                self.follower_2_vehicle = self.world.try_spawn_actor(vehicle_bp, f2_tf)
                if self.follower_2_vehicle is None:
                    self._safe_destroy(self.leader_vehicle)
                    self._safe_destroy(self.follower_1_vehicle)
                    raise RuntimeError("Failed to spawn follower_2")

        self.leader_vehicle.set_autopilot(False)
        self.follower_1_vehicle.set_autopilot(False)
        if self.follower_2_vehicle is not None:
            self.follower_2_vehicle.set_autopilot(False)

        collision_bp = bp_lib.find("sensor.other.collision")
        for agent in self.possible_agents:
            veh = self._vehicle(agent)
            sens = self.world.spawn_actor(collision_bp, carla.Transform(), attach_to=veh)

            def _cb(event, aid=agent):
                self._collision_flags[aid] = True

            sens.listen(_cb)
            self.collision_sensors[agent] = sens

        for _ in range(10):
            self.world.tick()

    def _safe_destroy(self, actor):
        if actor is None:
            return
        try:
            actor.destroy()
        except Exception:
            pass

    def _cleanup(self):
        self._platoon_leader = None
        self._platoon_followers = []
        self._platoon_config = None

        for s in self.collision_sensors.values():
            try:
                s.destroy()
            except Exception:
                pass
        self.collision_sensors.clear()

        for v in [self.follower_1_vehicle, self.follower_2_vehicle, self.leader_vehicle]:
            self._safe_destroy(v)

        self.follower_1_vehicle = None
        self.follower_2_vehicle = None
        self.leader_vehicle = None

        if self.world is not None:
            try:
                settings = self.world.get_settings()
                settings.synchronous_mode = False
                self.world.apply_settings(settings)
            except Exception:
                pass

    # -------------------------------------------------------------------------
    # Geometry / obs
    # -------------------------------------------------------------------------
    # Kinematics/geometry helpers and observation + global-state feature builders.
    @staticmethod
    def _speed_kmh(vehicle) -> float:
        vel = vehicle.get_velocity()
        return 3.6 * math.sqrt(vel.x**2 + vel.y**2 + vel.z**2)

    @staticmethod
    def _dist(a, b) -> float:
        la = a.get_location()
        lb = b.get_location()
        return math.sqrt((la.x - lb.x) ** 2 + (la.y - lb.y) ** 2 + (la.z - lb.z) ** 2)

    def _waypoint(self, location):
        try:
            return self.map.get_waypoint(location, project_to_road=True, lane_type=carla.LaneType.Driving)
        except TypeError:
            return self.map.get_waypoint(location)

    @staticmethod
    def _norm_angle_deg(angle: float) -> float:
        while angle > 180:
            angle -= 360
        while angle < -180:
            angle += 360
        return angle

    def _predecessor_behind(self, ego: carla.Vehicle, pred: carla.Vehicle) -> bool:
        ego_tf = ego.get_transform()
        ego_loc = ego_tf.location
        pred_loc = pred.get_location()
        forward = ego_tf.get_forward_vector()
        to_p = carla.Vector3D(pred_loc.x - ego_loc.x, pred_loc.y - ego_loc.y, 0.0)
        dot = forward.x * to_p.x + forward.y * to_p.y
        return dot < self.LEADER_BEHIND_DISTANCE

    def _get_local_observation(self, agent: str) -> np.ndarray:
        st = self._follower_state[agent]
        try:
            ego = self._vehicle(agent)
            pred = self._predecessor(agent)
            leader = self.leader_vehicle
            if leader is None:
                raise RuntimeError("Leader vehicle missing")

            ego_speed = self._speed_kmh(ego)
            pred_speed = self._speed_kmh(pred)
            leader_speed = self._speed_kmh(leader)
            distance_pred = self._dist(ego, pred)
            distance_leader = self._dist(ego, leader)

            rel_speed_pred = ego_speed - pred_speed
            rel_speed_leader = ego_speed - leader_speed
            leader_stopped = 1.0 if leader_speed < 1.0 else 0.0

            left_avail = 1.0 if self._lane_available(ego, "left") else 0.0
            left_clear = 1.0 if self._lane_clear(ego, "left") else 0.0
            right_avail = 1.0 if self._lane_available(ego, "right") else 0.0
            right_clear = 1.0 if self._lane_clear(ego, "right") else 0.0
            lane_pos = self._lane_position(ego)

            ego_wp = self._waypoint(ego.get_location())
            ego_lane_id = ego_wp.lane_id if ego_wp else 0
            original_lane_id = st.original_lane_id if st.original_lane_id is not None else ego_lane_id

            target_side = self._target_lane_side(agent)
            rear_dist, rear_rel_speed, front_dist, front_rel_speed = self._nearest_target_lane_vehicle_features(
                ego, target_side
            )

            # follower_1=0.0, follower_2=1.0 (single-follower episodes pad the critic with zeros)
            platoon_position_index = 0.0 if agent == "follower_1" else 1.0

            return np.array(
                [
                    min(ego_speed / self.MAX_SPEED, 1.0),
                    math.tanh(float(ego_lane_id) / 10.0),
                    math.tanh(float(original_lane_id) / 10.0),
                    lane_pos,
                    1.0 if st.lane_change_active else 0.0,
                    min(distance_pred / self.MAX_DISTANCE, 1.0),
                    max(-1.0, min(1.0, rel_speed_pred / self.MAX_SPEED)),
                    min(distance_leader / self.MAX_DISTANCE, 1.0),
                    max(-1.0, min(1.0, rel_speed_leader / self.MAX_SPEED)),
                    leader_stopped,
                    left_avail,
                    left_clear,
                    right_avail,
                    right_clear,
                    rear_dist,
                    rear_rel_speed,
                    front_dist,
                    front_rel_speed,
                    platoon_position_index,
                ],
                dtype=np.float32,
            )
        except RuntimeError:
            # If CARLA actor is temporarily invalid/destroyed, return safe default observation.
            return np.zeros(self._local_obs_space.shape, dtype=np.float32)

    def _get_global_state(self) -> np.ndarray:
        def _norm(v: float, s: float) -> float:
            if s <= 0.0:
                return 0.0
            return max(-1.0, min(1.0, v / s))

        try:
            local_f1 = self._get_local_observation("follower_1")
            if self.num_followers >= 2:
                local_f2 = self._get_local_observation("follower_2")
            else:
                local_f2 = np.zeros(self._local_obs_space.shape, dtype=np.float32)
            local_concat = np.concatenate([local_f1, local_f2], axis=0)  # 38

            assert self.leader_vehicle is not None
            assert self.follower_1_vehicle is not None

            leader_speed = self._speed_kmh(self.leader_vehicle)
            leader_wp = self._waypoint(self.leader_vehicle.get_location())
            leader_lane_norm = _norm(float(leader_wp.lane_id if leader_wp else 0), 10.0)
            leader_stopped = 1.0 if leader_speed < 1.0 else 0.0
            dist_leader_to_f1 = min(
                self._dist(self.leader_vehicle, self.follower_1_vehicle) / self.MAX_DISTANCE, 1.0
            )
            leader_state = np.array(
                [
                    min(leader_speed / self.MAX_SPEED, 1.0),
                    leader_lane_norm,
                    leader_stopped,
                    dist_leader_to_f1,
                ],
                dtype=np.float32,
            )  # 4

            # Platoon ordering / spacing features.
            l_ahead_f1 = 1.0 if self._is_ahead(self.leader_vehicle, self.follower_1_vehicle) else 0.0
            if self.follower_2_vehicle is not None:
                f1_ahead_f2 = (
                    1.0 if self._is_ahead(self.follower_1_vehicle, self.follower_2_vehicle) else 0.0
                )
                f1_f2_gap = min(
                    self._dist(self.follower_1_vehicle, self.follower_2_vehicle) / self.MAX_DISTANCE, 1.0
                )
            else:
                f1_ahead_f2 = 0.0
                f1_f2_gap = 0.0
            ordering = np.array([l_ahead_f1, f1_ahead_f2, f1_f2_gap], dtype=np.float32)  # 3

            lane_occ = self._lane_occupancy_around_platoon()  # 6
            any_overtaking = np.array([1.0 if self._any_overtaking_active() else 0.0], dtype=np.float32)  # 1
            traffic_density = np.array([self._global_traffic_density_flag()], dtype=np.float32)  # 1
            failure_type = self._failure_type_vector()  # 5 (none, collision, fell_off, max_steps, destroyed/other)
            failure_timer = np.array([self._failure_timer_norm()], dtype=np.float32)  # 1

            state = np.concatenate(
                [
                    local_concat,   # 38
                    leader_state,   # 4
                    ordering,       # 3
                    lane_occ,       # 6
                    any_overtaking, # 1
                    traffic_density,# 1
                    failure_type,   # 5
                    failure_timer,  # 1
                ],
                axis=0,
            )
            if state.shape[0] != 58:
                return np.zeros((58,), dtype=np.float32)
            return state.astype(np.float32)
        except Exception:
            return np.zeros((58,), dtype=np.float32)

    def _get_observation(self, agent: str) -> Dict[str, np.ndarray]:
        local_obs = self._get_local_observation(agent)
        global_state = self._get_global_state()
        return {"obs": local_obs, "state": global_state}

    def _is_ahead(self, front: carla.Vehicle, back: carla.Vehicle) -> bool:
        back_tf = back.get_transform()
        back_loc = back_tf.location
        front_loc = front.get_location()
        fwd = back_tf.get_forward_vector()
        rel = carla.Vector3D(front_loc.x - back_loc.x, front_loc.y - back_loc.y, 0.0)
        return (fwd.x * rel.x + fwd.y * rel.y) > 0.0

    def _lane_occupancy_around_platoon(self) -> np.ndarray:
        # left/right/center x front/rear occupancy around follower_1.
        occ = np.zeros((6,), dtype=np.float32)
        if self.world is None or self.follower_1_vehicle is None:
            return occ

        ego = self.follower_1_vehicle
        ego_loc = ego.get_location()
        ego_wp = self._waypoint(ego_loc)
        if not ego_wp:
            return occ

        left_wp = ego_wp.get_left_lane()
        right_wp = ego_wp.get_right_lane()
        lane_ids = {
            "left": left_wp.lane_id if left_wp and left_wp.lane_type == carla.LaneType.Driving else None,
            "center": ego_wp.lane_id,
            "right": right_wp.lane_id if right_wp and right_wp.lane_type == carla.LaneType.Driving else None,
        }

        ego_tf = ego.get_transform()
        fwd = ego_tf.get_forward_vector()
        platoon_ids = set(self._platoon_vehicle_ids())
        max_count = 3.0

        vehicles = self.world.get_actors().filter("vehicle.*")
        for v in vehicles:
            if v.id == ego.id or v.id in platoon_ids:
                continue
            v_loc = v.get_location()
            if self._dist(ego, v) > self.LANE_CLEAR_DISTANCE:
                continue
            v_wp = self._waypoint(v_loc)
            if not v_wp or v_wp.road_id != ego_wp.road_id:
                continue

            lane_key = None
            if lane_ids["left"] is not None and v_wp.lane_id == lane_ids["left"]:
                lane_key = "left"
            elif v_wp.lane_id == lane_ids["center"]:
                lane_key = "center"
            elif lane_ids["right"] is not None and v_wp.lane_id == lane_ids["right"]:
                lane_key = "right"
            if lane_key is None:
                continue

            rel = carla.Vector3D(v_loc.x - ego_loc.x, v_loc.y - ego_loc.y, 0.0)
            signed = fwd.x * rel.x + fwd.y * rel.y
            front_idx = {"left": 0, "center": 2, "right": 4}[lane_key]
            rear_idx = front_idx + 1
            if signed >= 0.0:
                occ[front_idx] = min(occ[front_idx] + 1.0 / max_count, 1.0)
            else:
                occ[rear_idx] = min(occ[rear_idx] + 1.0 / max_count, 1.0)
        return occ

    def _any_overtaking_active(self) -> bool:
        s1 = self._follower_state["follower_1"]
        o1 = (
            s1.lane_change_active
            or (s1.passed_predecessor and not s1.returned_to_lane)
        )
        if self.num_followers < 2:
            return bool(o1)
        s2 = self._follower_state["follower_2"]
        return bool(
            o1
            or s2.lane_change_active
            or (s2.passed_predecessor and not s2.returned_to_lane)
        )

    def _failure_type_vector(self) -> np.ndarray:
        # [none, collision, fell_off, max_steps, other]
        none = 1.0
        collision = 1.0 if any(self._collision_flags.values()) else 0.0
        fell = 1.0 if any(self._fell_off_flags.values()) else 0.0
        max_steps = 1.0 if self.step_count >= self.max_episode_steps else 0.0
        other = 0.0
        if collision or fell or max_steps:
            none = 0.0
        return np.array([none, collision, fell, max_steps, other], dtype=np.float32)

    def _failure_timer_norm(self) -> float:
        # Simple proxy: elapsed episode fraction, useful when failure flags activate.
        if self.max_episode_steps <= 0:
            return 0.0
        return min(float(self.step_count) / float(self.max_episode_steps), 1.0)

    def _global_traffic_density_flag(self) -> float:
        if self.world is None or self.follower_1_vehicle is None:
            return 0.0
        center = self.follower_1_vehicle.get_location()
        platoon_ids = set(self._platoon_vehicle_ids())
        nearby = 0
        vehicles = self.world.get_actors().filter("vehicle.*")
        for v in vehicles:
            if v.id in platoon_ids:
                continue
            loc = v.get_location()
            d = math.sqrt((loc.x - center.x) ** 2 + (loc.y - center.y) ** 2)
            if d <= 50.0:
                nearby += 1
        return 1.0 if nearby >= 8 else 0.0

    def _lane_available(self, ego: carla.Vehicle, side: str) -> bool:
        wp = self._waypoint(ego.get_location())
        if not wp:
            return False
        adj = wp.get_left_lane() if side == "left" else wp.get_right_lane()
        return bool(adj and adj.lane_type == carla.LaneType.Driving)

    def _lane_clear(self, ego: carla.Vehicle, side: str, check_distance: Optional[float] = None) -> bool:
        if check_distance is None:
            check_distance = self.LANE_CLEAR_DISTANCE

        ego_loc = ego.get_location()
        ego_wp = self._waypoint(ego_loc)
        if not ego_wp:
            return False

        adj_wp = ego_wp.get_left_lane() if side == "left" else ego_wp.get_right_lane()
        if not adj_wp or adj_wp.lane_type != carla.LaneType.Driving:
            return False

        adj_lane_id = adj_wp.lane_id
        adj_road_id = adj_wp.road_id

        ego_tf = ego.get_transform()
        fwd = ego_tf.get_forward_vector()

        vehicles = self.world.get_actors().filter("vehicle.*")
        for v in vehicles:
            if v.id == ego.id:
                continue

            v_loc = v.get_location()
            if self._dist(ego, v) > check_distance:
                continue

            v_wp = self._waypoint(v_loc)
            if not v_wp:
                continue

            if v_wp.road_id != adj_road_id or v_wp.lane_id != adj_lane_id:
                continue

            lane_center = adj_wp.transform.location
            lateral = math.sqrt((v_loc.x - lane_center.x) ** 2 + (v_loc.y - lane_center.y) ** 2)
            if lateral > self.LANE_CLEAR_LATERAL_TOL:
                continue

            rel = carla.Vector3D(v_loc.x - ego_loc.x, v_loc.y - ego_loc.y, 0.0)
            signed = fwd.x * rel.x + fwd.y * rel.y
            if abs(signed) < check_distance:
                return False

        return True

    def _advance_waypoint_along_travel(
        self, ego: carla.Vehicle, wp: Any, step_distance: float
    ) -> Optional[Any]:
        """Move forward along a lane in the vehicle's travel direction (same as platoon_controller)."""
        try:
            veh_yaw = ego.get_transform().rotation.yaw
            lane_yaw = wp.transform.rotation.yaw
            yaw_diff = abs(self._norm_angle_deg(lane_yaw - veh_yaw))
            if yaw_diff <= 90:
                nxt = wp.next(step_distance)
            else:
                nxt = wp.previous(step_distance)
            return nxt[0] if nxt else None
        except Exception:
            try:
                nxt = wp.next(step_distance)
                return nxt[0] if nxt else None
            except Exception:
                return None

    def _map_gate_allows_lane_change(self, ego: carla.Vehicle, side: str, debug: bool = False) -> bool:
        """
        Map-based gate before building a lane-change path: junction, lane type, markings,
        direction match, oncoming (left), clearance.
        """
        if side not in ("left", "right"):
            if debug:
                print(f"[map_gate] FAIL: invalid side={side}", flush=True)
            return False
        wp = self._waypoint(ego.get_location())
        if not wp:
            if debug:
                print("[map_gate] FAIL: no waypoint", flush=True)
            return False
        if bool(getattr(wp, "is_junction", False)) and not self.ignore_junction_lane_change_gate:
            if debug:
                print("[map_gate] FAIL: is_junction", flush=True)
            return False
        adj = wp.get_left_lane() if side == "left" else wp.get_right_lane()
        if not adj or adj.lane_type != carla.LaneType.Driving:
            if debug:
                print(f"[map_gate] FAIL: no adjacent Driving lane (adj={adj})", flush=True)
            return False

        ego_yaw = ego.get_transform().rotation.yaw
        adj_yaw = adj.transform.rotation.yaw
        oncoming_left = side == "left" and (wp.lane_id * adj.lane_id < 0)
        if oncoming_left and not self.allow_oncoming_overtake:
            if debug:
                print(
                    f"[map_gate] FAIL: oncoming_left={oncoming_left} but allow_oncoming_overtake={self.allow_oncoming_overtake}",
                    flush=True,
                )
            return False
        yaw_diff = abs(self._norm_angle_deg(adj_yaw - ego_yaw))
        if (not oncoming_left) and yaw_diff > 90:
            if debug:
                print(f"[map_gate] FAIL: yaw_diff={yaw_diff:.1f} > 90", flush=True)
            return False

        # Check CARLA lane markings (solid lines) unless we're ignoring them for curriculum
        if not self.ignore_lane_markings:
            try:
                lc_raw = str(getattr(wp, "lane_change", "")).lower()
                if side == "left":
                    if "left" not in lc_raw and "both" not in lc_raw:
                        if debug:
                            print(f"[map_gate] FAIL: lane_change={lc_raw} doesn't allow left", flush=True)
                        return False
                if side == "right":
                    if "right" not in lc_raw and "both" not in lc_raw:
                        if debug:
                            print(f"[map_gate] FAIL: lane_change={lc_raw} doesn't allow right", flush=True)
                        return False
            except Exception:
                pass

        clear = self._lane_clear(ego, side)
        if not clear and debug:
            print("[map_gate] FAIL: lane not clear", flush=True)
        return bool(clear)

    def _build_planned_lane_change_path(self, ego: carla.Vehicle, side: str) -> List[Any]:
        """Build waypoint path for overtake/return following road curvature."""
        step = float(self.LC_PATH_STEP_M)
        path: List[Any] = []
        start_wp = self._waypoint(ego.get_location())
        if not start_wp:
            return []

        # Return phase: use a short return path on the requested side (left/right).
        st_for_ego: Optional[FollowerControlState] = None
        try:
            for agent in self.agents:
                veh = self._vehicle(agent)
                if veh.id == ego.id:
                    st_for_ego = self._follower_state.get(agent)
                    break
        except Exception:
            st_for_ego = None
        is_return = bool(
            st_for_ego
            and st_for_ego.passed_predecessor
            and not st_for_ego.returned_to_lane
        )

        if is_return and side in ("left", "right"):
            current_wp = start_wp

            traveled = 0.0
            while traveled < float(self.LC_PATH_RETURN_LEAD_M):
                nxt = self._advance_waypoint_along_travel(ego, current_wp, step)
                if not nxt:
                    break
                current_wp = nxt
                path.append(current_wp)
                traveled += step

            adj_wp = current_wp.get_left_lane() if side == "left" else current_wp.get_right_lane()
            if not adj_wp or adj_wp.lane_type != carla.LaneType.Driving:
                return []

            current_wp = self._advance_waypoint_along_travel(ego, adj_wp, step)
            if not current_wp:
                return []

            path.append(current_wp)

            traveled = 0.0
            while traveled < float(self.LC_PATH_RETURN_FORWARD_M):
                nxt = self._advance_waypoint_along_travel(ego, current_wp, step)
                if not nxt:
                    break
                current_wp = nxt
                path.append(current_wp)
                traveled += step

            return path

        if side == "left":
            current_wp = start_wp
            traveled = 0.0
            while traveled < float(self.LC_PATH_IN_LANE_LEAD_M):
                nxt = self._advance_waypoint_along_travel(ego, current_wp, step)
                if not nxt:
                    return []
                current_wp = nxt
                path.append(current_wp)
                traveled += step

            left_wp = current_wp.get_left_lane()
            if not left_wp or left_wp.lane_type != carla.LaneType.Driving:
                return []
            oncoming = current_wp.lane_id * left_wp.lane_id < 0
            if oncoming and not self.allow_oncoming_overtake:
                return []

            current_wp = self._advance_waypoint_along_travel(ego, left_wp, step)
            if not current_wp:
                return []
            path.append(current_wp)

            traveled = 0.0
            while traveled < float(self.LC_PATH_PASS_FORWARD_M):
                nxt = self._advance_waypoint_along_travel(ego, current_wp, step)
                if not nxt:
                    break
                current_wp = nxt
                path.append(current_wp)
                traveled += step
            return path

        if side == "right":
            current_wp = start_wp
            # Lead-in: advance in current lane first for a smooth entry into return
            traveled = 0.0
            while traveled < float(self.LC_PATH_RETURN_LEAD_M):
                nxt = self._advance_waypoint_along_travel(ego, current_wp, step)
                if not nxt:
                    break
                current_wp = nxt
                path.append(current_wp)
                traveled += step

            right_wp = current_wp.get_right_lane()
            if not right_wp or right_wp.lane_type != carla.LaneType.Driving:
                return []
            current_wp = self._advance_waypoint_along_travel(ego, right_wp, step)
            if not current_wp:
                return []
            path.append(current_wp)
            traveled = 0.0
            while traveled < float(self.LC_PATH_RETURN_FORWARD_M):
                nxt = self._advance_waypoint_along_travel(ego, current_wp, step)
                if not nxt:
                    break
                current_wp = nxt
                path.append(current_wp)
                traveled += step
            return path

        return []

    def _leader_stop_trigger_ready(self) -> bool:
        """
        Ensure we only trigger the curriculum stop when follower_1 can actually
        initiate the intended left overtake (adjacent driving lane exists + clear).
        """
        if self.follower_1_vehicle is None:
            return True
        ego = self.follower_1_vehicle
        return bool(self._lane_available(ego, "left") and self._lane_clear(ego, "left"))

    def _clear_planned_lane_change_path(self, st: FollowerControlState) -> None:
        print(
            f"[CLEAR_PATH] step={self.step_count} "
            f"active={st.lane_change_active} target={st.lane_change_target} "
            f"passed={st.passed_predecessor} returned={st.returned_to_lane} "
            f"path_idx={st.lane_change_path_idx}/{len(st.lane_change_path)}",
            flush=True,
        )
        st.lane_change_path = []
        st.lane_change_path_idx = 0

    def _target_lane_side(self, agent: str) -> Optional[str]:
        st = self._follower_state[agent]
        if st.lane_change_active and st.lane_change_target in ("left", "right"):
            return st.lane_change_target

        ego = self._vehicle(agent)
        pred = self._predecessor(agent)
        pred_speed = self._speed_kmh(pred)

        # Heuristic for local observation: if predecessor is stopped, prefer a clear side.
        if pred_speed < 1.0:
            if self._lane_available(ego, "left") and self._lane_clear(ego, "left"):
                return "left"
            if self._lane_available(ego, "right") and self._lane_clear(ego, "right"):
                return "right"

        return None

    def _is_roadside_contact(self, ego: carla.Vehicle) -> bool:
        """
        Hard roadside/lane-edge contact check.
        Treat as contact when the vehicle center is too close to lane boundaries,
        or when no valid driving waypoint is available.
        """
        try:
            loc = ego.get_location()
            wp = self._waypoint(loc)
            if not wp:
                return True
            if getattr(wp, "lane_type", carla.LaneType.Driving) != carla.LaneType.Driving:
                return True

            lane_width = float(getattr(wp, "lane_width", 3.5) or 3.5)
            half_width = max(0.5, lane_width * 0.5)
            tf = wp.transform
            center = tf.location
            yaw_rad = math.radians(tf.rotation.yaw + 90.0)
            right_x = math.cos(yaw_rad)
            right_y = math.sin(yaw_rad)
            dx = loc.x - center.x
            dy = loc.y - center.y
            lateral_offset = dx * right_x + dy * right_y

            # 90% of half-lane width acts as a hard roadside-edge contact threshold.
            return abs(lateral_offset) >= (0.9 * half_width)
        except RuntimeError:
            return True
        except Exception:
            return False

    def _update_lane_edge_contact(self, agent: str, contact: bool) -> None:
        if contact:
            self._lane_edge_contact_counts[agent] = int(self._lane_edge_contact_counts.get(agent, 0)) + 1
        else:
            self._lane_edge_contact_counts[agent] = 0
        if self._lane_edge_contact_counts[agent] >= int(self.LANE_EDGE_CONTACT_STEPS):
            self._lane_edge_flags[agent] = True

    def _conflicting_lane_change_rejections(self, actions: Dict[str, int]) -> Set[str]:
        """Reject new requests that would make followers overtake in opposite directions."""
        if self.num_followers < 2:
            return set()

        targets: Dict[str, str] = {}
        requested: Set[str] = set()
        for agent in self.agents:
            act = int(actions.get(agent, 0))
            if act in (1, 2):
                targets[agent] = "left" if act == 1 else "right"
                requested.add(agent)
                continue

            st = self._follower_state.get(agent)
            if st and st.lane_change_active and st.lane_change_target in ("left", "right"):
                targets[agent] = st.lane_change_target

        if targets.get("follower_1") in ("left", "right") and targets.get("follower_2") in ("left", "right"):
            if targets["follower_1"] != targets["follower_2"]:
                return requested
        return set()

    def _apply_rl_rule_lane_change_assist(self, agent: str, action: int) -> int:
        """
        RL mode assist: use the rule-based stopped-leader lane-change decision.

        The learned policy still runs, but if follower_1 is stuck behind a stopped
        leader long enough, this overrides FOLLOW with a safe left lane-change and
        later a right return. This keeps --follower-control rl while avoiding a
        degenerate always-follow policy in the blocked-leader curriculum.
        """
        if not self.rl_rule_lane_change_assist or self.follower_control != "rl":
            return action
        if agent != "follower_1":
            # In hybrid curriculum, lane changes are rule-assisted. Prevent early
            # random exploration from making trailing followers turn left at spawn.
            return 0 if action in (1, 2) else action

        st = self._follower_state[agent]
        ego = self._vehicle(agent)
        pred = self._predecessor(agent)
        pred_speed = self._speed_kmh(pred)

        if agent == "follower_1" and self.step_count % 5 == 0:
            ego_wp = self._waypoint(ego.get_location())
            pred_behind = self._predecessor_behind(ego, pred)
            print(
                "[state_debug] step={} active={} target={} passed={} returned={} "
                "path_idx={}/{} ego_lane={} orig_lane={} pred_behind={} dist_pred={:.1f} speed={:.1f}".format(
                    self.step_count,
                    st.lane_change_active,
                    st.lane_change_target,
                    st.passed_predecessor,
                    st.returned_to_lane,
                    st.lane_change_path_idx,
                    len(st.lane_change_path),
                    ego_wp.lane_id if ego_wp else None,
                    st.original_lane_id,
                    pred_behind,
                    self._dist(ego, pred),
                    self._speed_kmh(ego),
                ),
                flush=True,
            )

        if pred_speed < 1.0:
            if st.leader_stopped_since_step is None:
                st.leader_stopped_since_step = self.step_count
        else:
            st.leader_stopped_since_step = None

        if st.passed_predecessor and not st.returned_to_lane:
            self._return_side_this_step[agent] = None
            in_original = self._in_original_lane(ego, st)
            center_offset = self._lane_center_offset_m(ego)

            if in_original:
                if self.step_count % 10 == 0:
                    wp = self._waypoint(ego.get_location())
                    left = wp.get_left_lane() if wp else None
                    right = wp.get_right_lane() if wp else None
                    print(
                        f"[return] step={self.step_count} side=none "
                        f"in_original=True cur_lane={getattr(wp, 'lane_id', None) if wp else None} "
                        f"orig_lane={st.original_lane_id} "
                        f"left_lane={getattr(left, 'lane_id', None) if left else None} "
                        f"right_lane={getattr(right, 'lane_id', None) if right else None} "
                        f"center_offset={center_offset:.2f}",
                        flush=True,
                    )
                return 0

            # ADD RETURN DELAY HERE
            passed_step = st.passed_predecessor_step
            if passed_step is not None:
                steps_since_pass = self.step_count - int(passed_step)
            else:
                steps_since_pass = 0

            ego_tf = ego.get_transform()
            ego_loc = ego_tf.location
            pred_loc = pred.get_location()
            ego_fwd = ego_tf.get_forward_vector()
            rel_to_pred = carla.Vector3D(
                pred_loc.x - ego_loc.x,
                pred_loc.y - ego_loc.y,
                0.0,
            )
            signed_pred_distance = ego_fwd.x * rel_to_pred.x + ego_fwd.y * rel_to_pred.y

            # After passing, predecessor should be behind, so signed distance is negative.
            clearance_behind_m = -float(signed_pred_distance)

            return_delay_ok = (
                steps_since_pass >= int(self.RETURN_AFTER_PASS_DELAY_STEPS)
                and (
                    clearance_behind_m >= float(self.RETURN_AFTER_PASS_CLEARANCE_M)
                    or steps_since_pass >= int(self.RETURN_AFTER_PASS_MAX_DELAY_STEPS)
                )
            )

            if not return_delay_ok:
                if self.step_count % 5 == 0:
                    wp_dbg = self._waypoint(ego.get_location())
                    print(
                        f"[return_delay] step={self.step_count} "
                        f"steps_since_pass={steps_since_pass} "
                        f"clearance_behind={clearance_behind_m:.1f}m "
                        f"cur_lane={getattr(wp_dbg, 'lane_id', None) if wp_dbg else None} "
                        f"orig_lane={st.original_lane_id}",
                        flush=True,
                    )
                return 0

            wp = self._waypoint(ego.get_location())
            left = wp.get_left_lane() if wp else None
            right = wp.get_right_lane() if wp else None

            chosen_side: Optional[str] = None
            # Return to the original lane according to CARLA topology.
            # In an oncoming-lane overtake, CARLA's get_left_lane()/get_right_lane()
            # can look opposite to the human/camera view.
            if wp and self._adjacent_lane_matches_original(wp, "right", st):
                chosen_side = "right"
            elif wp and self._adjacent_lane_matches_original(wp, "left", st):
                chosen_side = "left"

            side_avail = bool(chosen_side and self._lane_available(ego, chosen_side))
            side_clear = bool(chosen_side and self._lane_clear(ego, chosen_side))

            if self.step_count % 10 == 0:
                print(
                    f"[return] step={self.step_count} carla_return_side={chosen_side} "
                    f"in_original={in_original} "
                    f"road={getattr(wp, 'road_id', None) if wp else None} "
                    f"cur_lane={getattr(wp, 'lane_id', None) if wp else None}, "
                    f"orig_lane={st.original_lane_id}, "
                    f"left_lane={getattr(left, 'lane_id', None) if left else None}, "
                    f"right_lane={getattr(right, 'lane_id', None) if right else None}, "
                    f"left_avail={self._lane_available(ego, 'left')} "
                    f"left_clear={self._lane_clear(ego, 'left')} "
                    f"right_avail={self._lane_available(ego, 'right')} "
                    f"right_clear={self._lane_clear(ego, 'right')} "
                    f"center_offset={center_offset:.2f}",
                    flush=True,
                )

            if chosen_side and side_avail and side_clear:
                self._return_side_this_step[agent] = chosen_side
                action_id = 1 if chosen_side == "left" else 2
                self._rule_assist_actions[agent] = action_id
                return action_id

            return 0
          
        if st.lane_change_active and st.lane_change_target == "left":
            phase = "return" if st.passed_predecessor and not st.returned_to_lane else "overtake"
            if self.step_count % 10 == 0:
                print(
                    f"[assist] step={self.step_count} reason=continue_active_left phase={phase}",
                    flush=True,
                )
            self._rule_assist_actions[agent] = 1
            return 1
        if st.lane_change_active and st.lane_change_target == "right":
            self._rule_assist_actions[agent] = 2
            return 2

        stopped_start = st.leader_stopped_since_step
        stopped_long_enough = (
            stopped_start is not None
            and (self.step_count - int(stopped_start)) >= self.rl_rule_stopped_steps
        )
        # Compare by actor ID (not object identity) to avoid CARLA Python wrapper issues.
        pred_is_leader = (
            self.leader_vehicle is not None
            and pred.id == self.leader_vehicle.id
        )
        wp = self._waypoint(ego.get_location())
        already_left_original = bool(
            wp
            and st.original_lane_id is not None
            and wp.lane_id != st.original_lane_id
        )

        already_started_overtake = bool(
            st.lane_change_start_step is not None
            and not st.passed_predecessor
        )

        if already_started_overtake and already_left_original and not st.passed_predecessor:
            # We are already in the overtaking lane but have not passed the leader yet.
            # Keep commanding LEFT so _execute_lane_change() continues/extends the overtake path.
            if self.step_count % 10 == 0:
                print(
                    f"[assist] step={self.step_count} reason=continue_overtake_until_pass "
                    f"(cur_lane={getattr(wp, 'lane_id', None)}, "
                    f"orig_lane={st.original_lane_id}, passed={st.passed_predecessor})",
                    flush=True,
                )
            self._rule_assist_actions[agent] = 1
            return 1
        
        if stopped_long_enough and pred_is_leader:
            # Use _map_gate_allows_lane_change which checks oncoming, lane markings, AND clearance.
            # This ensures the assist only triggers when _execute_lane_change will actually work.
            # Enable debug on first check after threshold to diagnose failures.
            stopped_for = self.step_count - int(stopped_start)
            debug_this_step = stopped_for == self.rl_rule_stopped_steps
            map_gate_ok = self._map_gate_allows_lane_change(ego, "left", debug=debug_this_step)
            if debug_this_step or (self.step_count % 10 == 0):
                print(
                    f"[assist] step={self.step_count} stopped_for={stopped_for} "
                    f"map_gate_ok={map_gate_ok}",
                    flush=True,
                )
            if map_gate_ok:
                print(
                    f"[assist] step={self.step_count} reason=start_left_overtake "
                    f"stopped_for={stopped_for}",
                    flush=True,
                )
                self._rule_assist_actions[agent] = 1
                return 1
        # In the hybrid curriculum, lateral actions are owned by the rule assist.
        # Ignore policy lane-change outputs unless one of the explicit rule
        # phases above selected left/right.
        return 0 if action in (1, 2) else action

    def _nearest_target_lane_vehicle_features(
        self, ego: carla.Vehicle, side: Optional[str]
    ) -> Tuple[float, float, float, float]:
        # Defaults: no nearby vehicles in target lane.
        default = (1.0, 0.0, 1.0, 0.0)
        if side not in ("left", "right"):
            return default

        ego_loc = ego.get_location()
        ego_wp = self._waypoint(ego_loc)
        if not ego_wp:
            return default

        target_wp = ego_wp.get_left_lane() if side == "left" else ego_wp.get_right_lane()
        if not target_wp or target_wp.lane_type != carla.LaneType.Driving:
            return default

        ego_tf = ego.get_transform()
        ego_forward = ego_tf.get_forward_vector()
        ego_speed = self._speed_kmh(ego)

        target_lane_id = target_wp.lane_id
        target_road_id = target_wp.road_id

        platoon_ids = set(self._platoon_vehicle_ids())
        rear_signed = None
        rear_rel_speed = 0.0
        front_signed = None
        front_rel_speed = 0.0

        vehicles = self.world.get_actors().filter("vehicle.*")
        for v in vehicles:
            if v.id == ego.id or v.id in platoon_ids:
                continue

            v_loc = v.get_location()
            v_wp = self._waypoint(v_loc)
            if not v_wp:
                continue
            if v_wp.road_id != target_road_id or v_wp.lane_id != target_lane_id:
                continue

            rel = carla.Vector3D(v_loc.x - ego_loc.x, v_loc.y - ego_loc.y, 0.0)
            signed = ego_forward.x * rel.x + ego_forward.y * rel.y
            if abs(signed) > self.LANE_CLEAR_DISTANCE:
                continue

            v_speed = self._speed_kmh(v)
            if signed < 0.0:
                abs_signed = abs(signed)
                if rear_signed is None or abs_signed < rear_signed:
                    rear_signed = abs_signed
                    rear_rel_speed = v_speed - ego_speed
            else:
                if front_signed is None or signed < front_signed:
                    front_signed = signed
                    front_rel_speed = ego_speed - v_speed

        rear_dist_norm = min((rear_signed if rear_signed is not None else self.LANE_CLEAR_DISTANCE) / self.LANE_CLEAR_DISTANCE, 1.0)
        front_dist_norm = min((front_signed if front_signed is not None else self.LANE_CLEAR_DISTANCE) / self.LANE_CLEAR_DISTANCE, 1.0)
        rear_rel_norm = max(-1.0, min(1.0, rear_rel_speed / self.MAX_SPEED))
        front_rel_norm = max(-1.0, min(1.0, front_rel_speed / self.MAX_SPEED))
        return rear_dist_norm, rear_rel_norm, front_dist_norm, front_rel_norm

    def _in_original_lane(self, ego: carla.Vehicle, st: FollowerControlState) -> bool:
        wp = self._waypoint(ego.get_location())
        if not wp:
            return False

        center_offset = self._lane_center_offset_m(ego)

        # Must be physically centered first
        if center_offset > self.RETURN_LANE_CENTER_TOLERANCE_M:
            return False

        # If we don't know original lane, be conservative
        if st.original_lane_id is None:
            return False

        # Exact match (best case)
        if wp.lane_id == st.original_lane_id:
            return True

        # Fallback: CARLA lane_id can change across segments
        # Accept same-direction lane if centered
        try:
            if wp.lane_id * st.original_lane_id > 0:
                return True
        except Exception:
            pass

        return False

    def _has_original_lane_id(self, ego: carla.Vehicle, st: FollowerControlState) -> bool:
        wp = self._waypoint(ego.get_location())
        return bool(wp and st.original_lane_id is not None and wp.lane_id == st.original_lane_id)

    def _lane_center_offset_m(self, ego: carla.Vehicle) -> float:
        """Lateral distance from the current waypoint lane center, in meters."""
        try:
            loc = ego.get_location()
            wp = self._waypoint(loc)
            if not wp:
                return float("inf")
            center = wp.transform.location
            yaw_rad = math.radians(wp.transform.rotation.yaw + 90.0)
            right_x = math.cos(yaw_rad)
            right_y = math.sin(yaw_rad)
            return abs((loc.x - center.x) * right_x + (loc.y - center.y) * right_y)
        except Exception:
            return float("inf")
        
    def _adjacent_lane_matches_original(
        self, wp: Any, side: str, st: FollowerControlState
    ) -> bool:
        if side not in ("left", "right") or not wp or st.original_lane_id is None:
            return False
        try:
            adj = wp.get_left_lane() if side == "left" else wp.get_right_lane()
        except Exception:
            adj = None
        if not adj or adj.lane_type != carla.LaneType.Driving:
            return False

        # Prefer exact original lane_id match.
        if adj.lane_id == st.original_lane_id:
            return True

        # Optional road_id check can be inspected for debug, but we do not require
        # same road_id because CARLA can change road_id across segments.
        try:
            _ = getattr(adj, "road_id", None)
        except Exception:
            pass

        # Fallback: accept same lane direction/sign.
        try:
            return bool(adj.lane_id * st.original_lane_id > 0)
        except Exception:
            return False

    def _lane_change_complete_by_old_logic(
        self, ego: carla.Vehicle, st: FollowerControlState
    ) -> bool:
        current_wp = self._waypoint(ego.get_location())
        if not current_wp or st.lane_change_target not in ("left", "right"):
            return False

        center_offset = self._lane_center_offset_m(ego)
        centered_enough = center_offset < float(self.RETURN_LANE_CENTER_TOLERANCE_M)

        # RETURN phase:
        # After passing the predecessor, the lane-change side may be "left" or "right"
        # depending on CARLA waypoint topology.
        # Return is complete only when ego itself is back in the original lane.
        if st.passed_predecessor and not st.returned_to_lane:
            return bool(self._in_original_lane(ego, st))

        # OVERTAKE phase:
        # Before passing, left means leaving original lane to overtake.
        if st.lane_change_target == "left":
            ego_speed = self._speed_kmh(ego)
            offset = self._lane_center_offset_m(ego)

            candidate_complete = bool(
                not self._has_original_lane_id(ego, st)
                and self._adjacent_lane_matches_original(current_wp, "right", st)
                and offset < float(self.OVERTAKE_LANE_CENTER_TOLERANCE_M)
                and ego_speed < float(self.OVERTAKE_LANE_STABLE_MAX_SPEED_KMH)
            )

            if candidate_complete:
                st.lane_change_centered_steps += 1
            else:
                st.lane_change_centered_steps = 0

            if self.step_count % 5 == 0:
                print(
                    f"[left_complete_gate] step={self.step_count} "
                    f"cur_lane={getattr(current_wp, 'lane_id', None) if current_wp else None} "
                    f"orig_lane={st.original_lane_id} "
                    f"offset={offset:.2f} speed={ego_speed:.1f} "
                    f"centered_steps={st.lane_change_centered_steps}",
                    flush=True,
                )

            return bool(st.lane_change_centered_steps >= int(self.OVERTAKE_LANE_STABLE_STEPS))

        # Normal right/fallback completion.
        return bool(self._in_original_lane(ego, st))

    def _predecessor_tracking_metrics(self, agent: str) -> Dict[str, Any]:
        ego = self._vehicle(agent)
        pred = self._predecessor(agent)
        ego_wp = self._waypoint(ego.get_location())
        pred_wp = self._waypoint(pred.get_location())
        distance = float(self._dist(ego, pred))
        ego_speed = float(self._speed_kmh(ego))
        pred_speed = float(self._speed_kmh(pred))

        same_lane = bool(
            ego_wp
            and pred_wp
            and ego_wp.road_id == pred_wp.road_id
            and ego_wp.lane_id == pred_wp.lane_id
        )
        lane_offset = 0.0
        if ego_wp and pred_wp:
            lane_offset = float(ego_wp.lane_id - pred_wp.lane_id)

        predecessor_ahead = self._is_ahead(pred, ego)
        st = self._follower_state[agent]
        intentionally_out_of_lane = bool(
            st.lane_change_active
            or st.passed_predecessor
            or st.lane_change_target in ("left", "right")
        )
        platoon_lost = bool(
            distance > self.PLATOON_LOST_DISTANCE
            or not predecessor_ahead
            or ((not same_lane) and not intentionally_out_of_lane)
        )

        return {
            "distance_to_predecessor": distance,
            "speed_error_to_predecessor": ego_speed - pred_speed,
            "same_lane": same_lane,
            "lane_offset": lane_offset,
            "predecessor_ahead": predecessor_ahead,
            "platoon_lost": platoon_lost,
        }

    def _lane_position(self, ego: carla.Vehicle) -> float:
        try:
            wp = self._waypoint(ego.get_location())
            if not wp:
                return 0.0
            left_boundary = wp.get_left_lane()
            right_boundary = wp.get_right_lane()
            if left_boundary and right_boundary:
                ego_pos = ego.get_location()
                left_pos = left_boundary.transform.location
                right_pos = right_boundary.transform.location
                dx = abs(right_pos.x - left_pos.x)
                dy = abs(right_pos.y - left_pos.y)
                if dx > dy:
                    total_width = dx
                    position = (ego_pos.x - left_pos.x) / total_width if total_width > 0 else 0.5
                else:
                    total_width = dy
                    position = (ego_pos.y - left_pos.y) / total_width if total_width > 0 else 0.5
                return max(-1.0, min(1.0, (position - 0.5) * 2))
        except Exception:
            pass
        return 0.0

    def _build_cruise_control_like_leader(self, vehicle: carla.Vehicle) -> carla.VehicleControl:
        """
        Build a waypoint-following cruise controller (same style as leader driving),
        but without any stop curriculum logic.
        """
        speed_kmh = self._speed_kmh(vehicle)
        control = carla.VehicleControl()
        if speed_kmh < self.target_speed:
            control.throttle = self.LEADER_THROTTLE_HIGH
        else:
            control.throttle = self.LEADER_THROTTLE_LOW
        control.brake = 0.0
        control.steer = 0.0
        control.hand_brake = False
        control.manual_gear_shift = False

        wp = self._waypoint(vehicle.get_location())
        if not wp:
            return control

        v_tf = vehicle.get_transform()
        v_loc = v_tf.location
        v_yaw = v_tf.rotation.yaw
        lookahead_m = max(4.0, min(10.0, speed_kmh / 4.0))
        next_waypoints = wp.next(lookahead_m)
        if not next_waypoints:
            return control

        if len(next_waypoints) > 1 or getattr(wp, "is_junction", False):
            current_lane_yaw = wp.transform.rotation.yaw
            best_wp = None
            best_score = None
            for cand in next_waypoints:
                cand_lane_yaw = cand.transform.rotation.yaw
                yaw_diff = abs(self._norm_angle_deg(cand_lane_yaw - current_lane_yaw))
                lane_penalty = 0.0 if cand.lane_id == wp.lane_id else 25.0
                lane_type_penalty = 0.0
                try:
                    if cand.lane_type != carla.LaneType.Driving:
                        lane_type_penalty = 100.0
                except Exception:
                    pass
                score = yaw_diff + lane_penalty + lane_type_penalty
                if best_score is None or score < best_score:
                    best_score = score
                    best_wp = cand
            next_wp = best_wp if best_wp else next_waypoints[0]
        else:
            next_wp = next_waypoints[0]

        target = next_wp.transform.location
        dx = target.x - v_loc.x
        dy = target.y - v_loc.y
        target_yaw = math.degrees(math.atan2(dy, dx))
        angle_diff = (target_yaw - v_yaw + 180) % 360 - 180
        control.steer = max(-1.0, min(1.0, angle_diff / self.LEADER_STEER_GAIN))
        return control

    # -------------------------------------------------------------------------
    # Control (per follower)
    # -------------------------------------------------------------------------
    # Low-level follower controller: converts discrete actions into vehicle control.
    def _apply_action_vehicle(self, agent: str, action: int) -> float:
        ego = self._vehicle(agent)
        pred = self._predecessor(agent)
        st = self._follower_state[agent]

        invalid_penalty = 0.0
        ego_speed = self._speed_kmh(ego)
        pred_speed = self._speed_kmh(pred)
        distance = self._dist(ego, pred)

        wp = self._waypoint(ego.get_location())
        ego_tf = ego.get_transform()
        ego_yaw = ego_tf.rotation.yaw

        control = carla.VehicleControl()
        control.hand_brake = False
        control.manual_gear_shift = False

        def steer_to_target(target_loc, gain, steer_clip=1.0):
            dx = target_loc.x - ego_tf.location.x
            dy = target_loc.y - ego_tf.location.y
            target_yaw = math.degrees(math.atan2(dy, dx))
            angle_diff = (target_yaw - ego_yaw + 180) % 360 - 180
            return max(-steer_clip, min(steer_clip, angle_diff / gain))

        def apply_cruise() -> None:
            cruise = self._build_cruise_control_like_leader(ego)
            control.throttle = float(cruise.throttle)
            control.brake = float(cruise.brake)
            control.steer = float(cruise.steer)

        if action == 0:
            if st.passed_predecessor and st.returned_to_lane:
                # After overtake + return, use open-road waypoint cruise.
                apply_cruise()

            elif (
                st.passed_predecessor
                and not st.returned_to_lane
                and not self._has_original_lane_id(ego, st)
            ):
                # Follow the current overtaking lane in the ego's travel direction.
                # Do not use _build_cruise_control_like_leader() here, because oncoming-lane
                # waypoint direction may be opposite to ego travel direction.
                wp_now = self._waypoint(ego.get_location())
                center_offset = self._lane_center_offset_m(ego)

                # DEBUG SAFE MODE:
                # During straight overtake cruise, do not chase a waypoint yet.
                # The waypoint target was pushing the car farther toward the lane edge.
                # Slowly relax steering toward zero so the car drives straighter.
                control.steer = max(-0.08, min(0.08, st.prev_steer * 0.5))

                # Do not use predecessor-follow braking here, because the predecessor is behind.
                # Keep speed moderate while opening clearance.
                if ego_speed < self.target_speed * 0.60:
                    control.throttle = 0.12
                    control.brake = 0.0
                elif ego_speed > self.target_speed * 0.80:
                    control.throttle = 0.0
                    control.brake = 0.12
                else:
                    control.throttle = 0.05
                    control.brake = 0.0

                if self.step_count % 5 == 0:
                    ego_tf_dbg = ego.get_transform()
                    pred_loc_dbg = pred.get_location()
                    ego_loc_dbg = ego_tf_dbg.location
                    ego_fwd_dbg = ego_tf_dbg.get_forward_vector()
                    rel_dbg = carla.Vector3D(
                        pred_loc_dbg.x - ego_loc_dbg.x,
                        pred_loc_dbg.y - ego_loc_dbg.y,
                        0.0,
                    )
                    signed_dbg = ego_fwd_dbg.x * rel_dbg.x + ego_fwd_dbg.y * rel_dbg.y
                    print(
                        f"[overtake_cruise] step={self.step_count} "
                        f"clearance_behind={-signed_dbg:.1f}m "
                        f"offset={center_offset:.2f}m "
                        f"speed={ego_speed:.1f}km/h "
                        f"steer={control.steer:.2f}",
                        flush=True,
                    )

            elif st.passed_predecessor and (
                self._has_original_lane_id(ego, st)
                or self._in_original_lane(ego, st)
            ):
                center_offset = self._lane_center_offset_m(ego)

                if center_offset > self.RETURN_LANE_CENTER_TOLERANCE_M and wp:
                    # Current lane center is the most important target.
                    current_center = wp.transform.location

                    # Add a short forward component so the car does not aim sideways only.
                    center_wps = wp.next(2.0)
                    if center_wps:
                        forward_center = center_wps[0].transform.location

                        # Strongly bias toward current lane center.
                        center_target = carla.Location(
                            x=0.75 * current_center.x + 0.25 * forward_center.x,
                            y=0.75 * current_center.y + 0.25 * forward_center.y,
                            z=current_center.z,
                        )
                    else:
                        center_target = current_center

                    dx = center_target.x - ego_tf.location.x
                    dy = center_target.y - ego_tf.location.y
                    target_yaw = math.degrees(math.atan2(dy, dx))
                    angle_diff = (target_yaw - ego_yaw + 180) % 360 - 180

                    # Stronger correction than cruise, but avoid full steering saturation.
                    control.steer = max(-0.45, min(0.45, angle_diff / 28.0))

                    # Slow down while centering. Do not accelerate hard when offset is large.
                    if ego_speed > self.target_speed * 0.65:
                        control.throttle = 0.0
                        control.brake = 0.12
                    else:
                        control.throttle = 0.25
                        control.brake = 0.0

                    if self.step_count % 5 == 0:
                        print(
                            f"[return_center] step={self.step_count} "
                            f"offset={center_offset:.2f}m steer={control.steer:.2f} "
                            f"speed={ego_speed:.1f}km/h",
                            flush=True,
                        )

                else:
                    cruise = self._build_cruise_control_like_leader(ego)
                    control.throttle = float(cruise.throttle)
                    control.brake = float(cruise.brake)
                    control.steer = float(cruise.steer)
                    
            else:
                if st.lane_change_active:
                    self._check_lane_change_complete(agent)

                ego_speed_ms = ego_speed / 3.6
                safe_distance = self.SAFE_DISTANCE_BASE + ego_speed_ms * self.TIME_HEADWAY
                pred_stopped = pred_speed < 1.0
                pred_ahead = not self._predecessor_behind(ego, pred)
                hold_distance = max(safe_distance * 1.35, self.SAFE_DISTANCE_BASE + 3.0)
                emergency_distance = max(self.SAFE_DISTANCE_BASE * 0.9, 4.5)

                # Hard anti-rear-end guard for blocked predecessor (leader stop curriculum):
                # do not creep forward with throttle when the predecessor is stopped and close.
                if pred_ahead and pred_stopped and distance < hold_distance:
                    control.throttle = 0.0
                    control.brake = self.BRAKE_EMERGENCY if distance < emergency_distance else self.BRAKE_MODERATE
                elif pred_ahead and pred_stopped and distance < (safe_distance * 2.0):
                    control.throttle = 0.0
                    control.brake = 0.12
                elif distance < 0.6 * safe_distance:
                    control.throttle = 0.0
                    control.brake = self.BRAKE_EMERGENCY
                elif distance < safe_distance:
                    control.throttle = 0.0
                    control.brake = self.BRAKE_MODERATE
                elif ego_speed < min(pred_speed, self.target_speed):
                    control.throttle = self.FOLLOW_THROTTLE_HIGH
                    control.brake = 0.0
                else:
                    control.throttle = self.FOLLOW_THROTTLE_LOW
                    control.brake = 0.0

                if wp:
                    lookahead_m = max(4.0, min(10.0, ego_speed / 4.0))
                    next_wps = wp.next(lookahead_m)
                    if next_wps:
                        if len(next_wps) > 1 or getattr(wp, "is_junction", False):
                            current_lane_yaw = wp.transform.rotation.yaw
                            best_wp = None
                            best_score = None
                            for cand in next_wps:
                                cand_lane_yaw = cand.transform.rotation.yaw
                                yaw_diff = abs(self._norm_angle_deg(cand_lane_yaw - current_lane_yaw))
                                lane_penalty = 0.0 if cand.lane_id == wp.lane_id else 25.0
                                lane_type_penalty = 0.0
                                try:
                                    if cand.lane_type != carla.LaneType.Driving:
                                        lane_type_penalty = 100.0
                                except Exception:
                                    pass
                                score = yaw_diff + lane_penalty + lane_type_penalty
                                if best_score is None or score < best_score:
                                    best_score = score
                                    best_wp = cand
                            next_wp = best_wp if best_wp else next_wps[0]
                        else:
                            next_wp = next_wps[0]
                        target = next_wp.transform.location
                        control.steer = steer_to_target(target, self.STEER_GAIN_FOLLOW, 1.0)

        elif action in (1, 2):
            side = "left" if action == 1 else "right"
            if agent in self._conflict_rejected_agents:
                invalid_penalty += self.REWARD_INVALID_ACTION
                self._clear_planned_lane_change_path(st)
                st.lane_change_active = False
                st.lane_change_target = None
                return invalid_penalty + self._apply_action_vehicle(agent, 0)

            lane_available = self._lane_available(ego, side)
            lane_clear = self._lane_clear(ego, side)

            # Only use lane availability/clearance to reject a NEW lane-change request.
            # If a lane change is already active with the same target, continue it.
            starting_new_lane_change = not (
                st.lane_change_active
                and st.lane_change_target == side
            )

            if starting_new_lane_change and ((not lane_available) or (not lane_clear)):
                print(
                    f"[CANCEL_INVALID_LANE] step={self.step_count} agent={agent} "
                    f"action_side={side} active={st.lane_change_active} target={st.lane_change_target} "
                    f"lane_available={lane_available} "
                    f"lane_clear={lane_clear} "
                    f"path_idx={st.lane_change_path_idx}/{len(st.lane_change_path)} "
                    f"passed={st.passed_predecessor}",
                    flush=True,
                )
                invalid_penalty += self.REWARD_INVALID_ACTION
                self._clear_planned_lane_change_path(st)
                st.lane_change_active = False
                st.lane_change_target = None
                return invalid_penalty + self._apply_action_vehicle(agent, 0)

            if not st.lane_change_active:
                st.lane_change_target = side
            steer, thr, brk = self._execute_lane_change(agent)
            control.steer = steer
            control.throttle = thr
            control.brake = brk

            # Safety override during lane-change initiation: if predecessor is stopped
            # and still too close ahead, avoid rear-ending while still allowing enough
            # crawl speed to build lateral progress into the target lane.
            pred_behind = self._predecessor_behind(ego, pred)
            if side == "left" and (not pred_behind) and pred_speed < 1.0:
                lane_progress = abs(self._lane_position(ego))
                if (
                    distance < self.LANE_CHANGE_CLOSE_BRAKE_DISTANCE
                    and lane_progress < self.LANE_CHANGE_PROGRESS_THRESHOLD
                ):
                    control.throttle = 0.0
                    control.brake = self.BRAKE_EMERGENCY
                elif distance < self.LANE_CHANGE_HOLD_DISTANCE:
                    if lane_progress < self.LANE_CHANGE_PROGRESS_THRESHOLD:
                        control.throttle = max(control.throttle, self.LANE_CHANGE_CRAWL_THROTTLE)
                        control.brake = min(control.brake, 0.05)
                    else:
                        # Once lateral progress is visible, allow normal lane-change
                        # throttle so the vehicle can clear the stopped leader.
                        control.throttle = max(control.throttle, self.FOLLOW_THROTTLE_LOW)
                        control.brake = min(control.brake, 0.0)

        if control.steer > st.prev_steer + self.MAX_STEER_CHANGE:
            control.steer = st.prev_steer + self.MAX_STEER_CHANGE
        elif control.steer < st.prev_steer - self.MAX_STEER_CHANGE:
            control.steer = st.prev_steer - self.MAX_STEER_CHANGE
        st.prev_steer = control.steer

        ego.apply_control(control)
        return invalid_penalty

    def _execute_lane_change(self, agent: str) -> Tuple[float, float, float]:
        ego = self._vehicle(agent)
        st = self._follower_state[agent]

        if not st.lane_change_active:
            st.lane_change_active = True
            st.lane_change_start_step = self.step_count
            st.lane_change_centered_steps = 0
            wp0 = self._waypoint(ego.get_location())
            if wp0:
                # This is the lane where the current lane-change maneuver starts.
                # Do not overwrite st.original_lane_id here, because original_lane_id
                # must remain the reset/original platoon lane.
                st.original_lane_waypoint = wp0

                # Only initialize original_lane_id if it was somehow missing.
                if st.original_lane_id is None:
                    st.original_lane_id = wp0.lane_id
            self._clear_planned_lane_change_path(st)

        if st.lane_change_start_step is not None:
            elapsed = self.step_count - int(st.lane_change_start_step)
            if elapsed > int(self.LANE_CHANGE_TIMEOUT):
                print(
                    f"[CANCEL_TIMEOUT] step={self.step_count} target={st.lane_change_target} "
                    f"elapsed={elapsed} path_idx={st.lane_change_path_idx}/{len(st.lane_change_path)}",
                    flush=True,
                )
                st.lane_change_active = False
                st.lane_change_target = None
                self._clear_planned_lane_change_path(st)
                return 0.0, self.FOLLOW_THROTTLE_LOW, 0.0

        if self._lane_change_complete_by_old_logic(ego, st):
            wp_dbg = self._waypoint(ego.get_location())
            pred = self._predecessor(agent)
            pred_behind = self._predecessor_behind(ego, pred)

            print(
                f"[lane_change_complete_DEBUG] step={self.step_count} "
                f"target={st.lane_change_target} "
                f"cur_lane={getattr(wp_dbg, 'lane_id', None) if wp_dbg else None} "
                f"orig_lane={st.original_lane_id} "
                f"offset={self._lane_center_offset_m(ego):.2f} "
                f"passed={st.passed_predecessor} "
                f"pred_behind={pred_behind} "
                f"path_idx={st.lane_change_path_idx}/{len(st.lane_change_path)}",
                flush=True,
            )

            # IMPORTANT FIX:
            # For left/overtake, reaching the left lane is not enough.
            # Keep lane_change_active alive until the predecessor is behind.
            if st.lane_change_target == "left" and not st.passed_predecessor and not pred_behind:
                print(
                    f"[left_complete_blocked] step={self.step_count} "
                    f"left lane reached but predecessor not behind yet; keep overtaking",
                    flush=True,
                )
            else:
                st.lane_change_active = False
                st.lane_change_target = None
                self._clear_planned_lane_change_path(st)
                return 0.0, self.FOLLOW_THROTTLE_LOW, 0.0

        ego_tf = ego.get_transform()
        ego_yaw = ego_tf.rotation.yaw
        ego_speed = self._speed_kmh(ego)

        def steer_to_target_loc(target_loc, gain, steer_clip=1.0) -> float:
            dx = target_loc.x - ego_tf.location.x
            dy = target_loc.y - ego_tf.location.y
            target_yaw = math.degrees(math.atan2(dy, dx))
            angle_diff = (target_yaw - ego_yaw + 180) % 360 - 180
            return max(-steer_clip, min(steer_clip, angle_diff / gain))
        
        # Small debug/tweak experiment:
        # During RETURN, avoid following the long planned path.
        # Instead, steer directly toward the adjacent original-lane waypoint center,
        # like the old working single-agent rl_env.py.
        if st.passed_predecessor and not st.returned_to_lane:
            wp_now = self._waypoint(ego.get_location())
            if not wp_now or st.lane_change_target not in ("left", "right"):
                st.lane_change_active = False
                st.lane_change_target = None
                self._clear_planned_lane_change_path(st)
                return 0.0, self.FOLLOW_THROTTLE_LOW, 0.0

            target_lane = (
                wp_now.get_left_lane()
                if st.lane_change_target == "left"
                else wp_now.get_right_lane()
            )

            if not target_lane or target_lane.lane_type != carla.LaneType.Driving:
                # If CARLA already says we are in the original lane ID, let action=0 center it.
                if self._has_original_lane_id(ego, st):
                    st.lane_change_active = False
                    st.lane_change_target = None
                    self._clear_planned_lane_change_path(st)
                    return 0.0, self.FOLLOW_THROTTLE_LOW, 0.0

                return 0.0, self.FOLLOW_THROTTLE_LOW, 0.0

            # Aim slightly ahead in the target/original lane, not just sideways.
            ahead = self._advance_waypoint_along_travel(ego, target_lane, 6.0)
            target_wp = ahead if ahead else target_lane
            target_loc = target_wp.transform.location

            steer_value = steer_to_target_loc(
                target_loc,
                self.STEER_GAIN_LANE_CHANGE,
                0.30,
            )

            if self.step_count % 5 == 0:
                print(
                    f"[return_direct_steer] step={self.step_count} agent={agent} "
                    f"target={st.lane_change_target} "
                    f"cur_lane={getattr(wp_now, 'lane_id', None)} "
                    f"orig_lane={st.original_lane_id} "
                    f"target_lane={getattr(target_wp, 'lane_id', None)} "
                    f"offset={self._lane_center_offset_m(ego):.2f} "
                    f"steer={steer_value:.2f} speed={ego_speed:.1f}",
                    flush=True,
                )

            return steer_value, 0.28, 0.0

        if not st.lane_change_path:
            if st.lane_change_target not in ("left", "right"):
                st.lane_change_active = False
                return 0.0, self.FOLLOW_THROTTLE_LOW, 0.0
            if not self._map_gate_allows_lane_change(ego, st.lane_change_target):
                print(
                    f"[CANCEL_MAP_GATE] step={self.step_count} target={st.lane_change_target} "
                    f"path_idx={st.lane_change_path_idx}/{len(st.lane_change_path)} "
                    f"passed={st.passed_predecessor}",
                    flush=True,
                )
                st.lane_change_active = False
                st.lane_change_target = None
                self._clear_planned_lane_change_path(st)
                return 0.0, self.FOLLOW_THROTTLE_LOW, 0.0
            
            path = self._build_planned_lane_change_path(ego, st.lane_change_target)
            if not path:
                st.lane_change_active = False
                st.lane_change_target = None
                self._clear_planned_lane_change_path(st)
                return 0.0, self.FOLLOW_THROTTLE_LOW, 0.0
            st.lane_change_path = path
            st.lane_change_path_idx = 0

        path = st.lane_change_path
        idx = st.lane_change_path_idx
        ego_loc = ego.get_location()
        min_pass = 3.0 + ego_speed / 10.0

        while idx < len(path):
            dist = ego_loc.distance(path[idx].transform.location)
            if dist > min_pass:
                break
            idx += 1
        st.lane_change_path_idx = idx

        if idx >= len(path):
            # If the left overtake path is exhausted but we have not passed yet,
            # do not drop into action-0 follow/brake. Extend forward in the current
            # overtaking lane and keep lane_change_active alive.
            if st.lane_change_target == "left" and not st.passed_predecessor:
                wp_now = self._waypoint(ego.get_location())
                if wp_now:
                    extra_path = []
                    current_wp = wp_now
                    traveled = 0.0
                    while traveled < 20.0:
                        nxt = self._advance_waypoint_along_travel(ego, current_wp, float(self.LC_PATH_STEP_M))
                        if not nxt:
                            break
                        current_wp = nxt
                        extra_path.append(current_wp)
                        traveled += float(self.LC_PATH_STEP_M)

                    if extra_path:
                        st.lane_change_path = extra_path
                        st.lane_change_path_idx = 0
                        idx = 0
                        path = st.lane_change_path
                    else:
                        return 0.0, 0.12, 0.0
                else:
                    return 0.0, 0.12, 0.0
            else:
                self._clear_planned_lane_change_path(st)
                st.lane_change_active = False
                st.lane_change_target = None
                return 0.0, self.FOLLOW_THROTTLE_LOW, 0.0

        look = min(idx + max(1, int(self.LC_PATH_LOOKAHEAD_WP)), len(path) - 1)
        target_loc = path[look].transform.location
        steer_value = steer_to_target_loc(
            target_loc, self.STEER_GAIN_LANE_CHANGE, self.MAX_STEER_LANE_CHANGE
        )

        if self.step_count % 5 == 0:
            wp_now = self._waypoint(ego.get_location())
            target_wp = path[look]
            print(
                f"[lc_steer_debug] step={self.step_count} agent={agent} "
                f"phase={'return' if st.passed_predecessor and not st.returned_to_lane else 'overtake'} "
                f"target={st.lane_change_target} "
                f"cur_lane={getattr(wp_now, 'lane_id', None) if wp_now else None} "
                f"orig_lane={st.original_lane_id} "
                f"target_lane={getattr(target_wp, 'lane_id', None)} "
                f"path_idx={idx}/{len(path)} look={look} "
                f"offset={self._lane_center_offset_m(ego):.2f} "
                f"steer_raw={steer_value:.2f} "
                f"speed={ego_speed:.1f}",
                flush=True,
            )

        if st.passed_predecessor and not st.returned_to_lane:
            # Return maneuver: slower than overtake to avoid overshoot.
            return steer_value, min(self.LANE_CHANGE_THROTTLE_HIGH, 0.40), 0.0

        return steer_value, self.LANE_CHANGE_THROTTLE_HIGH, 0.0

    def _check_lane_change_complete(self, agent: str) -> bool:
        ego = self._vehicle(agent)
        st = self._follower_state[agent]

        if not st.lane_change_active or not st.original_lane_waypoint:
            return False

        if self._lane_change_complete_by_old_logic(ego, st):
            st.lane_change_active = False
            st.lane_change_target = None
            self._clear_planned_lane_change_path(st)
            return True
        return False

    def _control_leader(self):
        assert self.leader_vehicle is not None and self.world is not None
        leader_speed = self._speed_kmh(self.leader_vehicle)
        control = carla.VehicleControl()

        if self._leader_stop_at_step is None:
            self._leader_should_stop = False
            self._leader_resume_at_step = None
            if self.leader_should_stop and (not self._leader_stop_consumed):
                if self.leader_stop_step is not None:
                    # Explicit CLI-controlled stop step.
                    self._leader_stop_at_step = int(self.leader_stop_step)
                elif self.leader_stop_random_timing:
                    self._leader_stop_at_step = random.randint(*self.LEADER_STOP_START_RANGE)
                else:
                    # Deterministic curriculum timing when random is disabled.
                    self._leader_stop_at_step = int(self.LEADER_STOP_START_RANGE[0])
            else:
                self._leader_stop_at_step = 10**9

        if (
            self.leader_should_stop
            and (not self._leader_stop_consumed)
            and self.step_count >= self._leader_stop_at_step
            and not self._leader_should_stop
        ):
            # In stop curriculum, delay stop trigger until overtake is feasible.
            # This avoids dead episodes where follower has no adjacent driving lane.
            if self._leader_stop_trigger_ready():
                self._leader_should_stop = True
                self._leader_stop_consumed = True
                # Requested behavior: once stop triggers, leader remains stopped for
                # the rest of the episode (no resume scheduling).
                self._leader_resume_at_step = None

        if self._leader_should_stop:
            control.throttle = 0.0
            control.brake = self.LEADER_BRAKE_FULL
            control.steer = 0.0
        else:
            if leader_speed < self.target_speed:
                control.throttle = self.LEADER_THROTTLE_HIGH
            else:
                control.throttle = self.LEADER_THROTTLE_LOW
            control.brake = 0.0

            wp = self._waypoint(self.leader_vehicle.get_location())
            if wp:
                leader_tf = self.leader_vehicle.get_transform()
                leader_location = leader_tf.location
                leader_rotation = leader_tf.rotation.yaw
                lookahead_m = max(4.0, min(10.0, leader_speed / 4.0))
                next_waypoints = wp.next(lookahead_m)
                if next_waypoints:
                    if len(next_waypoints) > 1 or getattr(wp, "is_junction", False):
                        current_lane_yaw = wp.transform.rotation.yaw
                        best_wp = None
                        best_score = None
                        for cand in next_waypoints:
                            cand_lane_yaw = cand.transform.rotation.yaw
                            yaw_diff = abs(self._norm_angle_deg(cand_lane_yaw - current_lane_yaw))
                            lane_penalty = 0.0 if cand.lane_id == wp.lane_id else 25.0
                            lane_type_penalty = 0.0
                            try:
                                if cand.lane_type != carla.LaneType.Driving:
                                    lane_type_penalty = 100.0
                            except Exception:
                                pass
                            score = yaw_diff + lane_penalty + lane_type_penalty
                            if best_score is None or score < best_score:
                                best_score = score
                                best_wp = cand
                        next_wp = best_wp if best_wp else next_waypoints[0]
                    else:
                        next_wp = next_waypoints[0]
                    target = next_wp.transform.location
                    dx = target.x - leader_location.x
                    dy = target.y - leader_location.y
                    target_yaw = math.degrees(math.atan2(dy, dx))
                    angle_diff = (target_yaw - leader_rotation + 180) % 360 - 180
                    control.steer = max(-1.0, min(1.0, angle_diff / self.LEADER_STEER_GAIN))

        control.hand_brake = False
        self.leader_vehicle.apply_control(control)

    # -------------------------------------------------------------------------
    # Reward
    # -------------------------------------------------------------------------
    # Episode success checks and reward decomposition (individual + cooperative terms).
    def _platoon_success(self) -> bool:
        if self.follower_control == "rule_based":
            return False

        for agent in self.possible_agents:
            st = self._follower_state[agent]
            ego = self._vehicle(agent)

            if not st.passed_predecessor:
                return False

            if not st.returned_to_lane:
                return False

            if st.lane_change_active:
                return False

            # Use the same return definition as the reward logic.
            if not self._in_original_lane(ego, st):
                return False

        return True

    def _compute_team_reward(self) -> Tuple[float, Dict[str, Any]]:
        """
        Cooperative terms (shared scalar r_team for both agents):

        - Throughput: when leader speed goes from blocked (< LEADER_BLOCKED_SPEED_KMH) to moving,
          bonus scales with how short the blockage was (clears faster → larger reward).

        - Coordination penalty: both followers have an active lane change with opposite targets
          (left vs right); or one follower is lane-changing while close to the other who still
          needs to return to the original lane (blocks safe merge-back).
        """
        info: Dict[str, Any] = {}
        r_throughput = 0.0
        r_coord = 0.0

        if self.leader_vehicle is not None:
            try:
                leader_speed = self._speed_kmh(self.leader_vehicle)
            except RuntimeError:
                leader_speed = 0.0
            blocked = leader_speed < self.LEADER_BLOCKED_SPEED_KMH
            if blocked:
                if self._leader_blocked_since_step is None:
                    self._leader_blocked_since_step = self.step_count
            else:
                if self._leader_blocked_since_step is not None:
                    blocked_duration = self.step_count - self._leader_blocked_since_step
                    # Shorter blockage → factor closer to 1.0
                    factor = 1.0 - min(
                        float(blocked_duration) / float(max(1, self.max_episode_steps)),
                        1.0,
                    )
                    r_throughput = self.REWARD_TEAM_THROUGHPUT_CLEAR * factor
                    info["team_throughput"] = True
                    info["leader_blockage_steps"] = blocked_duration
                self._leader_blocked_since_step = None

        s1 = self._follower_state["follower_1"]
        if self.num_followers >= 2:
            s2 = self._follower_state["follower_2"]
            if (
                s1.lane_change_active
                and s2.lane_change_active
                and s1.lane_change_target in ("left", "right")
                and s2.lane_change_target in ("left", "right")
                and s1.lane_change_target != s2.lane_change_target
            ):
                r_coord += self.REWARD_COORD_CONFLICT_PENALTY
                info["coord_conflicting_lane_change"] = True

        def _block_return_penalty(need_agent: str, other_agent: str) -> float:
            need = self._follower_state[need_agent]
            other = self._follower_state[other_agent]
            if not (need.passed_predecessor and not need.returned_to_lane):
                return 0.0
            if not other.lane_change_active:
                return 0.0
            try:
                v_need = self._vehicle(need_agent)
                v_other = self._vehicle(other_agent)
                if self._dist(v_need, v_other) < self.COORD_BLOCK_RETURN_DISTANCE:
                    return self.REWARD_COORD_BLOCK_RETURN_PENALTY
            except RuntimeError:
                return 0.0
            return 0.0

        if self.num_followers >= 2:
            br1 = _block_return_penalty("follower_1", "follower_2")
            br2 = _block_return_penalty("follower_2", "follower_1")
            r_coord += br1 + br2
            if br1 != 0.0 or br2 != 0.0:
                info["coord_blocks_return"] = True

        r_team = float(r_throughput + r_coord)
        info["r_team"] = r_team
        info["r_team_throughput"] = float(r_throughput)
        info["r_team_coordination"] = float(r_coord)
        return r_team, info

    def _compute_reward(self, agent: str, action: int, invalid_penalty: float):
        """
        Phase 5 — Individual MARL reward terms only (combined with team term in step()).

        1. progress           — reward for moving (ego_speed > 1 km/h)
        2. time penalty       — small negative each step
        3. collision penalty  — large negative on collision
        4. too-close penalty  — negative when too close to predecessor
        5. invalid lane-change penalty — passed in from step() when action invalid
        6. lane-position reward/penalty — good if centered, bad if near boundary
        7. completed overtake reward — one-time bonus when passed predecessor
        8. return-to-lane reward — one-time bonus when back in original lane
        """
        ego = self._vehicle(agent)
        pred = self._predecessor(agent)
        st = self._follower_state[agent]

        reward = 0.0
        info: Dict[str, Any] = {}

        # --- 3. Collision penalty (terminal) ---
        if self._collision_flags.get(agent, False):
            info["termination"] = "collision"
            return float(self.REWARD_COLLISION), info

        if any(self._collision_flags.values()):
            info["termination"] = "collision_other"
            return float(self.REWARD_COLLISION * 0.5), info

        try:
            ego_loc = ego.get_location()
        except RuntimeError:
            info["termination"] = "destroyed"
            return float(self.REWARD_COLLISION), info

        if ego_loc.z < -5.0:
            self._fell_off_flags[agent] = True
            info["termination"] = "fell_off"
            return float(self.REWARD_FELL_OFF_MAP), info

        try:
            distance = self._dist(ego, pred)
            ego_speed = self._speed_kmh(ego)
            pred_speed = self._speed_kmh(pred)
            tracking = self._predecessor_tracking_metrics(agent)
        except RuntimeError:
            info["termination"] = "destroyed"
            return float(self.REWARD_COLLISION), info

        info.update(tracking)
        in_original_lane = self._in_original_lane(ego, st)
        pred_behind = self._predecessor_behind(ego, pred)

        # --- Phase classification ---
        if st.passed_predecessor and not st.returned_to_lane:
            _phase = "return"
        elif st.lane_change_active or st.lane_change_target is not None:
            _phase = "overtake"
        else:
            _phase = "follow"
        info["maneuver_phase"] = _phase
        info["is_overtaking_phase"] = _phase == "overtake"
        info["is_returning_phase"] = _phase == "return"

        # Lane/offset diagnostics
        _ego_wp = self._waypoint(ego.get_location())
        info["current_lane_id"] = int(getattr(_ego_wp, "lane_id", 0)) if _ego_wp else None
        info["original_lane_id"] = st.original_lane_id
        info["lane_center_offset_m"] = float(self._lane_center_offset_m(ego))
        info["carla_return_side"] = self._return_side_this_step.get(agent)

        # --- 1. Progress reward ---
        if ego_speed > 1.0:
            reward += self.REWARD_PROGRESS
            info["progress"] = True

        # --- 2. Time penalty ---
        reward += self.REWARD_TIME_PENALTY

        # --- 4. Too-close penalty ---
        if not pred_behind:
            ego_speed_ms = ego_speed / 3.6
            safe_distance = self.SAFE_DISTANCE_BASE + ego_speed_ms * self.TIME_HEADWAY
            if distance < safe_distance:
                severity = 1.0 - max(0.0, min(1.0, distance / max(0.1, safe_distance)))
                reward += self.REWARD_TOO_CLOSE * severity
                info["too_close"] = True

        # --- 4b. Platoon tracking: keep each follower near its predecessor ---
        if not pred_behind:
            gap_error = abs(distance - self.DESIRED_PLATOON_DISTANCE)
            speed_error = abs(ego_speed - pred_speed)
            if gap_error <= self.PLATOON_DISTANCE_TOLERANCE:
                reward += self.REWARD_PLATOON_GAP
                info["platoon_gap_ok"] = True
            else:
                scaled_gap_error = min(gap_error / max(1.0, self.DESIRED_PLATOON_DISTANCE), 2.0)
                reward += self.REWARD_PLATOON_GAP_ERROR * scaled_gap_error
                info["platoon_gap_error"] = float(gap_error)

            if speed_error <= self.PREDECESSOR_SPEED_TOLERANCE:
                reward += self.REWARD_PREDECESSOR_SPEED_MATCH
                info["predecessor_speed_match"] = True
            else:
                scaled_speed_error = min(speed_error / max(1.0, self.MAX_SPEED), 1.0)
                reward += self.REWARD_PREDECESSOR_SPEED_ERROR * scaled_speed_error
                info["predecessor_speed_error_abs"] = float(speed_error)

            if tracking.get("same_lane"):
                reward += self.REWARD_SAME_LANE_FOLLOWING
            if tracking.get("platoon_lost"):
                reward += self.REWARD_PLATOON_LOST

        # Phase-split platoon_lost flags (backward-compat: info["platoon_lost"] already set by tracking)
        _platoon_lost_raw = bool(tracking.get("platoon_lost", False))
        info["platoon_lost_raw"] = _platoon_lost_raw
        info["platoon_lost_during_follow"] = _platoon_lost_raw and (_phase == "follow")
        info["platoon_lost_during_overtake"] = _platoon_lost_raw and (_phase == "overtake")
        info["platoon_lost_during_return"] = _platoon_lost_raw and (_phase == "return")

        # --- 5. Invalid lane-change penalty (passed from step) ---
        reward += float(invalid_penalty)
        if invalid_penalty < 0.0:
            info["invalid_lane_change"] = True
        if agent in self._conflict_rejected_agents:
            info["coord_conflicting_lane_change"] = True
            info["coord_conflict_rejected"] = True
            info["simultaneous_overtake_rejected"] = True
        if agent in self._rule_assist_actions:
            info["rl_rule_lane_change_assist"] = True
            info["rl_rule_assist_action"] = int(self._rule_assist_actions[agent])
        if agent in self._effective_actions:
            info["effective_action"] = int(self._effective_actions[agent])

        # --- 6. Lane-position reward/penalty ---
        lane_pos = self._lane_position(ego)
        if abs(lane_pos) < self.LANE_POSITION_THRESHOLD:
            reward += self.REWARD_GOOD_LANE_POSITION
            info["good_lane_position"] = True
        elif abs(lane_pos) > self.LANE_BOUNDARY_DANGER:
            reward += self.REWARD_BAD_LANE_POSITION
            info["bad_lane_position"] = True
        # Keep lane-position threshold as a warning signal only.
        # Hard lane-edge termination is handled in step() using persistent
        # roadside contact checks to avoid one-frame false positives.
        if abs(lane_pos) >= self.LANE_EDGE_TERMINATION and not st.lane_change_active:
            info["lane_edge_warning"] = True

        # Phase-split lane-violation flags (raw = same condition as bad_lane_position)
        _lane_viol_raw = bool(abs(lane_pos) > self.LANE_BOUNDARY_DANGER)
        info["lane_violation_raw"] = _lane_viol_raw
        info["lane_violation_during_follow"] = _lane_viol_raw and (_phase == "follow")
        info["lane_violation_during_overtake"] = _lane_viol_raw and (_phase == "overtake")
        info["lane_violation_during_return"] = _lane_viol_raw and (_phase == "return")

        # --- 7. Completed overtake reward ---
        if pred_behind and not st.passed_predecessor and not st.lane_change_active:
            st.passed_predecessor = True
            st.passed_predecessor_step = self.step_count
            reward += self.REWARD_PASS_LEADER
            info["passed_predecessor"] = True
            info["passed_predecessor_step"] = int(self.step_count)

        # --- 8. Return-to-lane reward ---
        return_center_offset = self._lane_center_offset_m(ego)
        if (
            st.passed_predecessor
            and in_original_lane
            and return_center_offset < self.RETURN_LANE_CENTER_TOLERANCE_M
            and not st.returned_to_lane
        ):
            st.returned_to_lane = True
            st.lane_change_active = False
            st.lane_change_target = None
            self._clear_planned_lane_change_path(st)

            reward += self.REWARD_RETURN_TO_LANE
            info["returned_to_lane"] = True
            info["agent_task_success"] = True
            info["return_lane_center_offset_m"] = float(return_center_offset)

        return float(reward), info

    def close(self):
        self._cleanup()


def env(**kwargs):
    """PettingZoo-style env constructor for RLlib registration."""
    return CarlaPlatoonLaneChangeParallelEnv(**kwargs)
