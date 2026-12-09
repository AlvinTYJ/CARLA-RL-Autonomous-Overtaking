"""\
CARLA RL Environment (Gymnasium) for Lane-Change Decision Making (PPO-friendly)

Scenario:
  - Ego vehicle follows a leader vehicle.
  - Leader will occasionally stop for a random duration.
  - Agent decides when to change left to pass and when to return right.

Key fixes / improvements vs original:
  1) Safe-distance units fixed (km/h -> m/s) for time-headway.
  2) Leader stopped-time uses SIM time (step_count * fixed_dt), not wall-clock time.
  3) Correct Gymnasium termination handling (terminated vs truncated).
  4) Avoid reward farming: progress reward reduced and time penalty kept meaningful.
  5) Observation includes right-lane availability/clear for action=2.
  6) Invalid lane-change actions are penalized (instead of silently overriding).
  7) Lane-clear check uses waypoint lane_id matching (less noisy).

Observation space (10 dims):
  0. distance_to_leader: [0,1], 1 = 50m+
  1. own_speed: [0,1], 1 = 50 km/h
  2. leader_speed: [0,1], 1 = 50 km/h
  3. relative_speed: [-1,1], (ego - leader) / 50 km/h
  4. leader_stopped_time: [0,1], 1 = 10s+
  5. left_lane_available: {0,1}
  6. left_lane_clear: {0,1} (no vehicles within clear distance)
  7. right_lane_available: {0,1}
  8. right_lane_clear: {0,1}
  9. is_in_original_lane: {0,1}

Action space (3 discrete):
  0: FOLLOW
  1: LANE_CHANGE_LEFT
  2: LANE_CHANGE_RIGHT

Returns (Gymnasium): obs, reward, terminated, truncated, info
"""

import glob
import os
import sys
import math
import random
import numpy as np

# -----------------------------
# Add CARLA paths
# -----------------------------
script_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(script_dir)

try:
    egg_pattern = os.path.join(
        parent_dir,
        'PythonAPI',
        'carla',
        'dist',
        'carla-*%d.%d-%s.egg' % (
            sys.version_info.major,
            sys.version_info.minor,
            'win-amd64' if os.name == 'nt' else 'linux-x86_64'
        )
    )
    egg_files = glob.glob(egg_pattern)
    if egg_files:
        sys.path.insert(0, egg_files[0])
except Exception:
    pass

# Try Python 3.7 egg
try:
    egg_pattern_37 = os.path.join(
        parent_dir,
        'PythonAPI',
        'carla',
        'dist',
        'carla-*3.7-%s.egg' % ('win-amd64' if os.name == 'nt' else 'linux-x86_64')
    )
    egg_files_37 = glob.glob(egg_pattern_37)
    if egg_files_37:
        sys.path.insert(0, egg_files_37[0])
except Exception:
    pass

carla_path = os.path.join(parent_dir, 'PythonAPI', 'carla')
if os.path.exists(carla_path):
    sys.path.insert(0, carla_path)

sys.path.append(script_dir)

import carla

try:
    import gymnasium as gym
    from gymnasium import spaces
except ImportError:
    import gym
    from gym import spaces


class CarlaLaneChangeEnv(gym.Env):
    """CARLA environment for training lane-change decision-making."""

    metadata = {'render_modes': ['human']}

    # =====================================================================
    # CONFIGURABLE PARAMETERS
    # =====================================================================

    # ============================================================================
    # REWARD VARIABLES - TUNE THESE TO SHAPE AGENT BEHAVIOR
    # ============================================================================

    # Core rewards (balance exploration vs exploitation)
    REWARD_PROGRESS = 0.02          # per step with positive speed (encourages movement)
    REWARD_TIME_PENALTY = -0.05     # per step (encourages efficiency, prevents infinite episodes)

    # Success rewards (should be substantial but not exploitable)
    REWARD_PASS_LEADER = 20.0       # one-time: leader is behind ego
    REWARD_RETURN_TO_LANE = 30.0    # one-time: successful completion

    # Progressive lane change rewards (shape the entire maneuver)
    REWARD_LANE_CHANGE_INITIATED = 0.2   # when agent starts lane change
    REWARD_LANE_CHANGE_PROGRESS = 0.3    # per step during successful lane change
    REWARD_LANE_CHANGE_COMPLETED = 5.0   # when lane change finishes successfully
    REWARD_LANE_CHANGE_ABORTED = -3.0    # when lane change is abandoned

    # Lane position and safety rewards
    REWARD_GOOD_LANE_POSITION = 0.1      # per step when properly centered in lane
    REWARD_BAD_LANE_POSITION = -0.5      # per step when too close to lane boundaries

    # Penalty rewards (prevent dangerous/bad behavior)
    REWARD_COLLISION = -100.0       # episode termination (general)
    REWARD_COLLISION_BARRIER = -150.0  # road barrier collision (most severe)
    REWARD_TOO_CLOSE = -0.5         # per step when distance < TOO_CLOSE_DISTANCE
    REWARD_UNNECESSARY_LANE_CHANGE = -2.0  # lane change when leader moving
    REWARD_FELL_OFF_MAP = -50.0     # episode termination

    # Lane change state machine constants
    LANE_CHANGE_TIMEOUT = 90         # steps before considering lane change failed
    LANE_POSITION_THRESHOLD = 0.3    # distance from lane center (0-1 scale)
    LANE_BOUNDARY_DANGER = 0.8      # proximity to lane boundary (0-1 scale)

    # ============================================================================
    # OTHER VARIABLES - ENVIRONMENT AND CONTROL PARAMETERS
    # ============================================================================

    # Normalization constants (for observation space)
    MAX_DISTANCE = 50.0          # meters
    MAX_SPEED = 50.0             # km/h
    MAX_STOPPED_TIME = 10.0      # seconds

    # Environment setup
    LEADER_SPAWN_OFFSET = 30.0   # meters ahead of ego
    TARGET_SPEED = 20.0          # km/h
    MAX_EPISODE_STEPS = 2000      # decision steps (not physics ticks)

    # Leader behavior control
    LEADER_SHOULD_STOP = False
    LEADER_STOP_TIME_RANGE = (5.0, 15.0)      # seconds
    LEADER_STOP_START_RANGE = (50, 200)       # steps before first stop
    LEADER_DRIVE_RESUME_RANGE = (200, 400)    # steps before next stop cycle

    # Control parameters - FOLLOW action (adaptive cruise control)
    SAFE_DISTANCE_BASE = 7.0      # meters
    TIME_HEADWAY = 1.2            # seconds (IMPORTANT: uses m/s internally)
    FOLLOW_THROTTLE_HIGH = 0.55
    FOLLOW_THROTTLE_LOW = 0.30
    BRAKE_EMERGENCY = 0.85
    BRAKE_MODERATE = 0.35

    # Lane following steering (FOLLOW action)
    WAYPOINT_LOOKAHEAD = 12.0
    STEER_GAIN_FOLLOW = 60.0

    # Lane change parameters
    WAYPOINT_LOOKAHEAD_LANE_CHANGE = 18.0
    STEER_GAIN_LANE_CHANGE = 45.0
    MAX_STEER_LANE_CHANGE = 0.45
    LANE_CHANGE_THROTTLE_HIGH = 0.65
    LANE_CHANGE_THROTTLE_LOW = 0.45
    LANE_CHANGE_RETURN_THROTTLE = 0.55

    # Steering smoothing
    MAX_STEER_CHANGE = 0.10

    # Distance thresholds
    TOO_CLOSE_DISTANCE = 5.0      # meters (for too close penalty)
    LEADER_BEHIND_DISTANCE = -5.0 # meters behind ego (for pass detection)
    LANE_CLEAR_DISTANCE = 45.0  # meters to check for clear lane
    LANE_CLEAR_LATERAL_TOL = 2.0  # meters (used by _lane_clear)

    # Physics and rendering
    FIXED_DELTA_SECONDS = 0.05    # 20 FPS simulation
    VEHICLE_SPAWN_HEIGHT_OFFSET = 0.5  # lift vehicles off ground

    # Leader control parameters
    LEADER_THROTTLE_HIGH = 0.5   # when accelerating
    LEADER_THROTTLE_LOW = 0.3    # when maintaining speed
    LEADER_BRAKE_FULL = 1.0      # full brake when stopping
    LEADER_STEER_GAIN = 40.0     # steering sensitivity
    LEADER_WAYPOINT_LOOKAHEAD = 10.0  # meters ahead for steering
    LEADER_BEHIND_DISTANCE = -5.0
    REWARD_PASS_LEADER = 15.0
    REWARD_RETURN_TO_LANE = 60.0

    # Safety / terminal rewards
    REWARD_COLLISION = -100.0
    REWARD_FELL_OFF_MAP = -50.0

    # Invalid action penalty
    REWARD_INVALID_ACTION = -1.0

    # Physics
    FIXED_DELTA_SECONDS = 0.05      # 20 FPS
    ACTION_REPEAT = 2              # hold chosen action for N physics ticks (2 -> 10 Hz decisions)
    VEHICLE_SPAWN_HEIGHT_OFFSET = 0.5

    # Leader control parameters
    LEADER_THROTTLE_HIGH = 0.50
    LEADER_THROTTLE_LOW = 0.30
    LEADER_BRAKE_FULL = 1.0
    LEADER_STEER_GAIN = 60.0
    LEADER_WAYPOINT_LOOKAHEAD = 14.0

    def __init__(
        self,
        host='127.0.0.1',
        port=2000,
        town='Town01',
        spawn_index=39,
        leader_spawn_offset=None,
        target_speed=None,
        max_episode_steps=None,
        leader_stop_time_range=None,
        action_repeat=None,
        render_mode=None,
    ):
        super().__init__()

        self.host = host
        self.port = port
        self.town = town
        self.spawn_index = spawn_index
        self.leader_spawn_offset = leader_spawn_offset if leader_spawn_offset is not None else self.LEADER_SPAWN_OFFSET
        self.target_speed = target_speed if target_speed is not None else self.TARGET_SPEED
        self.max_episode_steps = max_episode_steps if max_episode_steps is not None else self.MAX_EPISODE_STEPS
        self.leader_stop_time_range = leader_stop_time_range if leader_stop_time_range is not None else self.LEADER_STOP_TIME_RANGE
        self.action_repeat = int(action_repeat) if action_repeat is not None else int(self.ACTION_REPEAT)
        self.render_mode = render_mode

        # Observation: 11 dims (added lane position)
        self.observation_space = spaces.Box(
            low=np.array([0, 0, 0, -1, 0, 0, 0, 0, 0, 0, -1], dtype=np.float32),
            high=np.array([1, 1, 1,  1, 1, 1, 1, 1, 1, 1,  1], dtype=np.float32),
            dtype=np.float32
        )
        self.action_space = spaces.Discrete(3)

        # CARLA objects
        self.client = None
        self.world = None
        self.map = None
        self.ego_vehicle = None
        self.leader_vehicle = None
        self.collision_sensor = None

        # Episode state
        self.step_count = 0                # decision steps
        self._physics_tick_count = 0       # physics ticks
        self.collision_occurred = False
        self.collision_type = None             # 'vehicle', 'barrier', 'static', 'other'
        self.collision_severity = 0.0          # 0-1 scale based on impact
        self.leader_stopped_since_step = None
        self.leader_stop_duration = 0.0
        self.original_lane_id = None
        self.passed_leader = False
        self.returned_to_lane = False

        # Lane change state machine (PlatoonLeader-inspired)
        self.lane_change_active = False
        self.lane_change_target = None          # 'left' or 'right'
        self.lane_change_start_step = None
        self.original_lane_waypoint = None
        self.lane_change_last_reward_step = None

        # Leader stop scheduling
        self._leader_should_stop = False
        self._leader_stop_at_step = None
        self._leader_resume_at_step = None

        # Control state
        self._prev_steer = 0.0

        # Phase-1 evaluation metrics (aggregated per episode; see episode_metrics in info)
        self._min_gap_m = float("inf")
        self._min_ttc_s = float("inf")
        self._sim_time_pass_s = None
        self._sim_time_return_s = None
        self._invalid_lane_change_count = 0
        self._boundary_violation_steps = 0

    # -----------------------------
    # CARLA helpers
    # -----------------------------

    def _connect_carla(self):
        if self.client is None:
            self.client = carla.Client(self.host, self.port)
            self.client.set_timeout(10.0)

            self.world = self.client.get_world()
            self.map = self.world.get_map()

            # Synchronous mode
            settings = self.world.get_settings()
            settings.synchronous_mode = True
            settings.fixed_delta_seconds = self.FIXED_DELTA_SECONDS
            self.world.apply_settings(settings)

    def _spawn_vehicles(self):
        blueprint_library = self.world.get_blueprint_library()
        vehicle_bp = blueprint_library.filter('vehicle.tesla.model3')[0]

        spawn_points = self.map.get_spawn_points()
        if self.spawn_index >= len(spawn_points):
            self.spawn_index = 0

        ego_spawn = spawn_points[self.spawn_index]
        ego_wp = self.map.get_waypoint(ego_spawn.location)
        if ego_wp is None:
            raise RuntimeError('Failed to get waypoint for ego spawn')
        self.original_lane_id = ego_wp.lane_id

        # Find leader waypoint ahead
        leader_wp = ego_wp
        distance = 0.0
        while distance < self.leader_spawn_offset:
            next_wps = leader_wp.next(2.0)
            if not next_wps:
                break
            leader_wp = next_wps[0]
            distance += 2.0

        leader_spawn = leader_wp.transform
        leader_spawn.location.z += self.VEHICLE_SPAWN_HEIGHT_OFFSET

        ego_spawn.location.z += self.VEHICLE_SPAWN_HEIGHT_OFFSET
        self.ego_vehicle = self.world.try_spawn_actor(vehicle_bp, ego_spawn)
        if self.ego_vehicle is None:
            raise RuntimeError('Failed to spawn ego vehicle')

        self.leader_vehicle = self.world.try_spawn_actor(vehicle_bp, leader_spawn)
        if self.leader_vehicle is None:
            self.ego_vehicle.destroy()
            raise RuntimeError('Failed to spawn leader vehicle')

        # Collision sensor
        collision_bp = blueprint_library.find('sensor.other.collision')
        collision_transform = carla.Transform()
        self.collision_sensor = self.world.spawn_actor(
            collision_bp, collision_transform, attach_to=self.ego_vehicle
        )
        self.collision_sensor.listen(self._on_collision)

        # Let physics settle
        for _ in range(10):
            self.world.tick()

    def _on_collision(self, event):
        """Enhanced collision detection with object type identification"""
        self.collision_occurred = True

        # Analyze collision event to determine object type and severity
        if hasattr(event, 'other_actor'):
            other_actor = event.other_actor
            actor_type = other_actor.type_id.lower()

            # Classify collision type
            if 'vehicle' in actor_type:
                self.collision_type = 'vehicle'
            elif any(keyword in actor_type for keyword in ['barrier', 'guardrail', 'wall', 'fence']):
                self.collision_type = 'barrier'
            elif any(keyword in actor_type for keyword in ['static', 'prop', 'building']):
                self.collision_type = 'static'
            else:
                self.collision_type = 'other'

            # Estimate collision severity (simplified - could use impulse data)
            # For now, use a basic severity based on actor type
            severity_map = {
                'barrier': 1.0,    # Road barriers are most dangerous
                'vehicle': 0.8,    # Vehicle collisions
                'static': 0.6,     # Static objects (buildings, etc.)
                'other': 0.4       # Other objects
            }
            self.collision_severity = severity_map.get(self.collision_type, 0.5)
        else:
            # Fallback if event structure is different
            self.collision_type = 'unknown'
            self.collision_severity = 0.5

    @staticmethod
    def _speed_kmh(vehicle) -> float:
        vel = vehicle.get_velocity()
        return 3.6 * math.sqrt(vel.x**2 + vel.y**2 + vel.z**2)

    @staticmethod
    def _dist(a, b) -> float:
        la = a.get_location()
        lb = b.get_location()
        return math.sqrt((la.x - lb.x)**2 + (la.y - lb.y)**2 + (la.z - lb.z)**2)

    def _waypoint(self, location):
        try:
            return self.map.get_waypoint(location, project_to_road=True, lane_type=carla.LaneType.Driving)
        except TypeError:
            # Older CARLA signature
            return self.map.get_waypoint(location)

    def _lane_available(self, side: str) -> bool:
        wp = self._waypoint(self.ego_vehicle.get_location())
        if not wp:
            return False
        if side == 'left':
            adj = wp.get_left_lane()
        else:
            adj = wp.get_right_lane()
        return bool(adj and adj.lane_type == carla.LaneType.Driving)

    def _lane_clear(self, side: str, check_distance=None) -> bool:
        """Check if adjacent lane is clear using waypoint lane_id matching."""
        if check_distance is None:
            check_distance = self.LANE_CLEAR_DISTANCE

        ego_loc = self.ego_vehicle.get_location()
        ego_wp = self._waypoint(ego_loc)
        if not ego_wp:
            return False

        adj_wp = ego_wp.get_left_lane() if side == 'left' else ego_wp.get_right_lane()
        if not adj_wp or adj_wp.lane_type != carla.LaneType.Driving:
            return False

        adj_lane_id = adj_wp.lane_id
        adj_road_id = adj_wp.road_id

        # Ego forward vector for approximate longitudinal distance
        ego_tf = self.ego_vehicle.get_transform()
        fwd = ego_tf.get_forward_vector()

        vehicles = self.world.get_actors().filter('vehicle.*')
        for v in vehicles:
            if v.id in [self.ego_vehicle.id, self.leader_vehicle.id]:
                continue

            v_loc = v.get_location()
            if self._dist(self.ego_vehicle, v) > check_distance:
                continue

            v_wp = self._waypoint(v_loc)
            if not v_wp:
                continue

            # must be on same adjacent lane
            if v_wp.road_id != adj_road_id or v_wp.lane_id != adj_lane_id:
                continue

            # lateral closeness to that lane center (avoid false matches)
            lane_center = adj_wp.transform.location
            lateral = math.sqrt((v_loc.x - lane_center.x)**2 + (v_loc.y - lane_center.y)**2)
            if lateral > self.LANE_CLEAR_LATERAL_TOL:
                continue

            # ensure it's not far behind on a different segment: compute signed distance along ego forward
            rel = carla.Vector3D(v_loc.x - ego_loc.x, v_loc.y - ego_loc.y, 0.0)
            signed = fwd.x * rel.x + fwd.y * rel.y

            # block if within +/- check_distance longitudinally
            if abs(signed) < check_distance:
                return False

        return True

    def _in_original_lane(self) -> bool:
        wp = self._waypoint(self.ego_vehicle.get_location())
        return bool(wp and wp.lane_id == self.original_lane_id)

    def _lane_position(self) -> float:
        """Calculate ego vehicle's position within current lane (-1 to +1, 0 = center)"""
        try:
            wp = self._waypoint(self.ego_vehicle.get_location())
            if not wp:
                return 0.0

            # Get lane boundaries
            left_boundary = wp.get_left_lane()
            right_boundary = wp.get_right_lane()

            if left_boundary and right_boundary:
                # Calculate position relative to lane center
                ego_pos = self.ego_vehicle.get_location()
                left_pos = left_boundary.transform.location
                right_pos = right_boundary.transform.location

                # Use the dominant axis for lane orientation
                dx = abs(right_pos.x - left_pos.x)
                dy = abs(right_pos.y - left_pos.y)

                if dx > dy:
                    # Lane oriented east-west
                    total_width = dx
                    position = (ego_pos.x - left_pos.x) / total_width if total_width > 0 else 0.5
                else:
                    # Lane oriented north-south
                    total_width = dy
                    position = (ego_pos.y - left_pos.y) / total_width if total_width > 0 else 0.5

                # Normalize to [-1, 1] range (0 = center)
                return max(-1.0, min(1.0, (position - 0.5) * 2))
        except:
            pass
        return 0.0

    def _leader_behind(self) -> bool:
        ego_tf = self.ego_vehicle.get_transform()
        ego_loc = ego_tf.location
        leader_loc = self.leader_vehicle.get_location()

        forward = ego_tf.get_forward_vector()
        to_leader = carla.Vector3D(leader_loc.x - ego_loc.x, leader_loc.y - ego_loc.y, 0.0)
        dot = forward.x * to_leader.x + forward.y * to_leader.y
        return dot < self.LEADER_BEHIND_DISTANCE

    # -----------------------------
    # Observation / reward
    # -----------------------------

    def _get_observation(self) -> np.ndarray:
        distance = self._dist(self.ego_vehicle, self.leader_vehicle)
        ego_speed = self._speed_kmh(self.ego_vehicle)
        leader_speed = self._speed_kmh(self.leader_vehicle)
        rel_speed = ego_speed - leader_speed

        # Leader stopped time based on SIM time
        if leader_speed < 1.0:
            if self.leader_stopped_since_step is None:
                self.leader_stopped_since_step = self.step_count
            stopped_time = (self.step_count - self.leader_stopped_since_step) * (self.FIXED_DELTA_SECONDS * self.action_repeat)
        else:
            self.leader_stopped_since_step = None
            stopped_time = 0.0

        self.leader_stop_duration = stopped_time

        left_avail = 1.0 if self._lane_available('left') else 0.0
        left_clear = 1.0 if self._lane_clear('left') else 0.0
        right_avail = 1.0 if self._lane_available('right') else 0.0
        right_clear = 1.0 if self._lane_clear('right') else 0.0
        in_orig = 1.0 if self._in_original_lane() else 0.0
        lane_pos = self._lane_position()

        obs = np.array([
            min(distance / self.MAX_DISTANCE, 1.0),
            min(ego_speed / self.MAX_SPEED, 1.0),
            min(leader_speed / self.MAX_SPEED, 1.0),
            max(-1.0, min(1.0, rel_speed / self.MAX_SPEED)),
            min(stopped_time / self.MAX_STOPPED_TIME, 1.0),
            left_avail,
            left_clear,
            right_avail,
            right_clear,
            in_orig,
            lane_pos,
        ], dtype=np.float32)

        return obs

    def _compute_reward(self, action):
        """Return (reward, terminated, truncated, info)."""
        reward = 0.0
        info = {}

        distance = self._dist(self.ego_vehicle, self.leader_vehicle)
        ego_speed = self._speed_kmh(self.ego_vehicle)
        leader_speed = self._speed_kmh(self.leader_vehicle)
        in_original_lane = self._in_original_lane()
        leader_behind = self._leader_behind()

        # Termination conditions
        if self.collision_occurred:
            info['termination'] = 'collision'
            info['collision_type'] = self.collision_type
            info['collision_severity'] = self.collision_severity

            # Use specific collision rewards based on object type
            if self.collision_type == 'barrier':
                collision_reward = self.REWARD_COLLISION_BARRIER
                info['collision_with_barrier'] = True
            else:
                collision_reward = self.REWARD_COLLISION

            return collision_reward, True, False, info

        # Fell off map
        if self.ego_vehicle.get_location().z < -5.0:
            info['termination'] = 'fell_off'
            return self.REWARD_FELL_OFF_MAP, True, False, info

        # Step limit -> truncated
        if self.step_count >= self.max_episode_steps:
            info['termination'] = 'max_steps'
            # still provide shaping reward for this step
            # (don’t early-return; treat as truncated at end)

        # Progress reward
        if ego_speed > 1.0:
            reward += self.REWARD_PROGRESS

        # Time penalty
        reward += self.REWARD_TIME_PENALTY

        # Too-close penalty (smooth)
        if not leader_behind:
            # use speed-based safe distance
            ego_speed_ms = ego_speed / 3.6
            safe_distance = self.SAFE_DISTANCE_BASE + ego_speed_ms * self.TIME_HEADWAY
            if distance < safe_distance:
                # scaled penalty in [0, 1]
                severity = 1.0 - max(0.0, min(1.0, distance / max(0.1, safe_distance)))
                reward += self.REWARD_TOO_CLOSE * severity
                info['too_close'] = True

        # Progressive lane change rewards (PlatoonLeader-inspired)
        if self.lane_change_active:
            # Check if lane change completed
            if self._check_lane_change_complete():
                reward += self.REWARD_LANE_CHANGE_COMPLETED
                info['lane_change_completed'] = True
            else:
                # Reward progress during lane change (but not too frequently)
                if self.lane_change_last_reward_step is None or self.step_count - self.lane_change_last_reward_step >= 5:
                    reward += self.REWARD_LANE_CHANGE_PROGRESS
                    self.lane_change_last_reward_step = self.step_count
                    info['lane_change_progress'] = True

                # Check for timeout (lane change taking too long)
                if self.step_count - self.lane_change_start_step > self.LANE_CHANGE_TIMEOUT:
                    reward += self.REWARD_LANE_CHANGE_ABORTED
                    info['lane_change_timeout'] = True
                    self.lane_change_active = False
                    self.lane_change_target = None
                    self.lane_change_start_step = None
                    self.lane_change_last_reward_step = None

        # Lane position rewards (encourage staying centered)
        lane_pos = self._lane_position()
        if abs(lane_pos) < self.LANE_POSITION_THRESHOLD:
            reward += self.REWARD_GOOD_LANE_POSITION
            info['good_lane_position'] = True
        elif abs(lane_pos) > self.LANE_BOUNDARY_DANGER:
            reward += self.REWARD_BAD_LANE_POSITION
            info['bad_lane_position'] = True

        # Penalize unnecessary lane change unless leader is truly stopped (use stopped_time)
        stopped_time = self.leader_stop_duration
        if action in [1, 2] and stopped_time < 1.5 and leader_speed > 2.0:
            reward -= 2.0
            info['unnecessary_lane_change'] = True

        # Passing reward
        if leader_behind and not self.passed_leader:
            self.passed_leader = True
            reward += self.REWARD_PASS_LEADER
            info['passed_leader'] = True

        # Success: returned to original lane after passing
        if self.passed_leader and in_original_lane and not self.returned_to_lane:
            self.returned_to_lane = True
            reward += self.REWARD_RETURN_TO_LANE
            info['returned_to_lane'] = True
            info['termination'] = 'success'
            return reward, True, False, info

        terminated = False
        truncated = (info.get('termination') == 'max_steps')
        return reward, terminated, truncated, info

    # -----------------------------
    # Control
    # -----------------------------

    def _apply_action(self, action: int) -> float:
        """Apply chosen high-level action. Returns invalid_action_penalty (0 or negative)."""
        invalid_penalty = 0.0

        ego_speed = self._speed_kmh(self.ego_vehicle)
        leader_speed = self._speed_kmh(self.leader_vehicle)
        distance = self._dist(self.ego_vehicle, self.leader_vehicle)

        wp = self._waypoint(self.ego_vehicle.get_location())
        ego_tf = self.ego_vehicle.get_transform()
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

        if action == 0:
            # FOLLOW: Adaptive cruise control with lane change completion check
            # Check if we just completed a lane change
            if self.lane_change_active:
                self._check_lane_change_complete()

            # Optional: Auto-trigger lane change if gap is too small (like PlatoonLeader)
            # Comment out if you want fully manual control
            # if not self.lane_change_active and self._check_lane_change_needed():
            #     # Auto lane change - could set action to 1 or 2 here
            #     pass

            ego_speed_ms = ego_speed / 3.6
            safe_distance = self.SAFE_DISTANCE_BASE + ego_speed_ms * self.TIME_HEADWAY

            if distance < 0.6 * safe_distance:
                control.throttle = 0.0
                control.brake = self.BRAKE_EMERGENCY
            elif distance < safe_distance:
                control.throttle = 0.0
                control.brake = self.BRAKE_MODERATE
            elif ego_speed < min(leader_speed, self.target_speed):
                control.throttle = self.FOLLOW_THROTTLE_HIGH
                control.brake = 0.0
            else:
                control.throttle = self.FOLLOW_THROTTLE_LOW
                control.brake = 0.0

            if wp:
                # Use speed-based lookahead and robust junction waypoint selection.
                # This mirrors the leader-side logic to reduce off-road behavior on turns.
                lookahead_m = max(4.0, min(10.0, ego_speed / 4.0))
                next_wps = wp.next(lookahead_m)
                if next_wps:
                    if len(next_wps) > 1 or getattr(wp, 'is_junction', False):
                        current_lane_yaw = wp.transform.rotation.yaw
                        best_wp = None
                        best_score = None

                        for cand in next_wps:
                            cand_lane_yaw = cand.transform.rotation.yaw
                            yaw_diff = abs(self._norm_angle_deg(cand_lane_yaw - current_lane_yaw))

                            # Prefer same lane_id and driving lane candidates.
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

        elif action == 1:
            # Lane change left (PlatoonLeader-inspired)
            if (not self._lane_available('left')) or (not self._lane_clear('left')):
                invalid_penalty += self.REWARD_INVALID_ACTION
                action = 0  # fallback to follow
                return invalid_penalty + self._apply_action(action)

            # Check if we need to start lane change
            if not self.lane_change_active:
                self.lane_change_target = 'left'
                lane_change_steer, lane_change_throttle, lane_change_brake = self._execute_lane_change()
                control.steer = lane_change_steer
                control.throttle = lane_change_throttle
                control.brake = lane_change_brake
            else:
                # Continue existing lane change
                lane_change_steer, lane_change_throttle, lane_change_brake = self._execute_lane_change()
                control.steer = lane_change_steer
                control.throttle = lane_change_throttle
                control.brake = lane_change_brake

        elif action == 2:
            # Lane change right (PlatoonLeader-inspired)
            if (not self._lane_available('right')) or (not self._lane_clear('right')):
                invalid_penalty += self.REWARD_INVALID_ACTION
                action = 0  # fallback to follow
                return invalid_penalty + self._apply_action(action)

            # Check if we need to start lane change
            if not self.lane_change_active:
                self.lane_change_target = 'right'
                lane_change_steer, lane_change_throttle, lane_change_brake = self._execute_lane_change()
                control.steer = lane_change_steer
                control.throttle = lane_change_throttle
                control.brake = lane_change_brake
            else:
                # Continue existing lane change
                lane_change_steer, lane_change_throttle, lane_change_brake = self._execute_lane_change()
                control.steer = lane_change_steer
                control.throttle = lane_change_throttle
                control.brake = lane_change_brake

        # Smooth steering
        if control.steer > self._prev_steer + self.MAX_STEER_CHANGE:
            control.steer = self._prev_steer + self.MAX_STEER_CHANGE
        elif control.steer < self._prev_steer - self.MAX_STEER_CHANGE:
            control.steer = self._prev_steer - self.MAX_STEER_CHANGE
        self._prev_steer = control.steer

        self.ego_vehicle.apply_control(control)
        return invalid_penalty

    def _control_leader(self):
        leader_speed = self._speed_kmh(self.leader_vehicle)
        control = carla.VehicleControl()

        # Schedule initialization
        if self._leader_stop_at_step is None:
            self._leader_should_stop = False
            self._leader_resume_at_step = None
            if self.LEADER_SHOULD_STOP:
                self._leader_stop_at_step = random.randint(*self.LEADER_STOP_START_RANGE)
            else:
                self._leader_stop_at_step = 10**9

        # Start stop
        if self.LEADER_SHOULD_STOP and self.step_count >= self._leader_stop_at_step and not self._leader_should_stop:
            self._leader_should_stop = True
            stop_duration = random.uniform(*self.leader_stop_time_range)
            stop_steps = int(stop_duration / (self.FIXED_DELTA_SECONDS * self.action_repeat))
            self._leader_resume_at_step = self.step_count + max(1, stop_steps)

        # Resume driving
        if self._leader_resume_at_step is not None and self.step_count >= self._leader_resume_at_step:
            self._leader_should_stop = False
            self._leader_stop_at_step = self.step_count + random.randint(*self.LEADER_DRIVE_RESUME_RANGE)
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

                # Speed-based lookahead (PlatoonLeader approach)
                lookahead_m = max(4.0, min(10.0, leader_speed / 4.0))  # 20 km/h -> ~5m
                next_waypoints = wp.next(lookahead_m)

                if next_waypoints:
                    # Junction handling (PlatoonLeader approach)
                    if len(next_waypoints) > 1 or getattr(wp, 'is_junction', False):
                        current_lane_yaw = wp.transform.rotation.yaw
                        best_wp = None
                        best_score = None

                        for cand in next_waypoints:
                            cand_lane_yaw = cand.transform.rotation.yaw
                            yaw_diff = abs(self._norm_angle_deg(cand_lane_yaw - current_lane_yaw))

                            # Prefer same lane_id
                            lane_penalty = 0.0 if cand.lane_id == wp.lane_id else 25.0

                            # Avoid non-driving lanes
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
                        # Only one continuation (normal road/corner)
                        next_wp = next_waypoints[0]

                    # Steering calculation
                    target = next_wp.transform.location
                    dx = target.x - leader_location.x
                    dy = target.y - leader_location.y
                    target_yaw = math.degrees(math.atan2(dy, dx))
                    angle_diff = (target_yaw - leader_rotation + 180) % 360 - 180
                    control.steer = max(-1.0, min(1.0, angle_diff / self.LEADER_STEER_GAIN))

        control.hand_brake = False
        self.leader_vehicle.apply_control(control)

    def _norm_angle_deg(self, angle):
        """Normalize angle to [-180, 180] degrees"""
        while angle > 180:
            angle -= 360
        while angle < -180:
            angle += 360
        return angle

    def _check_lane_change_needed(self):
        """Check if lane change is necessary (PlatoonLeader approach)"""
        distance = self._dist(self.ego_vehicle, self.leader_vehicle)
        lane_change_threshold = self.SAFE_DISTANCE_BASE  # Use safe distance as threshold

        # Check if gap is too small (similar to platoon controller logic)
        if distance < lane_change_threshold and self.leader_stop_duration > 1.0:
            # Check if adjacent lanes are available and clear
            waypoint = self._waypoint(self.ego_vehicle.get_location())
            if not waypoint:
                return False

            # Try left lane first, then right (prefer left like platoon controller)
            left_lane = waypoint.get_left_lane()
            right_lane = waypoint.get_right_lane()

            # Check if lanes are valid driving lanes and clear
            if (left_lane and left_lane.lane_type == carla.LaneType.Driving and
                self._lane_clear('left', check_distance=self.LANE_CLEAR_DISTANCE)):
                self.lane_change_target = 'left'
                return True
            elif (right_lane and right_lane.lane_type == carla.LaneType.Driving and
                  self._lane_clear('right', check_distance=self.LANE_CLEAR_DISTANCE)):
                self.lane_change_target = 'right'
                return True

        return False

    def _execute_lane_change(self):
        """Execute lane change maneuver (PlatoonLeader-inspired)"""
        if not self.lane_change_active:
            self.lane_change_active = True
            self.lane_change_start_step = self.step_count
            waypoint = self._waypoint(self.ego_vehicle.get_location())
            if waypoint:
                self.original_lane_waypoint = waypoint

        # Get target lane waypoint
        current_waypoint = self._waypoint(self.ego_vehicle.get_location())
        if not current_waypoint:
            self.lane_change_active = False
            return

        target_lane = None
        if self.lane_change_target == 'left':
            target_lane = current_waypoint.get_left_lane()
        elif self.lane_change_target == 'right':
            target_lane = current_waypoint.get_right_lane()

        if target_lane and target_lane.lane_type == carla.LaneType.Driving:
            # Steer toward target lane (PlatoonLeader approach)
            target_location = target_lane.transform.location
            vehicle_location = self.ego_vehicle.get_location()
            vehicle_transform = self.ego_vehicle.get_transform()

            # Calculate steering to target lane
            dx = target_location.x - vehicle_location.x
            dy = target_location.y - vehicle_location.y
            target_yaw = math.degrees(math.atan2(dy, dx))
            angle_diff = target_yaw - vehicle_transform.rotation.yaw

            # Normalize angle
            angle_diff = self._norm_angle_deg(angle_diff)

            steer_value = max(-self.MAX_STEER_LANE_CHANGE, min(self.MAX_STEER_LANE_CHANGE, angle_diff / self.STEER_GAIN_LANE_CHANGE))

            # Return steering control for lane change
            return steer_value, self.LANE_CHANGE_THROTTLE_HIGH, 0.0  # steer, throttle, brake
        else:
            # Target lane not available, abort lane change
            self.lane_change_active = False
            self.lane_change_target = None
            return 0.0, self.FOLLOW_THROTTLE_LOW, 0.0  # fallback to follow

    def _check_lane_change_complete(self):
        """Check if lane change is complete (PlatoonLeader approach)"""
        if not self.lane_change_active or not self.original_lane_waypoint:
            return False

        current_lane_wp = self._waypoint(self.ego_vehicle.get_location())
        if not current_lane_wp:
            return False

        distance_to_leader = self._dist(self.ego_vehicle, self.leader_vehicle)

        # Check if we're now in the target lane
        if self.lane_change_target == 'left':
            # For left lane change, check if right lane now matches original
            right_lane = current_lane_wp.get_right_lane()
            if right_lane and hasattr(right_lane, 'id') and hasattr(self.original_lane_waypoint, 'id'):
                if right_lane.id == self.original_lane_waypoint.id:
                    # Lane change complete if safe gap exists
                    if distance_to_leader > self.SAFE_DISTANCE_BASE * 1.5:
                        self.lane_change_active = False
                        self.lane_change_target = None
                        return True
        elif self.lane_change_target == 'right':
            # For right lane change, check if left lane now matches original
            left_lane = current_lane_wp.get_left_lane()
            if left_lane and hasattr(left_lane, 'id') and hasattr(self.original_lane_waypoint, 'id'):
                if left_lane.id == self.original_lane_waypoint.id:
                    # Lane change complete if safe gap exists
                    if distance_to_leader > self.SAFE_DISTANCE_BASE * 1.5:
                        self.lane_change_active = False
                        self.lane_change_target = None
                        return True

        return False

    # -----------------------------
    # Gym API
    # -----------------------------

    def reset(self, seed=None, options=None):
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)

        self._cleanup()
        self._connect_carla()
        self._spawn_vehicles()

        self.step_count = 0
        self._physics_tick_count = 0
        self.collision_occurred = False
        self.collision_type = None
        self.collision_severity = 0.0
        self.leader_stopped_since_step = None
        self.leader_stop_duration = 0.0
        self.passed_leader = False
        self.returned_to_lane = False

        # Reset lane change state machine (PlatoonLeader-inspired)
        self.lane_change_active = False
        self.lane_change_target = None
        self.lane_change_start_step = None
        self.original_lane_waypoint = None
        self.lane_change_last_reward_step = None

        self._prev_steer = 0.0

        self._leader_should_stop = False
        self._leader_stop_at_step = None
        self._leader_resume_at_step = None

        self._min_gap_m = float("inf")
        self._min_ttc_s = float("inf")
        self._sim_time_pass_s = None
        self._sim_time_return_s = None
        self._invalid_lane_change_count = 0
        self._boundary_violation_steps = 0

        obs = self._get_observation()
        info = {}
        return obs, info

    def _decision_dt_s(self) -> float:
        return float(self.FIXED_DELTA_SECONDS) * float(self.action_repeat)

    def _sim_time_s(self) -> float:
        return float(self.step_count) * self._decision_dt_s()

    def _collect_episode_metrics(self) -> dict:
        """Fixed evaluation suite fields (Phase 1)."""
        T = self._sim_time_pass_s
        R = self._sim_time_return_s
        steps = int(self.step_count)
        inv = int(self._invalid_lane_change_count)
        return {
            "min_gap_m": None if self._min_gap_m == float("inf") else float(self._min_gap_m),
            "min_ttc_s": None if self._min_ttc_s == float("inf") else float(self._min_ttc_s),
            "time_to_pass_stopped_leader_s": T,
            "time_to_return_to_original_lane_s": R,
            "time_pass_to_return_s": (R - T) if (T is not None and R is not None) else None,
            "invalid_lane_change_count": inv,
            "invalid_lane_change_rate": (inv / steps) if steps > 0 else 0.0,
            "lane_boundary_violation_steps": int(self._boundary_violation_steps),
            "lane_boundary_violation_rate": (self._boundary_violation_steps / steps) if steps > 0 else 0.0,
            "decision_steps": steps,
            "sim_time_s": self._sim_time_s(),
        }

    def _update_episode_metrics(self, action: int, invalid_penalty: float, info: dict) -> None:
        """Update running mins and counters; attach episode_metrics when episode ends."""
        if self.ego_vehicle is None or self.leader_vehicle is None:
            return

        dist = self._dist(self.ego_vehicle, self.leader_vehicle)
        self._min_gap_m = min(self._min_gap_m, dist)

        ego_kmh = self._speed_kmh(self.ego_vehicle)
        leader_kmh = self._speed_kmh(self.leader_vehicle)
        rel_ms = (ego_kmh - leader_kmh) / 3.6
        if rel_ms > 1e-3:
            ttc = dist / rel_ms
            self._min_ttc_s = min(self._min_ttc_s, ttc)

        info["sim_time_s"] = float(self._sim_time_s())
        info["gap_m"] = float(dist)
        info["ttc_s"] = float(dist / rel_ms) if rel_ms > 1e-3 else None

        if info.get("passed_leader") and self._sim_time_pass_s is None:
            self._sim_time_pass_s = float(self._sim_time_s())

        if info.get("termination") == "success":
            self._sim_time_return_s = float(self._sim_time_s())

        if int(action) in (1, 2):
            if invalid_penalty != 0.0 or info.get("unnecessary_lane_change"):
                self._invalid_lane_change_count += 1

        if info.get("bad_lane_position"):
            self._boundary_violation_steps += 1

        term = info.get("termination")
        if term in ("collision", "fell_off", "success") or term == "max_steps":
            info["episode_metrics"] = self._collect_episode_metrics()

    def step(self, action: int):
        self.step_count += 1

        # Apply action once per decision step
        invalid_penalty = self._apply_action(int(action))

        # Run physics ticks (action repeat)
        for _ in range(self.action_repeat):
            self._control_leader()
            self.world.tick()
            self._physics_tick_count += 1
            if self.collision_occurred:
                break

        obs = self._get_observation()
        reward, terminated, truncated, info = self._compute_reward(int(action))
        reward += float(invalid_penalty)
        self._update_episode_metrics(int(action), float(invalid_penalty), info)

        return obs, float(reward), bool(terminated), bool(truncated), info

    def _cleanup(self):
        actors = []
        if self.collision_sensor is not None:
            actors.append(self.collision_sensor)
        if self.ego_vehicle is not None:
            actors.append(self.ego_vehicle)
        if self.leader_vehicle is not None:
            actors.append(self.leader_vehicle)

        for a in actors:
            try:
                a.destroy()
            except Exception:
                pass

        self.collision_sensor = None
        self.ego_vehicle = None
        self.leader_vehicle = None

    def close(self):
        self._cleanup()
        if self.world is not None:
            try:
                settings = self.world.get_settings()
                settings.synchronous_mode = False
                self.world.apply_settings(settings)
            except Exception:
                pass


# Standalone quick test
if __name__ == '__main__':
    print('Testing CarlaLaneChangeEnv (PPO-ready)...')

    env = CarlaLaneChangeEnv(
        host='127.0.0.1',
        port=2000,
        spawn_index=39,
        target_speed=20.0,
        max_episode_steps=300,
        action_repeat=2,
    )

    try:
        obs, info = env.reset(seed=0)
        print('Initial obs:', obs)
        total = 0.0
        for t in range(200):
            a = env.action_space.sample()
            obs, r, terminated, truncated, info = env.step(a)
            total += r
            if t % 20 == 0:
                print(f't={t:03d} a={a} r={r:+.3f} term={terminated} trunc={truncated} obs={obs}')
            if terminated or truncated:
                print('Episode end:', info, 'total=', total)
                break
        print('Total reward:', total)
    finally:
        env.close()
        print('Closed.')
