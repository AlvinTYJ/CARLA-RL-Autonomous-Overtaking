"""
CARLA RL Environment (Gymnasium) for Continuous Lane-Change Decision Making (PPO-friendly)

Scenario - CONTINUOUS DRIVING:
  - Ego vehicle follows a leader vehicle that NEVER stops.
  - Agent learns to maintain safe following distance and make strategic lane changes.
  - Focus: Efficient lane utilization, safe following, and traffic flow optimization.

Key optimizations for continuous driving:
  1) Simplified leader control (no stopping logic)
  2) Streamlined observation space (no leader stopped time)
  3) Adjusted reward structure for continuous traffic flow
  4) Focus on safe following and lane change efficiency

Observation space (9 dims):
  0. distance_to_leader: [0,1], 1 = 50m+
  1. own_speed: [0,1], 1 = 50 km/h
  2. leader_speed: [0,1], 1 = 50 km/h
  3. relative_speed: [-1,1], (ego - leader) / 50 km/h
  4. left_lane_available: {0,1}
  5. left_lane_clear: {0,1} (no vehicles within clear distance)
  6. right_lane_available: {0,1}
  7. right_lane_clear: {0,1}
  8. is_in_original_lane: {0,1}

Action space (3 discrete):
  0: FOLLOW - maintain lane with adaptive cruise control
  1: LANE_CHANGE_LEFT - change to left lane
  2: LANE_CHANGE_RIGHT - change to right lane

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
    egg_pattern = os.path.join(parent_dir, 'PythonAPI', 'carla', 'dist',
                               'carla-*%d.%d-%s.egg' % (
                                   sys.version_info.major,
                                   sys.version_info.minor,
                                   'win-amd64' if os.name == 'nt' else 'linux-x86_64'))
    egg_files = glob.glob(egg_pattern)
    if egg_files:
        sys.path.insert(0, egg_files[0])
except Exception:
    pass

# Try Python 3.7 egg
try:
    egg_pattern_37 = os.path.join(parent_dir, 'PythonAPI', 'carla', 'dist',
                                 'carla-*3.7-%s.egg' % (
                                     'win-amd64' if os.name == 'nt' else 'linux-x86_64'))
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


class CarlaContinuousEnv(gym.Env):
    """
    CARLA environment for continuous lane-change decision making.

    Optimized for scenarios where leader vehicle never stops.
    """

    metadata = {'render_modes': ['human']}

    # ============================================================================
    # CONFIGURABLE PARAMETERS
    # ============================================================================

    # ============================================================================
    # REWARD VARIABLES - TUNE THESE TO SHAPE AGENT BEHAVIOR
    # ============================================================================

    # Core rewards (balance exploration vs exploitation)
    REWARD_PROGRESS = 0.05          # per step with positive speed (higher for continuous driving)
    REWARD_TIME_PENALTY = -0.02     # per step (lighter penalty for continuous scenarios)

    # Success rewards (lane change completion)
    REWARD_LANE_CHANGE_SUCCESS = 15.0    # completing any lane change maneuver
    REWARD_MAINTAIN_DISTANCE = 0.1      # per step when maintaining good following distance

    # Penalty rewards (prevent dangerous behavior)
    REWARD_COLLISION = -100.0       # episode termination
    REWARD_TOO_CLOSE = -1.0         # per step when dangerously close
    REWARD_LANE_CHANGE_FAIL = -5.0  # failed lane change (collision or timeout)
    REWARD_FELL_OFF_MAP = -50.0     # episode termination

    # ============================================================================
    # OTHER VARIABLES - ENVIRONMENT AND CONTROL PARAMETERS
    # ============================================================================

    # Normalization constants (for observation space)
    MAX_DISTANCE = 50.0          # meters
    MAX_SPEED = 50.0             # km/h

    # Environment setup
    LEADER_SPAWN_OFFSET = 25.0   # meters ahead (closer for continuous driving)
    TARGET_SPEED = 25.0          # km/h (slightly faster for continuous flow)
    MAX_EPISODE_STEPS = 1000      # longer episodes for continuous driving

    # Leader behavior (simplified - never stops)
    LEADER_SHOULD_STOP = False   # Always False for this environment
    LEADER_SPEED_VARIATION = 2.0 # km/h variation for realistic driving

    # Control parameters - FOLLOW action (adaptive cruise control)
    SAFE_DISTANCE_BASE = 6.0      # meters
    TIME_HEADWAY = 1.0            # seconds (shorter for continuous driving)
    FOLLOW_THROTTLE_HIGH = 0.6
    FOLLOW_THROTTLE_LOW = 0.3
    BRAKE_EMERGENCY = 0.8
    BRAKE_MODERATE = 0.3

    # Lane following steering
    WAYPOINT_LOOKAHEAD = 10.0
    STEER_GAIN_FOLLOW = 50.0

    # Lane change parameters
    WAYPOINT_LOOKAHEAD_LANE_CHANGE = 15.0
    STEER_GAIN_LANE_CHANGE = 40.0
    MAX_STEER_LANE_CHANGE = 0.4
    LANE_CHANGE_THROTTLE = 0.5
    LANE_CHANGE_DURATION_MAX = 60  # steps to complete lane change

    # Steering smoothing
    MAX_STEER_CHANGE = 0.08

    # Distance thresholds
    TOO_CLOSE_DISTANCE = 4.0      # meters (stricter for continuous driving)
    GOOD_DISTANCE_MIN = 6.0       # meters
    GOOD_DISTANCE_MAX = 15.0      # meters
    LANE_CLEAR_DISTANCE = 40.0    # meters to check for clear lane

    # Physics and rendering
    FIXED_DELTA_SECONDS = 0.05    # 20 FPS simulation
    VEHICLE_SPAWN_HEIGHT_OFFSET = 0.5  # lift vehicles off ground

    # Leader control parameters
    LEADER_THROTTLE_HIGH = 0.6   # when accelerating
    LEADER_THROTTLE_LOW = 0.4    # when maintaining speed
    LEADER_STEER_GAIN = 45.0     # steering sensitivity
    LEADER_WAYPOINT_LOOKAHEAD = 12.0  # meters ahead for steering

    def __init__(
        self,
        host='127.0.0.1',
        port=2000,
        town='Town01',
        spawn_index=39,
        leader_spawn_offset=None,  # meters ahead (uses LEADER_SPAWN_OFFSET if None)
        target_speed=None,  # km/h (uses TARGET_SPEED if None)
        max_episode_steps=None,  # (uses MAX_EPISODE_STEPS if None)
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
        self.render_mode = render_mode

        # Define spaces (9 dimensions - no leader stopped time)
        self.observation_space = spaces.Box(
            low=np.array([0, 0, 0, -1, 0, 0, 0, 0, 0], dtype=np.float32),
            high=np.array([1, 1, 1, 1, 1, 1, 1, 1, 1], dtype=np.float32),
            dtype=np.float32
        )

        self.action_space = spaces.Discrete(3)  # FOLLOW, LEFT, RIGHT

        # CARLA objects (initialized in reset)
        self.client = None
        self.world = None
        self.map = None
        self.ego_vehicle = None
        self.leader_vehicle = None
        self.collision_sensor = None

        # Episode state
        self.step_count = 0
        self.collision_occurred = False
        self.current_action = 0
        self.lane_change_in_progress = False
        self.lane_change_start_time = None
        self.lane_change_start_step = None
        self.last_lane_change_reward = 0.0

        # Control state for smooth actions
        self._prev_steer = 0.0

        # Leader speed variation
        self._leader_speed_offset = 0.0

    def _connect_carla(self):
        """Connect to CARLA server"""
        if self.client is None:
            self.client = carla.Client(self.host, self.port)
            self.client.set_timeout(10.0)

            # Map already loaded by start_map.py

            self.world = self.client.get_world()
            self.map = self.world.get_map()

            # Set synchronous mode
            settings = self.world.get_settings()
            settings.synchronous_mode = True
            settings.fixed_delta_seconds = self.FIXED_DELTA_SECONDS
            self.world.apply_settings(settings)

    def _spawn_vehicles(self):
        """Spawn ego and leader vehicles"""
        blueprint_library = self.world.get_blueprint_library()
        vehicle_bp = blueprint_library.filter('vehicle.tesla.model3')[0]

        spawn_points = self.map.get_spawn_points()

        if self.spawn_index >= len(spawn_points):
            self.spawn_index = 0

        ego_spawn = spawn_points[self.spawn_index]

        # Get waypoint and advance for leader spawn
        ego_wp = self.map.get_waypoint(ego_spawn.location)
        self.original_lane_id = ego_wp.lane_id

        # Find leader spawn point ahead
        leader_wp = ego_wp
        distance = 0
        while distance < self.leader_spawn_offset:
            next_wps = leader_wp.next(2.0)
            if not next_wps:
                break
            leader_wp = next_wps[0]
            distance += 2.0

        leader_spawn = leader_wp.transform
        leader_spawn.location.z += self.VEHICLE_SPAWN_HEIGHT_OFFSET  # Lift slightly

        # Spawn ego
        ego_spawn.location.z += self.VEHICLE_SPAWN_HEIGHT_OFFSET
        self.ego_vehicle = self.world.try_spawn_actor(vehicle_bp, ego_spawn)
        if self.ego_vehicle is None:
            raise RuntimeError("Failed to spawn ego vehicle")

        # Spawn leader
        self.leader_vehicle = self.world.try_spawn_actor(vehicle_bp, leader_spawn)
        if self.leader_vehicle is None:
            self.ego_vehicle.destroy()
            raise RuntimeError("Failed to spawn leader vehicle")

        # Setup collision sensor
        collision_bp = blueprint_library.find('sensor.other.collision')
        collision_transform = carla.Transform()
        self.collision_sensor = self.world.spawn_actor(
            collision_bp, collision_transform, attach_to=self.ego_vehicle
        )
        self.collision_sensor.listen(self._on_collision)

        # Tick to let physics settle
        for _ in range(10):
            self.world.tick()

    def _on_collision(self, event):
        """Collision callback"""
        self.collision_occurred = True

    def _get_speed(self, vehicle):
        """Get vehicle speed in km/h"""
        vel = vehicle.get_velocity()
        return 3.6 * math.sqrt(vel.x**2 + vel.y**2 + vel.z**2)

    def _get_distance(self, v1, v2):
        """Get distance between two vehicles"""
        loc1 = v1.get_location()
        loc2 = v2.get_location()
        return math.sqrt(
            (loc1.x - loc2.x)**2 +
            (loc1.y - loc2.y)**2 +
            (loc1.z - loc2.z)**2
        )

    def _waypoint(self, location):
        """Get waypoint for location"""
        return self.map.get_waypoint(location)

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

        # Check for vehicles in the adjacent lane
        vehicles = self.world.get_actors().filter('vehicle.*')
        for v in vehicles:
            if v.id in [self.ego_vehicle.id, self.leader_vehicle.id]:
                continue
            v_loc = v.get_location()
            # Check if vehicle is in adjacent lane and within distance
            adj_lane_loc = adj_wp.transform.location
            dist_to_adj_lane = math.sqrt((v_loc.x - adj_lane_loc.x)**2 + (v_loc.y - adj_lane_loc.y)**2)
            dist_to_ego = math.sqrt((v_loc.x - ego_loc.x)**2 + (v_loc.y - ego_loc.y)**2)
            if dist_to_adj_lane < 3.0 and dist_to_ego < check_distance:
                return False
        return True

    def _is_left_lane_available(self):
        """Check if left lane exists and is drivable"""
        wp = self.map.get_waypoint(self.ego_vehicle.get_location())
        if not wp:
            return False
        left = wp.get_left_lane()
        if not left:
            return False
        return left.lane_type == carla.LaneType.Driving

    def _is_right_lane_available(self):
        """Check if right lane exists and is drivable"""
        wp = self.map.get_waypoint(self.ego_vehicle.get_location())
        if not wp:
            return False
        right = wp.get_right_lane()
        if not right:
            return False
        return right.lane_type == carla.LaneType.Driving

    def _is_in_original_lane(self):
        """Check if ego is in original lane"""
        wp = self.map.get_waypoint(self.ego_vehicle.get_location())
        if not wp:
            return False
        return wp.lane_id == self.original_lane_id

    def _get_observation(self):
        """Build observation vector (9 dimensions)"""
        distance = self._get_distance(self.ego_vehicle, self.leader_vehicle)
        ego_speed = self._get_speed(self.ego_vehicle)
        leader_speed = self._get_speed(self.leader_vehicle)
        relative_speed = ego_speed - leader_speed

        obs = np.array([
            min(distance / self.MAX_DISTANCE, 1.0),
            min(ego_speed / self.MAX_SPEED, 1.0),
            min(leader_speed / self.MAX_SPEED, 1.0),
            max(-1.0, min(1.0, relative_speed / self.MAX_SPEED)),
            1.0 if self._is_left_lane_available() else 0.0,
            1.0 if self._lane_clear('left') else 0.0,
            1.0 if self._is_right_lane_available() else 0.0,
            1.0 if self._lane_clear('right') else 0.0,
            1.0 if self._is_in_original_lane() else 0.0,
        ], dtype=np.float32)

        return obs

    def _apply_action(self, action):
        """Apply the chosen action to the ego vehicle"""
        control = carla.VehicleControl()

        ego_speed = self._get_speed(self.ego_vehicle)
        distance = self._get_distance(self.ego_vehicle, self.leader_vehicle)
        leader_speed = self._get_speed(self.leader_vehicle)

        wp = self.map.get_waypoint(self.ego_vehicle.get_location())
        ego_transform = self.ego_vehicle.get_transform()
        ego_yaw = ego_transform.rotation.yaw

        if action == 0:  # FOLLOW
            # Adaptive cruise control
            safe_distance = self.SAFE_DISTANCE_BASE + ego_speed * self.TIME_HEADWAY / 3.6  # Convert to meters

            if distance < safe_distance * 0.5:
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

            # Lane following steering
            if wp:
                next_wps = wp.next(self.WAYPOINT_LOOKAHEAD)
                if next_wps:
                    target = next_wps[0].transform.location
                    dx = target.x - ego_transform.location.x
                    dy = target.y - ego_transform.location.y
                    target_yaw = math.degrees(math.atan2(dy, dx))
                    angle_diff = (target_yaw - ego_yaw + 180) % 360 - 180
                    control.steer = max(-1, min(1, angle_diff / self.STEER_GAIN_FOLLOW))

        elif action == 1:  # LANE_CHANGE_LEFT
            if wp and not self.lane_change_in_progress:
                left = wp.get_left_lane()
                if left and left.lane_type == carla.LaneType.Driving:
                    self.lane_change_in_progress = True
                    self.lane_change_start_step = self.step_count

            if self.lane_change_in_progress:
                # Check if lane change completed or timed out
                current_lane = self._is_in_original_lane()
                if not current_lane:  # Successfully changed lanes
                    self.lane_change_in_progress = False
                elif self.step_count - self.lane_change_start_step > self.LANE_CHANGE_DURATION_MAX:
                    self.lane_change_in_progress = False  # Timeout

                # Steering toward left lane
                left_lane = wp.get_left_lane()
                if left_lane:
                    left_ahead = left_lane.next(self.WAYPOINT_LOOKAHEAD_LANE_CHANGE)
                    if left_ahead:
                        target = left_ahead[0].transform.location
                    else:
                        target = left_lane.transform.location
                else:
                    # Emergency fallback - shouldn't happen if we checked properly
                    return self._apply_action(0)

                dx = target.x - ego_transform.location.x
                dy = target.y - ego_transform.location.y
                target_yaw = math.degrees(math.atan2(dy, dx))
                angle_diff = (target_yaw - ego_yaw + 180) % 360 - 180
                control.steer = max(-self.MAX_STEER_LANE_CHANGE, min(self.MAX_STEER_LANE_CHANGE, angle_diff / self.STEER_GAIN_LANE_CHANGE))
                control.throttle = self.LANE_CHANGE_THROTTLE
                control.brake = 0.0
            else:
                # Cannot change lanes, follow instead
                return self._apply_action(0)

        elif action == 2:  # LANE_CHANGE_RIGHT
            if wp and not self.lane_change_in_progress:
                right = wp.get_right_lane()
                if right and right.lane_type == carla.LaneType.Driving:
                    self.lane_change_in_progress = True
                    self.lane_change_start_step = self.step_count

            if self.lane_change_in_progress:
                # Check if lane change completed or timed out
                current_lane = self._is_in_original_lane()
                if current_lane:  # Successfully returned to original lane
                    self.lane_change_in_progress = False
                elif self.step_count - self.lane_change_start_step > self.LANE_CHANGE_DURATION_MAX:
                    self.lane_change_in_progress = False  # Timeout

                # Steering toward right lane
                right_lane = wp.get_right_lane()
                if right_lane:
                    right_ahead = right_lane.next(self.WAYPOINT_LOOKAHEAD_LANE_CHANGE)
                    if right_ahead:
                        target = right_ahead[0].transform.location
                    else:
                        target = right_lane.transform.location
                else:
                    # Emergency fallback - shouldn't happen if we checked properly
                    return self._apply_action(0)

                dx = target.x - ego_transform.location.x
                dy = target.y - ego_transform.location.y
                target_yaw = math.degrees(math.atan2(dy, dx))
                angle_diff = (target_yaw - ego_yaw + 180) % 360 - 180
                control.steer = max(-self.MAX_STEER_LANE_CHANGE, min(self.MAX_STEER_LANE_CHANGE, angle_diff / self.STEER_GAIN_LANE_CHANGE))
                control.throttle = self.LANE_CHANGE_THROTTLE
                control.brake = 0.0
            else:
                # Cannot change lanes, follow instead
                return self._apply_action(0)

        # Smooth steering
        if control.steer > self._prev_steer + self.MAX_STEER_CHANGE:
            control.steer = self._prev_steer + self.MAX_STEER_CHANGE
        elif control.steer < self._prev_steer - self.MAX_STEER_CHANGE:
            control.steer = self._prev_steer - self.MAX_STEER_CHANGE
        self._prev_steer = control.steer

        control.hand_brake = False
        control.manual_gear_shift = False

        self.ego_vehicle.apply_control(control)
        return control

    def _control_leader(self):
        """Control the leader vehicle - continuous driving with slight speed variation"""
        leader_speed = self._get_speed(self.leader_vehicle)
        control = carla.VehicleControl()

        # Add slight speed variation for realistic driving
        if random.random() < 0.02:  # 2% chance per step
            self._leader_speed_offset = random.uniform(-self.LEADER_SPEED_VARIATION, self.LEADER_SPEED_VARIATION)

        target_speed_with_variation = self.target_speed + self._leader_speed_offset

        if leader_speed < target_speed_with_variation:
            control.throttle = self.LEADER_THROTTLE_HIGH
            control.brake = 0.0
        else:
            control.throttle = self.LEADER_THROTTLE_LOW
            control.brake = 0.0

        # Enhanced lane following (PlatoonLeader-inspired)
        wp = self.map.get_waypoint(self.leader_vehicle.get_location())
        if wp:
            leader_transform = self.leader_vehicle.get_transform()
            leader_location = leader_transform.location
            leader_rotation = leader_transform.rotation.yaw

            # Speed-based lookahead
            lookahead_m = max(4.0, min(10.0, leader_speed / 4.0))  # 20 km/h -> ~5m
            next_waypoints = wp.next(lookahead_m)

            if next_waypoints:
                # Junction handling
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
                    next_wp = next_waypoints[0]

                # Steering calculation
                target = next_wp.transform.location
                dx = target.x - leader_location.x
                dy = target.y - leader_location.y
                target_yaw = math.degrees(math.atan2(dy, dx))
                angle_diff = (target_yaw - leader_rotation + 180) % 360 - 180
                control.steer = max(-1, min(1, angle_diff / self.LEADER_STEER_GAIN))

        control.hand_brake = False
        self.leader_vehicle.apply_control(control)

    def _norm_angle_deg(self, angle):
        """Normalize angle to [-180, 180] degrees"""
        while angle > 180:
            angle -= 360
        while angle < -180:
            angle += 360
        return angle

    def _compute_reward(self, action):
        """Return (reward, terminated, truncated, info)."""
        reward = 0.0
        terminated = False
        info = {}

        distance = self._get_distance(self.ego_vehicle, self.leader_vehicle)
        ego_speed = self._get_speed(self.ego_vehicle)

        # Collision penalty
        if self.collision_occurred:
            reward += self.REWARD_COLLISION
            terminated = True
            info['termination'] = 'collision'
            return reward, terminated, False, info

        # Progress reward
        if ego_speed > 1.0:
            reward += self.REWARD_PROGRESS

        # Time penalty
        reward += self.REWARD_TIME_PENALTY

        # Distance-based rewards
        ego_speed_ms = ego_speed / 3.6  # Convert to m/s
        safe_distance = self.SAFE_DISTANCE_BASE + ego_speed_ms * self.TIME_HEADWAY

        if distance < self.TOO_CLOSE_DISTANCE:
            # Too close penalty
            reward += self.REWARD_TOO_CLOSE
            info['too_close'] = True
        elif distance >= self.GOOD_DISTANCE_MIN and distance <= self.GOOD_DISTANCE_MAX:
            # Good following distance reward
            reward += self.REWARD_MAINTAIN_DISTANCE
            info['good_distance'] = True

        # Lane change rewards
        if action in [1, 2]:  # Lane change actions
            if self.lane_change_in_progress:
                if not self._is_in_original_lane():  # Successfully changed lanes
                    reward += self.REWARD_LANE_CHANGE_SUCCESS
                    info['lane_change_success'] = True
            else:
                # Failed lane change attempt
                reward += self.REWARD_LANE_CHANGE_FAIL
                info['lane_change_failed'] = True

        # Episode termination checks
        if self.step_count >= self.max_episode_steps:
            terminated = False  # Truncated
            info['termination'] = 'max_steps'

        # Off-road check
        ego_loc = self.ego_vehicle.get_location()
        if ego_loc.z < -5.0:
            reward += self.REWARD_FELL_OFF_MAP
            terminated = True
            info['termination'] = 'fell_off'

        return reward, terminated, False, info

    def reset(self, seed=None, options=None):
        """Reset the environment"""
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)

        # Cleanup previous episode
        self._cleanup()

        # Connect and spawn
        self._connect_carla()
        self._spawn_vehicles()

        # Reset state
        self.step_count = 0
        self.collision_occurred = False
        self.current_action = 0
        self.lane_change_in_progress = False
        self.lane_change_start_time = None
        self.lane_change_start_step = None
        self.last_lane_change_reward = 0.0
        self._prev_steer = 0.0
        self._leader_speed_offset = 0.0

        obs = self._get_observation()
        info = {}

        return obs, info

    def step(self, action):
        """Execute one step"""
        self.step_count += 1
        self.current_action = action

        prev_obs = self._get_observation()

        # Apply actions
        self._apply_action(action)
        self._control_leader()

        # Tick simulation
        self.world.tick()

        # Get new observation and reward
        obs = self._get_observation()
        reward, terminated, truncated, info = self._compute_reward(action)

        return obs, reward, terminated, truncated, info

    def _cleanup(self):
        """Destroy actors"""
        actors_to_destroy = []
        if self.collision_sensor:
            actors_to_destroy.append(self.collision_sensor)
        if self.ego_vehicle:
            actors_to_destroy.append(self.ego_vehicle)
        if self.leader_vehicle:
            actors_to_destroy.append(self.leader_vehicle)

        for actor in actors_to_destroy:
            try:
                actor.destroy()
            except Exception:
                pass

        self.collision_sensor = None
        self.ego_vehicle = None
        self.leader_vehicle = None

    def close(self):
        """Cleanup when done"""
        self._cleanup()

        if self.world:
            settings = self.world.get_settings()
            settings.synchronous_mode = False
            self.world.apply_settings(settings)


# For testing the environment standalone
if __name__ == '__main__':
    print("Testing CarlaContinuousEnv...")

    env = CarlaContinuousEnv(
        host='127.0.0.1',
        port=2000,
        spawn_index=39,
        target_speed=25.0,
        max_episode_steps=300,
    )

    try:
        obs, info = env.reset()
        print(f"Initial observation: {obs}")

        total_reward = 0
        for step in range(100):
            # Random action for testing
            action = env.action_space.sample()
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward

            if step % 20 == 0:
                print(f"Step {step}: action={action}, reward={reward:.2f}, obs={obs[:4]}")

            if terminated or truncated:
                print(f"Episode ended at step {step}: {info}")
                break

        print(f"Total reward: {total_reward:.2f}")

    finally:
        env.close()
        print("Environment closed.")