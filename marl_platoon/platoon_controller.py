"""
Platoon Controller Module
Implements leader and follower control logic for CARLA platoon simulation.
"""

import math
import sys
import os
import time
import logging
import weakref

# Add PythonAPI to path for agents module
# From marl_platoon/ directory, PythonAPI is two levels up
script_dir = os.path.dirname(os.path.abspath(__file__))
project_dir = os.path.dirname(script_dir)
parent_dir = os.path.dirname(project_dir)  # Go up to CARLA root
python_api_path = os.path.join(parent_dir, 'PythonAPI')
if os.path.exists(python_api_path):
    sys.path.append(python_api_path)
    # CARLA agents live under PythonAPI/carla (e.g. agents.navigation.controller)
    carla_agents_path = os.path.join(python_api_path, 'carla')
    if os.path.exists(carla_agents_path):
        sys.path.append(carla_agents_path)

import carla

# Try to import numpy for camera processing
try:
    import numpy as np
    NUMPY_AVAILABLE = True
except ImportError:
    NUMPY_AVAILABLE = False
    logging.warning("NumPy not available - camera images will not be processed")

try:
    from agents.tools.misc import get_speed
except ImportError:
    # Fallback: define get_speed locally if import fails
    def get_speed(vehicle):
        """Compute speed of a vehicle in Km/h."""
        import math
        vel = vehicle.get_velocity()
        return 3.6 * math.sqrt(vel.x ** 2 + vel.y ** 2 + vel.z ** 2)

try:
    # Use CARLA's reference PID lateral controller (same used by LocalPlanner/automatic_control)
    from agents.navigation.controller import PIDLateralController  # type: ignore
    PID_LATERAL_AVAILABLE = True
except Exception:
    PIDLATERAL_AVAILABLE_ERR = True
    PID_LATERAL_AVAILABLE = False


def _norm_angle_deg(a):
    while a > 180.0:
        a -= 360.0
    while a < -180.0:
        a += 360.0
    return a


class CameraSensor:
    """Camera sensor wrapper for vehicle detection"""
    
    def __init__(
        self,
        vehicle,
        world,
        role_name="camera",
        image_size=(640, 480),
        fov=90,
        sensor_tick=0.1,
        save_every=20,
    ):
        self.vehicle = vehicle
        self.world = world
        self.role_name = role_name
        self.image_size = image_size
        self.fov = fov
        self.sensor_tick = sensor_tick
        self.save_every = save_every
        self.camera = None
        # Store latest raw CARLA image; convert to numpy lazily on demand
        self.latest_carla_image = None
        self._latest_numpy = None
        self._latest_numpy_frame = None
        self.image_count = 0
        self.save_images = False
        self.output_dir = "camera_output"
        
    def setup(self, save_images=False, output_dir="camera_output"):
        """Attach camera sensor to vehicle"""
        self.save_images = save_images
        self.output_dir = output_dir
        
        if save_images and not os.path.exists(output_dir):
            os.makedirs(output_dir)
        
        blueprint_library = self.world.get_blueprint_library()
        camera_bp = blueprint_library.find('sensor.camera.rgb')
        camera_bp.set_attribute('image_size_x', str(self.image_size[0]))
        camera_bp.set_attribute('image_size_y', str(self.image_size[1]))
        camera_bp.set_attribute('fov', str(self.fov))
        # Reduce callback pressure (especially in synchronous mode): default 10 Hz
        # Note: CARLA expects string seconds; "0.0" means every tick.
        try:
            camera_bp.set_attribute('sensor_tick', str(self.sensor_tick))
        except Exception:
            # Some CARLA builds may not expose the attribute; safe to ignore.
            pass
        
        # Mount camera on vehicle hood looking forward
        camera_transform = carla.Transform(
            carla.Location(x=2.0, y=0.0, z=1.4),  # Front of car, 1.4m high
            carla.Rotation(pitch=-5.0)  # Slight downward angle
        )
        
        self.camera = self.world.spawn_actor(
            camera_bp, 
            camera_transform, 
            attach_to=self.vehicle
        )
        
        # Use weak reference to avoid circular reference
        weak_self = weakref.ref(self)
        self.camera.listen(lambda image: CameraSensor._on_image(weak_self, image))
        
        logging.info(f"Camera attached to {self.role_name}")
        return self.camera
    
    @staticmethod
    def _on_image(weak_self, image):
        """Callback when camera captures an image"""
        self = weak_self()
        if not self:
            return
            
        self.image_count += 1
        # Keep callback lightweight: just store the raw CARLA image.
        # Converting to numpy here can stall the main tick loop (GIL/CPU), especially with 3+ cameras.
        self.latest_carla_image = image
        self._latest_numpy = None
        self._latest_numpy_frame = None

        # Save every Nth frame if enabled (disk IO can be heavy; keep it decimated)
        if self.save_images and self.save_every > 0 and self.image_count % self.save_every == 0:
            filename = os.path.join(
                self.output_dir,
                f"{self.role_name}_{getattr(image, 'frame', self.image_count):06d}.png"
            )
            try:
                image.save_to_disk(filename)
            except Exception:
                # Don't ever let disk write failures stall the sim loop.
                logging.exception(f"Failed to save camera image for {self.role_name}")
    
    def get_latest_image(self):
        """Get the latest captured image as numpy array"""
        if not NUMPY_AVAILABLE or self.latest_carla_image is None:
            return None
        frame = getattr(self.latest_carla_image, 'frame', None)
        if self._latest_numpy is not None and frame is not None and frame == self._latest_numpy_frame:
            return self._latest_numpy

        # Convert on demand (BGR)
        image = self.latest_carla_image
        array = np.frombuffer(image.raw_data, dtype=np.uint8)
        array = array.reshape((image.height, image.width, 4))  # BGRA
        array = array[:, :, :3]  # BGR
        self._latest_numpy = array
        self._latest_numpy_frame = frame
        return self._latest_numpy

    def get_latest_carla_image(self):
        """Get the latest captured CARLA Image object (no numpy conversion)."""
        return self.latest_carla_image
    
    def detect_vehicle_ahead(self, distance_threshold=30.0):
        """
        Simple detection: check if there's a vehicle ahead using camera image.
        Returns True if a significant portion of the image center shows a vehicle.
        
        For more advanced detection, integrate with YOLO or other object detection.
        """
        if not NUMPY_AVAILABLE or self.latest_image is None:
            return False, None
        
        # Simple heuristic: check the center region for non-road colors
        # This is a placeholder - real detection would use ML models
        h, w = self.latest_image.shape[:2]
        center_region = self.latest_image[h//3:2*h//3, w//3:2*w//3]
        
        # Check for red (brake lights) or dark colors (vehicle body)
        # This is very basic - real detection needs proper ML
        red_channel = center_region[:, :, 2]  # BGR format
        avg_red = np.mean(red_channel)
        
        # Placeholder return - actual detection would be more sophisticated
        return False, None
    
    def destroy(self):
        """Clean up camera sensor"""
        if self.camera is not None:
            self.camera.stop()
            self.camera.destroy()
            self.camera = None


class PlatoonLeader:
    """Leader vehicle controller with enhanced failure injection"""
    
    def __init__(self, vehicle, config):
        self.vehicle = vehicle
        self.config = config
        self.target_speed = config.leader_target_speed  # km/h
        self.failure_active = False
        self.failure_type = None
        self.failure_start_time = None
        self.failure_duration = 0.0  # 0 = permanent
        self.failure_severity = 'medium'  # low, medium, high
        self.control = carla.VehicleControl()
        self.pre_failure_steer = 0.0  # For steering lock failure
        self.progressive_brake_level = 0.0  # For progressive brake failure
        
        # Camera sensor
        self.camera = None

        # Lateral control (lane tracking) - prefer CARLA PID controller for smooth cornering
        self._lat_pid = None
        self._past_steer = 0.0
        if PID_LATERAL_AVAILABLE:
            dt = 1.0 / float(getattr(self.config, 'fps', 20))
            # Defaults taken from CARLA LocalPlanner (PythonAPI/carla/agents/navigation/local_planner.py)
            self._lat_pid = PIDLateralController(self.vehicle, K_P=1.95, K_I=0.05, K_D=0.2, dt=dt)
        
        # Set initial speed
        self.vehicle.set_autopilot(False)
    
    def setup_camera(
        self,
        world,
        save_images=False,
        output_dir="camera_output",
        image_size=(640, 480),
        fov=90,
        sensor_tick=0.1,
        save_every=20,
    ):
        """Setup camera sensor on this vehicle"""
        self.camera = CameraSensor(
            self.vehicle,
            world,
            role_name="leader",
            image_size=image_size,
            fov=fov,
            sensor_tick=sensor_tick,
            save_every=save_every,
        )
        return self.camera.setup(save_images=save_images, output_dir=output_dir)
    
    def get_camera_image(self):
        """Get latest camera image"""
        if self.camera:
            return self.camera.get_latest_image()
        return None
    
    def destroy_camera(self):
        """Clean up camera sensor"""
        if self.camera:
            self.camera.destroy()
            self.camera = None
        
    def update(self):
        """Update leader control"""
        # Check for failure recovery
        if self.failure_active and self.failure_duration > 0:
            import time
            elapsed = time.time() - self.failure_start_time
            if elapsed >= self.failure_duration:
                self._recover_from_failure()
        
        if self.failure_active:
            self._apply_failure()
        else:
            self._normal_control()
        
        self.vehicle.apply_control(self.control)
    
    def _normal_control(self):
        """Normal driving control"""
        current_speed = get_speed(self.vehicle)
        
        # Simple speed control
        if current_speed < self.target_speed:
            self.control.throttle = 0.7
            self.control.brake = 0.0
        elif current_speed > self.target_speed + 2.0:
            self.control.throttle = 0.0
            self.control.brake = 0.3
        else:
            self.control.throttle = 0.3
            self.control.brake = 0.0
        
        # Follow waypoints for steering - go straight at junctions unless the road truly turns
        waypoint = self.config.map.get_waypoint(self.vehicle.get_location())
        if waypoint:
            vehicle_transform = self.vehicle.get_transform()
            vehicle_location = vehicle_transform.location
            vehicle_rotation = vehicle_transform.rotation.yaw

            # Lookahead tuned like CARLA LocalPlanner (sampling radius ~2m) but slightly longer for stability
            # Scale with speed to reduce "cutting" at corners.
            lookahead_m = max(4.0, min(10.0, current_speed / 4.0))  # e.g. 20 km/h -> ~5m
            next_waypoints = waypoint.next(lookahead_m)
            
            if next_waypoints:
                # For junctions, choose the candidate that is "straight" relative to the lane direction.
                # Using waypoint yaw (lane heading) is more reliable than vehicle yaw at intersections.
                if len(next_waypoints) > 1 or getattr(waypoint, 'is_junction', False):
                    current_lane_yaw = waypoint.transform.rotation.yaw
                    best_wp = None
                    best_score = None

                    for cand in next_waypoints:
                        cand_lane_yaw = cand.transform.rotation.yaw
                        yaw_diff = abs(_norm_angle_deg(cand_lane_yaw - current_lane_yaw))

                        # Strong bias to keep lane_id (road_id often changes across junctions even when straight)
                        lane_penalty = 0.0 if cand.lane_id == waypoint.lane_id else 25.0

                        # If it leaves the driving lane type, penalize heavily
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
                    # Only one continuation (normal road/corner) - follow it
                    next_wp = next_waypoints[0]
                
                # Steering: use CARLA PID lateral controller if available for lane-accurate cornering
                if self._lat_pid is not None:
                    desired_steer = float(self._lat_pid.run_step(next_wp))
                    # Rate-limit steering like VehiclePIDController does (prevents oscillation)
                    if desired_steer > self._past_steer + 0.1:
                        desired_steer = self._past_steer + 0.1
                    elif desired_steer < self._past_steer - 0.1:
                        desired_steer = self._past_steer - 0.1
                    max_steer = float(getattr(self.config, 'max_steer', 0.7))
                    self.control.steer = max(-max_steer, min(max_steer, desired_steer))
                    self._past_steer = self.control.steer
                else:
                    # Fallback: angle-to-waypoint heuristic
                    dx = next_wp.transform.location.x - vehicle_location.x
                    dy = next_wp.transform.location.y - vehicle_location.y
                    target_yaw = math.degrees(math.atan2(dy, dx))
                    angle_diff = _norm_angle_deg(target_yaw - vehicle_rotation)
                    self.control.steer = max(-1.0, min(1.0, angle_diff / 40.0))
            else:
                self.control.steer = 0.0
        else:
            self.control.steer = 0.0
        
        self.control.hand_brake = False
        self.control.manual_gear_shift = False
    
    def _apply_failure(self):
        """Apply failure mode with enhanced failure types"""
        # Store normal steering before applying failure (for steering lock)
        if not hasattr(self, '_steering_locked'):
            self._steering_locked = False
        
        if self.failure_type == 'brake' or self.failure_type == 'sudden_brake_medium':
            # Medium emergency brake
            self.control.throttle = 0.0
            self.control.brake = 0.8
            self.control.steer = 0.0
            
        elif self.failure_type == 'sudden_brake_light':
            # Light emergency brake
            self.control.throttle = 0.0
            self.control.brake = 0.5
            self.control.steer = 0.0
            
        elif self.failure_type == 'sudden_brake_hard':
            # Maximum emergency brake
            self.control.throttle = 0.0
            self.control.brake = 1.0
            self.control.steer = 0.0
            
        elif self.failure_type == 'progressive_brake':
            # Gradually increasing brake
            import time
            if self.failure_start_time:
                elapsed = time.time() - self.failure_start_time
                self.progressive_brake_level = min(1.0, elapsed / 3.0)  # Ramp up over 3 seconds
            self.control.throttle = 0.0
            self.control.brake = self.progressive_brake_level * 0.9
            self.control.steer = 0.0
            
        elif self.failure_type == 'throttle_cut':
            # Engine power loss - coasting
            self.control.throttle = 0.0
            self.control.brake = 0.0
            self.control.steer = 0.0
            
        elif self.failure_type == 'engine_failure':
            # Gradual engine failure
            import time
            if self.failure_start_time:
                elapsed = time.time() - self.failure_start_time
                # Gradually reduce throttle over 5 seconds
                throttle_factor = max(0.0, 1.0 - (elapsed / 5.0))
                current_speed = get_speed(self.vehicle)
                if current_speed < self.target_speed:
                    self.control.throttle = 0.7 * throttle_factor
                else:
                    self.control.throttle = 0.0
            self.control.brake = 0.0
            self.control.steer = 0.0
            
        elif self.failure_type == 'steering_lock':
            # Steering locks at current angle
            if not self._steering_locked:
                self.pre_failure_steer = self.control.steer
                self._steering_locked = True
            self.control.steer = self.pre_failure_steer
            # Still allow throttle/brake
            current_speed = get_speed(self.vehicle)
            if current_speed < self.target_speed:
                self.control.throttle = 0.5
                self.control.brake = 0.0
            else:
                self.control.throttle = 0.0
                self.control.brake = 0.2
                
        elif self.failure_type == 'brake_failure':
            # Brakes don't respond - can only use engine braking
            current_speed = get_speed(self.vehicle)
            if current_speed > self.target_speed + 5.0:
                # Can't brake, so cut throttle completely
                self.control.throttle = 0.0
                self.control.brake = 0.0  # Brakes don't work
            else:
                self.control.throttle = 0.3
                self.control.brake = 0.0
            self.control.steer = 0.0
            
        elif self.failure_type == 'both':
            # Combined emergency brake + throttle cut
            self.control.throttle = 0.0
            self.control.brake = 0.9
            self.control.steer = 0.0
            
        else:
            # Unknown failure type - default to brake
            self.control.throttle = 0.0
            self.control.brake = 0.8
            self.control.steer = 0.0
    
    def _recover_from_failure(self):
        """Recover from failure after duration expires"""
        self.failure_active = False
        self.failure_type = None
        self._steering_locked = False
        self.progressive_brake_level = 0.0
    
    def inject_failure(self, failure_type, duration=0.0, severity='medium'):
        """
        Inject failure into leader
        
        Args:
            failure_type: Type of failure ('brake', 'throttle_cut', 'sudden_brake_light',
                          'sudden_brake_medium', 'sudden_brake_hard', 'progressive_brake',
                          'engine_failure', 'steering_lock', 'brake_failure', 'both')
            duration: Duration in seconds (0 = permanent)
            severity: Failure severity ('low', 'medium', 'high')
        """
        import time
        self.failure_active = True
        self.failure_type = failure_type
        self.failure_duration = duration
        self.failure_severity = severity
        self.failure_start_time = time.time()
        self.progressive_brake_level = 0.0
        self._steering_locked = False
    
    def get_speed(self):
        """Get current speed in km/h"""
        return get_speed(self.vehicle)
    
    def get_location(self):
        """Get current location"""
        return self.vehicle.get_location()
    
    def get_transform(self):
        """Get current transform"""
        return self.vehicle.get_transform()


class PlatoonFollower:
    """Follower vehicle controller with rule-based following strategy (distance-based only)"""
    
    def __init__(self, vehicle, leader, config, predecessor=None):
        """
        Args:
            vehicle: This follower's vehicle
            leader: The platoon leader (for reference)
            config: Configuration object
            predecessor: The vehicle directly in front (if None, follows leader)
        """
        self.vehicle = vehicle
        self.leader = leader
        self.predecessor = predecessor if predecessor else leader
        self.config = config
        self.desired_distance = config.platoon_spacing  # meters
        self.control = carla.VehicleControl()
        
        # Lane change state
        self.lane_change_active = False
        self.lane_change_target = None
        self.lane_change_start_time = None
        self.original_lane_waypoint = None
        
        # Camera sensor
        self.camera = None
        self.follower_index = None  # Set by run_platoon.py

        # Lateral control (lane tracking)
        self._lat_pid = None
        self._past_steer = 0.0
        if PID_LATERAL_AVAILABLE:
            dt = 1.0 / float(getattr(self.config, 'fps', 20))
            self._lat_pid = PIDLateralController(self.vehicle, K_P=1.95, K_I=0.05, K_D=0.2, dt=dt)

        # Longitudinal smoothing (prevents aggressive accel -> hard brake oscillation)
        self._prev_throttle = 0.0
        self._prev_brake = 0.0
        
        # Overtake/acting-as-leader state
        self._leader_stopped_since = None  # timestamp when leader first stopped
        self._is_acting_as_leader = False  # True when this follower has overtaken and become leader
        self._overtake_in_progress = False  # True during overtake maneuver
        self._overtake_phase = 0  # 0=not overtaking, 1=changing left, 2=passing, 3=changing right
        self._overtake_start_x = None  # X position when overtake started
        self._leader_target_speed = config.leader_target_speed  # Speed to use when acting as leader
        
        # Set to manual control
        self.vehicle.set_autopilot(False)
    
    def setup_camera(
        self,
        world,
        follower_index=0,
        save_images=False,
        output_dir="camera_output",
        image_size=(640, 480),
        fov=90,
        sensor_tick=0.1,
        save_every=20,
    ):
        """Setup camera sensor on this vehicle"""
        self.follower_index = follower_index
        self.camera = CameraSensor(
            self.vehicle,
            world,
            role_name=f"follower_{follower_index}",
            image_size=image_size,
            fov=fov,
            sensor_tick=sensor_tick,
            save_every=save_every,
        )
        return self.camera.setup(save_images=save_images, output_dir=output_dir)
    
    def get_camera_image(self):
        """Get latest camera image"""
        if self.camera:
            return self.camera.get_latest_image()
        return None
    
    def destroy_camera(self):
        """Clean up camera sensor"""
        if self.camera:
            self.camera.destroy()
            self.camera = None
    
    def update(self):
        """Update follower control based on distance to predecessor"""
        import time
        
        # Overtake retry control (prevents spam / oscillation)
        if not hasattr(self, '_overtake_last_attempt_time'):
            self._overtake_last_attempt_time = None
        if not hasattr(self, '_overtake_blocked_until_leader_moves'):
            self._overtake_blocked_until_leader_moves = False
        if not hasattr(self, '_overtake_retry_cooldown_s'):
            self._overtake_retry_cooldown_s = 3.0
        
        # Check if we're already acting as leader (after successful overtake)
        if self._is_acting_as_leader:
            self._drive_as_leader()
            self.vehicle.apply_control(self.control)
            return
        
        # Check if overtake is in progress
        if self._overtake_in_progress:
            self._execute_overtake()
            self.vehicle.apply_control(self.control)
            return
        
        # Check if leader (predecessor) has been stopped for > 5 seconds
        predecessor_speed = self.predecessor.get_speed()
        
        if predecessor_speed < 1.0:  # Leader is stopped
            if self._leader_stopped_since is None:
                self._leader_stopped_since = time.time()
                # New stop event -> allow one overtake attempt (unless we later block it)
                self._overtake_blocked_until_leader_moves = False
            else:
                stopped_duration = time.time() - self._leader_stopped_since
                
                # If stopped for > 5 seconds and we're the first follower (directly behind leader)
                if stopped_duration > 5.0 and self.predecessor == self.leader:
                    # If we already determined overtake is impossible while leader is stopped, don't keep retrying.
                    if self._overtake_blocked_until_leader_moves:
                        self._follow_predecessor()
                        self.vehicle.apply_control(self.control)
                        return
                    
                    # Cooldown between attempts (avoid log spam and oscillation)
                    now = time.time()
                    if self._overtake_last_attempt_time is not None:
                        if (now - self._overtake_last_attempt_time) < float(self._overtake_retry_cooldown_s):
                            self._follow_predecessor()
                            self.vehicle.apply_control(self.control)
                            return
                    self._overtake_last_attempt_time = now

                    # Check if left lane is clear for overtake
                    if self._is_left_lane_clear():
                        logging.info(f"Leader stopped for {stopped_duration:.1f}s - initiating overtake")
                        if self._start_overtake():
                            self.vehicle.apply_control(self.control)
                            return
                        # Overtake not possible here (e.g., oncoming traffic) -> block further attempts until leader moves
                        self._overtake_blocked_until_leader_moves = True
        else:
            # Leader is moving again, reset the stopped timer
            self._leader_stopped_since = None
            self._overtake_last_attempt_time = None
            self._overtake_blocked_until_leader_moves = False
        
        # Normal following behavior
        self._follow_predecessor()
        self.vehicle.apply_control(self.control)
    
    def _is_left_lane_clear(self, check_distance=50.0):
        """Check if the left lane is clear of incoming traffic"""
        try:
            # Get current waypoint
            wp = self.config.map.get_waypoint(self.vehicle.get_location())
            if not wp:
                return False
            
            # Get left lane
            left_lane = wp.get_left_lane()
            if not left_lane or left_lane.lane_type != carla.LaneType.Driving:
                return False  # No valid left lane
            
            # Check for vehicles in the left lane
            # Look ahead and behind for incoming traffic
            world = self.vehicle.get_world()
            vehicles = world.get_actors().filter('vehicle.*')
            
            my_location = self.vehicle.get_location()
            left_lane_location = left_lane.transform.location
            
            for vehicle in vehicles:
                if vehicle.id == self.vehicle.id:
                    continue
                
                veh_location = vehicle.get_location()
                
                # Check if vehicle is in the left lane area
                dist_to_left_lane = math.sqrt(
                    (veh_location.x - left_lane_location.x) ** 2 +
                    (veh_location.y - left_lane_location.y) ** 2
                )
                
                # If vehicle is close to the left lane and within check_distance
                if dist_to_left_lane < 4.0:  # Lane width ~3.5m
                    dist_to_me = math.sqrt(
                        (veh_location.x - my_location.x) ** 2 +
                        (veh_location.y - my_location.y) ** 2
                    )
                    if dist_to_me < check_distance:
                        # Check if it's coming toward us (opposite direction)
                        veh_velocity = vehicle.get_velocity()
                        veh_speed = math.sqrt(veh_velocity.x**2 + veh_velocity.y**2) * 3.6  # km/h
                        if veh_speed > 2.0:  # Vehicle is moving
                            return False  # Not clear
            
            return True  # Left lane is clear
            
        except Exception as e:
            logging.warning(f"Error checking left lane: {e}")
            return False
    
    def _start_overtake(self):
        """Start the overtake maneuver using waypoint-based path planning"""
        import time
        
        # Generate lane change path using CARLA's waypoint system
        current_wp = self.config.map.get_waypoint(self.vehicle.get_location())
        if not current_wp:
            logging.warning("Cannot start overtake - no waypoint found")
            return False

        # Remember the original lane so we can return after passing
        self._overtake_origin_road_id = getattr(current_wp, 'road_id', None)
        self._overtake_origin_lane_id = getattr(current_wp, 'lane_id', None)
        self._return_in_progress = False
        self._return_path = []
        self._return_waypoint_idx = 0
        
        self._overtake_path = self._generate_overtake_path(current_wp)
        
        if not self._overtake_path:
            logging.warning("Cannot start overtake - no valid path found")
            return False
        
        self._overtake_in_progress = True
        self._overtake_phase = 1
        self._phase1_start_time = time.time()
        self._overtake_waypoint_idx = 0
        logging.info(f"Starting overtake maneuver - {len(self._overtake_path)} waypoints generated")
        return True

    def _advance_along_travel(self, wp, step_distance):
        """
        Advance along a lane in the same direction the vehicle is currently traveling.
        This is important when borrowing the oncoming lane: we must use `.previous()`
        to keep moving forward in world space.
        """
        try:
            veh_yaw = self.vehicle.get_transform().rotation.yaw
            lane_yaw = wp.transform.rotation.yaw
            yaw_diff = abs(_norm_angle_deg(lane_yaw - veh_yaw))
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

    def _find_adjacent_lane_matching_origin(self, wp, max_hops=3):
        """
        Try to find an adjacent driving lane that matches the original lane_id (preferred)
        or at least the original lane direction (lane_id sign).
        """
        origin_lane_id = getattr(self, '_overtake_origin_lane_id', None)
        origin_road_id = getattr(self, '_overtake_origin_road_id', None)
        if origin_lane_id is None:
            return None

        def is_good(candidate):
            if candidate is None or candidate.lane_type != carla.LaneType.Driving:
                return False
            # Prefer exact lane_id match
            if candidate.lane_id == origin_lane_id:
                return True
            # Otherwise at least match lane direction (sign)
            try:
                return (candidate.lane_id * origin_lane_id) > 0
            except Exception:
                return False

        # BFS over adjacent lanes
        seen = set()
        queue = [(wp, 0)]
        while queue:
            node, depth = queue.pop(0)
            if node is None:
                continue
            key = (getattr(node, 'road_id', None), getattr(node, 'lane_id', None), node.transform.location.x, node.transform.location.y)
            if key in seen:
                continue
            seen.add(key)

            if is_good(node):
                # If we have origin road_id, prefer staying on same road_id
                if origin_road_id is None or getattr(node, 'road_id', None) == origin_road_id or node.lane_id == origin_lane_id:
                    return node

            if depth >= max_hops:
                continue

            try:
                queue.append((node.get_left_lane(), depth + 1))
            except Exception:
                pass
            try:
                queue.append((node.get_right_lane(), depth + 1))
            except Exception:
                pass

        return None

    def _generate_return_to_origin_lane_path(self, start_wp, step_distance=2.0, forward_distance=25.0):
        """
        Create a short path to return to the original (right) lane after overtaking.
        We search adjacent lanes to find one matching the origin lane_id/sign, then
        advance along that lane in the current travel direction.
        """
        path = []

        # 1) Move a little forward in current lane for stability
        current = start_wp
        for _ in range(2):
            nxt = self._advance_along_travel(current, step_distance)
            if not nxt:
                break
            current = nxt
            path.append(current)

        # 2) Find target lane near current position matching origin
        target_lane_wp = self._find_adjacent_lane_matching_origin(current)
        if not target_lane_wp:
            logging.warning("Return-to-lane: could not find a suitable adjacent lane to return to")
            return []

        # 3) Switch to that lane (one waypoint) then continue forward in that lane
        path.append(target_lane_wp)
        current = target_lane_wp

        traveled = 0.0
        while traveled < forward_distance:
            nxt = self._advance_along_travel(current, step_distance)
            if not nxt:
                break
            current = nxt
            path.append(current)
            traveled += step_distance

        return path
    
    def _generate_overtake_path(self, start_waypoint, step_distance=2.0):
        """
        Generate a waypoint path for overtaking:
        1. Stay in lane briefly (5m)
        2. Change to left lane
        3. Drive in left lane (40m to pass)
        """
        path = []
        
        # Get our current forward direction to ensure we don't go backward
        my_yaw = self.vehicle.get_transform().rotation.yaw
        
        # Phase 1: Stay in current lane briefly (5m)
        current_wp = start_waypoint
        distance = 0
        while distance < 5.0:
            next_wps = current_wp.next(step_distance)
            if not next_wps:
                return []
            current_wp = next_wps[0]
            path.append(current_wp)
            distance += step_distance
        
        # Phase 2: Get the left lane waypoint
        left_wp = current_wp.get_left_lane()
        if not left_wp or left_wp.lane_type != carla.LaneType.Driving:
            logging.warning("No valid left lane for overtake")
            return []
        
        # Determine whether this "left lane" is same-direction or opposite-direction.
        # In CARLA, lanes with opposite travel direction generally have opposite sign lane_id.
        oncoming_left = (current_wp.lane_id * left_wp.lane_id < 0)
        allow_oncoming = bool(getattr(self.config, 'allow_oncoming_overtake', False))
        if oncoming_left and not allow_oncoming:
            logging.warning("Left lane is oncoming traffic (opposite direction) - cannot overtake! "
                            "If you really want to borrow it when clear, run with --allow-oncoming-overtake.")
            return []
        
        # Also verify yaw is similar (not opposite direction)
        left_yaw = left_wp.transform.rotation.yaw
        yaw_diff = abs(_norm_angle_deg(left_yaw - my_yaw))
        # If it's oncoming and we're allowing it, yaw will be ~180° different. That's expected.
        if (not oncoming_left) and yaw_diff > 90:
            logging.warning(f"Left lane facing wrong direction (yaw diff: {yaw_diff:.0f}°) - cannot overtake!")
            return []
        
        # Check if lane change is allowed by road markings
        lane_change_type = str(current_wp.lane_change)
        if lane_change_type not in ['Left', 'Both']:
            logging.warning(f"Lane change not permitted here: {lane_change_type}")
            # Still try if lane direction is correct
        
        # Move into the left lane, then advance along that lane in our travel direction.
        current_wp = self._advance_along_travel(left_wp, step_distance)
        if not current_wp:
            logging.warning("Cannot advance in left lane for overtake")
            return []
        path.append(current_wp)
        
        # Phase 3: Drive in left lane for 40m (enough to pass the leader)
        distance = 0
        while distance < 40.0:
            nxt = self._advance_along_travel(current_wp, step_distance)
            if not nxt:
                break
            current_wp = nxt
            path.append(current_wp)
            distance += step_distance
        
        logging.info(f"Generated overtake path with {len(path)} waypoints")
        return path
    
    def _execute_overtake(self):
        """Execute the overtake maneuver by following waypoint path"""
        import time
        
        my_location = self.vehicle.get_location()
        my_transform = self.vehicle.get_transform()
        my_speed = get_speed(self.vehicle)
        leader_location = self.leader.get_location()
        
        # Calculate signed distance to leader (positive = ahead, negative = behind)
        my_forward = my_transform.get_forward_vector()
        to_leader = carla.Vector3D(
            leader_location.x - my_location.x,
            leader_location.y - my_location.y,
            0
        )
        signed_dist_to_leader = my_forward.x * to_leader.x + my_forward.y * to_leader.y
        
        # If we are returning to the original lane, follow the return path first.
        if getattr(self, '_return_in_progress', False):
            if not getattr(self, '_return_path', None):
                logging.warning("Return-to-lane: missing return path, aborting return and continuing as leader")
                self._return_in_progress = False
                self._overtake_in_progress = False
                self._overtake_phase = 0
                self._is_acting_as_leader = True
                return

            min_distance = 3.0 + my_speed / 10.0
            while self._return_waypoint_idx < len(self._return_path):
                wp = self._return_path[self._return_waypoint_idx]
                if my_location.distance(wp.transform.location) > min_distance:
                    break
                self._return_waypoint_idx += 1

            if self._return_waypoint_idx >= len(self._return_path):
                logging.info("Return-to-lane complete - now acting as leader")
                self._return_in_progress = False
                self._overtake_in_progress = False
                self._overtake_phase = 0
                self._is_acting_as_leader = True
                return

            target_wp = self._return_path[self._return_waypoint_idx]
            target_loc = target_wp.transform.location
            dx = target_loc.x - my_location.x
            dy = target_loc.y - my_location.y
            target_yaw = math.degrees(math.atan2(dy, dx))
            current_yaw = my_transform.rotation.yaw
            angle_diff = _norm_angle_deg(target_yaw - current_yaw)
            self.control.steer = max(-0.6, min(0.6, angle_diff / 30.0))

            # While returning, keep a modest speed (avoid drift/instability)
            target_speed = min(self._leader_target_speed, 25.0)
            if my_speed < target_speed:
                self.control.throttle = 0.5
                self.control.brake = 0.0
            elif my_speed > target_speed + 4:
                self.control.throttle = 0.0
                self.control.brake = 0.3
            else:
                self.control.throttle = 0.25
                self.control.brake = 0.0
            self.control.hand_brake = False
            self.control.manual_gear_shift = False
            return

        # Check if we have a valid path
        if not hasattr(self, '_overtake_path') or not self._overtake_path:
            logging.warning("No overtake path - aborting")
            self._overtake_in_progress = False
            self._overtake_phase = 0
            return
        
        # Find the next waypoint to follow (purge passed waypoints)
        min_distance = 3.0 + my_speed / 10.0  # Dynamic lookahead
        
        while self._overtake_waypoint_idx < len(self._overtake_path):
            target_wp = self._overtake_path[self._overtake_waypoint_idx]
            dist_to_wp = my_location.distance(target_wp.transform.location)
            if dist_to_wp > min_distance:
                break
            self._overtake_waypoint_idx += 1
        
        # Check if we've completed the path
        if self._overtake_waypoint_idx >= len(self._overtake_path):
            # Check if leader is behind us
            if signed_dist_to_leader < -8.0:
                logging.info("Overtake pass confirmed - leader is {:.1f}m behind. Returning to right lane...".format(abs(signed_dist_to_leader)))
                # Generate return-to-origin-lane path
                current_wp = self.config.map.get_waypoint(my_location)
                if current_wp:
                    self._return_path = self._generate_return_to_origin_lane_path(current_wp)
                else:
                    self._return_path = []
                if self._return_path:
                    self._return_in_progress = True
                    self._return_waypoint_idx = 0
                else:
                    logging.warning("Return-to-lane: no path found; continuing as leader in current lane")
                    self._overtake_in_progress = False
                    self._overtake_phase = 0
                    self._is_acting_as_leader = True
            else:
                # Need to keep going - extend the path
                self._extend_overtake_path()
            return
        
        # Get target waypoint
        target_wp = self._overtake_path[self._overtake_waypoint_idx]
        
        # === STEERING: Follow the waypoint ===
        target_loc = target_wp.transform.location
        dx = target_loc.x - my_location.x
        dy = target_loc.y - my_location.y
        target_yaw = math.degrees(math.atan2(dy, dx))
        current_yaw = my_transform.rotation.yaw
        angle_diff = _norm_angle_deg(target_yaw - current_yaw)
        
        # Use PID-like steering
        self.control.steer = max(-0.6, min(0.6, angle_diff / 30.0))
        
        # === THROTTLE: Maintain speed to pass ===
        target_speed = self._leader_target_speed + 10  # Go faster than leader
        
        if my_speed < target_speed:
            self.control.throttle = 0.7
            self.control.brake = 0.0
        elif my_speed > target_speed + 5:
            self.control.throttle = 0.0
            self.control.brake = 0.3
        else:
            self.control.throttle = 0.4
            self.control.brake = 0.0
        
        self.control.hand_brake = False
        self.control.manual_gear_shift = False
        
        # Timeout check
        phase_duration = time.time() - getattr(self, '_phase1_start_time', time.time())
        if phase_duration > 15.0:
            logging.warning("Overtake timeout after {:.1f}s - completing".format(phase_duration))
            self._overtake_in_progress = False
            self._overtake_phase = 0
            self._is_acting_as_leader = True
    
    def _extend_overtake_path(self, distance=20.0, step_distance=2.0):
        """Extend the overtake path if we haven't passed the leader yet"""
        if not self._overtake_path:
            return
        
        last_wp = self._overtake_path[-1]
        current_wp = last_wp
        added = 0
        
        while added < distance:
            nxt = self._advance_along_travel(current_wp, step_distance)
            if not nxt:
                break
            current_wp = nxt
            self._overtake_path.append(current_wp)
            added += step_distance
        
        logging.info(f"Extended overtake path by {added:.0f}m, now {len(self._overtake_path)} waypoints")
    
    # Lane change is now handled by waypoint path following in _execute_overtake
    
    # _drive_in_left_lane is now handled by waypoint path following in _execute_overtake
    
    def _drive_as_leader(self):
        """Drive at leader speed after becoming the acting leader"""
        current_speed = get_speed(self.vehicle)
        
        # Speed control (same as PlatoonLeader)
        if current_speed < self._leader_target_speed:
            self.control.throttle = 0.7
            self.control.brake = 0.0
        elif current_speed > self._leader_target_speed + 2.0:
            self.control.throttle = 0.0
            self.control.brake = 0.3
        else:
            self.control.throttle = 0.3
            self.control.brake = 0.0
        
        # Steering: follow waypoints (same as leader)
        waypoint = self.config.map.get_waypoint(self.vehicle.get_location())
        if waypoint:
            vehicle_transform = self.vehicle.get_transform()
            vehicle_location = vehicle_transform.location
            vehicle_rotation = vehicle_transform.rotation.yaw
            
            next_waypoints = waypoint.next(15.0)
            
            if next_waypoints:
                # At junction: pick straightest path
                if len(next_waypoints) > 1 or getattr(waypoint, 'is_junction', False):
                    same_lane_wps = [wp for wp in next_waypoints 
                                    if wp.road_id == waypoint.road_id and wp.lane_id == waypoint.lane_id]
                    if same_lane_wps:
                        next_wp = same_lane_wps[0]
                    else:
                        best_wp = None
                        min_angle_diff = 180.0
                        current_yaw = waypoint.transform.rotation.yaw
                        for wp in next_waypoints:
                            yaw_diff = abs(_norm_angle_deg(wp.transform.rotation.yaw - current_yaw))
                            if yaw_diff < min_angle_diff:
                                min_angle_diff = yaw_diff
                                best_wp = wp
                        next_wp = best_wp if best_wp else next_waypoints[0]
                else:
                    next_wp = next_waypoints[0]
                
                dx = next_wp.transform.location.x - vehicle_location.x
                dy = next_wp.transform.location.y - vehicle_location.y
                target_yaw = math.degrees(math.atan2(dy, dx))
                angle_diff = _norm_angle_deg(target_yaw - vehicle_rotation)
                
                self.control.steer = max(-1.0, min(1.0, angle_diff / 40.0))
            else:
                self.control.steer = 0.0
        else:
            self.control.steer = 0.0
        
        self.control.hand_brake = False
        self.control.manual_gear_shift = False
    
    def _follow_predecessor(self):
        """Distance-based following strategy - follows the vehicle directly in front"""
        # Get current states
        predecessor_location = self.predecessor.get_location()
        follower_location = self.vehicle.get_location()
        
        # Calculate distance to predecessor
        distance = math.sqrt(
            (predecessor_location.x - follower_location.x) ** 2 +
            (predecessor_location.y - follower_location.y) ** 2 +
            (predecessor_location.z - follower_location.z) ** 2
        )
        
        # Get speeds
        predecessor_speed = self.predecessor.get_speed()  # km/h
        follower_speed = get_speed(self.vehicle)  # km/h
        
        # Convert to m/s for calculations
        predecessor_speed_ms = predecessor_speed / 3.6
        follower_speed_ms = follower_speed / 3.6
        
        # Calculate desired distance:
        # - While moving: platoon_spacing and time_headway dominate (e.g. 12m+)
        # - While (predecessor) stopped: allow tighter stop spacing (e.g. 6m)
        time_headway = self.config.time_headway
        stop_spacing = float(getattr(self.config, 'stop_spacing', 6.0))
        if predecessor_speed < 2.0:
            desired_distance = stop_spacing
        else:
            desired_distance = max(self.desired_distance, predecessor_speed_ms * time_headway)
        
        # Calculate closing speed (positive = getting closer)
        closing_speed = follower_speed_ms - predecessor_speed_ms
        
        # Calculate time to collision if closing
        time_to_collision = float('inf')
        if closing_speed > 0.1:
            time_to_collision = distance / closing_speed
        
        # ===== DISTANCE + SPEED BASED CONTROL =====
        
        # Track if we're braking
        is_braking = False
        
        # CASE 1: Predecessor is stopped - special handling
        if predecessor_speed < 2.0:  # Predecessor nearly stopped
            if distance < stop_spacing:
                # Too close to stopped vehicle - hard brake
                self.control.throttle = 0.0
                self.control.brake = 1.0
                is_braking = True
            elif distance < stop_spacing + 1.5:
                # Getting close - moderate brake
                self.control.throttle = 0.0
                self.control.brake = 0.7
                is_braking = True
            elif distance < stop_spacing + 4.0:
                # Still approaching - brake based on own speed
                brake_strength = min(1.0, 0.3 + follower_speed / 30.0)
                self.control.throttle = 0.0
                self.control.brake = brake_strength
                is_braking = True
            elif follower_speed > 5.0:
                # Far but still moving - slow down
                self.control.throttle = 0.0
                self.control.brake = 0.4
                is_braking = True
            else:
                # CREEP to the desired stop spacing instead of freezing wherever we stopped.
                # This is what makes stop_spacing actually matter.
                gap_error = distance - stop_spacing
                if gap_error > 0.6:
                    # Approach slowly (cap target speed to stay safe)
                    target_stop_speed = min(6.0, max(1.5, gap_error * 0.8))  # km/h
                    if follower_speed < target_stop_speed:
                        self.control.throttle = 0.18
                        self.control.brake = 0.0
                        is_braking = False
                    else:
                        self.control.throttle = 0.0
                        self.control.brake = 0.2
                        is_braking = True
                else:
                    # Close enough: hold position with a light brake
                    self.control.throttle = 0.0
                    self.control.brake = 0.2
                    is_braking = True
        
        # CASE 2: Collision imminent (< 2 seconds)
        elif time_to_collision < 2.0:
            self.control.throttle = 0.0
            self.control.brake = min(1.0, 0.5 + (2.0 - time_to_collision) / 2.0)
            is_braking = True
        
        # CASE 3: Emergency brake zone - way too close
        elif distance < 6.0:
            self.control.throttle = 0.0
            self.control.brake = 1.0
            is_braking = True
        
        # CASE 4: Critical zone - too close
        elif distance < desired_distance * 0.6:
            self.control.throttle = 0.0
            self.control.brake = 0.8
            is_braking = True
        
        # CASE 5: Close zone - moderate braking
        elif distance < desired_distance * 0.8:
            self.control.throttle = 0.0
            self.control.brake = 0.5
            is_braking = True
        
        # CASE 6: Slightly close - light braking
        elif distance < desired_distance:
            self.control.throttle = 0.0
            self.control.brake = 0.3
            is_braking = True
        
        # CASE 7: Good distance - MATCH predecessor's speed
        elif distance < desired_distance * 1.2:
            # Get speed difference
            speed_diff = predecessor_speed - follower_speed  # positive = need to speed up
            
            if speed_diff > 1.0:
                # Slower than predecessor - accelerate to match
                self.control.throttle = min(0.6, 0.3 + speed_diff / 20.0)
                self.control.brake = 0.0
            elif speed_diff < -1.0:
                # Faster than predecessor - slow down to match
                self.control.throttle = 0.0
                self.control.brake = min(0.3, abs(speed_diff) / 20.0)
                is_braking = True
            else:
                # Speed matched - COAST (don't add throttle that could shrink the gap and cause braking)
                self.control.throttle = 0.0
                self.control.brake = 0.0
        
        # CASE 8+: Far - need to catch up (higher speed than leader)
        else:
            distance_error = distance - desired_distance

            # ---- Anti-overshoot catch-up ----
            # Instead of opening throttle aggressively, compute a target speed cap:
            #  - When slightly far, stay near predecessor speed
            #  - When very far, allow a limited speed boost (prevents "rush in then stop")
            #
            # This is the main fix for the "sudden stop for a while" behavior.
            # Allow the follower to be a bit faster to close large gaps, but keep a hard cap to avoid overshoot.
            max_speed_boost_kmh = 12.0  # hard cap on how much faster than predecessor we try to go
            speed_boost_kmh = min(max_speed_boost_kmh, max(0.0, distance_error * 0.5))  # 10m -> +5 km/h
            target_speed_kmh = predecessor_speed + speed_boost_kmh

            # If we are closing fast and not that far anymore, back off to avoid overshoot
            if closing_speed > 2.0 and distance_error < 10.0:
                target_speed_kmh = predecessor_speed

            speed_error = target_speed_kmh - follower_speed  # km/h

            # Throttle command from speed error (gentle ramp)
            if speed_error > 0.5:
                desired_throttle = min(0.7, 0.20 + speed_error / 35.0)
                desired_brake = 0.0
            else:
                desired_throttle = 0.0
                desired_brake = 0.0

            # Slew-rate limit throttle/brake to avoid sharp acceleration spikes
            max_throttle_step = 0.04  # per tick at 20 FPS ~ 0.8/s (smooth)
            max_brake_step = 0.06
            throttle = self._prev_throttle + max(-max_throttle_step, min(max_throttle_step, desired_throttle - self._prev_throttle))
            brake = self._prev_brake + max(-max_brake_step, min(max_brake_step, desired_brake - self._prev_brake))

            self.control.throttle = max(0.0, min(1.0, throttle))
            self.control.brake = max(0.0, min(1.0, brake))
        
        # Store previous for smoothing next tick (only if not in explicit braking logic above)
        self._prev_throttle = float(self.control.throttle)
        self._prev_brake = float(self.control.brake)

        # ===== STEERING: Follow lane centerline using PID (like automatic_control) =====
        # This prevents cutting corners / drifting into the oncoming lane.
        try:
            wp = self.config.map.get_waypoint(self.vehicle.get_location())
        except Exception:
            wp = None

        if wp is not None:
            lookahead_m = max(3.0, min(8.0, follower_speed / 5.0))  # 20 km/h -> 4m
            cands = wp.next(lookahead_m)
            
            # Check if we're at a junction
            at_junction = (len(cands) > 1 if cands else False) or getattr(wp, 'is_junction', False)
            
            if at_junction:
                # AT JUNCTION: Steer directly toward predecessor's location
                # This ensures we follow the same path they took
                try:
                    pred_loc = self.predecessor.get_location()
                    vehicle_transform = self.vehicle.get_transform()
                    vehicle_location = vehicle_transform.location
                    vehicle_rotation = vehicle_transform.rotation.yaw
                    
                    dx = pred_loc.x - vehicle_location.x
                    dy = pred_loc.y - vehicle_location.y
                    target_yaw = math.degrees(math.atan2(dy, dx))
                    angle_diff = _norm_angle_deg(target_yaw - vehicle_rotation)
                    
                    # Smoother steering at junctions
                    desired_steer = angle_diff / 40.0
                    if desired_steer > self._past_steer + 0.08:
                        desired_steer = self._past_steer + 0.08
                    elif desired_steer < self._past_steer - 0.08:
                        desired_steer = self._past_steer - 0.08
                    
                    max_steer = float(getattr(self.config, 'max_steer', 0.7))
                    self.control.steer = max(-max_steer, min(max_steer, desired_steer))
                    self._past_steer = self.control.steer
                except Exception:
                    self.control.steer = 0.0
            elif cands:
                # NOT AT JUNCTION: Normal lane-following with PID
                target_wp = cands[0]

                if self._lat_pid is not None:
                    desired_steer = float(self._lat_pid.run_step(target_wp))
                    if desired_steer > self._past_steer + 0.1:
                        desired_steer = self._past_steer + 0.1
                    elif desired_steer < self._past_steer - 0.1:
                        desired_steer = self._past_steer - 0.1
                    max_steer = float(getattr(self.config, 'max_steer', 0.7))
                    steer = max(-max_steer, min(max_steer, desired_steer))
                    # If hard braking, damp steering a bit to avoid instability
                    if is_braking and self.control.brake >= 0.8:
                        steer *= 0.6
                    self.control.steer = steer
                    self._past_steer = self.control.steer
                else:
                    # Fallback steering
                    vehicle_transform = self.vehicle.get_transform()
                    vehicle_location = vehicle_transform.location
                    vehicle_rotation = vehicle_transform.rotation.yaw
                    dx = target_wp.transform.location.x - vehicle_location.x
                    dy = target_wp.transform.location.y - vehicle_location.y
                    target_yaw = math.degrees(math.atan2(dy, dx))
                    angle_diff = _norm_angle_deg(target_yaw - vehicle_rotation)
                    self.control.steer = max(-1.0, min(1.0, angle_diff / 35.0))
            else:
                self.control.steer = 0.0
        else:
            self.control.steer = 0.0
        
        self.control.hand_brake = False
        self.control.manual_gear_shift = False
    
    def get_speed(self):
        """Get current speed in km/h"""
        return get_speed(self.vehicle)
    
    def get_location(self):
        """Get current location"""
        return self.vehicle.get_location()

    def get_transform(self):
        """Get current transform (used by downstream followers for junction-branch selection)."""
        return self.vehicle.get_transform()
    
    def _check_lane_change_needed(self):
        """Check if lane change is necessary"""
        distance = self.get_distance_to_predecessor()
        lane_change_threshold = getattr(self.config, 'lane_change_gap_threshold', 10.0)
        
        # Check if gap is too small
        if distance < lane_change_threshold:
            # Check if adjacent lanes are available
            waypoint = self.config.map.get_waypoint(self.vehicle.get_location())
            if not waypoint:
                return False
            
            # Try left lane first, then right
            left_lane = waypoint.get_left_lane() if hasattr(waypoint, 'get_left_lane') else None
            right_lane = waypoint.get_right_lane() if hasattr(waypoint, 'get_right_lane') else None
            
            # Check if lanes are valid driving lanes
            if left_lane and left_lane.lane_type == carla.LaneType.Driving:
                self.lane_change_target = 'left'
                return True
            elif right_lane and right_lane.lane_type == carla.LaneType.Driving:
                self.lane_change_target = 'right'
                return True
        
        return False
    
    def _execute_lane_change(self):
        """Execute lane change maneuver"""
        import time
        
        if not self.lane_change_active:
            self.lane_change_active = True
            self.lane_change_start_time = time.time()
            waypoint = self.config.map.get_waypoint(self.vehicle.get_location())
            if waypoint:
                self.original_lane_waypoint = waypoint
        
        # Get target lane waypoint
        current_waypoint = self.config.map.get_waypoint(self.vehicle.get_location())
        if not current_waypoint:
            self.lane_change_active = False
            return
        
        target_lane = None
        if self.lane_change_target == 'left':
            target_lane = current_waypoint.get_left_lane() if hasattr(current_waypoint, 'get_left_lane') else None
        elif self.lane_change_target == 'right':
            target_lane = current_waypoint.get_right_lane() if hasattr(current_waypoint, 'get_right_lane') else None
        
        if target_lane and target_lane.lane_type == carla.LaneType.Driving:
            # Steer toward target lane
            target_location = target_lane.transform.location
            vehicle_location = self.vehicle.get_location()
            vehicle_transform = self.vehicle.get_transform()
            
            # Calculate steering to target lane
            dx = target_location.x - vehicle_location.x
            dy = target_location.y - vehicle_location.y
            target_yaw = math.degrees(math.atan2(dy, dx))
            angle_diff = target_yaw - vehicle_transform.rotation.yaw
            
            # Normalize angle
            while angle_diff > 180:
                angle_diff -= 360
            while angle_diff < -180:
                angle_diff += 360
            
            self.control.steer = max(-1.0, min(1.0, angle_diff / 25.0))
            
            # Moderate speed during lane change
            distance = self.get_distance_to_predecessor()
            if distance < 15.0:
                self.control.throttle = 0.2
                self.control.brake = 0.3
            else:
                self.control.throttle = 0.4
                self.control.brake = 0.1
            
            # Check if lane change is complete (vehicle is in target lane)
            current_lane_wp = self.config.map.get_waypoint(self.vehicle.get_location())
            if current_lane_wp:
                # Check if we're now in the target lane
                if self.lane_change_target == 'left':
                    right_lane = current_lane_wp.get_right_lane() if hasattr(current_lane_wp, 'get_right_lane') else None
                    if right_lane and right_lane.id == self.original_lane_waypoint.id:
                        # Lane change complete, can return to original lane if safe
                        if self.get_distance_to_predecessor() > getattr(self.config, 'lane_change_gap_threshold', 10.0) * 1.5:
                            self.lane_change_active = False
                elif self.lane_change_target == 'right':
                    left_lane = current_lane_wp.get_left_lane() if hasattr(current_lane_wp, 'get_left_lane') else None
                    if left_lane and left_lane.id == self.original_lane_waypoint.id:
                        # Lane change complete
                        if self.get_distance_to_predecessor() > getattr(self.config, 'lane_change_gap_threshold', 10.0) * 1.5:
                            self.lane_change_active = False
        else:
            # Target lane not available, abort lane change
            self.lane_change_active = False
            self._follow_predecessor()
    
    def _steer_to_waypoint(self):
        """Steer toward next waypoint"""
        waypoint = self.config.map.get_waypoint(self.vehicle.get_location())
        if waypoint:
            next_waypoints = waypoint.next(5.0)
            if next_waypoints:
                next_wp = next_waypoints[0]
                vehicle_transform = self.vehicle.get_transform()
                vehicle_location = vehicle_transform.location
                vehicle_rotation = vehicle_transform.rotation.yaw
                
                dx = next_wp.transform.location.x - vehicle_location.x
                dy = next_wp.transform.location.y - vehicle_location.y
                target_yaw = math.degrees(math.atan2(dy, dx))
                
                angle_diff = target_yaw - vehicle_rotation
                while angle_diff > 180:
                    angle_diff -= 360
                while angle_diff < -180:
                    angle_diff += 360
                
                self.control.steer = max(-1.0, min(1.0, angle_diff / 30.0))
            else:
                self.control.steer = 0.0
        else:
            self.control.steer = 0.0
    
    def get_distance_to_predecessor(self):
        """Calculate distance to predecessor (vehicle in front)"""
        predecessor_location = self.predecessor.get_location()
        follower_location = self.vehicle.get_location()
        return math.sqrt(
            (predecessor_location.x - follower_location.x) ** 2 +
            (predecessor_location.y - follower_location.y) ** 2 +
            (predecessor_location.z - follower_location.z) ** 2
        )
    
    def get_distance_to_leader(self):
        """Calculate distance to leader (for compatibility)"""
        leader_location = self.leader.get_location()
        follower_location = self.vehicle.get_location()
        return math.sqrt(
            (leader_location.x - follower_location.x) ** 2 +
            (leader_location.y - follower_location.y) ** 2 +
            (leader_location.z - follower_location.z) ** 2
        )


class MPCFollower:
    """
    MPC-based follower controller with predictive horizon and lane change capability.
    Lightweight MPC implementation for platoon following.
    """
    
    def __init__(self, vehicle, leader, config, predecessor=None):
        """
        Args:
            vehicle: This follower's vehicle
            leader: The platoon leader (for reference)
            config: Configuration object
            predecessor: The vehicle directly in front (if None, follows leader)
        """
        self.vehicle = vehicle
        self.leader = leader
        self.predecessor = predecessor if predecessor else leader  # Follow predecessor
        self.config = config
        self.control = carla.VehicleControl()
        
        # MPC parameters
        self.mpc_horizon = getattr(config, 'mpc_horizon_s', 1.5)
        self.k_gap = getattr(config, 'mpc_k_gap', 0.25)
        self.k_rel = getattr(config, 'mpc_k_rel', 0.4)
        self.max_accel = getattr(config, 'mpc_max_accel', 3.0)
        self.max_decel = getattr(config, 'mpc_max_decel', 4.0)
        self.min_gap = getattr(config, 'platoon_spacing', 6.0)
        self.time_headway = getattr(config, 'time_headway', 0.8)
        
        # Lane change state
        self.lane_change_active = False
        self.lane_change_target = None
        self.original_lane_waypoint = None
        
        # Camera sensor
        self.camera = None
        self.follower_index = None

        # Lateral control (lane tracking)
        self._lat_pid = None
        self._past_steer = 0.0
        if PID_LATERAL_AVAILABLE:
            dt = 1.0 / float(getattr(self.config, 'fps', 20))
            self._lat_pid = PIDLateralController(self.vehicle, K_P=1.95, K_I=0.05, K_D=0.2, dt=dt)
        
        self.vehicle.set_autopilot(False)
    
    def setup_camera(
        self,
        world,
        follower_index=0,
        save_images=False,
        output_dir="camera_output",
        image_size=(640, 480),
        fov=90,
        sensor_tick=0.1,
        save_every=20,
    ):
        """Setup camera sensor on this vehicle"""
        self.follower_index = follower_index
        self.camera = CameraSensor(
            self.vehicle,
            world,
            role_name=f"mpc_follower_{follower_index}",
            image_size=image_size,
            fov=fov,
            sensor_tick=sensor_tick,
            save_every=save_every,
        )
        return self.camera.setup(save_images=save_images, output_dir=output_dir)
    
    def get_camera_image(self):
        """Get latest camera image"""
        if self.camera:
            return self.camera.get_latest_image()
        return None
    
    def destroy_camera(self):
        """Clean up camera sensor"""
        if self.camera:
            self.camera.destroy()
            self.camera = None
    
    def update(self):
        """Update MPC follower control (distance-based)"""
        # Simple following - no lane change, just follow predecessor
        self._mpc_control()
        self.vehicle.apply_control(self.control)
    
    def _mpc_control(self):
        """MPC-based control logic with improved stopping"""
        # Get current states
        predecessor_speed = self.predecessor.get_speed()  # km/h
        predecessor_speed_ms = predecessor_speed / 3.6  # m/s
        my_speed = get_speed(self.vehicle)  # km/h
        my_speed_ms = my_speed / 3.6  # m/s
        gap = self._get_distance()
        
        # Desired gap:
        # - While moving: min_gap (platoon_spacing) and time_headway dominate
        # - While stopped: allow tighter stop spacing (e.g. 6m)
        stop_spacing = float(getattr(self.config, 'stop_spacing', 6.0))
        if predecessor_speed < 2.0:
            desired_gap = stop_spacing
        else:
            desired_gap = max(self.min_gap, predecessor_speed_ms * self.time_headway)
        
        # Calculate closing speed
        closing_speed = my_speed_ms - predecessor_speed_ms
        time_to_collision = float('inf')
        if closing_speed > 0.1:
            time_to_collision = gap / closing_speed
        
        # ===== DISTANCE + SPEED BASED CONTROL =====
        
        # CASE 1: Predecessor is stopped
        if predecessor_speed < 2.0:
            if gap < stop_spacing:
                self.control.throttle = 0.0
                self.control.brake = 1.0
                self.control.steer = 0.0
                return
            elif gap < stop_spacing + 1.5:
                self.control.throttle = 0.0
                self.control.brake = 0.7
                self.control.steer = 0.0
                return
            elif gap < stop_spacing + 4.0:
                brake_strength = min(1.0, 0.3 + my_speed / 30.0)
                self.control.throttle = 0.0
                self.control.brake = brake_strength
                self.control.steer = 0.0
                return
            elif my_speed > 5.0:
                self.control.throttle = 0.0
                self.control.brake = 0.4
                self.control.steer = 0.0
                return
            else:
                # Creep to stop spacing (otherwise we may stop far back and never close the gap)
                gap_error = gap - stop_spacing
                if gap_error > 0.6:
                    target_stop_speed = min(6.0, max(1.5, gap_error * 0.8))  # km/h
                    if my_speed < target_stop_speed:
                        self.control.throttle = 0.18
                        self.control.brake = 0.0
                    else:
                        self.control.throttle = 0.0
                        self.control.brake = 0.2
                else:
                    self.control.throttle = 0.0
                    self.control.brake = 0.2
                self.control.steer = 0.0
                return
        
        # CASE 2: Collision imminent
        if time_to_collision < 2.0:
            self.control.throttle = 0.0
            self.control.brake = min(1.0, 0.5 + (2.0 - time_to_collision) / 2.0)
            self.control.steer = 0.0
            return
        
        # CASE 3: Emergency - way too close
        if gap < 6.0:
            self.control.throttle = 0.0
            self.control.brake = 1.0
            self.control.steer = 0.0
            return
        
        # CASE 4: Critical zone
        if gap < desired_gap * 0.6:
            self.control.throttle = 0.0
            self.control.brake = 0.8
            self.control.steer = 0.0
            return
        
        # CASE 5: Close zone
        if gap < desired_gap * 0.8:
            self.control.throttle = 0.0
            self.control.brake = 0.5
            self.control.steer = 0.0
            return
        
        # CASE 6: Slightly close
        if gap < desired_gap:
            self.control.throttle = 0.0
            self.control.brake = 0.3
            self.control.steer = 0.0
            return
        
        # ===== Normal MPC control when gap is OK =====
        gap_error = gap - desired_gap
        
        # Accelerate harder when far
        if gap > desired_gap * 2.0:
            # Very far - full throttle
            self.control.throttle = 1.0
            self.control.brake = 0.0
        elif gap > desired_gap * 1.5:
            # Far - high throttle
            self.control.throttle = 0.8
            self.control.brake = 0.0
        elif gap > desired_gap * 1.2:
            # Slightly far
            self.control.throttle = 0.6
            self.control.brake = 0.0
        else:
            # MPC prediction for normal following
            desired_rel_speed = max(-5.0, min(5.0, gap_error / self.mpc_horizon))
            rel_speed = predecessor_speed_ms - my_speed_ms
            rel_speed_error = desired_rel_speed - rel_speed
            
            # MPC control law
            desired_acc = max(
                -self.max_decel,
                min(self.max_accel, 
                    self.k_gap * gap_error + self.k_rel * rel_speed_error)
            )
            
            # Convert acceleration to throttle/brake
            if desired_acc >= 0:
                self.control.throttle = max(0.0, min(0.7, desired_acc / self.max_accel * 0.7))
                self.control.brake = 0.0
            else:
                self.control.throttle = 0.0
                self.control.brake = max(0.0, min(0.8, abs(desired_acc) / self.max_decel * 0.8))
                self.control.steer = 0.0
                return
        
        # Steering: follow lane centerline (PID) to avoid cutting corners
        try:
            wp = self.config.map.get_waypoint(self.vehicle.get_location())
        except Exception:
            wp = None
        if wp is not None:
            lookahead_m = max(3.0, min(8.0, my_speed / 5.0))
            cands = wp.next(lookahead_m)
            
            # Check if we're at a junction
            at_junction = (len(cands) > 1 if cands else False) or getattr(wp, 'is_junction', False)
            
            if at_junction:
                # AT JUNCTION: Steer directly toward predecessor's location
                try:
                    pred_loc = self.predecessor.get_location()
                    vehicle_transform = self.vehicle.get_transform()
                    vehicle_location = vehicle_transform.location
                    vehicle_rotation = vehicle_transform.rotation.yaw
                    
                    dx = pred_loc.x - vehicle_location.x
                    dy = pred_loc.y - vehicle_location.y
                    target_yaw = math.degrees(math.atan2(dy, dx))
                    angle_diff = _norm_angle_deg(target_yaw - vehicle_rotation)
                    
                    desired_steer = angle_diff / 40.0
                    if desired_steer > self._past_steer + 0.08:
                        desired_steer = self._past_steer + 0.08
                    elif desired_steer < self._past_steer - 0.08:
                        desired_steer = self._past_steer - 0.08
                    
                    max_steer = float(getattr(self.config, 'max_steer', 0.7))
                    self.control.steer = max(-max_steer, min(max_steer, desired_steer))
                    self._past_steer = self.control.steer
                except Exception:
                    self.control.steer = 0.0
            elif cands:
                # NOT AT JUNCTION: Normal lane-following with PID
                target_wp = cands[0]

                if self._lat_pid is not None:
                    desired_steer = float(self._lat_pid.run_step(target_wp))
                    if desired_steer > self._past_steer + 0.1:
                        desired_steer = self._past_steer + 0.1
                    elif desired_steer < self._past_steer - 0.1:
                        desired_steer = self._past_steer - 0.1
                    max_steer = float(getattr(self.config, 'max_steer', 0.7))
                    steer = max(-max_steer, min(max_steer, desired_steer))
                    if self.control.brake >= 0.8:
                        steer *= 0.6
                    self.control.steer = steer
                    self._past_steer = self.control.steer
                else:
                    # Fallback
                    vehicle_transform = self.vehicle.get_transform()
                    vehicle_location = vehicle_transform.location
                    vehicle_rotation = vehicle_transform.rotation.yaw
                    dx = target_wp.transform.location.x - vehicle_location.x
                    dy = target_wp.transform.location.y - vehicle_location.y
                    target_yaw = math.degrees(math.atan2(dy, dx))
                    angle_diff = _norm_angle_deg(target_yaw - vehicle_rotation)
                    self.control.steer = max(-1.0, min(1.0, angle_diff / 35.0))
            else:
                self.control.steer = 0.0
        else:
            self.control.steer = 0.0
        
        self.control.hand_brake = False
        self.control.manual_gear_shift = False
    
    def _check_lane_change_needed(self):
        """Check if lane change is needed"""
        distance = self._get_distance()
        lane_change_threshold = getattr(self.config, 'lane_change_gap_threshold', 10.0)
        
        if distance < lane_change_threshold:
            waypoint = self.config.map.get_waypoint(self.vehicle.get_location())
            if not waypoint:
                return False
            
            left_lane = waypoint.get_left_lane() if hasattr(waypoint, 'get_left_lane') else None
            right_lane = waypoint.get_right_lane() if hasattr(waypoint, 'get_right_lane') else None
            
            if left_lane and left_lane.lane_type == carla.LaneType.Driving:
                self.lane_change_target = 'left'
                return True
            elif right_lane and right_lane.lane_type == carla.LaneType.Driving:
                self.lane_change_target = 'right'
                return True
        
        return False
    
    def _execute_lane_change(self):
        """Execute lane change maneuver"""
        import time
        
        if not self.lane_change_active:
            self.lane_change_active = True
            self.lane_change_start_time = time.time()
            waypoint = self.config.map.get_waypoint(self.vehicle.get_location())
            if waypoint:
                self.original_lane_waypoint = waypoint
        
        current_waypoint = self.config.map.get_waypoint(self.vehicle.get_location())
        if not current_waypoint:
            self.lane_change_active = False
            return
        
        target_lane = None
        if self.lane_change_target == 'left':
            target_lane = current_waypoint.get_left_lane() if hasattr(current_waypoint, 'get_left_lane') else None
        elif self.lane_change_target == 'right':
            target_lane = current_waypoint.get_right_lane() if hasattr(current_waypoint, 'get_right_lane') else None
        
        if target_lane and target_lane.lane_type == carla.LaneType.Driving:
            target_location = target_lane.transform.location
            vehicle_location = self.vehicle.get_location()
            vehicle_transform = self.vehicle.get_transform()
            
            dx = target_location.x - vehicle_location.x
            dy = target_location.y - vehicle_location.y
            target_yaw = math.degrees(math.atan2(dy, dx))
            angle_diff = target_yaw - vehicle_transform.rotation.yaw
            
            while angle_diff > 180:
                angle_diff -= 360
            while angle_diff < -180:
                angle_diff += 360
            
            self.control.steer = max(-1.0, min(1.0, angle_diff / 25.0))
            
            # Moderate speed during lane change
            distance = self._get_distance()
            if distance < 15.0:
                self.control.throttle = 0.2
                self.control.brake = 0.3
            else:
                self.control.throttle = 0.4
                self.control.brake = 0.1
            
            # Check completion
            current_lane_wp = self.config.map.get_waypoint(self.vehicle.get_location())
            if current_lane_wp:
                if self.lane_change_target == 'left':
                    right_lane = current_lane_wp.get_right_lane() if hasattr(current_lane_wp, 'get_right_lane') else None
                    if right_lane and right_lane.id == self.original_lane_waypoint.id:
                        if self._get_distance() > getattr(self.config, 'lane_change_gap_threshold', 10.0) * 1.5:
                            self.lane_change_active = False
                elif self.lane_change_target == 'right':
                    left_lane = current_lane_wp.get_left_lane() if hasattr(current_lane_wp, 'get_left_lane') else None
                    if left_lane and left_lane.id == self.original_lane_waypoint.id:
                        if self._get_distance() > getattr(self.config, 'lane_change_gap_threshold', 10.0) * 1.5:
                            self.lane_change_active = False
        else:
            self.lane_change_active = False
            self._mpc_control()
    
    def _steer_to_waypoint(self):
        """Steer toward next waypoint"""
        waypoint = self.config.map.get_waypoint(self.vehicle.get_location())
        if waypoint:
            next_waypoints = waypoint.next(5.0)
            if next_waypoints:
                next_wp = next_waypoints[0]
                vehicle_transform = self.vehicle.get_transform()
                vehicle_location = vehicle_transform.location
                vehicle_rotation = vehicle_transform.rotation.yaw
                
                dx = next_wp.transform.location.x - vehicle_location.x
                dy = next_wp.transform.location.y - vehicle_location.y
                target_yaw = math.degrees(math.atan2(dy, dx))
                
                angle_diff = target_yaw - vehicle_rotation
                while angle_diff > 180:
                    angle_diff -= 360
                while angle_diff < -180:
                    angle_diff += 360
                
                self.control.steer = max(-1.0, min(1.0, angle_diff / 30.0))
            else:
                self.control.steer = 0.0
        else:
            self.control.steer = 0.0
    
    def _steer_to_predecessor(self):
        """Steer toward predecessor (the vehicle in front)"""
        predecessor_location = self.predecessor.get_location()
        vehicle_transform = self.vehicle.get_transform()
        vehicle_location = vehicle_transform.location
        vehicle_rotation = vehicle_transform.rotation.yaw
        
        # Vector to predecessor
        dx = predecessor_location.x - vehicle_location.x
        dy = predecessor_location.y - vehicle_location.y
        target_yaw = math.degrees(math.atan2(dy, dx))
        
        angle_diff = target_yaw - vehicle_rotation
        while angle_diff > 180:
            angle_diff -= 360
        while angle_diff < -180:
            angle_diff += 360
        
        # Smooth steering - limit how aggressively we turn
        self.control.steer = max(-1.0, min(1.0, angle_diff / 45.0))
    
    def _get_distance(self):
        """Calculate distance to predecessor (vehicle in front)"""
        predecessor_location = self.predecessor.get_location()
        follower_location = self.vehicle.get_location()
        return math.sqrt(
            (predecessor_location.x - follower_location.x) ** 2 +
            (predecessor_location.y - follower_location.y) ** 2 +
            (predecessor_location.z - follower_location.z) ** 2
        )
    
    def get_speed(self):
        """Get current speed in km/h"""
        return get_speed(self.vehicle)
    
    def get_location(self):
        """Get current location"""
        return self.vehicle.get_location()

    def get_transform(self):
        """Get current transform (used by downstream followers for junction-branch selection)."""
        return self.vehicle.get_transform()
    
    def get_distance_to_predecessor(self):
        """Distance to the vehicle directly in front"""
        return self._get_distance()

    def get_distance_to_leader(self):
        """Calculate distance to leader"""
        leader_location = self.leader.get_location()
        follower_location = self.vehicle.get_location()
        return math.sqrt(
            (leader_location.x - follower_location.x) ** 2 +
            (leader_location.y - follower_location.y) ** 2 +
            (leader_location.z - follower_location.z) ** 2
        )

