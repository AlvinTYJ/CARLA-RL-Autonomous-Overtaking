#!/usr/bin/env python
"""
CARLA Platoon Simulation Script
Spawns 3-5 autonomous vehicles in a platoon formation on a highway map.
Supports leader failure injection, rule-based following, and CSV logging.
"""

import glob
import os
import sys
import argparse
import time
from collections import deque

# Add CARLA Python API to path
# From project/ directory, PythonAPI is one level up
script_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(script_dir)  # Go up one level to WindowsNoEditor

# Try multiple methods to find CARLA
carla_found = False
egg_path = None
carla_path = None

# Method 1: Try to find CARLA egg file in PythonAPI/carla/dist/
# First try current Python version
try:
    egg_pattern = os.path.join(parent_dir, 'PythonAPI', 'carla', 'dist', 
                               'carla-*%d.%d-%s.egg' % (
                                   sys.version_info.major,
                                   sys.version_info.minor,
                                   'win-amd64' if os.name == 'nt' else 'linux-x86_64'))
    egg_files = glob.glob(egg_pattern)
    if egg_files:
        egg_path = egg_files[0]
        sys.path.insert(0, egg_path)
        carla_found = True
except Exception:
    pass

# If not found, try Python 3.7 (common CARLA version)
if not carla_found:
    try:
        egg_pattern_37 = os.path.join(parent_dir, 'PythonAPI', 'carla', 'dist', 
                                     'carla-*3.7-%s.egg' % (
                                         'win-amd64' if os.name == 'nt' else 'linux-x86_64'))
        egg_files_37 = glob.glob(egg_pattern_37)
        if egg_files_37:
            egg_path = egg_files_37[0]
            sys.path.insert(0, egg_path)
            carla_found = True
            # Warn user about version mismatch
            print("WARNING: CARLA was built for Python 3.7, but you're using Python %d.%d" % 
                  (sys.version_info.major, sys.version_info.minor), file=sys.stderr)
            print("This may cause compatibility issues. Consider using Python 3.7.", file=sys.stderr)
    except Exception:
        pass

# Method 2: Add carla directory directly (for development/release mode)
try:
    carla_path = os.path.join(parent_dir, 'PythonAPI', 'carla')
    if os.path.exists(carla_path):
        sys.path.insert(0, carla_path)
        carla_found = True
except Exception:
    pass

# Add current directory to path for local imports
try:
    sys.path.append(script_dir)
except IndexError:
    pass

# Add PythonAPI to path for agents module (one level up from project/)
python_api_path = os.path.join(parent_dir, 'PythonAPI')
if os.path.exists(python_api_path):
    sys.path.append(python_api_path)

# Try to import carla and verify it works
try:
    import carla
    # Verify carla has Client attribute
    if not hasattr(carla, 'Client'):
        raise ImportError("carla module imported but missing Client attribute")
except ImportError as e:
    error_msg = f"\n{'='*60}\n"
    error_msg += f"FAILED TO IMPORT CARLA PYTHON API\n"
    error_msg += f"{'='*60}\n\n"
    error_msg += f"Python version: {sys.version_info.major}.{sys.version_info.minor}\n"
    error_msg += f"Platform: {'win-amd64' if os.name == 'nt' else 'linux-x86_64'}\n\n"
    
    # Check what egg files exist
    dist_path = os.path.join(parent_dir, 'PythonAPI', 'carla', 'dist')
    if os.path.exists(dist_path):
        all_eggs = glob.glob(os.path.join(dist_path, 'carla-*.egg'))
        all_whls = glob.glob(os.path.join(dist_path, 'carla-*.whl'))
        if all_eggs or all_whls:
            error_msg += "Available CARLA packages:\n"
            for f in all_eggs + all_whls:
                error_msg += f"  - {os.path.basename(f)}\n"
            error_msg += "\n"
            
            # Check if Python 3.7 version exists
            py37_egg = [f for f in all_eggs if 'py3.7' in f or 'cp37' in f]
            if py37_egg:
                error_msg += "⚠️  DETECTED: CARLA is built for Python 3.7!\n"
                error_msg += f"   Found: {os.path.basename(py37_egg[0])}\n"
                error_msg += f"   But you're using Python {sys.version_info.major}.{sys.version_info.minor}\n\n"
                error_msg += "SOLUTION: Use Python 3.7 to run this script.\n"
                error_msg += "  1. Install Python 3.7\n"
                error_msg += "  2. Run: python3.7 run_platoon.py\n"
                error_msg += "  OR: py -3.7 run_platoon.py (on Windows)\n"
            else:
                error_msg += "No Python 3.7 compatible package found.\n"
    
    error_msg += f"\nError details: {e}\n"
    error_msg += f"\nScript directory: {script_dir}\n"
    error_msg += f"PythonAPI path: {python_api_path}\n"
    print(error_msg, file=sys.stderr)
    raise ImportError("CARLA Python API import failed. See error message above.")

import logging

# Import our modules
from platoon_controller import PlatoonLeader, PlatoonFollower, MPCFollower
from platoon_logger import PlatoonLogger
from config import PlatoonConfig

# ==============================================================================
# -- Main Simulation Class -----------------------------------------------------
# ==============================================================================

class PlatoonSimulation:
    """Main simulation class for platoon scenario"""
    
    def __init__(self, args):
        self.args = args
        self.config = PlatoonConfig(args)
        self.client = None
        self.world = None
        self.map = None
        self.leader = None
        self.followers = []
        self.npc_vehicles = []
        self.collision_sensors = []
        self.logger = None
        self.simulation_start_time = None
        
    def connect(self):
        """Connect to CARLA server"""
        logging.info(f"Connecting to CARLA server at {self.args.host}:{self.args.port}")
        self.client = carla.Client(self.args.host, self.args.port)
        self.client.set_timeout(10.0)
        self.world = self.client.get_world()
        
        # Load map if specified
        if self.args.map:
            # Handle both short format (Town04) and full format (/Game/Carla/Maps/Town04)
            map_name = self.args.map
            if map_name.startswith('/Game/Carla/Maps/'):
                # Extract short name from full path
                map_name = map_name.replace('/Game/Carla/Maps/', '')
            elif map_name.endswith('_Opt'):
                # Remove _Opt suffix if present (use base map)
                map_name = map_name.replace('_Opt', '')
            
            logging.info(f"Loading map: {map_name}")
            try:
                self.world = self.client.load_world(map_name)
            except RuntimeError as e:
                logging.error(f"Failed to load map {map_name}: {e}")
                logging.info("Available maps:")
                available_maps = self.client.get_available_maps()
                for m in sorted(available_maps):
                    logging.info(f"  - {m}")
                raise
        
        self.map = self.world.get_map()
        self.config.set_map(self.map)  # Set map in config for controllers
        logging.info(f"Connected to map: {self.map.name}")
        
        # Configure traffic light timings if requested
        self._configure_traffic_lights()

    def _configure_traffic_lights(self):
        """Configure traffic light timings if specified"""
        tl_green = getattr(self.args, 'tl_green', 0.0)
        tl_yellow = getattr(self.args, 'tl_yellow', 0.0)
        tl_red = getattr(self.args, 'tl_red', 0.0)
        
        if tl_green <= 0 and tl_yellow <= 0 and tl_red <= 0:
            return  # No changes requested
        
        traffic_lights = self.world.get_actors().filter('traffic.traffic_light')
        if not traffic_lights:
            logging.info("No traffic lights found in this map")
            return
        
        count = 0
        for tl in traffic_lights:
            if tl_green > 0:
                tl.set_green_time(tl_green)
            if tl_yellow > 0:
                tl.set_yellow_time(tl_yellow)
            if tl_red > 0:
                tl.set_red_time(tl_red)
            count += 1
        
        logging.info(f"Configured {count} traffic lights: "
                     f"green={tl_green if tl_green > 0 else 'unchanged'}s, "
                     f"yellow={tl_yellow if tl_yellow > 0 else 'unchanged'}s, "
                     f"red={tl_red if tl_red > 0 else 'unchanged'}s")
    
    def setup_simulation(self):
        """Setup simulation settings"""
        settings = self.world.get_settings()
        
        # Enable synchronous mode for reproducibility
        settings.synchronous_mode = True
        settings.fixed_delta_seconds = 1.0 / self.config.fps
        
        if self.args.no_rendering:
            settings.no_rendering_mode = True
            
        self.world.apply_settings(settings)
        logging.info(f"Simulation settings: sync={settings.synchronous_mode}, "
                    f"fps={self.config.fps}, no_rendering={settings.no_rendering_mode}")
        
    def spawn_platoon(self):
        """Spawn leader and follower vehicles"""
        blueprint_library = self.world.get_blueprint_library()
        
        # Use Tesla Model 3 for all vehicles
        vehicle_blueprint = blueprint_library.find('vehicle.tesla.model3')
        if vehicle_blueprint is None:
            # Fallback to first 4-wheeled vehicle if Tesla not available
            vehicle_blueprints = blueprint_library.filter('vehicle.*')
            vehicle_blueprints = [bp for bp in vehicle_blueprints 
                                if int(bp.get_attribute('number_of_wheels')) == 4]
            if not vehicle_blueprints:
                raise ValueError("No suitable vehicle blueprints found")
            vehicle_blueprint = vehicle_blueprints[0]
            logging.warning(f"Tesla Model 3 not found, using {vehicle_blueprint.id}")
        else:
            logging.info("Using vehicle.tesla.model3 for all platoon vehicles")

        num_vehicles = self.config.num_vehicles
        strategy = getattr(self.args, 'strategy', 'rule_based')

        # Robust spawning: try multiple base spawn points and use try_spawn_actor
        # so we don't crash if a spawn position is blocked.
        #
        # If --fixed-spawn is provided, we will ONLY try the requested --spawn-index
        # (deterministic spawning).
        spawn_points = self.map.get_spawn_points()
        if not spawn_points:
            raise RuntimeError("No spawn points available on this map.")

        spacing = float(getattr(self.config, 'platoon_spacing', 20.0))

        def destroy_spawned(spawned_actors):
            try:
                for actor in spawned_actors:
                    if actor and actor.is_alive:
                        actor.destroy()
            except Exception:
                pass

        def build_chain(base_transform, count):
            """
            Build transforms along the same lane, preferring 'previous' (followers behind leader).
            Falls back to 'next' if previous is not available.
            """
            base_wp = self.map.get_waypoint(base_transform.location)
            if not base_wp:
                return None
            chain = [base_transform]
            wp = base_wp
            for _ in range(1, count):
                prev_wps = wp.previous(spacing) if hasattr(wp, 'previous') else []
                if prev_wps:
                    wp = prev_wps[0]
                else:
                    next_wps = wp.next(spacing)
                    if not next_wps:
                        return None
                    wp = next_wps[0]
                chain.append(carla.Transform(wp.transform.location, wp.transform.rotation))
            return chain

        def spawn_follower_behind(leader_wp, follower_bp, i):
            """
            Deterministic spawning behind the leader. For follower i (1..N-1),
            try a small set of increasing offsets until try_spawn_actor succeeds.
            """
            # Base desired offset (meters) + deterministic backoff offsets
            base_offset = spacing * i
            # Expanded offsets to widen search window
            backoffs = [0.0, 5.0, 10.0, 15.0, 20.0, 30.0, 40.0,
                        50.0, 60.0, 70.0, 80.0, 90.0, 100.0, 125.0, 150.0, 200.0]
            for extra in backoffs:
                dist = base_offset + extra
                prev_wps = leader_wp.previous(dist) if hasattr(leader_wp, 'previous') else []
                wp = prev_wps[0] if prev_wps else None
                if wp is None:
                    next_wps = leader_wp.next(dist)
                    wp = next_wps[0] if next_wps else None
                if wp is None:
                    logging.warning(f"Follower {i}: no waypoint found at offset {dist:.1f} m")
                    continue
                tf = carla.Transform(wp.transform.location, wp.transform.rotation)
                veh = self.world.try_spawn_actor(follower_bp, tf)
                if veh is not None:
                    logging.info(f"Follower {i} spawned at offset {dist:.1f} m behind leader")
                    return veh
                else:
                    logging.warning(f"Follower {i}: spawn blocked at offset {dist:.1f} m behind leader")
            return None

        def spawn_follower_nearby(leader_tf, follower_bp, used_ids):
            """
            Deterministic fallback: pick the closest unused spawn point to the leader.
            """
            leader_loc = leader_tf.location
            candidates = []
            for idx, sp in enumerate(spawn_points):
                if idx in used_ids:
                    continue
                d2 = (sp.location.x - leader_loc.x) ** 2 + (sp.location.y - leader_loc.y) ** 2 + (sp.location.z - leader_loc.z) ** 2
                candidates.append((d2, idx, sp))
            candidates.sort(key=lambda x: x[0])  # deterministic nearest-first

            # Try nearest 80 candidates; log each attempt
            for attempt, (_, idx, sp) in enumerate(candidates[:80], 1):
                veh = self.world.try_spawn_actor(follower_bp, sp)
                if veh is not None:
                    logging.info(f"Follower fallback spawned at spawn index {idx} (attempt {attempt})")
                    used_ids.add(idx)
                    return veh
                else:
                    logging.warning(f"Follower fallback: spawn blocked at spawn index {idx} (attempt {attempt})")

            # As a last resort, try again even if previously used (may collide), limited attempts
            for attempt, (d2, idx, sp) in enumerate(candidates[:40], 1):
                veh = self.world.try_spawn_actor(follower_bp, sp)
                if veh is not None:
                    logging.info(f"Follower fallback (allow-reuse) spawned at spawn index {idx} (attempt {attempt})")
                    return veh
                else:
                    logging.warning(f"Follower fallback (allow-reuse): spawn blocked at spawn index {idx} (attempt {attempt})")
            return None

        # =====================================================================
        # EXPLICIT SPAWN INDICES MODE (most reliable)
        # =====================================================================
        explicit_indices = getattr(self.args, 'spawn_indices', None)
        if explicit_indices:
            indices = [int(x.strip()) for x in explicit_indices.split(',')]
            if len(indices) < num_vehicles:
                raise ValueError(f"--spawn-indices requires {num_vehicles} indices, got {len(indices)}")
            indices = indices[:num_vehicles]  # take only what we need
            
            logging.info(f"Using explicit spawn indices: {indices}")
            spawned_actors = []
            
            try:
                # Spawn leader at first index
                leader_idx = indices[0] % len(spawn_points)
                leader_bp = vehicle_blueprint
                leader_bp.set_attribute('role_name', 'leader')
                if leader_bp.has_attribute('color'):
                    leader_bp.set_attribute('color', '255,0,0')
                
                leader_tf = spawn_points[leader_idx]
                leader_vehicle = self.world.try_spawn_actor(leader_bp, leader_tf)
                if leader_vehicle is None:
                    raise RuntimeError(f"Leader spawn blocked at index {leader_idx}. "
                                       "Run destroy_all_actors.py first.")
                spawned_actors.append(leader_vehicle)
                self.leader = PlatoonLeader(leader_vehicle, self.config)
                logging.info(f"Spawned leader at index {leader_idx}: vehicle {leader_vehicle.id}")
                
                # Spawn followers at remaining indices
                self.followers = []
                for i in range(1, num_vehicles):
                    follower_idx = indices[i] % len(spawn_points)
                    follower_bp = vehicle_blueprint  # Same vehicle type as leader
                    follower_bp.set_attribute('role_name', f'follower_{i}')
                    if follower_bp.has_attribute('color'):
                        follower_bp.set_attribute('color', '0,255,0')
                    
                    follower_tf = spawn_points[follower_idx]
                    follower_vehicle = self.world.try_spawn_actor(follower_bp, follower_tf)
                    if follower_vehicle is None:
                        raise RuntimeError(f"Follower {i} spawn blocked at index {follower_idx}. "
                                           "Run destroy_all_actors.py first.")
                    spawned_actors.append(follower_vehicle)
                    
                    # Determine predecessor: first follower follows leader, others follow previous follower
                    if len(self.followers) == 0:
                        predecessor = self.leader  # First follower follows leader
                    else:
                        predecessor = self.followers[-1]  # Follow the previous follower
                    
                    if strategy == 'mpc':
                        follower = MPCFollower(follower_vehicle, self.leader, self.config, predecessor=predecessor)
                        logging.info(f"Spawned MPC follower {i} at index {follower_idx}: vehicle {follower_vehicle.id}")
                    else:
                        follower = PlatoonFollower(follower_vehicle, self.leader, self.config, predecessor=predecessor)
                        logging.info(f"Spawned rule-based follower {i} at index {follower_idx}: vehicle {follower_vehicle.id}")
                    self.followers.append(follower)
                
                # Add collision sensors and cameras
                self._add_collision_sensors()
                self._setup_cameras()
                return
                
            except Exception as e:
                destroy_spawned(spawned_actors)
                self.leader = None
                self.followers = []
                raise
        
        # =====================================================================
        # FIXED-SPAWN MODE (waypoint-based with fallbacks)
        # =====================================================================
        if getattr(self.args, 'fixed_spawn', False):
            base_idx = int(getattr(self.args, 'spawn_index', 0)) % len(spawn_points)
            candidate_bases = [spawn_points[base_idx]]
            logging.info(f"Using fixed spawn index: {base_idx} (deterministic spawning enabled)")
        else:
            candidate_bases = spawn_points

        # Try each base spawn until we can spawn the full platoon
        spawned_ok = False
        last_error = None
        for base in candidate_bases:
            spawned_actors = []
            try:
                chain = build_chain(base, num_vehicles)
                if not chain or len(chain) < num_vehicles:
                    logging.warning("Could not build full waypoint chain; trying fallback spawning.")
                    # If fixed spawn is requested, still allow fallback spawning even if the chain failed
                    if getattr(self.args, 'fixed_spawn', False):
                        chain = [base] + [None] * (num_vehicles - 1)
                    else:
                        continue

                # Spawn leader
                leader_bp = vehicle_blueprint
                leader_bp.set_attribute('role_name', 'leader')
                if leader_bp.has_attribute('color'):
                    leader_bp.set_attribute('color', '255,0,0')

                leader_vehicle = self.world.try_spawn_actor(leader_bp, chain[0])
                if leader_vehicle is None:
                    logging.warning("Leader spawn blocked at base spawn point.")
                    continue
                spawned_actors.append(leader_vehicle)
                self.leader = PlatoonLeader(leader_vehicle, self.config)
                logging.info(f"Spawned leader vehicle: {leader_vehicle.id}")

                # Get waypoint for last spawned vehicle (start with leader)
                last_spawned_wp = self.map.get_waypoint(chain[0].location)
                if last_spawned_wp is None:
                    raise RuntimeError("Could not get waypoint for leader spawn location")

                # Spawn followers
                self.followers = []
                used_spawn_ids = set()
                if getattr(self.args, 'fixed_spawn', False):
                    # Mark leader's actual spawn point index as used
                    try:
                        leader_idx = spawn_points.index(base)
                        used_spawn_ids.add(leader_idx)
                    except ValueError:
                        pass

                for i in range(1, num_vehicles):
                    follower_bp = vehicle_blueprint  # Same vehicle type as leader
                    follower_bp.set_attribute('role_name', f'follower_{i}')
                    if follower_bp.has_attribute('color'):
                        follower_bp.set_attribute('color', '0,255,0')

                    follower_vehicle = None
                    
                    # If deterministic spawning is requested, spawn relative to LAST spawned vehicle
                    if getattr(self.args, 'fixed_spawn', False):
                        # Try spawning behind the LAST spawned vehicle (not leader)
                        follower_vehicle = spawn_follower_behind(last_spawned_wp, follower_bp, 1)  # use offset for 1, not i
                        
                        if follower_vehicle is None:
                            logging.warning(f"Follower {i}: waypoint-based spawn failed, trying nearest spawn points...")
                            # Fallback: nearest free spawn point
                            follower_vehicle = spawn_follower_nearby(
                                spawned_actors[-1].get_transform(),  # last spawned vehicle
                                follower_bp, 
                                used_spawn_ids
                            )
                        
                        if follower_vehicle is None:
                            logging.warning(f"Follower {i}: nearest spawn fallback failed, trying brute-force...")
                            # Brute-force: try every spawn point (skipping used), log attempts
                            brute_attempts = 0
                            for idx, sp in enumerate(spawn_points):
                                if idx in used_spawn_ids:
                                    continue
                                brute_attempts += 1
                                veh = self.world.try_spawn_actor(follower_bp, sp)
                                if veh is not None:
                                    logging.info(f"Follower {i} brute-force spawned at spawn index {idx}")
                                    used_spawn_ids.add(idx)
                                    follower_vehicle = veh
                                    break
                                # Only log first 10 failures to avoid spam
                                if brute_attempts <= 10:
                                    logging.warning(f"Follower {i} brute-force: blocked at index {idx}")
                            if follower_vehicle is None:
                                logging.error(f"Follower {i}: ALL {brute_attempts} spawn points blocked!")
                        
                        if follower_vehicle is not None:
                            # Mark used if we can find index match
                            try:
                                fv_tf = follower_vehicle.get_transform()
                                min_idx = None
                                min_d2 = None
                                for idx, sp in enumerate(spawn_points):
                                    d2 = (sp.location.x - fv_tf.location.x) ** 2 + (sp.location.y - fv_tf.location.y) ** 2 + (sp.location.z - fv_tf.location.z) ** 2
                                    if min_d2 is None or d2 < min_d2:
                                        min_d2 = d2
                                        min_idx = idx
                                if min_idx is not None:
                                    used_spawn_ids.add(min_idx)
                            except Exception:
                                pass
                            # Update last_spawned_wp for next follower
                            last_spawned_wp = self.map.get_waypoint(follower_vehicle.get_transform().location)
                    else:
                        follower_vehicle = self.world.try_spawn_actor(follower_bp, chain[i])

                    if follower_vehicle is None:
                        raise RuntimeError(f"Spawn blocked for follower {i} (try_spawn_actor returned None)")
                    spawned_actors.append(follower_vehicle)

                    # Determine predecessor: first follower follows leader, others follow previous follower
                    if len(self.followers) == 0:
                        predecessor = self.leader  # First follower follows leader
                    else:
                        predecessor = self.followers[-1]  # Follow the previous follower
                    
                    if strategy == 'mpc':
                        follower = MPCFollower(follower_vehicle, self.leader, self.config, predecessor=predecessor)
                        logging.info(f"Spawned MPC follower vehicle {i}: {follower_vehicle.id}")
                    else:
                        follower = PlatoonFollower(follower_vehicle, self.leader, self.config, predecessor=predecessor)
                        logging.info(f"Spawned rule-based follower vehicle {i}: {follower_vehicle.id}")

                    self.followers.append(follower)

                spawned_ok = True
                break

            except Exception as e:
                last_error = e
                # Clean up any partially spawned actors for this attempt
                destroy_spawned(spawned_actors)
                self.leader = None
                self.followers = []
                continue

        if not spawned_ok:
            msg = "Failed to spawn the full platoon: spawn point(s) were blocked."
            if last_error:
                msg += f" Last error: {last_error}"
            msg += " Try running project/destroy_all_actors.py, then re-run."
            raise RuntimeError(msg)

        # Add collision sensors and cameras
        self._add_collision_sensors()
        self._setup_cameras()
        
    def _setup_cameras(self):
        """Setup camera sensors on all platoon vehicles if enabled"""
        if not getattr(self.args, 'enable_cameras', False):
            return

        # CARLA no_rendering_mode disables rendering sensors (including cameras).
        # Avoid confusing "enabled cameras" with black/no frames, and reduce risk of GPU issues.
        if getattr(self.args, 'no_rendering', False):
            logging.warning("--enable-cameras is set but --no-rendering is enabled; skipping camera sensors.")
            return
            
        save_images = getattr(self.args, 'save_camera_images', False)
        output_dir = getattr(self.args, 'camera_output_dir', 'camera_output')
        cam_w = int(getattr(self.args, 'camera_width', 320))
        cam_h = int(getattr(self.args, 'camera_height', 240))
        cam_fov = float(getattr(self.args, 'camera_fov', 90.0))
        cam_tick = float(getattr(self.args, 'camera_sensor_tick', 0.2))
        cam_save_every = int(getattr(self.args, 'camera_save_every', 20))
        
        logging.info("Setting up camera sensors on all vehicles...")
        
        # Setup camera on leader
        if self.leader:
            self.leader.setup_camera(
                self.world,
                save_images=save_images,
                output_dir=output_dir,
                image_size=(cam_w, cam_h),
                fov=cam_fov,
                sensor_tick=cam_tick,
                save_every=cam_save_every,
            )
        
        # Setup cameras on followers
        for i, follower in enumerate(self.followers):
            follower.setup_camera(
                self.world,
                follower_index=i,
                save_images=save_images,
                output_dir=output_dir,
                image_size=(cam_w, cam_h),
                fov=cam_fov,
                sensor_tick=cam_tick,
                save_every=cam_save_every,
            )
        
        logging.info(f"Camera sensors attached to {1 + len(self.followers)} vehicles")
        if save_images:
            logging.info(f"Camera images will be saved to: {output_dir}/")
        logging.info(f"Camera settings: {cam_w}x{cam_h}, fov={cam_fov}, sensor_tick={cam_tick}s")
        
    def _add_collision_sensors(self):
        """Add collision sensors to all vehicles"""
        collision_bp = self.world.get_blueprint_library().find('sensor.other.collision')
        
        # Add to leader
        def make_leader_collision_callback():
            return lambda event: self._on_collision(event, 'leader')
        collision_sensor = self.world.spawn_actor(
            collision_bp,
            carla.Transform(),
            attach_to=self.leader.vehicle
        )
        collision_sensor.listen(make_leader_collision_callback())
        self.collision_sensors.append(collision_sensor)
        
        # Add to followers
        for i, follower in enumerate(self.followers):
            collision_sensor = self.world.spawn_actor(
                collision_bp,
                carla.Transform(),
                attach_to=follower.vehicle
            )
            # Use a factory function to properly capture the index
            def make_collision_callback(idx):
                return lambda event: self._on_collision(event, f'follower_{idx}')
            collision_sensor.listen(make_collision_callback(i))
            self.collision_sensors.append(collision_sensor)
    
    def _on_collision(self, event, vehicle_name):
        """Handle collision events"""
        # Only log if not in quiet mode
        if not getattr(self.args, 'quiet', False):
            logging.warning(f"Collision detected for {vehicle_name} at frame {event.frame}")
        # Always record to CSV
        if self.logger:
            self.logger.record_collision(vehicle_name, event.frame)
    
    def spawn_npc_traffic(self):
        """Spawn optional NPC traffic"""
        if not self.args.npc_traffic:
            return
        
        blueprint_library = self.world.get_blueprint_library()
        vehicle_blueprints = blueprint_library.filter('vehicle.*')
        vehicle_blueprints = [bp for bp in vehicle_blueprints 
                            if int(bp.get_attribute('number_of_wheels')) == 4]
        
        spawn_points = self.map.get_spawn_points()
        num_npc = min(self.args.npc_traffic, len(spawn_points) - self.config.num_vehicles)
        
        if num_npc <= 0:
            logging.warning("No spawn points available for NPC traffic")
            return
        
        # Use Traffic Manager for NPC vehicles
        traffic_manager = self.client.get_trafficmanager(self.args.tm_port)
        traffic_manager.set_synchronous_mode(True)
        traffic_manager.set_global_distance_to_leading_vehicle(2.5)
        
        import random
        random.seed(self.args.seed if self.args.seed else int(time.time()))
        
        batch = []
        npc_spawn_points = random.sample(spawn_points, num_npc)
        
        for transform in npc_spawn_points:
            bp = random.choice(vehicle_blueprints)
            if bp.has_attribute('color'):
                color = random.choice(bp.get_attribute('color').recommended_values)
                bp.set_attribute('color', color)
            bp.set_attribute('role_name', 'npc')
            
            batch.append(carla.command.SpawnActor(bp, transform)
                        .then(carla.command.SetAutopilot(
                            carla.command.FutureActor, True, traffic_manager.get_port())))
        
        for response in self.client.apply_batch_sync(batch, True):
            if response.error:
                logging.error(f"Failed to spawn NPC: {response.error}")
            else:
                self.npc_vehicles.append(response.actor_id)
        
        logging.info(f"Spawned {len(self.npc_vehicles)} NPC vehicles")
    
    def run(self):
        """Run the simulation"""
        try:
            self.connect()
            self.setup_simulation()
            self.spawn_platoon()
            self.spawn_npc_traffic()
            
            # Initialize logger
            self.logger = PlatoonLogger(self.args.output_csv, self.config)
            
            # Wait for vehicles to stabilize
            for _ in range(10):
                self.world.tick()
            
            # Start delay: hold vehicles parked before driving
            start_delay = getattr(self.args, 'start_delay', 0)
            if start_delay > 0:
                logging.info(f"Holding vehicles for {start_delay} seconds before starting...")
                # Apply brakes to all vehicles
                for veh in [self.leader.vehicle] + [f.vehicle for f in self.followers]:
                    veh.apply_control(carla.VehicleControl(throttle=0.0, brake=1.0, hand_brake=True))
                
                # Real-time throttling setup for delay period
                real_time_mode = getattr(self.args, 'real_time', False)
                target_frame_time = 1.0 / self.config.fps
                delay_start = time.time()
                
                while time.time() - delay_start < start_delay:
                    frame_start = time.time()
                    self.world.tick()
                    
                    # Real-time throttling during delay
                    if real_time_mode:
                        frame_elapsed = time.time() - frame_start
                        if frame_elapsed < target_frame_time:
                            time.sleep(target_frame_time - frame_elapsed)
                
                # Release brakes
                for veh in [self.leader.vehicle] + [f.vehicle for f in self.followers]:
                    veh.apply_control(carla.VehicleControl(throttle=0.0, brake=0.0, hand_brake=False))
                
                logging.info("Start delay complete, vehicles now driving.")
            
            self.simulation_start_time = time.time()
            logging.info("Starting platoon simulation...")
            
            frame_count = 0
            failure_injected = False
            
            # Random failure injection setup
            import random
            random_failure_time = None
            if self.args.random_failure:
                if self.args.failure_time > 0:
                    # Random time within ±50% of specified time
                    base_time = self.args.failure_time
                    random_failure_time = random.uniform(base_time * 0.5, base_time * 1.5)
                else:
                    # Random time between 10-60 seconds
                    random_failure_time = random.uniform(10.0, 60.0)
                logging.info(f"Random failure will be injected at approximately {random_failure_time:.1f}s")
            
            # Random failure type selection
            failure_type = self.args.failure_type
            if self.args.random_failure_type and self.args.failure_type == 'random':
                failure_types = ['brake', 'sudden_brake_light', 'sudden_brake_medium', 
                                'sudden_brake_hard', 'throttle_cut', 'engine_failure', 
                                'steering_lock', 'brake_failure', 'progressive_brake']
                failure_type = random.choice(failure_types)
                logging.info(f"Randomly selected failure type: {failure_type}")
            
            # Real-time throttling setup
            real_time_mode = getattr(self.args, 'real_time', False)
            target_frame_time = 1.0 / self.config.fps  # seconds per frame
            if real_time_mode:
                logging.info(f"Real-time mode enabled: targeting {self.config.fps} FPS ({target_frame_time*1000:.1f}ms per frame)")
            
            try:
                if self.args.hold_start:
                    # Park all vehicles and hold position (no control loop)
                    for veh in [self.leader.vehicle] + [f.vehicle for f in self.followers]:
                        veh.apply_control(carla.VehicleControl(throttle=0.0, brake=1.0, hand_brake=True))
                    logging.info("Vehicles spawned and parked (hold-start enabled). Press Ctrl+C to exit.")
                    while True:
                        frame_start = time.time()
                        self.world.tick()
                        
                        # Real-time throttling
                        if real_time_mode:
                            frame_elapsed = time.time() - frame_start
                            sleep_time = target_frame_time - frame_elapsed
                            if sleep_time > 0:
                                time.sleep(sleep_time)
                        
                        if self.args.duration > 0:
                            elapsed_time = time.time() - self.simulation_start_time
                            if elapsed_time >= self.args.duration:
                                logging.info(f"Hold duration reached: {self.args.duration}s")
                                break
                else:
                    while True:
                        frame_start = time.time()
                        
                        # Check for failure injection
                        elapsed_time = time.time() - self.simulation_start_time
                        failure_time_to_check = random_failure_time if random_failure_time else self.args.failure_time
                        
                        if (not failure_injected and 
                            failure_time_to_check > 0 and 
                            elapsed_time >= failure_time_to_check):
                            logging.info(f"Injecting leader failure at {elapsed_time:.2f}s")
                            logging.info(f"Failure type: {failure_type}, Duration: {self.args.failure_duration}s, Severity: {self.args.failure_severity}")
                            self.leader.inject_failure(
                                failure_type, 
                                duration=self.args.failure_duration,
                                severity=self.args.failure_severity
                            )
                            failure_injected = True
                        
                        # Update leader
                        self.leader.update()
                        
                        # Update followers
                        for follower in self.followers:
                            follower.update()
                        
                        # Log state
                        if self.logger:
                            self.logger.log_state(frame_count, self.leader, self.followers)
                        
                        # Tick simulation
                        self.world.tick()
                        frame_count += 1
                        
                        # Real-time throttling
                        if real_time_mode:
                            frame_elapsed = time.time() - frame_start
                            sleep_time = target_frame_time - frame_elapsed
                            if sleep_time > 0:
                                time.sleep(sleep_time)
                        
                        # Print status every second
                        if frame_count % self.config.fps == 0 and not self.args.quiet:
                            elapsed = time.time() - self.simulation_start_time
                            leader_speed = self.leader.get_speed()
                            logging.info(f"Time: {elapsed:.1f}s | Leader speed: {leader_speed:.1f} km/h | "
                                        f"Frame: {frame_count}")
                        
                        # Check duration limit
                        if self.args.duration > 0 and elapsed_time >= self.args.duration:
                            logging.info(f"Simulation duration limit reached: {self.args.duration}s")
                            break
                        
            except KeyboardInterrupt:
                logging.info("Simulation interrupted by user")
            
        finally:
            self.cleanup()
    
    def cleanup(self):
        """Clean up all spawned actors"""
        logging.info("Cleaning up simulation...")
        
        # Destroy camera sensors first
        if self.leader and hasattr(self.leader, 'destroy_camera'):
            self.leader.destroy_camera()
        for follower in self.followers:
            if hasattr(follower, 'destroy_camera'):
                follower.destroy_camera()
        
        # Destroy collision sensors
        for sensor in self.collision_sensors:
            if sensor.is_alive:
                sensor.destroy()
        
        # Destroy followers
        for follower in self.followers:
            if follower.vehicle.is_alive:
                follower.vehicle.destroy()
        
        # Destroy leader
        if self.leader and self.leader.vehicle.is_alive:
            self.leader.vehicle.destroy()
        
        # Destroy NPC vehicles
        if self.npc_vehicles:
            self.client.apply_batch(
                [carla.command.DestroyActor(x) for x in self.npc_vehicles])
        
        # Restore world settings
        if self.world:
            settings = self.world.get_settings()
            settings.synchronous_mode = False
            settings.no_rendering_mode = False
            settings.fixed_delta_seconds = None
            self.world.apply_settings(settings)
        
        # Close logger
        if self.logger:
            self.logger.close()
        
        logging.info("Cleanup complete")


# ==============================================================================
# -- Main ----------------------------------------------------------------------
# ==============================================================================

def main():
    """Main function"""
    argparser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    
    argparser.add_argument(
        '--host',
        metavar='H',
        default='127.0.0.1',
        help='IP of the host server (default: 127.0.0.1)')
    argparser.add_argument(
        '-p', '--port',
        metavar='P',
        default=2000,
        type=int,
        help='TCP port to listen to (default: 2000)')
    argparser.add_argument(
        '-n', '--num-vehicles',
        metavar='N',
        default=4,
        type=int,
        choices=[2, 3, 4, 5],
        help='Number of vehicles in platoon (default: 4)')
    argparser.add_argument(
        '--leader-speed',
        metavar='LS',
        default=60.0,
        type=float,
        help='Leader target speed in km/h (default: 60.0)')
    argparser.add_argument(
        '--fps',
        metavar='FPS',
        default=20,
        type=int,
        help='Simulation frames per second (default: 20). Lower this to slow the sim.')
    argparser.add_argument(
        '--quiet',
        action='store_true',
        help='Reduce logging to warnings/errors only')
    argparser.add_argument(
        '--hold-start',
        action='store_true',
        help='Spawn vehicles and keep them parked (no driving control loop)')
    argparser.add_argument(
        '--start-delay',
        metavar='SECONDS',
        default=0,
        type=float,
        help='Hold vehicles parked for N seconds before starting (default: 0)')
    argparser.add_argument(
        '--fixed-spawn',
        action='store_true',
        help='Use deterministic spawning: only try --spawn-index or --spawn-indices')
    argparser.add_argument(
        '--spawn-index',
        metavar='SI',
        default=0,
        type=int,
        help='Base spawn point index for leader when --fixed-spawn is enabled (default: 0)')
    argparser.add_argument(
        '--spawn-indices',
        metavar='INDICES',
        default=None,
        type=str,
        help='Comma-separated spawn indices for all vehicles, e.g. "39,37,35" for 3 vehicles. '
             'Overrides --spawn-index. Use list_spawn_points.py to find suitable indices.')
    argparser.add_argument(
        '--map',
        metavar='M',
        default=None,
        help='Map to use (leave empty to keep the currently loaded map)')
    argparser.add_argument(
        '--npc-traffic',
        metavar='T',
        default=0,
        type=int,
        help='Number of NPC vehicles to spawn (default: 0)')
    argparser.add_argument(
        '--allow-oncoming-overtake',
        action='store_true',
        help='Allow overtake by temporarily using the opposite-direction (oncoming) lane if it is clear. '
             'DANGEROUS/UNREALISTIC unless you also spawn traffic and check carefully. Default: off.')
    argparser.add_argument(
        '--failure-time',
        metavar='F',
        default=30.0,
        type=float,
        help='Time in seconds to inject leader failure (0 to disable, default: 30.0)')
    argparser.add_argument(
        '--failure-type',
        metavar='FT',
        default='brake',
        choices=['brake', 'throttle_cut', 'both', 'sudden_brake_light', 'sudden_brake_medium',
                 'sudden_brake_hard', 'progressive_brake', 'engine_failure', 'steering_lock',
                 'brake_failure', 'random'],
        help='Type of failure to inject (default: brake). Options: brake, throttle_cut, both, '
             'sudden_brake_light, sudden_brake_medium, sudden_brake_hard, progressive_brake, '
             'engine_failure, steering_lock, brake_failure, random')
    argparser.add_argument(
        '--failure-duration',
        metavar='FD',
        default=0.0,
        type=float,
        help='Duration of failure in seconds (0 = permanent, default: 0.0)')
    argparser.add_argument(
        '--failure-severity',
        metavar='FS',
        default='medium',
        choices=['low', 'medium', 'high'],
        help='Failure severity level (default: medium)')
    argparser.add_argument(
        '--random-failure',
        action='store_true',
        help='Inject failure at random time (within ±50%% of --failure-time or 10-60s)')
    argparser.add_argument(
        '--random-failure-type',
        action='store_true',
        help='Randomly select failure type (requires --failure-type random)')
    argparser.add_argument(
        '--strategy',
        metavar='S',
        default='rule_based',
        choices=['rule_based', 'mpc'],
        help='Follower strategy: rule_based or mpc (default: rule_based)')
    argparser.add_argument(
        '--lane-change-threshold',
        metavar='LCT',
        default=10.0,
        type=float,
        help='Distance threshold (m) to trigger lane change (default: 10.0)')
    argparser.add_argument(
        '--emergency-threshold',
        metavar='ET',
        default=15.0,
        type=float,
        help='Distance threshold (m) for emergency braking (default: 15.0)')
    argparser.add_argument(
        '--mpc-horizon',
        metavar='MPCH',
        default=1.5,
        type=float,
        help='MPC prediction horizon in seconds (default: 1.5)')
    argparser.add_argument(
        '--mpc-k-gap',
        metavar='MPCKG',
        default=0.25,
        type=float,
        help='MPC gap error gain (default: 0.25)')
    argparser.add_argument(
        '--mpc-k-rel',
        metavar='MPCKR',
        default=0.4,
        type=float,
        help='MPC relative speed gain (default: 0.4)')
    argparser.add_argument(
        '--mpc-max-accel',
        metavar='MPCA',
        default=3.0,
        type=float,
        help='MPC maximum acceleration (m/s^2, default: 3.0)')
    argparser.add_argument(
        '--mpc-max-decel',
        metavar='MPCD',
        default=4.0,
        type=float,
        help='MPC maximum deceleration (m/s^2, default: 4.0)')
    argparser.add_argument(
        '--output-csv',
        metavar='O',
        default='platoon_log.csv',
        help='Output CSV file path (default: platoon_log.csv). File is created in current working directory.')
    argparser.add_argument(
        '--duration',
        metavar='D',
        default=0,
        type=float,
        help='Simulation duration in seconds (0 for infinite, default: 0)')
    argparser.add_argument(
        '--seed',
        metavar='S',
        type=int,
        help='Random seed for reproducibility')
    argparser.add_argument(
        '--tm-port',
        metavar='TM',
        default=8000,
        type=int,
        help='Traffic Manager port (default: 8000)')
    argparser.add_argument(
        '--no-rendering',
        action='store_true',
        help='Disable rendering for faster simulation')
    argparser.add_argument(
        '--real-time',
        action='store_true',
        help='Throttle simulation to run at real-time speed (prevents fast-forward effect)')
    argparser.add_argument(
        '--tl-green',
        metavar='TLG',
        default=0.0,
        type=float,
        help='Set all traffic lights green time in seconds (0 = leave unchanged)')
    argparser.add_argument(
        '--tl-yellow',
        metavar='TLY',
        default=0.0,
        type=float,
        help='Set all traffic lights yellow time in seconds (0 = leave unchanged)')
    argparser.add_argument(
        '--tl-red',
        metavar='TLR',
        default=0.0,
        type=float,
        help='Set all traffic lights red time in seconds (0 = leave unchanged)')
    argparser.add_argument(
        '--enable-cameras',
        action='store_true',
        help='Enable RGB camera sensors on all vehicles')
    argparser.add_argument(
        '--save-camera-images',
        action='store_true',
        help='Save camera images to disk (requires --enable-cameras)')
    argparser.add_argument(
        '--camera-output-dir',
        metavar='CAM',
        default='camera_output',
        help='Directory for camera images (default: camera_output)')
    argparser.add_argument(
        '--camera-width',
        metavar='CW',
        default=320,
        type=int,
        help='Camera image width in pixels (default: 320). Lower = less GPU load.')
    argparser.add_argument(
        '--camera-height',
        metavar='CH',
        default=240,
        type=int,
        help='Camera image height in pixels (default: 240). Lower = less GPU load.')
    argparser.add_argument(
        '--camera-fov',
        metavar='CFOV',
        default=90.0,
        type=float,
        help='Camera field of view in degrees (default: 90)')
    argparser.add_argument(
        '--camera-sensor-tick',
        metavar='CT',
        default=0.2,
        type=float,
        help='Camera sensor tick in seconds (default: 0.2 = 5 Hz). Higher = less GPU load.')
    argparser.add_argument(
        '--camera-save-every',
        metavar='CSE',
        default=20,
        type=int,
        help='If saving images, save every Nth frame (default: 20).')
    argparser.add_argument(
        '-v', '--verbose',
        action='store_true',
        help='Enable verbose logging')
    
    args = argparser.parse_args()
    
    # Setup logging
    if args.quiet:
        log_level = logging.WARNING
    else:
        log_level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(
        format='%(asctime)s - %(levelname)s - %(message)s',
        level=log_level)
    
    # Run simulation
    simulation = PlatoonSimulation(args)
    simulation.run()


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print('\nCancelled by user. Bye!')
    except Exception as e:
        logging.error(f"Error: {e}", exc_info=True)
        sys.exit(1)

