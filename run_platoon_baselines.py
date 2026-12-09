#!/usr/bin/env python
"""
Baseline platooning demo with rule-based and MPC-style followers.

- Spawns 1 leader + 3 followers on the current map (or optional --map).
- Followers can run either:
    * rule_based: simple time-headway gap + speed matching
    * mpc: tiny MPC-like controller (preview gap + acceleration limits)
- Basic lane-change helper: if following gap collapses and an adjacent driving
  lane exists, the follower will bias steering to the adjacent lane center.

Usage examples (from project/):
  py -3.7 run_platoon_baselines.py --duration 60 --strategy rule_based
  py -3.7 run_platoon_baselines.py --duration 60 --strategy mpc --no-rendering
  py -3.7 run_platoon_baselines.py --map Town04 --strategy mpc
"""

import argparse
import glob
import math
import os
import random
import sys
import time


# ---------------------------------------------------------------------------
# Helpers to add CARLA to path
# ---------------------------------------------------------------------------
def add_carla_to_path():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    parent_dir = os.path.dirname(script_dir)  # one level up from project/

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
    eggs = glob.glob(egg_pattern)
    if eggs:
        sys.path.insert(0, eggs[0])

    carla_src = os.path.join(parent_dir, "PythonAPI", "carla")
    if os.path.exists(carla_src):
        sys.path.append(carla_src)


add_carla_to_path()

try:
    import carla
    from agents.tools.misc import get_speed
except ImportError as e:
    print(f"ERROR: Could not import CARLA Python API ({e})", file=sys.stderr)
    sys.exit(1)


# ---------------------------------------------------------------------------
# Controllers
# ---------------------------------------------------------------------------
def clamp(val, lo, hi):
    return max(lo, min(hi, val))


def distance(a, b):
    return math.sqrt(
        (a.x - b.x) ** 2 + (a.y - b.y) ** 2 + (a.z - b.z) ** 2
    )


class LeaderController:
    def __init__(self, vehicle, target_speed_kmh=60.0):
        self.vehicle = vehicle
        self.target_speed = target_speed_kmh
        self.control = carla.VehicleControl()
        self.vehicle.set_autopilot(False)

    def update(self):
        spd = get_speed(self.vehicle)
        if spd < self.target_speed:
            self.control.throttle = 0.6
            self.control.brake = 0.0
        elif spd > self.target_speed + 2:
            self.control.throttle = 0.0
            self.control.brake = 0.3
        else:
            self.control.throttle = 0.35
            self.control.brake = 0.0

        # simple lane keeping using next waypoint
        waypoint = self.vehicle.get_world().get_map().get_waypoint(
            self.vehicle.get_location()
        )
        self.control.steer = self._steer_to_waypoint(waypoint)
        self.control.hand_brake = False
        self.control.manual_gear_shift = False
        self.vehicle.apply_control(self.control)

    def _steer_to_waypoint(self, waypoint, lookahead=5.0):
        if not waypoint:
            return 0.0
        nxt = waypoint.next(lookahead)
        if not nxt:
            return 0.0
        target = nxt[0].transform.location
        tf = self.vehicle.get_transform()
        dx = target.x - tf.location.x
        dy = target.y - tf.location.y
        target_yaw = math.degrees(math.atan2(dy, dx))
        angle = target_yaw - tf.rotation.yaw
        while angle > 180:
            angle -= 360
        while angle < -180:
            angle += 360
        return clamp(angle / 30.0, -1.0, 1.0)


class FollowerBase:
    def __init__(self, vehicle, lead_ref, world_map, cfg):
        self.vehicle = vehicle
        self.lead_ref = lead_ref
        self.map = world_map
        self.cfg = cfg
        self.control = carla.VehicleControl()
        self.vehicle.set_autopilot(False)
        self.lane_change_bias = 0.0  # -1 left, +1 right

    def _lane_change_if_needed(self, gap_m):
        """Bias steering to adjacent lane if gap collapses and lane exists."""
        if gap_m > self.cfg["lane_change_gap_trigger"]:
            self.lane_change_bias = 0.0
            return
        wp = self.map.get_waypoint(self.vehicle.get_location())
        if not wp:
            return
        # Prefer left, then right
        candidates = []
        left = wp.get_left_lane() if hasattr(wp, "get_left_lane") else None
        right = wp.get_right_lane() if hasattr(wp, "get_right_lane") else None
        for side, lane in [(-1.0, left), (1.0, right)]:
            if lane and lane.lane_type == carla.LaneType.Driving:
                candidates.append((side, lane))
        if candidates:
            # pick first available
            self.lane_change_bias = candidates[0][0]

    def _steer_to_path(self, lookahead=8.0):
        wp = self.map.get_waypoint(self.vehicle.get_location())
        if not wp:
            return 0.0
        # If lane-change bias set, nudge toward adjacent lane center
        if self.lane_change_bias != 0.0:
            adj = (
                wp.get_left_lane()
                if self.lane_change_bias < 0
                else wp.get_right_lane()
            )
            if adj:
                wp = adj
        nxt = wp.next(lookahead)
        if not nxt:
            return 0.0
        target = nxt[0].transform.location
        tf = self.vehicle.get_transform()
        dx = target.x - tf.location.x
        dy = target.y - tf.location.y
        target_yaw = math.degrees(math.atan2(dy, dx))
        angle = target_yaw - tf.rotation.yaw
        while angle > 180:
            angle -= 360
        while angle < -180:
            angle += 360
        return clamp(angle / 25.0, -1.0, 1.0)


class RuleBasedFollower(FollowerBase):
    def update(self):
        lead_loc = self.lead_ref.get_location()
        my_loc = self.vehicle.get_location()
        gap = distance(lead_loc, my_loc)

        lead_speed = self.lead_ref.get_speed() / 3.6  # m/s
        my_speed = get_speed(self.vehicle) / 3.6

        desired = max(self.cfg["min_gap_m"], lead_speed * self.cfg["time_headway_s"])
        error = gap - desired

        if error < -2.0:  # too close
            self.control.throttle = 0.0
            self.control.brake = clamp(abs(error) / 10.0, 0.0, 0.8)
        elif error > 4.0:  # too far
            self.control.throttle = clamp(0.4 + error / 15.0, 0.0, 0.9)
            self.control.brake = 0.0
        else:
            speed_err = (lead_speed - my_speed) * 3.6  # back to km/h diff
            if speed_err > 1.5:
                self.control.throttle = clamp(0.3 + speed_err / 20.0, 0.0, 0.8)
                self.control.brake = 0.0
            elif speed_err < -1.5:
                self.control.throttle = 0.0
                self.control.brake = clamp(abs(speed_err) / 15.0, 0.0, 0.5)
            else:
                self.control.throttle = 0.35
                self.control.brake = 0.0

        self._lane_change_if_needed(gap)
        self.control.steer = self._steer_to_path()
        self.control.hand_brake = False
        self.control.manual_gear_shift = False
        self.vehicle.apply_control(self.control)


class MPCFollower(FollowerBase):
    """
    Lightweight MPC-like controller:
      - Predicts gap over a short horizon assuming constant accel
      - Chooses accel to drive gap toward desired headway
      - Enforces accel/brake/steer bounds
    """

    def update(self):
        lead_speed = self.lead_ref.get_speed() / 3.6
        my_speed = get_speed(self.vehicle) / 3.6
        gap = distance(self.lead_ref.get_location(), self.vehicle.get_location())

        desired = max(self.cfg["min_gap_m"], lead_speed * self.cfg["time_headway_s"])
        gap_error = gap - desired

        # simple horizon prediction
        horizon = self.cfg["mpc_horizon_s"]
        # target acceleration to close/open gap smoothly
        desired_rel_speed = clamp(gap_error / horizon, -5.0, 5.0)
        rel_speed = lead_speed - my_speed
        rel_speed_error = desired_rel_speed - rel_speed

        desired_acc = clamp(
            self.cfg["k_gap"] * gap_error + self.cfg["k_rel"] * rel_speed_error,
            -self.cfg["max_decel"],
            self.cfg["max_accel"],
        )

        if desired_acc >= 0:
            self.control.throttle = clamp(desired_acc / self.cfg["max_accel"], 0.0, 1.0)
            self.control.brake = 0.0
        else:
            self.control.throttle = 0.0
            self.control.brake = clamp(abs(desired_acc) / self.cfg["max_decel"], 0.0, 1.0)

        self._lane_change_if_needed(gap)
        self.control.steer = self._steer_to_path()
        self.control.hand_brake = False
        self.control.manual_gear_shift = False
        self.vehicle.apply_control(self.control)


# ---------------------------------------------------------------------------
# Simulation orchestration
# ---------------------------------------------------------------------------
class BaselinePlatoon:
    def __init__(self, args):
        self.args = args
        self.client = carla.Client(args.host, args.port)
        self.client.set_timeout(10.0)
        self.world = None
        self.map = None
        self.vehicles = []
        self.controllers = []
        self.config = {
            "time_headway_s": 1.5,
            "min_gap_m": 15.0,
            "lane_change_gap_trigger": 10.0,
            "k_gap": 0.25,
            "k_rel": 0.4,
            "max_accel": 3.0,
            "max_decel": 4.0,
            "mpc_horizon_s": 1.5,
        }

    def connect(self):
        self.world = self.client.get_world()
        if self.args.map:
            short_name = self.args.map.replace("/Game/Carla/Maps/", "")
            if short_name.endswith("_Opt"):
                short_name = short_name.replace("_Opt", "")
            print(f"Loading map: {short_name}")
            self.world = self.client.load_world(short_name)
        self.map = self.world.get_map()

    def setup_world(self):
        settings = self.world.get_settings()
        settings.synchronous_mode = True
        settings.fixed_delta_seconds = 1.0 / 20.0
        settings.no_rendering_mode = self.args.no_rendering
        self.world.apply_settings(settings)
        # Give the simulator a few ticks to settle after changing settings.
        for _ in range(5):
            self.world.tick()

    def _find_spawn_points(self, count):
        sps = self.map.get_spawn_points()
        if len(sps) < count:
            raise RuntimeError(f"Not enough spawn points ({len(sps)}) for {count} vehicles")

        # Sort by road id / lane id to try to keep a straight stretch.
        sps_sorted = sorted(
            sps,
            key=lambda t: (
                self.map.get_waypoint(t.location).road_id if self.map.get_waypoint(t.location) else 0,
                self.map.get_waypoint(t.location).lane_id if self.map.get_waypoint(t.location) else 0,
                t.location.x,
                t.location.y,
            ),
        )

        # Try to build a chain with ~25 m spacing along the same lane.
        for base in sps_sorted:
            wp = self.map.get_waypoint(base.location)
            if not wp:
                continue
            chain = [base]
            current = wp
            for _ in range(1, count):
                nxt = current.next(25.0)
                if not nxt:
                    break
                current = nxt[0]
                chain.append(carla.Transform(current.transform.location, current.transform.rotation))
            if len(chain) >= count:
                return chain[:count]

        # Fallback: first N spawn points
        return sps_sorted[:count]

    def spawn_vehicles(self):
        bp_lib = self.world.get_blueprint_library()
        vehicle_bps = [bp for bp in bp_lib.filter("vehicle.*") if int(bp.get_attribute("number_of_wheels")) == 4]
        spawn_points = self._find_spawn_points(4)

        # leader
        leader_bp = vehicle_bps[0]
        leader_bp.set_attribute("role_name", "leader")
        if leader_bp.has_attribute("color"):
            leader_bp.set_attribute("color", "255,0,0")
        leader = self.world.try_spawn_actor(leader_bp, spawn_points[0])
        if leader is None:
            raise RuntimeError("Failed to spawn leader (spawn point blocked)")
        self.vehicles.append(leader)
        self.controllers.append(LeaderController(leader, target_speed_kmh=60.0))

        # followers
        for i in range(1, 4):
            bp = vehicle_bps[i % len(vehicle_bps)]
            bp.set_attribute("role_name", f"follower_{i}")
            if bp.has_attribute("color"):
                bp.set_attribute("color", "0,255,0")
            veh = self.world.try_spawn_actor(bp, spawn_points[i])
            if veh is None:
                raise RuntimeError(f"Failed to spawn follower {i} (spawn point blocked)")
            self.vehicles.append(veh)
            lead_ref = self.vehicles[i - 1]  # follow the immediate predecessor
            if self.args.strategy == "mpc":
                ctrl = MPCFollower(veh, lead_ref, self.map, self.config)
            else:
                ctrl = RuleBasedFollower(veh, lead_ref, self.map, self.config)
            self.controllers.append(ctrl)
        # Let physics settle before control loop
        for _ in range(5):
            self.world.tick()

    def tick(self, frame):
        # update all controllers
        for ctrl in self.controllers:
            ctrl.update()
        self.world.tick()
        if frame % 20 == 0:
            spds = [f"{get_speed(v):.1f}" for v in self.vehicles]
            print(f"[t={frame/20:.1f}s] speeds km/h: {spds}")

    def cleanup(self):
        actors = [v for v in self.vehicles if v.is_alive]
        if actors:
            self.client.apply_batch([carla.command.DestroyActor(a.id) for a in actors])
        if self.world:
            settings = self.world.get_settings()
            settings.synchronous_mode = False
            settings.no_rendering_mode = False
            settings.fixed_delta_seconds = None
            self.world.apply_settings(settings)


def main():
    parser = argparse.ArgumentParser(description="Baseline platoon (rule-based / MPC)")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("-p", "--port", type=int, default=2000)
    parser.add_argument("--map", help="Map name (optional). If omitted, keep current map.")
    parser.add_argument("--strategy", choices=["rule_based", "mpc"], default="rule_based")
    parser.add_argument("--duration", type=float, default=60.0, help="Duration in seconds (0=run forever)")
    parser.add_argument("--no-rendering", action="store_true", help="Disable rendering")
    parser.add_argument("--seed", type=int, help="Random seed")
    args = parser.parse_args()

    if args.seed:
        random.seed(args.seed)

    sim = BaselinePlatoon(args)
    try:
        sim.connect()
        sim.setup_world()
        sim.spawn_vehicles()

        start = time.time()
        frame = 0
        while True:
            sim.tick(frame)
            frame += 1
            if args.duration > 0 and (time.time() - start) >= args.duration:
                break
    except KeyboardInterrupt:
        print("Interrupted by user.")
    finally:
        sim.cleanup()


if __name__ == "__main__":
    sys.exit(main())

