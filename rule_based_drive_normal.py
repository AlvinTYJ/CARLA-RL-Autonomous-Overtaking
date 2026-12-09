#!/usr/bin/env python
"""
Rule-based CARLA driving (no RL).

Spawns a vehicle at `--spawn-index`, then uses CARLA's built-in `BehaviorAgent`
with `behavior=normal` to navigate to `--goal-index`.

Example:
  py -3.7 rule_based_drive_normal.py --spawn-index 39 --goal-index 40 --sync --max-steps 3000
"""

import argparse
import glob
import os
import sys
from typing import Optional


def _add_carla_to_path() -> None:
    """Make `import carla` + `from agents...` work (Windows-friendly)."""
    script_dir = os.path.dirname(os.path.abspath(__file__))
    parent_dir = os.path.dirname(script_dir)

    # Add CARLA egg (matches style used in your RL envs).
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

    # Add PythonAPI modules.
    try:
        carla_path = os.path.join(parent_dir, "PythonAPI", "carla")
        if os.path.exists(carla_path):
            sys.path.insert(0, carla_path)
    except Exception:
        pass

    # Make sure `agents.*` is importable.
    try:
        python_api_path = os.path.join(parent_dir, "PythonAPI")
        carla_agents_path = os.path.join(python_api_path, "carla")
        if os.path.exists(carla_agents_path):
            sys.path.append(carla_agents_path)
    except Exception:
        pass


_add_carla_to_path()

import carla  # noqa: E402

try:
    from agents.navigation.behavior_agent import BehaviorAgent  # type: ignore  # noqa: E402
except Exception as e:
    raise RuntimeError(
        "Failed to import CARLA BehaviorAgent. Check your CARLA PythonAPI setup."
    ) from e


def _spawn_vehicle(
    world: "carla.World",
    blueprint_filter: str,
    spawn_index: int,
) -> "carla.Vehicle":
    blueprint_library = world.get_blueprint_library()
    candidates = blueprint_library.filter(blueprint_filter)
    if not candidates:
        raise RuntimeError(f"No blueprints found for filter: {blueprint_filter}")
    blueprint = candidates[0]
    if blueprint.has_attribute("role_name"):
        blueprint.set_attribute("role_name", "hero")

    spawn_points = world.get_map().get_spawn_points()
    if not spawn_points:
        raise RuntimeError("Map has no spawn points")

    start_tf = spawn_points[spawn_index % len(spawn_points)]
    start_tf.location.z += 0.5

    vehicle = world.try_spawn_actor(blueprint, start_tf)
    if vehicle is None:
        raise RuntimeError("Failed to spawn vehicle (try another spawn-index).")
    vehicle.set_autopilot(False)
    return vehicle


def main() -> None:
    p = argparse.ArgumentParser(description="Rule-based CARLA normal driving (BehaviorAgent)")
    p.add_argument("--host", type=str, default="127.0.0.1")
    p.add_argument("--port", type=int, default=2000)
    p.add_argument("--spawn-index", type=int, default=39)
    p.add_argument("--goal-index", type=int, default=40)
    p.add_argument("--blueprint-filter", type=str, default="vehicle.tesla.model3")
    p.add_argument("--behavior", type=str, default="normal", choices=["normal", "cautious", "aggressive"])
    p.add_argument("--target-speed", type=float, default=20.0, help="Used for BasicAgent-style speed limits (km/h)")
    p.add_argument(
        "--max-steps",
        type=int,
        default=0,
        help="Max control steps; <=0 means no step limit (run until reached or Ctrl+C).",
    )
    p.add_argument("--sync", action="store_true", help="Run in CARLA synchronous mode (fixed dt).")
    p.add_argument("--fixed-delta-seconds", type=float, default=0.05)
    p.add_argument("--print-every", type=int, default=50)
    args = p.parse_args()

    client = carla.Client(args.host, args.port)
    client.set_timeout(10.0)
    world = client.get_world()

    old_settings: Optional["carla.WorldSettings"] = None
    try:
        if args.sync:
            old_settings = world.get_settings()
            settings = old_settings
            settings.synchronous_mode = True
            settings.fixed_delta_seconds = float(args.fixed_delta_seconds)
            world.apply_settings(settings)

        vehicle = _spawn_vehicle(world, args.blueprint_filter, args.spawn_index)

        # Choose goal from spawn points (similar to your leader env indexing).
        spawn_points = world.get_map().get_spawn_points()
        goal_tf = spawn_points[args.goal_index % len(spawn_points)]
        goal_location = goal_tf.location
        print(
            f"[GOAL] goal_index={args.goal_index} "
            f"x={goal_location.x:.2f} y={goal_location.y:.2f} z={goal_location.z:.2f}"
        )

        agent = BehaviorAgent(vehicle, behavior=args.behavior)
        # BehaviorAgent uses its internal speed logic, but we keep this for consistency.
        try:
            agent.set_target_speed(float(args.target_speed))
        except Exception:
            pass
        # User requested to ignore traffic lights.
        try:
            agent.ignore_traffic_lights(True)
        except Exception:
            pass
        agent.set_destination(goal_location)

        if args.sync:
            world.tick()
        else:
            world.wait_for_tick()

        reached_destination = False
        step = 0
        # No step/time limit when max_steps <= 0.
        while int(args.max_steps) <= 0 or step < int(args.max_steps):
            control = agent.run_step()
            control.manual_gear_shift = False
            vehicle.apply_control(control)

            if args.sync:
                world.tick()
            else:
                world.wait_for_tick()

            if step % int(args.print_every) == 0:
                loc = vehicle.get_location()
                print(f"step={step:05d} x={loc.x:.1f} y={loc.y:.1f}")

            if agent.done():
                reached_destination = True
                loc = vehicle.get_location()
                print(
                    f"[STATUS] REACHED_DESTINATION "
                    f"goal_index={args.goal_index} step={step} "
                    f"location=({loc.x:.2f}, {loc.y:.2f}, {loc.z:.2f})"
                )
                break

            step += 1

        if not reached_destination:
            loc = vehicle.get_location()
            print(
                f"[STATUS] NOT_REACHED "
                f"goal_index={args.goal_index} max_steps={args.max_steps} "
                f"last_location=({loc.x:.2f}, {loc.y:.2f}, {loc.z:.2f})"
            )

    finally:
        try:
            if "vehicle" in locals() and vehicle is not None:
                vehicle.destroy()
        except Exception:
            pass

        if args.sync and old_settings is not None:
            try:
                settings = world.get_settings()
                settings.synchronous_mode = False
                settings.fixed_delta_seconds = None
                world.apply_settings(settings)
            except Exception:
                pass


if __name__ == "__main__":
    main()

