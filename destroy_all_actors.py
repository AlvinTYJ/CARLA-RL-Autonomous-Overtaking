#!/usr/bin/env python
"""
Destroy all non-spectator actors in the current CARLA world.

Usage:
  python destroy_all_actors.py           # default localhost:2000, keeps spectator
  python destroy_all_actors.py --kill-spectator
  python destroy_all_actors.py --host 192.168.0.10 --port 2000
"""

import argparse
import glob
import os
import sys


def add_carla_to_path():
    """Try to add the CARLA egg or source to sys.path."""
    script_dir = os.path.dirname(os.path.abspath(__file__))
    parent_dir = os.path.dirname(script_dir)  # one level up from project/

    dist_pattern = os.path.join(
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
    eggs = glob.glob(dist_pattern)
    if eggs:
        sys.path.insert(0, eggs[0])

    # Fallback: add the PythonAPI/carla source directory
    carla_src = os.path.join(parent_dir, "PythonAPI", "carla")
    if os.path.exists(carla_src):
        sys.path.append(carla_src)


def main():
    parser = argparse.ArgumentParser(
        description="Destroy all actors in the current CARLA world."
    )
    parser.add_argument("--host", default="127.0.0.1", help="CARLA host (default: 127.0.0.1)")
    parser.add_argument("-p", "--port", default=2000, type=int, help="CARLA port (default: 2000)")
    parser.add_argument(
        "--kill-spectator",
        action="store_true",
        help="Also destroy the spectator (default: keep spectator)",
    )
    args = parser.parse_args()

    add_carla_to_path()

    try:
        import carla
    except ImportError as e:
        print(f"Could not import CARLA Python API: {e}", file=sys.stderr)
        sys.exit(1)

    client = carla.Client(args.host, args.port)
    client.set_timeout(10.0)

    world = client.get_world()
    actors = world.get_actors()

    victim_ids = []
    for actor in actors:
        if actor.type_id == "spectator" and not args.kill_spectator:
            continue
        victim_ids.append(actor.id)

    if not victim_ids:
        print("No actors to destroy (spectator kept).")
        return 0

    # Destroy in small chunks to avoid overwhelming the server and reduce fatal errors
    chunk_size = 50
    succeeded = 0
    failed_msgs = []

    for i in range(0, len(victim_ids), chunk_size):
        chunk = victim_ids[i : i + chunk_size]
        batch = [carla.command.DestroyActor(x) for x in chunk]
        try:
            results = client.apply_batch_sync(batch, True)
        except Exception as e:
            failed_msgs.append(f"Chunk {i//chunk_size}: {e}")
            continue

        for r in results:
            if r.error:
                failed_msgs.append(r.error)
            else:
                succeeded += 1

    print(f"Destroyed {succeeded} actors out of {len(victim_ids)}.")
    if failed_msgs:
        print(f"{len(failed_msgs)} failed to destroy:")
        for msg in failed_msgs:
            print(f"  - {msg}")

    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\nCancelled by user.")
        sys.exit(0)

