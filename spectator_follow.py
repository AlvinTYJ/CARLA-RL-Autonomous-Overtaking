#!/usr/bin/env python
"""
Teleport spectator camera to follow a vehicle in CARLA.

Usage:
  python spectator_follow.py                  # Follow first vehicle found
  python spectator_follow.py --role leader    # Follow vehicle with role_name 'leader'
  python spectator_follow.py --continuous     # Keep following (update every frame)
"""

import argparse
import glob
import os
import sys
import time

# Add CARLA to path
script_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(script_dir)
egg_pattern = os.path.join(parent_dir, 'PythonAPI', 'carla', 'dist',
                           'carla-*%d.%d-%s.egg' % (
                               sys.version_info.major,
                               sys.version_info.minor,
                               'win-amd64' if os.name == 'nt' else 'linux-x86_64'))
eggs = glob.glob(egg_pattern)
if eggs:
    sys.path.insert(0, eggs[0])

import carla


def main():
    parser = argparse.ArgumentParser(description="Follow a vehicle with spectator camera")
    parser.add_argument('--host', default='127.0.0.1', help='CARLA host')
    parser.add_argument('-p', '--port', default=2000, type=int, help='CARLA port')
    parser.add_argument('--role', default='leader', help='Role name of vehicle to follow (default: leader)')
    parser.add_argument('--height', default=10.0, type=float, help='Camera height above vehicle (default: 10)')
    parser.add_argument('--distance', default=20.0, type=float, help='Camera distance behind vehicle (default: 20)')
    parser.add_argument('--continuous', action='store_true', help='Keep following (press Ctrl+C to stop)')
    args = parser.parse_args()

    client = carla.Client(args.host, args.port)
    client.set_timeout(5.0)
    world = client.get_world()
    spectator = world.get_spectator()

    # Find vehicle to follow
    vehicles = world.get_actors().filter('vehicle.*')
    target = None
    
    for v in vehicles:
        if v.attributes.get('role_name') == args.role:
            target = v
            break
    
    if not target and vehicles:
        target = vehicles[0]  # Fallback to first vehicle
    
    if not target:
        print("No vehicles found!")
        return 1

    print(f"Following vehicle: {target.type_id} (id={target.id}, role={target.attributes.get('role_name', 'unknown')})")

    def update_spectator():
        transform = target.get_transform()
        # Position camera behind and above the vehicle
        import math
        yaw_rad = math.radians(transform.rotation.yaw)
        
        # Calculate position behind vehicle
        spectator_location = carla.Location(
            x=transform.location.x - args.distance * math.cos(yaw_rad),
            y=transform.location.y - args.distance * math.sin(yaw_rad),
            z=transform.location.z + args.height
        )
        
        # Look at vehicle (pitch down)
        spectator_rotation = carla.Rotation(
            pitch=-20.0,
            yaw=transform.rotation.yaw,
            roll=0.0
        )
        
        spectator.set_transform(carla.Transform(spectator_location, spectator_rotation))

    if args.continuous:
        print("Continuously following... Press Ctrl+C to stop.")
        try:
            while True:
                update_spectator()
                time.sleep(0.05)  # 20 Hz update
        except KeyboardInterrupt:
            print("\nStopped following.")
    else:
        update_spectator()
        print("Spectator moved to leader. Run with --continuous to keep following.")

    return 0


if __name__ == '__main__':
    sys.exit(main())

