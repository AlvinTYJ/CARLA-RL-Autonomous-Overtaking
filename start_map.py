#!/usr/bin/env python
"""
Simple script to start CARLA and load a specific map
Usage: python start_map.py [MAP_NAME]
Example: python start_map.py Town04
"""

import os
import sys
import glob
import time
import argparse

# Add CARLA Python API to path
script_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(script_dir)

# Try to find CARLA egg file
egg_pattern = os.path.join(parent_dir, 'PythonAPI', 'carla', 'dist', 
                           'carla-*%d.%d-%s.egg' % (
                               sys.version_info.major,
                               sys.version_info.minor,
                               'win-amd64' if os.name == 'nt' else 'linux-x86_64'))
egg_files = glob.glob(egg_pattern)

# Fallback to Python 3.7
if not egg_files:
    egg_pattern_37 = os.path.join(parent_dir, 'PythonAPI', 'carla', 'dist', 
                                 'carla-*3.7-%s.egg' % (
                                     'win-amd64' if os.name == 'nt' else 'linux-x86_64'))
    egg_files = glob.glob(egg_pattern_37)

if egg_files:
    sys.path.insert(0, egg_files[0])

try:
    import carla
except ImportError:
    print("Error: Could not import CARLA Python API")
    print("Make sure CARLA is installed and you're using Python 3.7")
    sys.exit(1)

def main():
    parser = argparse.ArgumentParser(
        description='Load a specific map in CARLA',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Load Town04 (default)
  python start_map.py
  
  # Load specific map
  python start_map.py Town03
  
  # Connect to different host/port
  python start_map.py Town04 --host localhost --port 2000
        """
    )
    
    parser.add_argument(
        'map',
        nargs='?',
        default='Town04',
        help='Map name to load (default: Town04)'
    )
    parser.add_argument(
        '--host',
        default='localhost',
        help='CARLA server host (default: localhost)'
    )
    parser.add_argument(
        '-p', '--port',
        type=int,
        default=2000,
        help='CARLA server port (default: 2000)'
    )
    parser.add_argument(
        '--wait-time',
        type=int,
        default=60,
        help='Wait time in seconds before loading map (default: 60, increase if crashes occur)'
    )
    parser.add_argument(
        '--pre-wait',
        type=int,
        default=0,
        help='Extra wait time in seconds before connecting to CARLA (helps if server is still starting)'
    )
    parser.add_argument(
        '--minimal-map-layers',
        action='store_true',
        help=('For layered (_Opt) maps, load with MapLayer.NONE (minimal core only). '
              'This can improve performance but may cause issues on some maps/builds.')
    )
    parser.add_argument(
        '--unload-optional-layers',
        action='store_true',
        help=('After loading, attempt to unload optional map layers via unload_map_layer(MapLayer.All). '
              'This is an aggressive optimization and may cause issues on some maps/builds.')
    )
    parser.add_argument(
        '--shorten-traffic-lights',
        action='store_true',
        help=('Shorten all traffic light phases (green=4s, yellow=2s, red=4s). '
              'Useful for quick demos; disable if you see traffic-light related instability.')
    )
    
    args = parser.parse_args()
    
    # Handle map name formats
    map_name = args.map
    if map_name.startswith('/Game/Carla/Maps/'):
        map_name = map_name.replace('/Game/Carla/Maps/', '')
    elif map_name.endswith('_Opt'):
        map_name = map_name.replace('_Opt', '')
    
    # Optional extra wait before connecting (useful if CARLA was just launched)
    if args.pre_wait > 0:
        pre_wait = args.pre_wait
        print(f"Waiting {pre_wait} seconds before connecting to CARLA server for extra stability...")
        for i in range(pre_wait, 0, -1):
            print(f"   Pre-wait: {i}...", end='\r')
            time.sleep(1)
        print("   Connecting now...       ")

    print(f"Connecting to CARLA server at {args.host}:{args.port}...")
    
    try:
        client = carla.Client(args.host, args.port)
        client.set_timeout(20.0)
        
        # Get current world
        world = client.get_world()
        current_map = world.get_map().name
        print(f"Connected! Current map: {current_map}")
        
        # Load the requested map if different
        # Check if map is already loaded (handle different formats)
        current_short = current_map.replace('/Game/Carla/Maps/', '').replace('Carla/Maps/', '')
        map_short = map_name.replace('/Game/Carla/Maps/', '')
        
        if current_short.startswith(map_short) or map_short.startswith(current_short.split('_')[0]):
            print(f"Map {map_name} is already loaded!")
        else:
            print(f"\nLoading map: {map_name}")
            print("⚠️  WARNING: Switching maps can cause shader compilation.")
            print("   This may take 10-30 seconds, especially when switching from large maps...")
            print("   If CARLA crashes, try restarting CARLA before loading a new map.\n")
            
            # Increase timeout for map loading (large maps can take a long time)
            client.set_timeout(60.0)
            
            # Wait before loading to ensure stability (longer wait helps avoid crashes)
            wait_time = args.wait_time
            print(f"Waiting {wait_time} seconds for stability...")
            print("   (Increase with --wait-time if crashes occur)")
            for i in range(wait_time, 0, -1):
                print(f"   {i}...", end='\r')
                time.sleep(1)
            print("   Loading now...     ")
            
            # Try layered maps first (_Opt) and request only the minimal base layout.
            # For layered maps we pass map_layers=carla.MapLayer.None so only the
            # non-toggleable core (roads/sidewalks/traffic signs/lights) is loaded.
            map_variants = [
                (f"{map_name}_Opt", True),  # Optimized layered (preferred)
                (map_name, False),  # Non-optimized / non-layered
                (f"/Game/Carla/Maps/{map_name}_Opt", True),  # Full path optimized
                (f"/Game/Carla/Maps/{map_name}", False),  # Full path non-optimized
            ]
            
            loaded = False
            for variant, is_layered in map_variants:
                try:
                    print(f"   Trying: {variant} (layered={is_layered})...")
                    if is_layered and args.minimal_map_layers:
                        world = client.load_world(variant, map_layers=carla.MapLayer.NONE)
                    else:
                        world = client.load_world(variant)
                    # Wait a moment for map to fully load
                    time.sleep(2)
                    # Verify it loaded
                    new_map = world.get_map().name
                    print(f"✅ Map loaded successfully!")
                    print(f"   Current map: {new_map}")
                    loaded = True
                    break
                except RuntimeError as e:
                    if "time-out" in str(e).lower():
                        print(f"   Timeout, trying next format...")
                        continue
                    elif (variant, is_layered) == map_variants[-1]:
                        # Last variant failed
                        raise
                    else:
                        continue
            
            if not loaded:
                print(f"❌ Failed to load map {map_name}")
                print("\nAvailable maps:")
                try:
                    maps = client.get_available_maps()
                    for m in sorted(maps):
                        # Show short name
                        short_name = m.replace('/Game/Carla/Maps/', '').replace('Carla/Maps/', '')
                        marker = " ← current" if m == current_map else ""
                        print(f"   - {short_name}{marker}")
                except:
                    pass
                return 1
        
        # Optional layer unload: opt-in only (can destabilize some builds/maps)
        if args.unload_optional_layers:
            try:
                world.unload_map_layer(carla.MapLayer.All)
                print("Optional map layers unloaded (MapLayer.All).")
            except Exception as e:
                print(f"Could not unload map layers (map may be non-layered): {e}")

        # Traffic light tweaks: opt-in only (avoid touching traffic system by default)
        if args.shorten_traffic_lights:
            try:
                tls = world.get_actors().filter('traffic.traffic_light')
                for tl in tls:
                    tl.set_green_time(4.0)
                    tl.set_yellow_time(2.0)
                    tl.set_red_time(4.0)
                print(f"Adjusted traffic lights: green=4s, yellow=2s, red=4s on {len(tls)} signals.")
            except Exception as e:
                print(f"Could not adjust traffic lights: {e}")
        
        print(f"\n{'='*60}")
        print(f"CARLA is running with map: {map_name}")
        print(f"{'='*60}")
        print("\nYou can now:")
        print("  - Use manual_control.py to drive")
        print("  - Run other CARLA scripts")
        print("  - Use the CARLA viewer")
        print("\nPress Ctrl+C to exit this script (CARLA will keep running)")
        
        # Keep script running
        try:
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            print("\n\nExiting...")
            return 0
            
    except RuntimeError as e:
        print(f"❌ Error: Could not connect to CARLA server: {e}")
        print(f"\nMake sure CARLA server is running at {args.host}:{args.port}")
        print("\nTo start CARLA:")
        print("  cd <CARLA_ROOT>\\WindowsNoEditor")
        print("  CarlaUE4.exe -dx11 -quality-level=Low")
        return 1
    except Exception as e:
        print(f"❌ Error: {e}")
        return 1

if __name__ == '__main__':
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\n\nCancelled by user")
        sys.exit(0)

