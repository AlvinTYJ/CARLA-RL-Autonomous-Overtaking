#!/usr/bin/env python
"""
Load map without rendering (avoids shader compilation issues)
Usage: python start_map_no_render.py [MAP_NAME]
"""

import os
import sys
import glob
import time
import argparse
import subprocess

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

def start_carla_no_render(port=2000):
    """Start CARLA without rendering to avoid shader issues"""
    exe_path = os.path.join(parent_dir, 'CarlaUE4.exe')
    if not os.path.exists(exe_path):
        print(f"Error: Could not find {exe_path}")
        return None
    
    print("Starting CARLA without rendering (no shader compilation)...")
    cmd = [
        exe_path,
        '-RenderOffScreen',
        '-quality-level=Low',
        f'-carla-rpc-port={port}',
        '-benchmark',
        '-fps=10'
    ]
    
    try:
        process = subprocess.Popen(
            cmd,
            cwd=parent_dir,
            creationflags=subprocess.CREATE_NEW_CONSOLE if os.name == 'nt' else 0
        )
        return process
    except Exception as e:
        print(f"Error starting CARLA: {e}")
        return None

def main():
    parser = argparse.ArgumentParser(
        description='Start CARLA without rendering and load a map (avoids shader issues)',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Start CARLA without rendering and load Town03
  python start_map_no_render.py Town03
  
  # Start CARLA server only (don't load map)
  python start_map_no_render.py --start-only
        """
    )
    
    parser.add_argument(
        'map',
        nargs='?',
        default=None,
        help='Map name to load (optional)'
    )
    parser.add_argument(
        '--start-only',
        action='store_true',
        help='Only start CARLA, don\'t load a map'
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
        '--wait',
        type=int,
        default=60,
        help='Wait time in seconds after starting CARLA (default: 60, increase if crashes occur)'
    )
    
    args = parser.parse_args()
    
    # Start CARLA without rendering
    print("="*60)
    print("Starting CARLA WITHOUT RENDERING")
    print("This avoids shader compilation issues!")
    print("="*60)
    
    process = start_carla_no_render(args.port)
    if not process:
        return 1
    
    wait_time = args.wait
    print(f"\nWaiting {wait_time} seconds for CARLA to start...")
    print("   (Increase with --wait if crashes occur or maps are heavy)")
    for i in range(wait_time, 0, -1):
        print(f"   {i}...", end='\r')
        time.sleep(1)
    print("   Connecting now...       ")
    
    if args.start_only:
        print("\n✅ CARLA started without rendering")
        print("   You can now connect and load maps without shader issues")
        print("   Press Ctrl+C to stop CARLA")
        try:
            process.wait()
        except KeyboardInterrupt:
            print("\nStopping CARLA...")
            process.terminate()
        return 0
    
    if not args.map:
        print("\nNo map specified. CARLA is running without rendering.")
        print("Use: python start_map.py Town03 (in another terminal)")
        print("Press Ctrl+C to stop CARLA")
        try:
            process.wait()
        except KeyboardInterrupt:
            print("\nStopping CARLA...")
            process.terminate()
        return 0
    
    # Load the map
    map_name = args.map
    if map_name.startswith('/Game/Carla/Maps/'):
        map_name = map_name.replace('/Game/Carla/Maps/', '')
    elif map_name.endswith('_Opt'):
        map_name = map_name.replace('_Opt', '')
    
    print(f"\nConnecting to CARLA and loading map: {map_name}")
    
    try:
        client = carla.Client(args.host, args.port)
        client.set_timeout(20.0)
        
        world = client.get_world()
        print(f"✅ Connected!")
        
        print(f"Loading map: {map_name}...")
        # Increase timeout for map loading; large maps can take a long time
        client.set_timeout(60.0)
        world = client.load_world(map_name)
        time.sleep(2)
        
        new_map = world.get_map().name
        print(f"✅ Map loaded: {new_map}")
        print(f"\n{'='*60}")
        print(f"CARLA is running WITHOUT RENDERING")
        print(f"Map: {map_name}")
        print(f"{'='*60}")
        print("\nNote: No visual window, but simulation runs normally")
        print("Perfect for headless testing and avoiding shader issues!")
        print("\nPress Ctrl+C to stop CARLA")
        
        try:
            process.wait()
        except KeyboardInterrupt:
            print("\nStopping CARLA...")
            process.terminate()
        
        return 0
        
    except Exception as e:
        print(f"❌ Error: {e}")
        print("\nStopping CARLA...")
        process.terminate()
        return 1

if __name__ == '__main__':
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\n\nCancelled by user")
        sys.exit(0)

