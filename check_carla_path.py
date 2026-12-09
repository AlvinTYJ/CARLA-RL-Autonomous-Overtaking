#!/usr/bin/env python
"""
Diagnostic script to check CARLA Python API path setup
Run this to diagnose import issues
"""

import os
import sys
import glob

print("=" * 60)
print("CARLA Python API Path Diagnostic")
print("=" * 60)

script_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(script_dir)

print(f"\nScript directory: {script_dir}")
print(f"Parent directory: {parent_dir}")
print(f"Python version: {sys.version_info.major}.{sys.version_info.minor}")
print(f"Platform: {'win-amd64' if os.name == 'nt' else 'linux-x86_64'}")

# Check PythonAPI directory
pythonapi_path = os.path.join(parent_dir, 'PythonAPI')
print(f"\nPythonAPI path: {pythonapi_path}")
print(f"PythonAPI exists: {os.path.exists(pythonapi_path)}")

# Check carla directory
carla_path = os.path.join(parent_dir, 'PythonAPI', 'carla')
print(f"\nCarla path: {carla_path}")
print(f"Carla exists: {os.path.exists(carla_path)}")

# Check for egg files
egg_pattern = os.path.join(parent_dir, 'PythonAPI', 'carla', 'dist', 
                           'carla-*%d.%d-%s.egg' % (
                               sys.version_info.major,
                               sys.version_info.minor,
                               'win-amd64' if os.name == 'nt' else 'linux-x86_64'))
print(f"\nEgg pattern: {egg_pattern}")
egg_files = glob.glob(egg_pattern)
print(f"Egg files found: {len(egg_files)}")
for egg in egg_files:
    print(f"  - {egg}")

# Check dist directory
dist_path = os.path.join(parent_dir, 'PythonAPI', 'carla', 'dist')
print(f"\nDist directory: {dist_path}")
print(f"Dist exists: {os.path.exists(dist_path)}")
if os.path.exists(dist_path):
    print("Files in dist:")
    try:
        files = os.listdir(dist_path)
        for f in files[:10]:  # Show first 10
            print(f"  - {f}")
        if len(files) > 10:
            print(f"  ... and {len(files) - 10} more")
    except Exception as e:
        print(f"  Error listing: {e}")

# Try to add paths and import
print("\n" + "=" * 60)
print("Attempting to import CARLA...")
print("=" * 60)

# Try egg file first (current Python version)
if egg_files:
    egg_path = egg_files[0]
    print(f"\nAdding egg file to path: {egg_path}")
    sys.path.insert(0, egg_path)
    try:
        import carla
        print("✅ Successfully imported carla from egg file!")
        print(f"   CARLA version: {carla.__version__ if hasattr(carla, '__version__') else 'unknown'}")
        print(f"   Has Client: {hasattr(carla, 'Client')}")
        if hasattr(carla, 'Client'):
            print("✅ carla.Client is available")
        else:
            print("❌ carla.Client is NOT available")
    except ImportError as e:
        print(f"❌ Failed to import from egg: {e}")

# Try Python 3.7 egg file if current version didn't work
if not egg_files:
    print(f"\n⚠️  No egg file found for Python {sys.version_info.major}.{sys.version_info.minor}")
    print("   Trying Python 3.7 egg file (common CARLA version)...")
    egg_pattern_37 = os.path.join(parent_dir, 'PythonAPI', 'carla', 'dist', 
                                 'carla-*3.7-%s.egg' % (
                                     'win-amd64' if os.name == 'nt' else 'linux-x86_64'))
    egg_files_37 = glob.glob(egg_pattern_37)
    if egg_files_37:
        egg_path_37 = egg_files_37[0]
        print(f"   Found Python 3.7 egg: {os.path.basename(egg_path_37)}")
        print(f"\n⚠️  VERSION MISMATCH DETECTED!")
        print(f"   Your Python: {sys.version_info.major}.{sys.version_info.minor}")
        print(f"   CARLA built for: Python 3.7")
        print(f"\n   SOLUTION: Use Python 3.7 to run the script:")
        print(f"   - Install Python 3.7")
        print(f"   - Run: python3.7 run_platoon.py")
        print(f"   - OR on Windows: py -3.7 run_platoon.py")
    else:
        print("   ❌ No Python 3.7 egg file found either")

# Try carla directory
if os.path.exists(carla_path):
    print(f"\nAdding carla directory to path: {carla_path}")
    sys.path.insert(0, carla_path)
    try:
        import carla
        print("✅ Successfully imported carla from directory!")
        print(f"   Has Client: {hasattr(carla, 'Client')}")
        if hasattr(carla, 'Client'):
            print("✅ carla.Client is available")
        else:
            print("❌ carla.Client is NOT available")
    except ImportError as e:
        print(f"❌ Failed to import from directory: {e}")

print("\n" + "=" * 60)
print("Current sys.path entries related to CARLA:")
print("=" * 60)
for i, path in enumerate(sys.path):
    if 'carla' in path.lower() or 'pythonapi' in path.lower():
        print(f"{i}: {path}")

print("\n" + "=" * 60)
print("Diagnostic complete")
print("=" * 60)

