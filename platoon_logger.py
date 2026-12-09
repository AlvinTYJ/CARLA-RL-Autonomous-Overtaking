"""
Platoon Logger Module
Handles CSV logging of platoon state data.
"""

import csv
import time
import sys
import os

# Add PythonAPI to path for agents module
# From project/ directory, PythonAPI is one level up
script_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(script_dir)  # Go up one level to WindowsNoEditor
python_api_path = os.path.join(parent_dir, 'PythonAPI')
if os.path.exists(python_api_path):
    sys.path.append(python_api_path)

try:
    from agents.tools.misc import get_speed
except ImportError:
    # Fallback: define get_speed locally if import fails
    def get_speed(vehicle):
        """Compute speed of a vehicle in Km/h."""
        import math
        vel = vehicle.get_velocity()
        return 3.6 * math.sqrt(vel.x ** 2 + vel.y ** 2 + vel.z ** 2)


class PlatoonLogger:
    """Logger for platoon simulation data"""
    
    def __init__(self, output_file, config):
        self.output_file = output_file
        self.config = config
        self.start_time = time.time()
        self.collisions = []
        
        # Open CSV file and write header
        self.csv_file = open(output_file, 'w', newline='')
        self.writer = csv.writer(self.csv_file)
        
        # Write header
        self._write_header()
    
    def _write_header(self):
        """Write CSV header"""
        header = [
            'timestamp',
            'frame',
            'sim_time',
            'leader_failure_active',
            'leader_failure_type',
            'leader_throttle',
            'leader_brake',
            'leader_speed_kmh',
            'leader_location_x',
            'leader_location_y',
            'leader_location_z',
        ]
        
        # Add follower columns
        for i in range(self.config.num_vehicles - 1):
            header.extend([
                f'follower_{i}_speed_kmh',
                f'follower_{i}_distance_to_predecessor',
                f'follower_{i}_distance_to_leader',
                f'follower_{i}_location_x',
                f'follower_{i}_location_y',
                f'follower_{i}_location_z',
            ])
        
        # Add collision column
        header.append('collisions')
        
        self.writer.writerow(header)
        self.csv_file.flush()
    
    def log_state(self, frame, leader, followers):
        """Log current state to CSV"""
        current_time = time.time()
        sim_time = current_time - self.start_time
        
        # Leader data
        leader_location = leader.get_location()
        leader_speed = leader.get_speed()
        try:
            leader_control = leader.vehicle.get_control()
            leader_throttle = leader_control.throttle
            leader_brake = leader_control.brake
        except Exception:
            leader_throttle = ''
            leader_brake = ''
        leader_failure_active = getattr(leader, 'failure_active', False)
        leader_failure_type = getattr(leader, 'failure_type', None)
        
        row = [
            current_time,
            frame,
            sim_time,
            leader_failure_active,
            leader_failure_type,
            leader_throttle,
            leader_brake,
            leader_speed,
            leader_location.x,
            leader_location.y,
            leader_location.z,
        ]
        
        # Follower data
        for follower in followers:
            follower_location = follower.get_location()
            follower_speed = follower.get_speed()
            # Log both: predecessor gap (true platoon spacing) and distance to leader (debug)
            distance_to_leader = follower.get_distance_to_leader()
            try:
                distance_to_predecessor = follower.get_distance_to_predecessor()
            except Exception:
                distance_to_predecessor = ''
            
            row.extend([
                follower_speed,
                distance_to_predecessor,
                distance_to_leader,
                follower_location.x,
                follower_location.y,
                follower_location.z,
            ])
        
        # Collision data (comma-separated list of collision frames)
        collision_str = ','.join([str(c) for c in self.collisions])
        row.append(collision_str)
        
        self.writer.writerow(row)
        self.csv_file.flush()
    
    def record_collision(self, vehicle_name, frame):
        """Record a collision event"""
        self.collisions.append(f"{vehicle_name}:{frame}")
    
    def close(self):
        """Close the CSV file"""
        if self.csv_file:
            self.csv_file.close()
            print(f"Logging complete. Data saved to {self.output_file}")

