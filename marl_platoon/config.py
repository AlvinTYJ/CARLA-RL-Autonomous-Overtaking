"""
Configuration Module
Centralized configuration parameters for platoon simulation.
"""


class PlatoonConfig:
    """Configuration class for platoon simulation"""
    
    def __init__(self, args):
        self.num_vehicles = args.num_vehicles
        
        # Leader parameters
        self.leader_target_speed = getattr(args, 'leader_speed', 60.0)  # km/h
        
        # Follower parameters
        self.platoon_spacing = 12.0  # meters (minimum distance between vehicles)
        self.time_headway = 1.2  # seconds (desired time headway)
        # When the platoon is stopped (or predecessor is nearly stopped), allow tighter spacing
        self.stop_spacing = 6.0  # meters
        
        # Simulation parameters
        self.fps = getattr(args, 'fps', 20)  # frames per second
        self.map = None  # Will be set after connection
        
        # Control parameters
        self.max_throttle = 0.8
        self.max_brake = 0.8
        self.max_steer = 0.7
        
        # Following strategy parameters
        self.distance_gain = 0.5  # Gain for distance control
        self.speed_gain = 0.3  # Gain for speed matching
        
        # Lane change parameters
        self.lane_change_gap_threshold = getattr(args, 'lane_change_threshold', 10.0)  # meters
        self.emergency_brake_threshold = getattr(args, 'emergency_threshold', 15.0)  # meters
        
        # MPC parameters (if using MPC strategy)
        self.mpc_horizon_s = getattr(args, 'mpc_horizon', 1.5)  # seconds
        self.mpc_k_gap = getattr(args, 'mpc_k_gap', 0.25)  # Gap error gain
        self.mpc_k_rel = getattr(args, 'mpc_k_rel', 0.4)  # Relative speed gain
        self.mpc_max_accel = getattr(args, 'mpc_max_accel', 3.0)  # m/s^2
        self.mpc_max_decel = getattr(args, 'mpc_max_decel', 4.0)  # m/s^2
        
        # Failure injection parameters
        self.failure_duration = getattr(args, 'failure_duration', 0.0)  # 0 = permanent
        self.failure_severity = getattr(args, 'failure_severity', 'medium')  # low, medium, high

        # Overtake behavior
        # If True, the follower may overtake by borrowing the opposite-direction lane (when clear).
        # Default is False because it's unsafe and can cause wrong-way driving if misused.
        self.allow_oncoming_overtake = bool(getattr(args, 'allow_oncoming_overtake', False))
        
    def set_map(self, map_instance):
        """Set the map instance"""
        self.map = map_instance

