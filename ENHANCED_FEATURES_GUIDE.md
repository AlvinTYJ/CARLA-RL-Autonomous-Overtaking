# Enhanced Features Guide

## Overview

This guide explains how to use the newly implemented features:
1. **Enhanced Rule-Based / MPC Baseline Strategies** with lane change capability
2. **Enhanced Leader-Failure Injection Module** with multiple failure types

---

## 1. Follower Strategies

### Available Strategies

#### A. Rule-Based Strategy (Default)
- Time-headway based following
- Speed matching
- **NEW**: Lane change when gap collapses
- **NEW**: Emergency response to sudden leader deceleration

#### B. MPC Strategy
- Predictive horizon control
- Smooth acceleration/deceleration
- **NEW**: Lane change capability
- **NEW**: Emergency response

### Usage Examples

```bash
# Use rule-based strategy (default)
python run_platoon.py --strategy rule_based

# Use MPC strategy
python run_platoon.py --strategy mpc

# MPC with custom parameters
python run_platoon.py --strategy mpc --mpc-horizon 2.0 --mpc-k-gap 0.3 --mpc-k-rel 0.5
```

### Strategy Parameters

#### Rule-Based Parameters
- `--lane-change-threshold`: Distance (m) to trigger lane change (default: 10.0)
- `--emergency-threshold`: Distance (m) for emergency braking (default: 15.0)

#### MPC Parameters
- `--mpc-horizon`: Prediction horizon in seconds (default: 1.5)
- `--mpc-k-gap`: Gap error gain (default: 0.25)
- `--mpc-k-rel`: Relative speed gain (default: 0.4)
- `--mpc-max-accel`: Maximum acceleration (m/s², default: 3.0)
- `--mpc-max-decel`: Maximum deceleration (m/s², default: 4.0)

---

## 2. Lane Change Behavior

### When Lane Change is Triggered

Lane change is automatically triggered when:
1. Distance to leader falls below `--lane-change-threshold` (default: 10m)
2. An adjacent driving lane is available
3. Vehicle is not already changing lanes

### Lane Change Process

1. **Detection**: System detects unsafe gap
2. **Lane Selection**: Checks left lane first, then right lane
3. **Execution**: Smooth steering transition to adjacent lane
4. **Completion**: Returns to original lane when safe (if gap recovers)

### Example

```bash
# Test lane change with tight spacing
python run_platoon.py --strategy rule_based --lane-change-threshold 8.0 --failure-time 20.0 --failure-type sudden_brake_hard
```

---

## 3. Enhanced Failure Injection

### Available Failure Types

#### Sudden Braking Failures
- `brake` or `sudden_brake_medium`: Medium emergency brake (0.8 brake)
- `sudden_brake_light`: Light emergency brake (0.5 brake)
- `sudden_brake_hard`: Maximum emergency brake (1.0 brake)
- `progressive_brake`: Gradually increasing brake over 3 seconds

#### Power/Engine Failures
- `throttle_cut`: Immediate throttle cut (coasting)
- `engine_failure`: Gradual engine power loss over 5 seconds

#### Hardware Failures
- `steering_lock`: Steering locks at current angle
- `brake_failure`: Brakes don't respond (can only use engine braking)

#### Combined Failures
- `both`: Emergency brake + throttle cut (most severe)

### Failure Parameters

- `--failure-time`: Time in seconds to inject failure (default: 30.0)
- `--failure-type`: Type of failure (see above)
- `--failure-duration`: Duration in seconds (0 = permanent, default: 0.0)
- `--failure-severity`: Severity level: `low`, `medium`, `high` (default: `medium`)

### Usage Examples

#### Basic Failure Injection
```bash
# Sudden brake at 20 seconds
python run_platoon.py --failure-time 20.0 --failure-type sudden_brake_hard

# Progressive brake failure
python run_platoon.py --failure-time 15.0 --failure-type progressive_brake

# Engine failure with recovery after 10 seconds
python run_platoon.py --failure-time 20.0 --failure-type engine_failure --failure-duration 10.0
```

#### Random Failure Injection
```bash
# Random failure time (between 10-60 seconds)
python run_platoon.py --random-failure --failure-type sudden_brake_medium

# Random failure time around 30 seconds (±50%)
python run_platoon.py --random-failure --failure-time 30.0 --failure-type brake

# Random failure type
python run_platoon.py --failure-time 25.0 --failure-type random --random-failure-type
```

#### Temporary Failures
```bash
# Temporary brake failure (recovers after 5 seconds)
python run_platoon.py --failure-time 20.0 --failure-type brake --failure-duration 5.0

# Temporary steering lock
python run_platoon.py --failure-time 15.0 --failure-type steering_lock --failure-duration 8.0
```

---

## 4. Complete Examples

### Example 1: MPC Strategy with Lane Change
```bash
python run_platoon.py \
    --strategy mpc \
    --num-vehicles 4 \
    --failure-time 25.0 \
    --failure-type sudden_brake_hard \
    --lane-change-threshold 12.0 \
    --duration 60 \
    --output-csv mpc_lanechange.csv
```

### Example 2: Rule-Based with Progressive Failure
```bash
python run_platoon.py \
    --strategy rule_based \
    --failure-time 20.0 \
    --failure-type progressive_brake \
    --failure-duration 0 \
    --emergency-threshold 12.0 \
    --duration 45
```

### Example 3: Random Failure Testing
```bash
python run_platoon.py \
    --strategy mpc \
    --random-failure \
    --failure-type random \
    --random-failure-type \
    --failure-duration 5.0 \
    --duration 120 \
    --output-csv random_failures.csv
```

### Example 4: Hardware Failure Simulation
```bash
python run_platoon.py \
    --failure-time 30.0 \
    --failure-type steering_lock \
    --failure-duration 10.0 \
    --failure-severity high \
    --duration 60
```

---

## 5. Behavior Comparison

### Rule-Based vs MPC

| Feature | Rule-Based | MPC |
|---------|-----------|-----|
| Response Speed | Fast | Smooth |
| Prediction | No | Yes (horizon-based) |
| Lane Change | Yes | Yes |
| Emergency Response | Yes | Yes |
| Tuning Complexity | Low | Medium |

### When to Use Each Strategy

- **Rule-Based**: Fast response, simple tuning, good for testing
- **MPC**: Smooth control, predictive behavior, better for realistic scenarios

---

## 6. Failure Type Comparison

| Failure Type | Severity | Recovery | Use Case |
|-------------|----------|----------|----------|
| `sudden_brake_light` | Low | Possible | Minor incident |
| `sudden_brake_medium` | Medium | Possible | Moderate emergency |
| `sudden_brake_hard` | High | Difficult | Severe emergency |
| `progressive_brake` | Medium | Possible | Gradual failure |
| `throttle_cut` | Low | Possible | Engine issue |
| `engine_failure` | Medium | Possible | Gradual power loss |
| `steering_lock` | High | Difficult | Hardware failure |
| `brake_failure` | High | Difficult | Brake system failure |
| `both` | Critical | Very Difficult | Complete failure |

---

## 7. Troubleshooting

### Lane Change Not Working
- Check if map has multiple lanes
- Verify `--lane-change-threshold` is appropriate
- Ensure leader is actually causing gap collapse

### Failure Not Triggering
- Verify `--failure-time` is less than `--duration`
- Check that failure type is valid
- For random failures, check random seed

### MPC Not Smooth
- Adjust `--mpc-horizon` (longer = smoother but slower)
- Tune `--mpc-k-gap` and `--mpc-k-rel` gains
- Check `--mpc-max-accel` and `--mpc-max-decel` limits

---

## 8. Integration with Existing Code

### Using in Custom Scripts

```python
from platoon_controller import PlatoonLeader, PlatoonFollower, MPCFollower
from config import PlatoonConfig

# Create config
config = PlatoonConfig(args)

# Create leader with enhanced failure injection
leader = PlatoonLeader(vehicle, config)
leader.inject_failure('sudden_brake_hard', duration=5.0, severity='high')

# Create follower with strategy selection
if args.strategy == 'mpc':
    follower = MPCFollower(follower_vehicle, leader, config)
else:
    follower = PlatoonFollower(follower_vehicle, leader, config)
```

---

## Summary

The enhanced features provide:
- ✅ **Lane change capability** for both rule-based and MPC strategies
- ✅ **9 different failure types** including hardware failures
- ✅ **Failure duration/recovery** support
- ✅ **Random failure injection** for testing
- ✅ **Emergency response** to sudden leader deceleration
- ✅ **Configurable parameters** for fine-tuning

All features are backward compatible with existing code!

