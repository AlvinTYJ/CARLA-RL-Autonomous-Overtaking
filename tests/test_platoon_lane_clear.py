#!/usr/bin/env python
"""Regression checks for platoon target-lane clearance filtering."""

from __future__ import annotations

import os
import sys

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_DIR)

import marl_platoon.platoon_lane_change_parallel_env as platoon_env  # noqa: E402

CarlaPlatoonLaneChangeParallelEnv = platoon_env.CarlaPlatoonLaneChangeParallelEnv


class _Location:
    def __init__(self, x, y, z=0.0):
        self.x = x
        self.y = y
        self.z = z


class _Forward:
    x = 1.0
    y = 0.0


class _Transform:
    def __init__(self, x=0.0, y=0.0):
        self.location = _Location(x, y)

    def get_forward_vector(self):
        return _Forward()


class _Waypoint:
    road_id = 1
    lane_id = 2
    lane_type = platoon_env.carla.LaneType.Driving

    def __init__(self, lane_id=1):
        self.lane_id = lane_id
        self.transform = _Transform(0.0, 3.5 if lane_id == 2 else 0.0)

    def get_left_lane(self):
        return _Waypoint(2)

    def get_right_lane(self):
        return _Waypoint(-1)


class _ActorList(list):
    def filter(self, _pattern):
        return self


class _World:
    def __init__(self, actors):
        self._actors = actors

    def get_actors(self):
        return _ActorList(self._actors)


class _Vehicle:
    def __init__(self, actor_id, x, y):
        self.id = actor_id
        self._loc = _Location(x, y)
        self._tf = _Transform(x, y)

    def get_location(self):
        return self._loc

    def get_transform(self):
        return self._tf


def _make_env(actors):
    env = object.__new__(CarlaPlatoonLaneChangeParallelEnv)
    env.world = _World(actors)
    env.LANE_CLEAR_DISTANCE = 45.0
    env.LANE_CLEAR_LATERAL_TOL = 2.0
    env._platoon_vehicle_ids = lambda: [1, 2, 3]
    env._waypoint = lambda loc: _Waypoint(2 if abs(loc.y - 3.5) < 0.5 else 1)
    env._dist = lambda a, b: (
        (a.get_location().x - b.get_location().x) ** 2
        + (a.get_location().y - b.get_location().y) ** 2
        + (a.get_location().z - b.get_location().z) ** 2
    ) ** 0.5
    return env


def test_lane_clear_ignores_ego_only_and_blocks_platoon_vehicle():
    ego = _Vehicle(1, 0.0, 0.0)
    other_platoon = _Vehicle(2, 1.0, 3.5)
    env = _make_env([ego, other_platoon])

    assert env._lane_clear(ego, "left") is False


def test_lane_clear_blocks_npc_vehicle():
    ego = _Vehicle(1, 0.0, 0.0)
    npc = _Vehicle(99, 1.0, 3.5)
    env = _make_env([ego, npc])

    assert env._lane_clear(ego, "left") is False


def test_lane_clear_allows_empty_target_lane():
    ego = _Vehicle(1, 0.0, 0.0)
    env = _make_env([ego])

    assert env._lane_clear(ego, "left") is True


if __name__ == "__main__":
    test_lane_clear_ignores_ego_only_and_blocks_platoon_vehicle()
    test_lane_clear_blocks_npc_vehicle()
    test_lane_clear_allows_empty_target_lane()
    print("lane_clear regression checks passed")
