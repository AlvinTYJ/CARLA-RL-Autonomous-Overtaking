#!/usr/bin/env python
"""Compatibility wrapper for marl_platoon/train_platoon_multi_rllib.py."""

from pathlib import Path
import runpy
import sys

module_dir = Path(__file__).resolve().parent / "marl_platoon"
sys.path.insert(0, str(module_dir))
runpy.run_path(str(module_dir / "train_platoon_multi_rllib.py"), run_name="__main__")
