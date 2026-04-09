from __future__ import annotations

import pickle
import sys
from pathlib import Path

import numpy as np
import roboticstoolbox as rtb

from code_v10.config import Q_HOME
from code_v10.swift_viewer import viewer


def main() -> int:
    if len(sys.argv) != 2:
        print("Usage: python -m code_v10.run_swift_sim <trajectory_pickle>")
        return 1

    traj_path = Path(sys.argv[1])
    if not traj_path.exists():
        print(f"Trajectory file not found: {traj_path}")
        return 1

    with traj_path.open("rb") as f:
        joint_trajectory = pickle.load(f)

    # IMPORTANT: use URDF model for Swift
    robot = rtb.models.URDF.UR10()
    q_home = np.array(Q_HOME)

    viewer(robot, q_home, joint_trajectory)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())