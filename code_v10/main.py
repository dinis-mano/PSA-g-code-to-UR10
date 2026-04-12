import numpy as np
import roboticstoolbox as rtb
from open_file import pick_file
from robot_parameters import build_ur10
from parse_gcode import parse_gcode
from trajectory import trajectory
from swift_viewer import viewer
from spatialmath import SE3
from config import Q_HOME, OFFSET, VEL, N_INTERP, SCALE, ACC, GRIPPER_LENGTH, TOOL_LENGTH


if __name__ == "__main__":
    # Open file-explorer dialog
    print("Opening file explorer...")
    filename = pick_file()
    print(f"Selected: {filename}\n")

    # -- 1. Build robot model --
    robot  = rtb.models.UR10()
    offset = OFFSET                         
    ee = robot.ee_links[0]
    q_home = np.array(Q_HOME)

    # Definir ferramenta
    robot.tool = SE3.Tx(GRIPPER_LENGTH + TOOL_LENGTH)

    result = parse_gcode(
        robot,
        filename,
        vel=VEL,
    )

    joint_trajectory = trajectory(              
        robot,
        result.get("events", []),
        q_home,
        N_interp=N_INTERP,
        acc=ACC,
        vel=VEL,
        scale=SCALE,
        offset=offset,
    )      

    errors = result.get("errors", 0)
    if errors == 0:
        print("\nProgram finished successfully.")
    else:
        unknown = result.get("unknown_codes", [])
        print(f"\nProgram finished with {errors} errors.\nUnknown codes: {unknown}")                                     

    viewer(
        robot,
        q_home,
        joint_trajectory,
    )  

    import sys
    sys.exit()