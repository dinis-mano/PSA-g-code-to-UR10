import numpy as np
import roboticstoolbox as rtb
from open_file import pick_file
from robot_parameters import build_ur10
from parse_gcode import parse_gcode
from trajectory import trajectory
from swift_viewer import viewer
from spatialmath import SE3

# Robot Control
import rtde_control
import rtde_receive

import sys

from config import Q_HOME, OFFSET, VEL, N_INTERP, SCALE, ACC, GRIPPER_LENGTH

def safe_rtde_shutdown(rtde_c, rtde_r, robot_ip):
    """Stop servo mode, terminate the uploaded RTDE control script, then disconnect."""
    print("\nStopping Program")

    if rtde_c is not None:
        try:
            rtde_c.servoStop()
        except Exception as exc:
            print(f"servoStop() skipped/failed: {exc}")

        try:
            rtde_c.stopScript()
        except Exception as exc:
            print(f"stopScript() failed: {exc}")

        try:
            rtde_c.disconnect()
        except Exception as exc:
            print(f"Control disconnect failed: {exc}")

    if rtde_r is not None:
        try:
            rtde_r.disconnect()
        except Exception as exc:
            print(f"Receive disconnect failed: {exc}")

    print("RTDE interface disconnected.")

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

    robot.tool = SE3.Tx(GRIPPER_LENGTH)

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

    # Automatically call the simulator viewer configuration prior to checking connection
    viewer(
        robot,
        q_home,
        joint_trajectory,
    )

    inp = input("Attempt robot control? (y/n) ")
    if inp.lower() != 'y':
        sys.exit()

    print("Attempting Connection...")
    robot_ip = "192.168.56.2"

    rtde_c = None
    rtde_r = None

    try:
        rtde_c = rtde_control.RTDEControlInterface(robot_ip)
        rtde_r = rtde_receive.RTDEReceiveInterface(robot_ip)

        print("Connection successful")
        input("Start Program? ")
        
        print("Current joints:", rtde_r.getActualQ())
        
        if isinstance(joint_trajectory, tuple):
            traj_list = joint_trajectory[0]
        else:
            traj_list = joint_trajectory

        if not traj_list or len(traj_list) == 0:
            raise ValueError("joint_trajectory is empty! Check your G-code parsing.")

        # ---------------------------------------------------------------------
        # STEP 1: Move safely to the starting configuration of the G-code
        # ---------------------------------------------------------------------
        print("\n--> Moving safely to the starting position of the trajectory...")
        
        first_q = np.array(traj_list[0]["q"])
        first_q_list = first_q.tolist()
        
        rtde_c.moveJ(first_q_list, speed=0.1, acceleration=0.1)
        print("Arrived at the starting position.")
        
        # ---------------------------------------------------------------------
        # STEP 2: Execute the real-time streaming trajectory loop
        # ---------------------------------------------------------------------
        input("\nRobot is in position. Clear the workspace and press Enter to execute the path... ")
        print("Streaming trajectory via servoJ...")

        DEFAULT_DT = 0.008

        for idx, frame in enumerate(traj_list):
            t_start = rtde_c.initPeriod()
            
            q_target = np.array(frame["q"])
            dt = frame.get("dt", DEFAULT_DT)
            
            # UR control requires a positive time delta window
            if dt <= 0:
                dt = DEFAULT_DT

            # Direct transmission—perfect velocity parsing matching simulation space
            rtde_c.servoJ(q_target.tolist(), 0.0, 0.0, dt, 0.1, 200)
            
            rtde_c.waitPeriod(t_start)
            
        print("\nTrajectory execution complete.")
            
    except Exception as e:
           print(f"\n[An error occurred during real robot execution]: {e}")
            
    finally:
        safe_rtde_shutdown(rtde_c, rtde_r, robot_ip) 

    sys.exit()