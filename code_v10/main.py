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
    print("\nStopping Program")
    if rtde_c is not None:
        try:
            rtde_c.servoStop()
        except Exception as exc:
            pass
        try:
            rtde_c.stopScript()
        except Exception as exc:
            pass
        try:
            rtde_c.disconnect()
        except Exception as exc:
            pass
    if rtde_r is not None:
        try:
            rtde_r.disconnect()
        except Exception as exc:
            pass
    print("RTDE interface disconnected.")

def resample_to_realtime(sparse_traj, dt=0.008):
    """
    Expands a sparse trajectory into a dense array of exact dt (0.008s) steps.
    This guarantees 100% synchronization with the UR CB3 125Hz controller.
    """
    print("\nResampling trajectory to strict 125Hz real-time frequency...")
    dense_traj = []
    
    if not sparse_traj:
        return dense_traj

    q_current = np.array(sparse_traj[0]["q"])
    
    for frame in sparse_traj:
        q_target = np.array(frame["q"])
        duration = frame.get("duration", dt)
        
        # Calculate how many 0.008s frames fit into this segment's duration
        n_frames = max(1, int(np.round(duration / dt)))
        
        # Linear joint-space interpolation for this micro-segment
        for step in range(1, n_frames + 1):
            fraction = step / n_frames
            q_interp = q_current + fraction * (q_target - q_current)
            
            dense_traj.append({
                "q": q_interp.tolist()
            })
            
        q_current = q_target
        
    print(f"Resampling complete: Generated {len(dense_traj)} frames.")
    return dense_traj

if __name__ == "__main__":
    print("Opening file explorer...")
    filename = pick_file()
    print(f"Selected: {filename}\n")

    robot  = rtb.models.UR10()
    offset = OFFSET                         
    q_home = np.array(Q_HOME)

    robot.tool = SE3.Tx(GRIPPER_LENGTH)

    result = parse_gcode(robot, filename, vel=VEL)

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

    viewer(robot, q_home, joint_trajectory)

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
        
        if isinstance(joint_trajectory, tuple):
            traj_list = joint_trajectory[0]
        else:
            traj_list = joint_trajectory

        if not traj_list or len(traj_list) == 0:
            raise ValueError("joint_trajectory is empty!")

        # ---------------------------------------------------------------------
        # STEP 1: Pre-Process Trajectory to 125Hz
        # ---------------------------------------------------------------------
        SERVO_DT = 0.008
        dense_path = resample_to_realtime(traj_list, dt=SERVO_DT)

        # ---------------------------------------------------------------------
        # STEP 2: Move safely to the starting configuration
        # ---------------------------------------------------------------------
        print("\n--> Moving safely to the starting position of the trajectory...")
        first_q = dense_path[0]["q"]
        rtde_c.moveJ(first_q, speed=0.1, acceleration=0.1)
        print("Arrived at the starting position.")
        
        # ---------------------------------------------------------------------
        # STEP 3: Execute the real-time 125Hz streaming loop
        # ---------------------------------------------------------------------
        input("\nRobot is in position. Clear the workspace and press Enter to execute the path... ")
        print("Streaming dense trajectory via servoJ...")

        for frame in dense_path:
            t_start = rtde_c.initPeriod()
            
            # Direct transmission—no calculation lag possible
            rtde_c.servoJ(frame["q"], 0.0, 0.0, SERVO_DT, 0.1, 300)
            
            rtde_c.waitPeriod(t_start)
            
        print("\nTrajectory execution complete.")
            
    except Exception as e:
           print(f"\n[An error occurred during real robot execution]: {e}")
            
    finally:
        safe_rtde_shutdown(rtde_c, rtde_r, robot_ip) 

    sys.exit()