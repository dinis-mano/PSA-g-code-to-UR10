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
            # Decelerates if currently in servo mode; harmless if already stopped on most versions.
            rtde_c.servoStop()
        except Exception as exc:
            print(f"servoStop() skipped/failed: {exc}")

        try:
            # This is the important part: disconnect() alone does not necessarily
            # terminate the uploaded UR control script on the controller.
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

    '''
    viewer(
        robot,
        q_home,
        joint_trajectory,
    )
    '''

    inp = input("Attempt robot control? (y/n)")

    print("Attempting Connection...")

    robot_ip = "192.168.56.2"

    # Initialize interface variables outside try block for global cleanup visibility
    rtde_c = None
    rtde_r = None

    try:
        rtde_c = rtde_control.RTDEControlInterface(robot_ip)
        rtde_r = rtde_receive.RTDEReceiveInterface(robot_ip)

        print("Connection successful")
        input("Start Program? ")
        
        # Check if robot is ready
        print("Current joints:", rtde_r.getActualQ())
        
        # Safely handle if trajectory is wrapped inside a tuple
        if isinstance(joint_trajectory, tuple):
            traj_list = joint_trajectory[0]
        else:
            traj_list = joint_trajectory

        if not traj_list or len(traj_list) == 0:
            raise ValueError("joint_trajectory is empty! Check your G-code parsing.")

        # ---------------------------------------------------------------------
        # STEP 1: Move safely to the starting configuration
        # ---------------------------------------------------------------------
        print("\n--> Moving safely to the starting position of the trajectory...")
        
        first_q = q_home
        first_q_list = first_q.tolist() if hasattr(first_q, "tolist") else list(first_q)
        
        rtde_c.moveJ(first_q_list, speed=0.1, acceleration=0.1)
        print("Arrived at the starting position.")
        
        # ---------------------------------------------------------------------
        # STEP 2: Execute the real-time streaming trajectory loop
        # ---------------------------------------------------------------------
        input("\nRobot is in position. Clear the workspace and press Enter to execute the path... ")
        print("Streaming trajectory via servoJ...")

        # ── VELOCITY CEILING PARAMETERS ──────────────────────────────────────
        # Hard limits: The robot will absolutely never exceed these limits
        DEFAULT_DT = 0.008
        MAX_JOINT_SPEED_RAD_S = 0.05  # Explicit maximum joint velocity cap
        # ────────────────────────────────────────────────────────────────────

        # Track the active virtual joint state starting from where the robot physically is right now
        q_current_virtual = np.array(rtde_r.getActualQ())

        for idx, frame in enumerate(traj_list):
            t_start = rtde_c.initPeriod()
            
            # Fetch target positions and time horizons
            q_target = np.array(frame["q"])
            dt = frame.get("dt", DEFAULT_DT)
            if dt <= 0:
                dt = DEFAULT_DT

            # 1. Calculate the raw joint displacement demanded by the trajectory
            q_delta = q_target - q_current_virtual
            
            # 2. Determine the maximum speed constraint per loop cycle
            max_delta_per_cycle = MAX_JOINT_SPEED_RAD_S * dt
            
            # 3. Check if any single joint exceeds the allowed safety barrier
            max_observed_displacement = np.max(np.abs(q_delta))
            
            if max_observed_displacement > max_delta_per_cycle:
                # Scale the entire displacement vector back down proportionally 
                # to prevent joint synchronization tearing
                scale_factor = max_delta_per_cycle / max_observed_displacement
                q_delta = q_delta * scale_factor
            
            # 4. Step our active position forward by the constrained amount
            q_current_virtual = q_current_virtual + q_delta
            
            # Convert back to standard list layout for transmission
            q_target_list = q_current_virtual.tolist()
            
            # 5. Stream the speed-clamped goal targets to the physical controller
            rtde_c.servoJ(q_target_list, 0.0, 0.0, dt, 0.1, 300)
            
            rtde_c.waitPeriod(t_start)
            
            #print(f"Progress: Processed {idx+1}/{len(traj_list)} waypoints...")
            print(q_target_list)
    except Exception as e:
           print(f"\n[An error occurred during real robot execution]: {e}")
            
    finally:
        safe_rtde_shutdown(rtde_c, rtde_r, robot_ip) 

    sys.exit()