import numpy as np
import roboticstoolbox as rtb
from open_file import pick_file
from robot_parameters import build_ur10
from parse_gcode import parse_gcode
from trajectory import trajectory
from swift_viewer import viewer
from spatialmath import SE3
from tqdm import tqdm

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
            print(f"stopScript() failed: {exc}")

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

def resample_to_realtime(sparse_traj, dt=0.008, MAX_JOINT_VEL=0.1):
    """
    Expands a sparse trajectory into a dense array of exact dt (0.008s) steps.
    Dynamically caps joint velocities by stretching the timeline if a rapid
    movement attempts to exceed MAX_JOINT_VEL (rad/s).
    """
    if not sparse_traj:
        return []

    dense_path = []
    
    # Extract total execution timeline from sparse path
    total_time = 0.0
    timeline = []
    for frame in sparse_traj:
        total_time += frame.get("dt", 0.02)
        timeline.append((total_time, frame))
        
    sparse_times = [t for t, _ in timeline]
    
    # 1. Standard linear resampling across the time domain
    t_current = 0.0
    raw_dense_q = []
    
    while t_current <= total_time:
        # Interpolate joint angles q at t_current
        q_interp = np.zeros_like(sparse_traj[0]["q"])
        for j in range(len(q_interp)):
            sparse_q_elements = [f["q"][j] for _, f in timeline]
            q_interp[j] = np.interp(t_current, sparse_times, sparse_q_elements)
            
        raw_dense_q.append(q_interp)
        t_current += dt

    if not raw_dense_q:
        return []

    # 2. SAFETY SHIELD: Dynamic Velocity Time-Stretching Loop
    dense_path.append({"q": raw_dense_q[0], "motion": sparse_traj[0].get("motion", "linear")})
    
    for idx in tqdm(range(1, len(raw_dense_q)), desc="A corrigir velocidades", smoothing=0.1, leave=True):
        q_prev = dense_path[-1]["q"]
        q_next = raw_dense_q[idx]
        
        # Calculate the raw required joint velocities for this 8ms step
        delta_q = q_next - q_prev
        joint_vels = np.abs(delta_q) / dt
        max_requested_vel = np.max(joint_vels)
        
        # If any joint exceeds our safe velocity limit, stretch this specific segment
        if max_requested_vel > MAX_JOINT_VEL:
            # Calculate how many extra steps we need to insert to bring velocity down to limits
            stretch_factor = np.ceil(max_requested_vel / MAX_JOINT_VEL)
            num_extra_steps = int(stretch_factor)
            
            # Sub-interpolate extra safe micro-steps
            for step in range(1, num_extra_steps + 1):
                fraction = step / num_extra_steps
                q_sub = q_prev + (delta_q * fraction)
                dense_path.append({
                    "q": q_sub,
                    "motion": "rapid_limited"
                })
        else:
            # Safe step; append normally
            dense_path.append({
                "q": q_next,
                "motion": "normal"
            })

    return dense_path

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

    inp= input('Viewer?')

    if inp.lower() == 'y':
        try:
            print("\nLaunching Swift Viewer...")
            viewer(robot, q_home, joint_trajectory)
        except KeyboardInterrupt:
            print("\n[Info] Visualization skipped/interrupted by user via terminal (Ctrl+C).")
        except Exception as e:
            print(f"\n[Info] Visualization window was closed or connection lost: {e}")

    inp = input("Attempt robot control? (y/n)")
    if inp.lower() != "y":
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
            raise ValueError("joint_trajectory is empty!")

        # STEP 1: Pre-Process and Smooth Trajectory to 125Hz
        SERVO_DT = 0.008
        dense_path = resample_to_realtime(traj_list, dt=SERVO_DT)

        # STEP 2: Move safely to the starting configuration
        print("\n--> Moving safely to the starting position of the trajectory...")
        first_q = np.array(dense_path[0]["q"])
        first_q_list = first_q.tolist()
        
        rtde_c.moveJ(first_q_list, speed=0.1, acceleration=0.1)
        
        # STEP 3: Execute the real-time 125Hz streaming loop
        input("\nRobot is in position. Clear the workspace and press Enter to execute the path... ")
        print(f"Streaming {len(dense_path)} frames via servoJ at 125 Hz...")

        for idx, frame in enumerate(dense_path):
            t_start = rtde_c.initPeriod()
            rtde_c.servoJ(frame["q"], 0.0, 0.0, SERVO_DT, 0.1, 300)
            rtde_c.waitPeriod(t_start)

            if idx % 1000 == 0:
                pct = 100 * idx // len(dense_path)
                print(f"  Progress: {idx}/{len(dense_path)} ({pct}%)")

        rtde_c.servoStop()
        print("Trajectory complete.")
    except Exception as e:
           print(f"\n[An error occurred during real robot execution]: {e}")
            
    finally:
        safe_rtde_shutdown(rtde_c, rtde_r, robot_ip) 

    sys.exit()