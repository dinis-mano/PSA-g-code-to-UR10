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

def resample_to_realtime(sparse_traj, dt=0.008):
    """
    Expands a sparse trajectory into a dense array of exact dt (0.008s) steps,
    applying continuous joint-space wrap resolution and a 2nd-order critically 
    damped tracking filter to eliminate Dwell shocks and micro-segment spikes.
    """
    print("\nResampling trajectory to strict 125Hz real-time frequency...")
    dense_traj = []
    
    if not sparse_traj:
        return dense_traj

    q_current = np.array(sparse_traj[0]["q"], dtype=float)
    
    # --- PHASE 1: Dense Joint Space Resampling & Wrap Correction ---
    for frame in sparse_traj:
        q_target = np.array(frame["q"], dtype=float)
        
        # Resolve any 2*pi joint wrap anomalies between sparse trajectory blocks
        for j in range(len(q_target)):
            diff = q_target[j] - q_current[j]
            q_target[j] -= 2 * np.pi * np.round(diff / (2 * np.pi))
            
        duration = frame.get("dt", dt)          
        n_frames = max(1, int(np.round(duration / dt)))
        
        for step in range(1, n_frames + 1):
            fraction = step / n_frames
            q_interp = q_current + fraction * (q_target - q_current)
            
            dense_traj.append({
                "q": q_interp.tolist()
            })
            
        q_current = q_target
        
    print(f"Resampling complete: Generated {len(dense_traj)} raw frames.")
    
    # --- PHASE 2: Critically Damped Kinematic Filtering ---
    print("Applying second-order tracking filter to eliminate velocity/acceleration shocks...")
    smoothed_traj = []
    
    q_filt = np.array(dense_traj[0]["q"], dtype=float)
    qd_filt = np.zeros_like(q_filt)
    
    # Omega sets the responsiveness of the filter tracking (40.0 rad/s is highly accurate yet smooth)
    omega = 40.0 
    
    # UR10 Physical Safety Caps
    MAX_ACC = 0.2  # rad/s^2 maximum joint acceleration acceleration
    MAX_VEL = 2   # rad/s maximum joint velocity
    
    for frame in dense_traj:
        q_target = np.array(frame["q"], dtype=float)
        
        # Ideal mass-spring-damper equations
        q_error = q_target - q_filt
        qddot = (omega ** 2) * q_error - 2.0 * omega * qd_filt
        
        # Apply physical bounding limits to filter signals
        qddot = np.clip(qddot, -MAX_ACC, MAX_ACC)
        qd_filt += qddot * dt
        
        qd_filt = np.clip(qd_filt, -MAX_VEL, MAX_VEL)
        q_filt += qd_filt * dt
        
        smoothed_traj.append({
            "q": q_filt.tolist()
        })

    # --- PHASE 3: Pre-Flight Safety Verification Guard ---
    # Max allowable joint displacement per 8ms frame (0.04 rad ~ 5 rad/s max localized speed)
    MAX_SAFE_DELTA = 0.04 
    for idx in range(1, len(smoothed_traj)):
        q_prev_f = np.array(smoothed_traj[idx - 1]["q"])
        q_curr_f = np.array(smoothed_traj[idx]["q"])
        max_delta = np.max(np.abs(q_curr_f - q_prev_f))
        
        if max_delta > MAX_SAFE_DELTA:
            raise ValueError(
                f"CRITICAL SAFETY VIOLATION: Discontinuous joint jump detected at frame {idx}! "
                f"Delta: {max_delta:.4f} rad exceeds the hard safe runtime limit of {MAX_SAFE_DELTA} rad. "
                f"Execution aborted before streaming to hardware."
            )
            
    print("Trajectory safety audit passed successfully. No velocity jumps detected.")
    return smoothed_traj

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
        
        rtde_c.moveJ(first_q_list, speed=0.1, acceleration=0.1)

        rtde_c.servoStop()
        print("Trajectory complete.")
    except Exception as e:
           print(f"\n[An error occurred during real robot execution]: {e}")
            
    finally:
        safe_rtde_shutdown(rtde_c, rtde_r, robot_ip) 

    sys.exit()