import socket
import sys
import time

import numpy as np
import roboticstoolbox as rtb
from spatialmath import SE3

from open_file import pick_file
from parse_gcode import parse_gcode
from trajectory import trajectory
from config import Q_HOME, OFFSET, VEL, N_INTERP, SCALE, ACC, GRIPPER_LENGTH

# Robot Control
import rtde_control
import rtde_receive


# -----------------------------------------------------------------------------
# USER SETTINGS
# -----------------------------------------------------------------------------
ROBOT_IP = "192.168.56.2"

# Classic CB-series UR10 controllers normally run RTDE at 125 Hz.
# e-Series / newer UR controllers can use 500 Hz. If your robot is UR10e, try
# RTDE_FREQUENCY = 500.0 after verifying the path is safe in simulation.
RTDE_FREQUENCY = 125.0
SERVO_DT = 1.0 / RTDE_FREQUENCY

# servoJ tuning. ur_rtde currently ignores velocity/acceleration for servoJ,
# but keeping them non-zero matches the official examples and older behaviour.
SERVO_VELOCITY = 0.5
SERVO_ACCELERATION = 0.5
SERVO_LOOKAHEAD = 0.10      # valid range is typically 0.03 to 0.20
SERVO_GAIN = 300            # valid range is typically 100 to 2000

MOVEJ_SPEED = 0.1
MOVEJ_ACCELERATION = 0.1

# If the Dashboard server is available, this can be used as a last-resort stop
# for a program that still appears as "running" on the teach pendant.
USE_DASHBOARD_STOP_ON_EXIT = False


# -----------------------------------------------------------------------------
# HELPERS
# -----------------------------------------------------------------------------
def as_joint_list(q, name="joint target"):
    """Return q as a validated Python list of 6 finite floats in radians."""
    arr = np.asarray(q, dtype=float).reshape(-1)
    if arr.size != 6:
        raise ValueError(f"{name} must contain 6 joints, got {arr.size}: {arr}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains non-finite values: {arr}")
    return arr.tolist()


def unwrap_trajectory(joint_trajectory):
    """trajectory() normally returns a list, but keep compatibility with tuple wrappers."""
    if isinstance(joint_trajectory, tuple):
        joint_trajectory = joint_trajectory[0]
    if not joint_trajectory:
        raise RuntimeError("joint_trajectory is empty. Check G-code parsing and IK generation.")
    return joint_trajectory


def connect_rtde(robot_ip):
    """Create RTDE interfaces, with a fallback for older ur_rtde bindings."""
    try:
        rtde_c = rtde_control.RTDEControlInterface(robot_ip, RTDE_FREQUENCY)
    except TypeError:
        # Older bindings may not expose the frequency constructor argument.
        rtde_c = rtde_control.RTDEControlInterface(robot_ip)
    rtde_r = rtde_receive.RTDEReceiveInterface(robot_ip)
    return rtde_c, rtde_r


def dashboard_stop(robot_ip, timeout=2.0):
    """Ask PolyScope's Dashboard server to stop the currently running program."""
    try:
        with socket.create_connection((robot_ip, 29999), timeout=timeout) as sock:
            sock.settimeout(timeout)
            try:
                greeting = sock.recv(1024).decode(errors="replace").strip()
                if greeting:
                    print(f"Dashboard: {greeting}")
            except socket.timeout:
                pass
            sock.sendall(b"stop\n")
            try:
                response = sock.recv(1024).decode(errors="replace").strip()
                print(f"Dashboard stop response: {response}")
            except socket.timeout:
                print("Dashboard stop command sent; no response received before timeout.")
    except OSError as exc:
        print(f"Dashboard stop not available: {exc}")


def safe_rtde_shutdown(rtde_c, rtde_r, robot_ip):
    """Stop servo mode, terminate the uploaded RTDE control script, then disconnect."""
    print("\nCleaning up RTDE connections...")

    if rtde_c is not None:
        try:
            # Decelerates if currently in servo mode; harmless if already stopped on most versions.
            rtde_c.servoStop()
            print("servoStop() sent.")
        except Exception as exc:
            print(f"servoStop() skipped/failed: {exc}")

        try:
            # This is the important part: disconnect() alone does not necessarily
            # terminate the uploaded UR control script on the controller.
            rtde_c.stopScript()
            print("stopScript() sent; RTDE control script terminated on controller.")
        except Exception as exc:
            print(f"stopScript() failed: {exc}")
            if USE_DASHBOARD_STOP_ON_EXIT:
                dashboard_stop(robot_ip)

        if USE_DASHBOARD_STOP_ON_EXIT:
            dashboard_stop(robot_ip)

        try:
            rtde_c.disconnect()
            print("RTDE control interface disconnected.")
        except Exception as exc:
            print(f"Control disconnect failed: {exc}")

    if rtde_r is not None:
        try:
            rtde_r.disconnect()
            print("RTDE receive interface disconnected.")
        except Exception as exc:
            print(f"Receive disconnect failed: {exc}")


def stream_servoj_trajectory(rtde_c, rtde_r, traj_list):
    """
    Stream a dense joint trajectory using a fixed RTDE control period.

    The generated frames may contain arbitrary `dt` values. For servoJ, the
    controller should receive a new close-by target every RTDE cycle. Therefore
    we use SERVO_DT for the actual servoJ command time and subdivide frames only
    when a frame's requested dt is larger than SERVO_DT.
    """
    print("Streaming trajectory via servoJ...")
    print(f"RTDE frequency: {RTDE_FREQUENCY:.1f} Hz, servoJ dt: {SERVO_DT:.4f} s")

    q_prev_cmd = np.asarray(rtde_r.getActualQ(), dtype=float)
    total_frames = len(traj_list)
    total_servo_cycles = 0

    for frame_idx, frame in enumerate(traj_list):
        if "q" not in frame:
            raise KeyError(f"Trajectory frame {frame_idx} does not contain a 'q' target.")

        q_target = np.asarray(as_joint_list(frame["q"], f"trajectory frame {frame_idx}"), dtype=float)

        # Keep the original trajectory timing when it is slower than the control
        # loop. If the generated dt is too small, still give servoJ one full
        # controller cycle, otherwise the robot can appear to execute waypoints
        # while not physically moving.
        raw_dt = float(frame.get("dt", SERVO_DT))
        frame_time = max(SERVO_DT, raw_dt)
        substeps = max(1, int(round(frame_time / SERVO_DT)))

        # Interpolate from the previously commanded q to avoid any sudden jump if
        # a trajectory frame has a larger dt or a larger joint delta.
        for substep in range(1, substeps + 1):
            alpha = substep / substeps
            q_cmd = (1.0 - alpha) * q_prev_cmd + alpha * q_target
            q_cmd_list = q_cmd.tolist()

            if hasattr(rtde_c, "isJointsWithinSafetyLimits"):
                try:
                    if not rtde_c.isJointsWithinSafetyLimits(q_cmd_list):
                        raise RuntimeError(
                            f"Joint target outside safety limits at frame {frame_idx}: {q_cmd_list}"
                        )
                except RuntimeError:
                    raise
                except Exception:
                    # Some older ur_rtde versions/controllers may not support the check reliably.
                    pass

            t_start = rtde_c.initPeriod()
            ok = rtde_c.servoJ(
                q_cmd_list,
                SERVO_VELOCITY,
                SERVO_ACCELERATION,
                SERVO_DT,
                SERVO_LOOKAHEAD,
                SERVO_GAIN,
            )
            rtde_c.waitPeriod(t_start)
            total_servo_cycles += 1

            if ok is False:
                raise RuntimeError(f"servoJ returned False at frame {frame_idx}, substep {substep}.")

        q_prev_cmd = q_target

        if frame_idx % 200 == 0 or frame_idx == total_frames - 1:
            actual = np.asarray(rtde_r.getActualQ(), dtype=float)
            err = np.linalg.norm(q_target - actual)
            print(
                f"Progress: Executed {frame_idx}/{total_frames} waypoints "
                f"({total_servo_cycles} servo cycles), joint error norm={err:.4f} rad"
            )

    rtde_c.servoStop()
    print("\nTrajectory execution complete. Robot has safely stopped servo mode.")


# -----------------------------------------------------------------------------
# MAIN
# -----------------------------------------------------------------------------
def main():
    print("Opening file explorer...")
    filename = pick_file()
    print(f"Selected: {filename}\n")

    robot = rtb.models.UR10()
    q_home = np.asarray(Q_HOME, dtype=float)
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
        offset=OFFSET,
    )
    traj_list = unwrap_trajectory(joint_trajectory)

    errors = result.get("errors", 0)
    if errors == 0:
        print("\nProgram parsed/solved successfully.")
    else:
        unknown = result.get("unknown_codes", [])
        print(f"\nProgram parsed with {errors} errors. Unknown codes: {unknown}")

    print(f"Generated {len(traj_list)} joint trajectory frames.")

    print("Attempting RTDE connection...")
    rtde_c = None
    rtde_r = None

    try:
        rtde_c, rtde_r = connect_rtde(ROBOT_IP)
        print("Connection successful.")
        print("Current joints:", rtde_r.getActualQ())

        input("Start Program? Press Enter to move to the first trajectory waypoint...")

        first_q = as_joint_list(traj_list[0]["q"], "first trajectory waypoint")
        print("\n--> Moving safely to the first trajectory waypoint...")
        moved = rtde_c.moveJ(first_q, speed=MOVEJ_SPEED, acceleration=MOVEJ_ACCELERATION)
        if moved is False:
            raise RuntimeError("moveJ to first trajectory waypoint returned False.")
        print("Arrived at first trajectory waypoint.")

        input("\nRobot is in position. Clear the workspace and press Enter to execute the path...")
        stream_servoj_trajectory(rtde_c, rtde_r, traj_list)

    except KeyboardInterrupt:
        print("\nInterrupted by user.")
    except Exception as exc:
        print(f"\n[An error occurred during real robot execution]: {exc}")
    finally:
        safe_rtde_shutdown(rtde_c, rtde_r, ROBOT_IP)
        print("Execution script finished.")


if __name__ == "__main__":
    main()
    sys.exit(0)
