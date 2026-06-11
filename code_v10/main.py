import numpy as np
import roboticstoolbox as rtb
from open_file import pick_file
from parse_gcode import parse_gcode
from trajectory import trajectory
from swift_viewer import viewer
from spatialmath import SE3
from tqdm import tqdm

# Robot Control (old RTDE streaming mode kept as fallback)
import rtde_control
import rtde_receive
import rtde_io

import sys
from pathlib import Path
from getpass import getpass

from config import Q_HOME, OFFSET, VEL, N_INTERP, SCALE, ACC, GRIPPER_LENGTH

from ur_program_transfer_v2 import (
    write_servoj_script,
    upload_file_sftp,
    upload_file_ftp,
    dashboard_load_and_play,
    dashboard_program_state,
    dashboard_robot_mode,
    dashboard_safety_status,
)

# ---------------------------------------------------------------------------
# Robot/upload configuration
# ---------------------------------------------------------------------------

ROBOT_IP = "192.168.56.2"

# Use "sftp" for PolyScope 5 with SSH/SFTP enabled. Use "ftp" if your robot
# has plain FTP enabled instead.
UPLOAD_METHOD = "sftp"

# Default SFTP credentials often used on UR controllers. If this is not valid
# on your robot, the program will ask you for the password at runtime.
SFTP_USERNAME = "root"
SFTP_PASSWORD = "easybot"

# The generated script is uploaded here. The PolyScope wrapper .urp must have
# a Script node in "File" mode pointing to this exact file.
REMOTE_SCRIPT_PATH = "/programs/generated_gcode_program.script"
REMOTE_SCRIPT_FILENAME = "generated_gcode_program.script"

# This .urp must already exist on the robot. Create it once on the pendant:
# Program -> Script node -> File -> /programs/generated_gcode_program.script
WRAPPER_URP_PROGRAM = "gcode_runner.urp"

SERVO_DT = 0.008  # 125 Hz, suitable for classic UR10/CB-series timing

_LOOKAHEAD = {
    "linear":       0.06,   # minimum — preserves sharp corners
    "dwell":        0.06,   # stationary hold, keep it tight
    "rapid":        0.06,   # reposition, smoothness > accuracy
    "tool_change":  0.06,
}
_LOOKAHEAD_DEFAULT = 0.06   # anything not in the table gets tight tracking
_SERVO_GAIN        = 300


def retry_with_prompt(connect_fn, description="connection"):
    """
    Runs `connect_fn()` and returns its result. On ANY exception, waits

    Returns whatever connect_fn returns on success.
    Raises KeyboardInterrupt if the user chooses to abort.
    """
    while True:
        try:
            print(f"Connecting to {description}...")
            return connect_fn()
        except KeyboardInterrupt:
            print("\n[Info] Aborted by user (Ctrl+C).")
            raise
        except Exception as exc:
            print(f"[Error] {description} failed: {exc}")

            while True:
                choice = input(
                    f"Retry {description}? [y/n]: "
                ).strip().lower()
                if choice in ("y", ""):
                    break  # retry the outer loop
                elif choice == "n":
                    sys.exit()
                else:
                    print("Please type 'y' or 'n'")

def safe_rtde_shutdown(rtde_c, rtde_r):
    print("\nStopping Program")
    if rtde_c is not None:
        try:
            rtde_c.servoStop()
        except Exception:
            pass
        try:
            rtde_c.stopScript()
        except Exception as exc:
            print(f"stopScript() failed: {exc}")

        try:
            rtde_c.disconnect()
        except Exception:
            pass
    if rtde_r is not None:
        try:
            rtde_r.disconnect()
        except Exception:
            pass
    print("RTDE interface disconnected.")


def resample_to_realtime(sparse_traj, dt=0.008, MAX_JOINT_VEL=1):
    """
    Expands a sparse trajectory into a dense array of exact dt steps.

    Each sparse frame carries its own "dt" representing how long that segment
    should take. We accumulate those to build a real timeline, then sample it
    at fixed `dt` intervals. This preserves the speed differences encoded by
    the upstream trajectory generator (rapid vs linear vs tool_change).

    MAX_JOINT_VEL acts only as a SAFETY ceiling (rad/s). It must be high enough
    that legitimate rapids are not clipped. The UR10e joint limit is ~pi rad/s
    for the wrist joints, so 3.14 is a safe, non-intrusive default. Lower it
    only if you actually want to slow the robot down globally.
    """
    if not sparse_traj:
        return []

    # 1. Build the original timeline using each frame's own dt.
    sparse_times = np.empty(len(sparse_traj), dtype=float)
    t_acc = 0.0
    for i, frame in enumerate(sparse_traj):
        t_acc += frame.get("dt", 0.02)
        sparse_times[i] = t_acc
    total_time = t_acc

    sparse_q_matrix = np.asarray([f["q"] for f in sparse_traj], dtype=float)
    num_joints = sparse_q_matrix.shape[1]

    # 2. Vectorized resampling at fixed dt — preserves per-segment speed.
    t_steps = np.arange(0.0, total_time + dt * 0.5, dt)
    # np.interp is already vectorized over its first arg; one call per joint.
    raw_dense_q = np.empty((len(t_steps), num_joints), dtype=float)
    for j in range(num_joints):
        raw_dense_q[:, j] = np.interp(t_steps, sparse_times, sparse_q_matrix[:, j])

    # 3. Carry the per-frame "motion" tag forward so the viewer / script
    #    writer can still tell rapid vs linear vs tool_change vs dwell apart.
    #    We use np.searchsorted to map each dense time back to its source frame.
    src_idx = np.searchsorted(sparse_times, t_steps, side="left")
    src_idx = np.clip(src_idx, 0, len(sparse_traj) - 1)

    dense_path = [{
        "q": raw_dense_q[0],
        "motion": sparse_traj[int(src_idx[0])].get("motion", "linear"),
    }]

    # Track which sparse-frame gripper commands have already been emitted so
    # they fire exactly once even if several dense frames map to the same source.
    emitted_gripper: set = set()
    src0 = int(src_idx[0])
    if "gripper" in sparse_traj[src0] and src0 not in emitted_gripper:
        dense_path[0]["gripper"] = sparse_traj[src0]["gripper"]
        emitted_gripper.add(src0)

    # 4. Safety velocity cap. Only kicks in for truly unsafe steps.
    for idx in range(1, len(raw_dense_q)):
        q_prev = dense_path[-1]["q"]
        q_next = raw_dense_q[idx]
        src = int(src_idx[idx])
        motion_tag = sparse_traj[src].get("motion", "linear")

        delta_q = q_next - q_prev
        max_requested_vel = np.max(np.abs(delta_q)) / dt

        if max_requested_vel > MAX_JOINT_VEL:
            stretch_factor = int(np.ceil(max_requested_vel / MAX_JOINT_VEL))
            for step in range(1, stretch_factor + 1):
                fraction = step / stretch_factor
                new_frame = {
                    "q": q_prev + delta_q * fraction,
                    "motion": motion_tag + "_limited",
                }
                dense_path.append(new_frame)
        else:
            new_frame = {
                "q": q_next,
                "motion": motion_tag,
            }
            # Propagate gripper command exactly once per source frame that carries one.
            if "gripper" in sparse_traj[src] and src not in emitted_gripper:
                new_frame["gripper"] = sparse_traj[src]["gripper"]
                emitted_gripper.add(src)
            dense_path.append(new_frame)

    return dense_path


def upload_and_start_robot_program(dense_path, local_output_dir="generated_programs"):
    """
    Export the dense trajectory to a URScript file, upload it to /programs on
    the robot, then load and play the existing PolyScope wrapper .urp.

    Required one-time pendant setup:
        Create /programs/gcode_runner.urp with a Script node in File mode
        pointing to /programs/generated_gcode_program.script.

    Gripper IO commands (DO0 = close, DO1 = open) are written into the script
    by write_servoj_script, which reads the "gripper" key already present on
    the relevant frames of dense_path.
    """
    if not dense_path:
        raise ValueError("dense_path is empty. Cannot export/upload program.")

    output_dir = Path(local_output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    local_script = output_dir / REMOTE_SCRIPT_FILENAME

    print("\nA gerar ficheiro URScript local...")
    script_path = write_servoj_script(
        dense_path,
        local_script,
        servo_dt=SERVO_DT,
        movej_speed=0.10,
        movej_acceleration=0.10,
        lookahead_time=0.10,
        gain=300,
    )

    print(f"Ficheiro criado: {script_path}")
    print(f"Frames exportadas: {len(dense_path)}")

    print("\n[2/4] Estado atual do robô via Dashboard:")
    try:
        print("      robotmode:", dashboard_robot_mode(ROBOT_IP))
        print("      safetystatus:", dashboard_safety_status(ROBOT_IP))
        print("      programState:", dashboard_program_state(ROBOT_IP))
    except Exception as exc:
        print(f"      [Aviso] Não foi possível ler o Dashboard ainda: {exc}")

    print(f"\n[3/4] A carregar {REMOTE_SCRIPT_FILENAME} para o robô ({UPLOAD_METHOD.upper()})...")

    if UPLOAD_METHOD.lower() == "sftp":
        msg = upload_file_sftp(
            script_path,
            ROBOT_IP,
            REMOTE_SCRIPT_PATH,
            username=SFTP_USERNAME,
            password=SFTP_PASSWORD,
        )
    elif UPLOAD_METHOD.lower() == "ftp":
        # Adjust these if your robot requires credentials for FTP.
        msg = upload_file_ftp(
            script_path,
            ROBOT_IP,
            remote_filename=REMOTE_SCRIPT_FILENAME,
            remote_dir="/programs",
            username="anonymous",
            password="",
        )
    else:
        raise ValueError("UPLOAD_METHOD must be either 'sftp' or 'ftp'.")

    print("      " + msg)

    print(f"\n[4/4] A carregar e iniciar o wrapper PolyScope: {WRAPPER_URP_PROGRAM}")
    print("      Nota: o robô tem de estar em Remote Control mode para aceitar play via Dashboard.")

    load_resp, play_resp, state_resp = dashboard_load_and_play(
        ROBOT_IP,
        WRAPPER_URP_PROGRAM,
        wait_after_load=1.0,
    )

    print("      LOAD:", load_resp)
    print("      PLAY:", play_resp)
    print("      STATE:", state_resp)

    return script_path


def _set_gripper(io, state: str) -> None:
    """
    Drive the two-output gripper via UR standard digital outputs.

    Wiring convention
    -----------------
    DO 0 → CLOSE signal  (True = close)
    DO 1 → OPEN  signal  (True = open)

    One output is always active; the pair is never both False.
    state must be "open" or "close".
    """
    if state == "open":
        io.setStandardDigitalOut(0, False)   # close signal OFF
        io.setStandardDigitalOut(1, True)    # open  signal ON"
    elif state == "close":
        io.setStandardDigitalOut(1, False)   # open  signal OFF  (cut first)
        io.setStandardDigitalOut(0, True)    # close signal ON
    else:
        raise ValueError(f"Unknown gripper state: {state!r}. Use 'open' or 'close'.")


def rtde_streaming_mode(dense_path):
    """
    Original RTDE streaming execution mode kept as fallback. This preserves the
    current VS Code behaviour if you still need it for testing.
    """
    print("Attempting Connection...")

    rtde_c = None
    rtde_r = None
    rtde_io_c = None

    def connect():
        c = rtde_control.RTDEControlInterface(ROBOT_IP)
        r = rtde_receive.RTDEReceiveInterface(ROBOT_IP)
        io= rtde_io.RTDEIOInterface(ROBOT_IP)
        return c, r, io

    try:
        rtde_c, rtde_r, rtde_io_c= retry_with_prompt(
            connect,
            description=f"RTDE @ {ROBOT_IP}"
        )

        print("Connection successful")

        # ── Gripper initialisation: always start with gripper OPEN ──────────
        print("[Gripper] Initialising → OPEN")
        _set_gripper(rtde_io_c, "open")

        print("\n--> Moving safely to the starting position of the trajectory...")
        first_q = np.array(dense_path[0]["q"])
        first_q_list = first_q.tolist()

        rtde_c.moveJ(first_q_list, speed=0.1, acceleration=0.1)

        input("\nRobot is in position. Press Enter to execute the path... ")
        print(f"Streaming {len(dense_path)} frames via servoJ at 125 Hz...")

        was_dwelling = False

        with tqdm(dense_path, desc="Streaming", unit="frame", dynamic_ncols=True) as pbar:
            for frame in pbar:
                # ── Fire gripper IO command before the servoJ tick ───────────
                if "gripper" in frame:
                    _set_gripper(rtde_io_c, frame["gripper"])

                # Check if this frame is a dwell command
                if frame["motion"] == "dwell":
                    if not was_dwelling:
                        # Cleanly decelerate the joints to a complete rest
                        rtde_c.servoStop()
                        was_dwelling = True
                    
                    # Maintain the 125Hz timing loop without spamming servoJ
                    t_start = rtde_c.initPeriod()
                    rtde_c.waitPeriod(t_start)
                    
                else:
                    # Reset the flag when we resume normal motion
                    was_dwelling = False
                    
                    lookahead = _LOOKAHEAD.get(frame["motion"], _LOOKAHEAD_DEFAULT)
                    t_start = rtde_c.initPeriod()
                    rtde_c.servoJ(frame["q"], 0.0, 0.0, SERVO_DT, lookahead, _SERVO_GAIN)
                    rtde_c.waitPeriod(t_start)

        rtde_c.servoStop()
        print("Trajectory complete.")

    except Exception as e:
        print(f"\n[An error occurred during real robot execution]: {e}")

    finally:
        safe_rtde_shutdown(rtde_c, rtde_r)


if __name__ == "__main__":
    print("Opening file explorer...")
    filename = pick_file()
    print(f"Selected: {filename}\n")

    robot = rtb.models.UR10()
    offset = OFFSET
    q_home = np.array(Q_HOME)

    robot.tool = SE3.Tx(GRIPPER_LENGTH)

    # Same processing flow as the current VS Code version.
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

    if isinstance(joint_trajectory, tuple):
        traj_list = joint_trajectory[0]
    else:
        traj_list = joint_trajectory

    if not traj_list or len(traj_list) == 0:
        raise ValueError("joint_trajectory is empty!")

    dense_path = resample_to_realtime(traj_list, dt=SERVO_DT)
    print(f"Total frames: {len(dense_path)}")
    print(f"Total time:   {len(dense_path) * SERVO_DT:.2f} s")

    # Count by motion type
    from collections import Counter
    print(Counter(f["motion"] for f in dense_path))

    errors = result.get("errors", 0)
    if errors == 0:
        print("\nProgram finished successfully.")
    else:
        unknown = result.get("unknown_codes", [])
        print(f"\nProgram finished with {errors} errors.\nUnknown codes: {unknown}")

    inp = input("Viewer? ")
    if inp.lower() == "y":
        try:
            viewer(robot, q_home, joint_trajectory)
        except KeyboardInterrupt:
            print("\n[Info] Visualization skipped/interrupted by user via terminal (Ctrl+C).")
        except Exception as e:
            print(f"\n[Info] Visualization window was closed or connection lost: {e}")

    print("\nModo de execução:")
    print("  [1] Exportar .script, enviar para o robô e iniciar wrapper .urp")
    print("  [2] Streaming RTDE via servoJ")
    print("  [n] Sair sem enviar para o robô")
    mode = input("Seleciona [1/2/n]: ").strip().lower()

    if mode == "1":
        upload_and_start_robot_program(dense_path)
    elif mode == "2":
        rtde_streaming_mode(dense_path)
    else:
        print("A sair sem executar no robô.")

    sys.exit()