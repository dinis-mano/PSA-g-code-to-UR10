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

# The generated script is uploaded here. The PolyScope wrapper .urp must have
# a Script node in "File" mode pointing to this exact file.
REMOTE_SCRIPT_PATH = "/programs/generated_gcode_program.script"
REMOTE_SCRIPT_FILENAME = "generated_gcode_program.script"

# This .urp must already exist on the robot. Create it once on the pendant:
# Program -> Script node -> File -> /programs/generated_gcode_program.script
WRAPPER_URP_PROGRAM = "gcode_runner.urp"

SERVO_DT = 0.008  # 125 Hz, suitable for classic UR10/CB-series timing


def safe_rtde_shutdown(rtde_c, rtde_r, robot_ip):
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


def resample_to_realtime(sparse_traj, dt=0.008, MAX_JOINT_VEL=0.1):
    """
    Expands a sparse trajectory into a dense array of exact dt (0.008s) steps.
    Dynamically caps joint velocities by stretching the timeline if a rapid
    movement attempts to exceed MAX_JOINT_VEL (rad/s).
    """
    if not sparse_traj:
        return []

    dense_path = []

    # 1. Construção da linha temporal original
    total_time = 0.0
    timeline = []
    for frame in sparse_traj:
        total_time += frame.get("dt", 0.02)
        timeline.append((total_time, frame))

    sparse_times = [t for t, _ in timeline]
    
    # Extração otimizada das juntas para uma matriz NumPy (evita loops redundantes)
    sparse_q_matrix = np.array([f["q"] for _, f in timeline], dtype=float)
    num_joints = sparse_q_matrix.shape[1]

    # Pré-calcula os passos de tempo exatos para que o tqdm saiba o tamanho total
    # O acréscimo de dt/2 serve para garantir que o limite superior é incluído sem erros de precisão float
    t_steps = np.arange(0.0, total_time + (dt / 2.0), dt)
    raw_dense_q = []

    # --- BARRA DE PROGRESSO 1: Interpolação Temporal ---
    for t_current in tqdm(t_steps, desc="1/2 - A interpolar para 125Hz", smoothing=0.1, leave=False):
        q_interp = np.zeros(num_joints, dtype=float)
        for j in range(num_joints):
            # Interpolação direta usando a coluna da matriz correspondente à junta
            q_interp[j] = np.interp(t_current, sparse_times, sparse_q_matrix[:, j])
        raw_dense_q.append(q_interp)

    if not raw_dense_q:
        return []

    # Adiciona o frame inicial
    dense_path.append({
        "q": raw_dense_q[0],
        "motion": sparse_traj[0].get("motion", "linear"),
    })

    # --- BARRA DE PROGRESSO 2: Correção e Limitação de Velocidades ---
    for idx in tqdm(range(1, len(raw_dense_q)), desc="2/2 - A corrigir velocidades", smoothing=0.1, leave=True):
        q_prev = dense_path[-1]["q"]
        q_next = raw_dense_q[idx]

        # Calcula a velocidade angular real exigida neste passo de 8ms
        delta_q = q_next - q_prev
        joint_vels = np.abs(delta_q) / dt
        max_requested_vel = np.max(joint_vels)

        # Se ultrapassar o limite, aplica o Time-Stretching (estica o tempo)
        if max_requested_vel > MAX_JOINT_VEL:
            stretch_factor = np.ceil(max_requested_vel / MAX_JOINT_VEL)
            num_extra_steps = int(stretch_factor)

            for step in range(1, num_extra_steps + 1):
                fraction = step / num_extra_steps
                q_sub = q_prev + (delta_q * fraction)
                dense_path.append({
                    "q": q_sub,
                    "motion": "rapid_limited",
                })
        else:
            dense_path.append({
                "q": q_next,
                "motion": "normal",
            })

    return dense_path


def upload_and_start_robot_program(dense_path, local_output_dir="generated_programs"):
    """
    Export the dense trajectory to a URScript file, upload it to /programs on
    the robot, then load and play the existing PolyScope wrapper .urp.

    Required one-time pendant setup:
        Create /programs/gcode_runner.urp with a Script node in File mode
        pointing to /programs/generated_gcode_program.script.
    """
    if not dense_path:
        raise ValueError("dense_path is empty. Cannot export/upload program.")

    output_dir = Path(local_output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    local_script = output_dir / REMOTE_SCRIPT_FILENAME

    print("\n[1/4] A gerar ficheiro URScript local...")
    script_path = write_servoj_script(
        dense_path,
        local_script,
        servo_dt=SERVO_DT,
        movej_speed=0.10,
        movej_acceleration=0.10,
        lookahead_time=0.10,
        gain=300,
    )

    print(f"      Ficheiro criado: {script_path}")
    print(f"      Frames exportadas: {len(dense_path)}")

    print("\n[2/4] Estado atual do robô via Dashboard:")
    try:
        print("      robotmode:", dashboard_robot_mode(ROBOT_IP))
        print("      safetystatus:", dashboard_safety_status(ROBOT_IP))
        print("      programState:", dashboard_program_state(ROBOT_IP))
    except Exception as exc:
        print(f"      [Aviso] Não foi possível ler o Dashboard ainda: {exc}")

    print(f"\n[3/4] A carregar {REMOTE_SCRIPT_FILENAME} para o robô ({UPLOAD_METHOD.upper()})...")

    if UPLOAD_METHOD.lower() == "sftp":
        password = getpass(f"Password SFTP do robô para o utilizador '{SFTP_USERNAME}': ")
        msg = upload_file_sftp(
            script_path,
            ROBOT_IP,
            REMOTE_SCRIPT_PATH,
            username=SFTP_USERNAME,
            password=password,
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


def run_old_rtde_streaming_mode(joint_trajectory):
    """
    Original RTDE streaming execution mode kept as fallback. This preserves the
    current VS Code behaviour if you still need it for testing.
    """
    print("Attempting Connection...")

    rtde_c = None
    rtde_r = None

    try:
        rtde_c = rtde_control.RTDEControlInterface(ROBOT_IP)
        rtde_r = rtde_receive.RTDEReceiveInterface(ROBOT_IP)

        print("Connection successful")
        input("Start Program? ")

        print("Current joints:", rtde_r.getActualQ())

        if isinstance(joint_trajectory, tuple):
            traj_list = joint_trajectory[0]
        else:
            traj_list = joint_trajectory

        if not traj_list or len(traj_list) == 0:
            raise ValueError("joint_trajectory is empty!")

        dense_path = resample_to_realtime(traj_list, dt=SERVO_DT)

        print("\n--> Moving safely to the starting position of the trajectory...")
        first_q = np.array(dense_path[0]["q"])
        first_q_list = first_q.tolist()

        rtde_c.moveJ(first_q_list, speed=0.1, acceleration=0.1)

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
        safe_rtde_shutdown(rtde_c, rtde_r, ROBOT_IP)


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

    errors = result.get("errors", 0)
    if errors == 0:
        print("\nProgram finished successfully.")
    else:
        unknown = result.get("unknown_codes", [])
        print(f"\nProgram finished with {errors} errors.\nUnknown codes: {unknown}")

    inp = input("Viewer? ")
    if inp.lower() == "y":
        try:
            print("\nLaunching Swift Viewer...")
            viewer(robot, q_home, joint_trajectory)
        except KeyboardInterrupt:
            print("\n[Info] Visualization skipped/interrupted by user via terminal (Ctrl+C).")
        except Exception as e:
            print(f"\n[Info] Visualization window was closed or connection lost: {e}")

    if isinstance(joint_trajectory, tuple):
        traj_list = joint_trajectory[0]
    else:
        traj_list = joint_trajectory

    if not traj_list or len(traj_list) == 0:
        raise ValueError("joint_trajectory is empty!")

    print("\nModo de execução:")
    print("  [1] Exportar .script, enviar para o robô e iniciar wrapper .urp")
    print("  [2] Streaming RTDE via servoJ")
    print("  [n] Sair sem enviar para o robô")
    mode = input("Seleciona [1/2/n]: ").strip().lower()

    if mode == "1":
        dense_path = resample_to_realtime(traj_list, dt=SERVO_DT)
        upload_and_start_robot_program(dense_path)
    elif mode == "2":
        run_old_rtde_streaming_mode(joint_trajectory)
    else:
        print("A sair sem executar no robô.")

    sys.exit()
