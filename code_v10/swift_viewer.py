import numpy as np
from tqdm import tqdm
from spatialmath import SE3
import swift
import spatialgeometry as sg
import time
from websockets.exceptions import ConnectionClosedOK
from config import MIN_TRAJ_SIZE


def viewer(robot, q_home, joint_trajectory):

    # --- Escolha do modo de desenho ---
    print("\nDrawing mode:")
    print("  [1] Progressive (draw as robot moves)")
    print("  [2] Draw trajectory (full trajectory without robot movement)")
    choice = input("Select [1/2]: ").strip()

    env = swift.Swift()
    env.launch(realtime=True)
    env.add(robot)
    robot.q = q_home
    env.step(0.1)

    if choice == "2":
        _predraw(env, robot, q_home, joint_trajectory)
    else:
        time.sleep(2)
        _progressive(env, robot, q_home, joint_trajectory)


def _predraw(env, robot, q_home, joint_trajectory):
    """Pré-desenha todo o trajeto sem animação do robô."""
    prev_tip = joint_trajectory[0]["tip"] if joint_trajectory else robot.fkine(q_home).t

    for i, frame in enumerate(tqdm(joint_trajectory, desc="Drawing trajectory", smoothing=0.1)):
        tip = frame["tip"]
        if np.linalg.norm(tip - prev_tip) > MIN_TRAJ_SIZE:
            color = [1.0, 0.0, 0.0, 0.3] if frame["motion"] == "rapid" else [0.0, 0.4, 1.0, 1.0]
            draw_segment(env, prev_tip, tip, color)
            prev_tip = tip.copy()

        if i % 50 == 0:
            env.step(0)  # ← flush para o browser sem avançar o tempo

    tqdm.write("Trajectory complete.")
    _hold(env)


def _progressive(env, robot, q_home, joint_trajectory):
    RENDER_EVERY = 3
    prev_tip = joint_trajectory[0]["tip"] if joint_trajectory else robot.fkine(q_home).t

    # Criar cilindro da ferramenta uma vez
    tool_cyl = sg.Cylinder(radius=0.0295, length=0.10112, color=[0.7, 0.7, 0.7])
    env.add(tool_cyl)

    try:
        t_wall = time.perf_counter()

        for i, frame in enumerate(tqdm(joint_trajectory, desc="Visualizing", smoothing=0.1)):
            robot.q = frame["q"]
            tip = frame["tip"]

            if np.linalg.norm(tip - prev_tip) > 0.003:
                color = [1.0, 0.0, 0.0, 0.3] if frame["motion"] == "rapid" else [0.0, 0.4, 1.0, 1.0]
                draw_segment(env, prev_tip, tip, color)
                prev_tip = tip.copy()

            if i % RENDER_EVERY == 0:
                T_tcp = robot.fkine(robot.q)  # já inclui o tool offset → ponta do cilindro
                T_cyl_center = T_tcp * SE3.Tx(0.10112/2)* SE3.Ry(np.pi / 2)  # rotação e transformação para correct tool position
                tool_cyl.T = T_cyl_center
                env.step(frame["dt"] * RENDER_EVERY)

            if env.realtime:
                t_wall += frame["dt"]
                remaining = t_wall - time.perf_counter()
                if remaining > 0:
                    time.sleep(remaining)
            else:
                t_wall = time.perf_counter()

    except ConnectionClosedOK:
        tqdm.write("\n[Info] Viewer closed by user.")
    except Exception as e:
        tqdm.write(f"\n[Info] Visualization stopped: {e}")
    finally:
        tqdm.write("Playback session ended.")

    _hold(env)


def _hold(env):
    tqdm.write("Viewer running — press Ctrl+C to exit.")
    try:
        while True:
            env.step(0.1)
    except (KeyboardInterrupt, ConnectionClosedOK):
        tqdm.write("Viewer closed.")


def draw_segment(env, p1, p2, color):
    p1, p2 = np.array(p1), np.array(p2)
    diff   = p2 - p1
    length = np.linalg.norm(diff)
    if length < 1e-6:
        return

    arrow = sg.Arrow(length=length, radius=0, head_length=0, head_radius=0, color=color[:3])

    z    = np.array([0, 0, 1])
    axis = np.cross(z, diff / length)
    dot  = np.dot(z, diff / length)
    if np.linalg.norm(axis) < 1e-6:
        rot = SE3() if dot > 0 else SE3.Rx(np.pi)
    else:
        angle = np.arccos(np.clip(dot, -1, 1))
        rot   = SE3.AngleAxis(angle, axis / np.linalg.norm(axis))

    arrow.T = SE3.Trans(p1) * rot
    env.add(arrow)