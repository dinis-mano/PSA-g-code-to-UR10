import numpy as np
from tqdm import tqdm
from spatialmath import SE3
import swift
import spatialgeometry as sg
import time
import asyncio
import websockets
from websockets.exceptions import ConnectionClosedOK

class MyServer:
    async def serve(self, websocket):
        async for msg in websocket:
            await websocket.send(msg)

    async def run(self, host="localhost", port=8765):
        async with websockets.serve(self.serve, host, port):
            print(f"WS server em ws://{host}:{port}")
            await asyncio.Future()  # corre para sempre

def viewer(
    robot,
    q_home,
    joint_trajectory,
    progress_callback=None,
    message_callback=None,
    stop_callback=None,
):
    def log(msg: str) -> None:
        if message_callback is not None:
            message_callback(msg)
        else:
            tqdm.write(msg)

    env = swift.Swift()
    env.launch(realtime=True)

    log("Waiting for Swift browser to connect...")
    time.sleep(8)

    robot.q = q_home
    env.add(robot)
    total_frames = len(joint_trajectory)

    for _ in range(20):
        env.step(0.05)
        time.sleep(0.05)

    prev_tip_pos = robot.fkine(robot.q).t.copy()

    try:
        for frame_index, frame in enumerate(
            tqdm(joint_trajectory, desc="Visualizing", smoothing=0.1),
            start=1,
        ):
            if stop_callback is not None and stop_callback():
                log("[Info] Viewer stopped by user.")
                break

            t_start = time.perf_counter()
            robot.q = frame["q"]
            current_tip_pos = robot.fkine(robot.q).t

            if progress_callback is not None:
                progress_callback(frame_index, total_frames, current_tip_pos)

            if np.linalg.norm(current_tip_pos - prev_tip_pos) > 0.001:
                if frame["motion"] == "rapid":
                    line_color = [1.0, 0.0, 0.0, 0.3]
                else:
                    line_color = [0.0, 0.4, 1.0, 1.0]

                draw_segment(env, prev_tip_pos, current_tip_pos, line_color)
                prev_tip_pos = current_tip_pos.copy()

            env.step(frame["dt"])

            elapsed = time.perf_counter() - t_start
            remaining = frame["dt"] - elapsed
            if remaining > 0:
                time.sleep(remaining)

    except ConnectionClosedOK:
        log("[Info] Viewer closed by user.")
    except Exception as e:
        log(f"[Info] Visualization stopped: {e}")
    finally:
        log("Playback session ended.")

    log("Keeping Swift scene open for 10 seconds...")
    for _ in range(100):
        if stop_callback is not None and stop_callback():
            break
        env.step(0.1)
        time.sleep(0.1)

    log("Viewer closed.")

def draw_segment(env, p1, p2, color):
    """Draw a thin cylinder between two 3D points to simulate a line."""
    p1, p2 = np.array(p1), np.array(p2)
    diff   = p2 - p1
    length = np.linalg.norm(diff)
    if length < 1e-6:
        return

    mid = (p1 + p2) / 2

    # Cylinder default axis is Z; rotate it to align with diff
    z    = np.array([0, 0, 1])
    axis = np.cross(z, diff / length)
    dot  = np.dot(z, diff / length)
    if np.linalg.norm(axis) < 1e-6:
        # Already aligned (or anti-aligned) with Z
        rot = SE3() if dot > 0 else SE3.Rx(np.pi)
    else:
        angle = np.arccos(np.clip(dot, -1, 1))
        rot   = SE3.AngleAxis(angle, axis / np.linalg.norm(axis))

    cyl   = sg.Cylinder(radius=0.0005, length=length, color=color)
    cyl.T = SE3.Trans(mid) * rot
    env.add(cyl)
