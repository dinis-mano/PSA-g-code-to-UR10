import numpy as np
import roboticstoolbox as rtb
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
    ):
    
    env = swift.Swift()
    env.launch(realtime=True)
    env.add(robot)
    robot.q = q_home
    
    prev_tip_pos = robot.fkine(robot.q).t
    env.step(0.1)
    time.sleep(2)

    try:
        for frame in tqdm(joint_trajectory, desc="Visualizing", smoothing=0.1):

            t_start = time.perf_counter() # Get start time
            robot.q = frame["q"]
            current_tip_pos = robot.fkine(robot.q).t

            # Only draw if we've moved significantly (1mm)
            if np.linalg.norm(current_tip_pos - prev_tip_pos) > 0.001:
                # [M06] Colour coding by motion type:
                #   rapid       → faint red
                #   linear/arc  → solid blue
                #   tool_change → solid orange
                if frame["motion"] == "rapid":
                    line_color = [1.0, 0.0, 0.0, 0.3]   # RGBA faint red
                elif frame["motion"] == "tool_change":
                    line_color = [1.0, 0.55, 0.0, 0.8]  # RGBA orange
                else:
                    line_color = [0.0, 0.4, 1.0, 1.0]   # RGBA solid blue

                draw_segment(env, prev_tip_pos, current_tip_pos, line_color)
                prev_tip_pos = current_tip_pos.copy()

            env.step(frame["dt"])

            #Add delay so that dt is correct
            elapsed = time.perf_counter() - t_start
            remaining = frame["dt"] - elapsed
            if remaining > 0:
                time.sleep(remaining)
    
    except ConnectionClosedOK:
        tqdm.write("\n[Info] Viewer closed by user.")
    except Exception as e:
        tqdm.write(f"\n[Info] Visualization stopped: {e}")
    finally:
        tqdm.write("Playback session ended.")

    tqdm.write("Viewer running — press Ctrl+C to exit.")

    try:
        while True:
            env.step(0.1)
    except (KeyboardInterrupt, ConnectionClosedOK):
        tqdm.write("Viewer closed.")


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
