import time
import numpy as np
from tqdm import tqdm
from spatialmath import SE3
import swift
import spatialgeometry as sg
from websockets.exceptions import ConnectionClosedOK
from config import (
    MIN_TRAJ_SIZE, GRIPPER_LENGTH, TOOL_RADIUS,
    RENDER_EVERY, COALESCE_ANGLE,
)
 
 
# ---------------------------------------------------------------------------
# Segment coalescer
# ---------------------------------------------------------------------------
 
class SegmentCoalescer:

    def __init__(self, env: swift.Swift,
                 angle_threshold_deg: float = COALESCE_ANGLE,
                 flush_every: int = 300):
        self.env = env
        self._cos_thresh = np.cos(np.radians(angle_threshold_deg))
        self._flush_every = flush_every
 
        self._start:  np.ndarray | None = None
        self._end:    np.ndarray | None = None
        self._color:  list | None = None
        self._motion: str  | None = None
        self._count = 0          # total arrows drawn so far
 
    def add(self, p1: np.ndarray, p2: np.ndarray, color: list, motion: str) -> None:
        p1, p2 = np.asarray(p1, float), np.asarray(p2, float)
 
        if self._start is None:
            self._start, self._end = p1.copy(), p2.copy()
            self._color, self._motion = color, motion
            return
 
        d_acc = self._end - self._start
        d_new = p2 - self._end          
        len_acc = np.linalg.norm(d_acc)
        len_new = np.linalg.norm(d_new)
 
        can_merge = False
        if motion == self._motion and len_acc > 1e-9 and len_new > 1e-9:
            cos_angle = np.dot(d_acc / len_acc, d_new / len_new)
            can_merge = cos_angle >= self._cos_thresh
 
        if can_merge:
            self._end = p2.copy()       
        else:
            self._flush_current()       
            self._start, self._end = p1.copy(), p2.copy()
            self._color, self._motion = color, motion
 
    def close(self) -> None:
        self._flush_current()
        self.env.step(0)
 
    def _flush_current(self) -> None:
        if self._start is None:
            return
        draw_segment(self.env, self._start, self._end, self._color)
        self._count += 1
        self._start = None
 
    @property
    def segment_count(self) -> int:
        return self._count
 
 
# ---------------------------------------------------------------------------
# Public entry point (Progressive only)
# ---------------------------------------------------------------------------
 
def viewer(robot, q_home, joint_trajectory):
    print("\nLaunching Swift Viewer")
 
    env = swift.Swift()
    env.launch(realtime=False)
    
    env.add(robot)
    robot.q = q_home
    env.step(0)
 
    current_tool_length = joint_trajectory[0].get("tool_length", 0.0) if joint_trajectory else 0.0
    render_len = max(0.001, current_tool_length)
    
    gripper_cyl = sg.Cylinder(radius=0.0295, length=GRIPPER_LENGTH, color=[0.7, 0.7, 0.7])
    
    # Initialize tool_cyl reference safely
    tool_cyl = None
    env.add(gripper_cyl)
    if current_tool_length > 0:
        tool_cyl = sg.Cylinder(radius=TOOL_RADIUS, length=render_len, color=[0.2, 0.2, 0.8])
        env.add(tool_cyl)
        
    coalescer = SegmentCoalescer(env)
    prev_tip = joint_trajectory[0]["tip"] if joint_trajectory else robot.fkine(q_home).t
 
    try:
        for i, frame in enumerate(tqdm(joint_trajectory, desc="Visualizing", smoothing=0.1)):
            tip = frame["tip"]
            is_dwell = frame.get("motion") == "dwell"

            render_len = frame.get("tool_length", 0.0)
            if not np.isclose(render_len, current_tool_length, atol=1e-4):
                if current_tool_length > 0 and tool_cyl is not None:
                    tool_cyl.T = SE3.Trans(0, 0, -99.0)
                current_tool_length = render_len
                if current_tool_length > 0:
                    tool_cyl = sg.Cylinder(radius=TOOL_RADIUS, length=current_tool_length, color=[0.2, 0.2, 0.8])
                    env.add(tool_cyl)

            if np.linalg.norm(tip - prev_tip) > MIN_TRAJ_SIZE:
                coalescer.add(prev_tip, tip, _motion_color(frame["motion"]), frame["motion"])
                prev_tip = tip.copy()

            # Force render for dwells, otherwise use the skip-rule
            if is_dwell or i % RENDER_EVERY == 0 or i == len(joint_trajectory) - 1:
                robot.q = frame["q"]
                T_tcp = robot.fkine(robot.q)

                T_gripper_center = T_tcp * SE3.Tx(GRIPPER_LENGTH / 2) * SE3.Ry(np.pi / 2)
                gripper_cyl.T = T_gripper_center

                if current_tool_length > 0 and tool_cyl is not None:
                    T_tool_center = T_tcp * SE3.Tx(GRIPPER_LENGTH + current_tool_length / 2) * SE3.Ry(np.pi / 2)
                    tool_cyl.T = T_tool_center

                env.step(0)

                if is_dwell:
                    # Cap the visible pause so you don't slow down playback excessively
                    visible_pause = min(frame.get("duration", 0.0), 0.5)
                    if visible_pause > 0:
                        time.sleep(visible_pause)
 
    except ConnectionClosedOK:
        tqdm.write("\n[Info] Viewer closed by user.")
    except Exception as e:
        tqdm.write(f"\n[Info] Visualization stopped: {e}")
    finally:
        coalescer.close()
        tqdm.write("Playback session ended.")
 
    _hold(env)
 
 
# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
 
def _motion_color(motion: str) -> list: 
    if motion == "rapid":
        return [1.0, 0.0, 0.0, 0.3]      
    elif motion == "tool_change":
        return [1.0, 0.55, 0.0, 0.8]     
    else:
        return [0.0, 0.4, 1.0, 1.0]      
 
 
def _hold(env):
    tqdm.write("Viewer running — press Ctrl+C to exit.")
    try:
        while True:
            env.step(0.1)
    except (KeyboardInterrupt, ConnectionClosedOK):
        tqdm.write("Viewer closed.")
 
 
def draw_segment(env, p1, p2, color):
    p1, p2 = np.asarray(p1, float), np.asarray(p2, float)
    diff   = p2 - p1
    length = np.linalg.norm(diff)
    if length < 1e-6:
        return
 
    arrow = sg.Arrow(length=length, radius=0.0,
                     head_length=0.0, head_radius=0.0, color=color[:3])
 
    z    = np.array([0.0, 0.0, 1.0])
    unit = diff / length
    axis = np.cross(z, unit)
    dot  = float(np.dot(z, unit))
 
    if np.linalg.norm(axis) < 1e-6:
        rot = SE3() if dot > 0 else SE3.Rx(np.pi)
    else:
        angle = np.arccos(np.clip(dot, -1.0, 1.0))
        rot   = SE3.AngleAxis(angle, axis / np.linalg.norm(axis))
 
    arrow.T = SE3.Trans(p1) * rot
    env.add(arrow)