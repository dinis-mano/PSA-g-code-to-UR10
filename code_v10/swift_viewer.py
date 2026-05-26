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
        self._count = 0          
 
    def add(self, p1: np.ndarray, p2: np.ndarray,
            color: list, motion: str) -> None:
        p1, p2 = np.asarray(p1, float), np.asarray(p2, float)
        if self._start is None:
            self._start = p1
            self._end   = p2
            self._color = color
            self._motion = motion
            return
 
        d1 = self._end - self._start
        d2 = p2 - self._end
        n1 = np.linalg.norm(d1)
        n2 = np.linalg.norm(d2)
 
        if n1 < 1e-6:
            self._start = p1
            self._end   = p2
            self._color = color
            self._motion = motion
            return
        if n2 < 1e-6:
            return
 
        cos_a = np.dot(d1, d2) / (n1 * n2)
        if (cos_a >= self._cos_thresh) and (self._motion == motion) and (self._color == color):
            self._end = p2
        else:
            self.flush()
            self._start = p1
            self._end   = p2
            self._color = color
            self._motion = motion
 
    def flush(self) -> None:
        if self._start is not None and self._end is not None:
            draw_segment(self.env, self._start, self._end, self._color)
            self._count += 1
            if self._count % self._flush_every == 0:
                self.env.step(0.001)
        self._start  = None
        self._end    = None
        self._color  = None
        self._motion = None
 
 
# ---------------------------------------------------------------------------
# Helpers & core loops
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
    if length < 1e-5: 
        return
 
    arrow = sg.Arrow(length=length, radius=0,
                     head_length=0, head_radius=0,
                     color=color)
 
    z_axis = np.array([0, 0, 1])
    if length > 1e-6:
        direction = diff / length
        cross_p   = np.cross(z_axis, direction)
        dot_p     = np.dot(z_axis, direction)
        if np.linalg.norm(cross_p) < 1e-6:
            if dot_p < 0:
                R = -np.eye(3)
                R[0, 0] = 1.0
            else:
                R = np.eye(3)
        else:
            s = np.linalg.norm(cross_p)
            c = dot_p
            v = cross_p
            V_skew = np.array([
                [0, -v[2], v[1]],
                [v[2], 0, -v[0]],
                [-v[1], v[0], 0]
            ])
            R = np.eye(3) + V_skew + (V_skew @ V_skew) * ((1.0 - c) / (s ** 2))
 
        T = SE3.Rt(R, p1)
        arrow.T = T
        env.add(arrow)
 
 
def viewer(robot, q_home, joint_trajectory: list):
    """
    Renders the robot execution path within the Swift simulation environment.
    """
    if not joint_trajectory:
        print("\n[Error] Joint trajectory list is empty. Cannot visualize.")
        return

    print("\nLaunching Swift simulation environment...")
    env = swift.Swift()
    env.launch(realtime=False)  # Launched non-blocking to prevent thread deadlocks
 
    robot.q = q_home
    env.add(robot)
 
    # Create Tool Holder Cylinder
    holder_length = GRIPPER_LENGTH if GRIPPER_LENGTH > 0 else 0.10112
    holder = sg.Cylinder(
        radius=TOOL_RADIUS * 1.5,
        length=holder_length,
        color=[0.3, 0.3, 0.3, 0.9]
    )
    env.add(holder)
 
    # Create Active Pen Tool Cylinder
    tool_visual = sg.Cylinder(
        radius=TOOL_RADIUS,
        length=0.01,
        color=[0.1, 0.8, 0.2, 0.9]
    )
    env.add(tool_visual)
 
    coalescer = SegmentCoalescer(env)
    prev_tip  = None
    simulated_robot_time = 0.0
 
    # Process the trajectory frames
    for idx, frame in enumerate(tqdm(joint_trajectory, desc="Simulating Path")):
        robot.q = frame["q"]
        T_flange = robot.fkine(frame["q"])
        tool_length = frame.get("tool_length", 0.0)
 
        # Update Tool Holder Pose
        holder.T = T_flange * SE3.Tx(holder_length / 2) * SE3.Ry(90, "deg")
 
        # Update Tool Mesh Pose
        if tool_length > 0:
            tool_visual.length = tool_length
            tool_visual.T = T_flange * SE3.Tx(holder_length + (tool_length / 2)) * SE3.Ry(90, "deg")
        else:
            tool_visual.length = 0.001
            tool_visual.T = T_flange * SE3.Ry(90, "deg")
 
        # Handle Path Line Segment Accumulation
        current_tip = np.asarray(frame["tip"])
        motion      = frame.get("motion", "linear")
 
        if prev_tip is not None and motion != "rapid" and motion != "dwell":
            color = _motion_color(motion)
            coalescer.add(prev_tip, current_tip, color, motion)
 
        prev_tip = current_tip
 
        # Render step synchronization
        if idx % RENDER_EVERY == 0:
            dt = frame.get("dt", frame.get("duration", 0.02))
            simulated_robot_time += dt
            env.step(dt)
 
    coalescer.flush()
    env.step()
    print(f"\nSimulation trajectory trace complete. Total path time: {simulated_robot_time:.2f}s")
    _hold(env)