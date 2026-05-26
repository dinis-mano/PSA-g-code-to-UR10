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
 
    # ------------------------------------------------------------------
    def add(self, p1: np.ndarray, p2: np.ndarray,
            color: list, motion: str) -> None:
        """Add a new micro-segment, coalescing with the current one if
        it is collinear and has the same motion type."""
        p1, p2 = np.asarray(p1, float), np.asarray(p2, float)
 
        if self._start is None:
            # First segment — just record it
            self._start, self._end = p1.copy(), p2.copy()
            self._color, self._motion = color, motion
            return
 
        # Direction of the accumulated segment and the incoming micro-segment
        d_acc = self._end - self._start
        d_new = p2 - self._end          # continues from current end
        len_acc = np.linalg.norm(d_acc)
        len_new = np.linalg.norm(d_new)
 
        # Merge if: same motion type AND nearly collinear
        can_merge = False
        if motion == self._motion and len_acc > 1e-9 and len_new > 1e-9:
            cos_angle = np.dot(d_acc / len_acc, d_new / len_new)
            can_merge = cos_angle >= self._cos_thresh
 
        if can_merge:
            self._end = p2.copy()       # just extend the current segment
        else:
            self._flush_current()       # commit current, start a new one
            self._start, self._end = p1.copy(), p2.copy()
            self._color, self._motion = color, motion
 
    # ------------------------------------------------------------------
    def close(self) -> None:
        """Flush the last accumulated segment and do a final env.step."""
        self._flush_current()
        self.env.step(0)
 
    # ------------------------------------------------------------------
    def _flush_current(self) -> None:
        if self._start is None:
            return
        draw_segment(self.env, self._start, self._end, self._color)
        self._count += 1
        self._start = None
        # Periodic flush to the browser so it doesn't go stale for too long
        if self._count % self._flush_every == 0:
            self.env.step(0)
 
    # ------------------------------------------------------------------
    @property
    def segment_count(self) -> int:
        return self._count
 
 
# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------
 
def viewer(robot, q_home, joint_trajectory):
    print("\nVisualization mode:")
    print("  [1] Progressive — draw path as robot moves  (Unpaced/Max Speed)")
    print("  [2] Pre-draw    — draw full path first, then animate robot  [recommended]")
    choice = input("Select [1/2]: ").strip()
 
    env = swift.Swift()
    env.launch(realtime=False)  # Disabled clock pacing at engine launch level
    env.add(robot)
    robot.q = q_home
    env.step(0)
 
    if choice == "2":
        _hybrid(env, robot, q_home, joint_trajectory)
    else:
        _progressive(env, robot, q_home, joint_trajectory)
 

# ---------------------------------------------------------------------------
# Mode 2 — pre-draw (recommended)
# ---------------------------------------------------------------------------
 
def _hybrid(env, robot, q_home, joint_trajectory):
    # Get initial tool parameters safely
    current_tool_length = joint_trajectory[0].get("tool_length", 0.0) if joint_trajectory else 0.0
    render_len = max(0.001, current_tool_length)

    # Initialize visual objects
    gripper_cyl = sg.Cylinder(radius=0.0295, length=GRIPPER_LENGTH, color=[0.7, 0.7, 0.7])
    tool_cyl = sg.Cylinder(radius=TOOL_RADIUS, length=render_len, color=[0.2, 0.2, 0.8])
    
    env.add(gripper_cyl)
    if current_tool_length > 0:
        env.add(tool_cyl)

    # 1. PRE-DRAWING PHASE
    tqdm.write("\nPre-drawing trajectory...")
    robot.q = q_home 
    
    prev_tip = joint_trajectory[0]["tip"] if joint_trajectory else robot.fkine(q_home).t
    coalescer = SegmentCoalescer(env)

    for frame in tqdm(joint_trajectory, desc="Drawing path"):
        tip = frame["tip"]
        if np.linalg.norm(tip - prev_tip) > MIN_TRAJ_SIZE:
            color = _motion_color(frame["motion"])
            coalescer.add(prev_tip, tip, color, frame["motion"])
            prev_tip = tip.copy()
            
    coalescer.close()
    
    # 2. ANIMATION PHASE
    tqdm.write("Animation starting...")

    try:
        for i, frame in enumerate(tqdm(joint_trajectory, desc="Simulating")):
            robot.q = frame["q"]

            # Graphics Update Stride
            if i % RENDER_EVERY == 0 or i == len(joint_trajectory) - 1:
                
                # Check for tool updates safely via substitution (no mutation)
                render_len = frame.get("tool_length", 0.0)
                if not np.isclose(render_len, current_tool_length, atol=1e-4):
                    if current_tool_length > 0:
                        try:
                            env.remove(tool_cyl)
                        except Exception:
                            pass
                    
                    current_tool_length = render_len
                    if current_tool_length > 0:
                        tool_cyl = sg.Cylinder(radius=TOOL_RADIUS, length=current_tool_length, color=[0.2, 0.2, 0.8])
                        env.add(tool_cyl)

                # Compute Forward Kinematics
                T_tcp = robot.fkine(robot.q)

                # Map Gripper Center Pose
                T_gripper_center = T_tcp * SE3.Tx(GRIPPER_LENGTH / 2) * SE3.Ry(np.pi / 2)
                gripper_cyl.T = T_gripper_center

                # Map Tool Tip Center Pose
                if current_tool_length > 0:
                    T_tool_center = T_tcp * SE3.Tx(GRIPPER_LENGTH + current_tool_length / 2) * SE3.Ry(np.pi / 2)
                    tool_cyl.T = T_tool_center

                # env.step(0) updates browser canvas assets instantly without timer calculations
                env.step(0)

    except ConnectionClosedOK:
        tqdm.write("\n[Info] Viewer closed by user.")
    except Exception as e:
        tqdm.write(f"\n[Info] Visualization stopped: {e}")
    finally:
        tqdm.write("Playback session ended.")
 
    _hold(env)
 
 
# ---------------------------------------------------------------------------
# Mode 1 — progressive (with coalescing)
# ---------------------------------------------------------------------------
 
def _progressive(env, robot, q_home, joint_trajectory):
    current_tool_length = joint_trajectory[0].get("tool_length", 0.0) if joint_trajectory else 0.0
    render_len = max(0.001, current_tool_length)
    
    gripper_cyl = sg.Cylinder(radius=0.0295, length=GRIPPER_LENGTH, color=[0.7, 0.7, 0.7])
    tool_cyl  = sg.Cylinder(radius=TOOL_RADIUS, length=render_len, color=[0.2, 0.2, 0.8])
    
    env.add(gripper_cyl)
    if current_tool_length > 0:
        env.add(tool_cyl)
        
    coalescer = SegmentCoalescer(env)
    prev_tip = joint_trajectory[0]["tip"] if joint_trajectory else robot.fkine(q_home).t
 
    try:
        for i, frame in enumerate(tqdm(joint_trajectory, desc="Visualizing", smoothing=0.1)):
            robot.q = frame["q"]
            tip = frame["tip"]
            
            # Check for tool updates safely via substitution (no mutation)
            render_len = frame.get("tool_length", 0.0)
            if not np.isclose(render_len, current_tool_length, atol=1e-4):
                if current_tool_length > 0:
                    try:
                        env.remove(tool_cyl)
                    except Exception:
                        pass
                
                current_tool_length = render_len
                if current_tool_length > 0:
                    tool_cyl = sg.Cylinder(radius=TOOL_RADIUS, length=current_tool_length, color=[0.2, 0.2, 0.8])
                    env.add(tool_cyl)
 
            # Progressive vector path segment collection
            if np.linalg.norm(tip - prev_tip) > MIN_TRAJ_SIZE:
                coalescer.add(prev_tip, tip, _motion_color(frame["motion"]), frame["motion"])
                prev_tip = tip.copy()
 
            # Graphics Rendering Stride
            if i % RENDER_EVERY == 0 or i == len(joint_trajectory) - 1:
                T_tcp = robot.fkine(robot.q)
                
                T_gripper_center = T_tcp * SE3.Tx(GRIPPER_LENGTH / 2) * SE3.Ry(np.pi / 2)
                gripper_cyl.T = T_gripper_center

                if current_tool_length > 0:
                    T_tool_center = T_tcp * SE3.Tx(GRIPPER_LENGTH + current_tool_length / 2) * SE3.Ry(np.pi / 2)
                    tool_cyl.T = T_tool_center
                
                # Push elements instantly to WebGL with 0 timer delays
                env.step(0)
 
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
        return [1.0, 0.0, 0.0, 0.3]      # Red for Rapid
    elif motion == "tool_change":
        return [1.0, 0.55, 0.0, 0.8]     # Orange for Tool Change
    else:
        return [0.0, 0.4, 1.0, 1.0]      # Blue for normal cutting lines
 
 
def _hold(env):
    tqdm.write("Viewer running — press Ctrl+C to exit.")
    try:
        while True:
            env.step(0.1)
    except (KeyboardInterrupt, ConnectionClosedOK):
        tqdm.write("Viewer closed.")
 
 
def draw_segment(env, p1, p2, color):
    """Draw a single line segment as a zero-thickness Arrow line."""
    p1, p2 = np.asarray(p1, float), np.asarray(p2, float)
    diff   = p2 - p1
    length = np.linalg.norm(diff)
    if length < 1e-6:
        return
 
    # Radius, head_length, and head_radius are set to 0 to look like thin lines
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