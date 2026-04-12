import numpy as np
from tqdm import tqdm
from spatialmath import SE3
import swift
import spatialgeometry as sg
import time
from websockets.exceptions import ConnectionClosedOK
from config import (
    MIN_TRAJ_SIZE, GRIPPER_LENGTH, TOOL_LENGTH, TOOL_RADIUS,
    RENDER_EVERY, COALESCE_ANGLE,
)
 
 
# ---------------------------------------------------------------------------
# Segment coalescer
# ---------------------------------------------------------------------------
 
class SegmentCoalescer:
    """
    Merges consecutive near-collinear, same-motion segments into a single Arrow.
 
    WHY THIS MATTERS
    ----------------
    Swift serialises the full scene state over WebSocket on every env.step().
    Each sg.Arrow is a permanent scene object, so as they accumulate the
    payload grows and rendering slows progressively.  A typical straight-line
    G-code move is broken into dozens of IK sub-steps; without coalescing that
    becomes dozens of arrows.  With coalescing it becomes one.
 
    NO APPROXIMATION — the robot still executes every IK-solved joint config;
    only the *drawn* lines are simplified.
    """
 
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
    print("  [1] Progressive — draw path as robot moves  (may slow for long paths)")
    print("  [2] Pre-draw    — draw full path, then hold (no robot animation)")
    print("  [3] Hybrid      — draw full path first, then animate robot  [recommended]")
    choice = input("Select [1/2/3]: ").strip()
 
    env = swift.Swift()
    env.launch(realtime=True)
    env.add(robot)
    robot.q = q_home
    env.step(0)
 
    if choice == "2":
        _predraw(env, robot, q_home, joint_trajectory)
    elif choice == "3":
        _hybrid(env, robot, q_home, joint_trajectory)
    else:
        time.sleep(2)
        _progressive(env, robot, q_home, joint_trajectory)
 
 
# ---------------------------------------------------------------------------
# Mode 2 — pre-draw only
# ---------------------------------------------------------------------------
 
def _predraw(env, robot, q_home, joint_trajectory):
    """Draw the complete coalesced trajectory without animating the robot."""
    prev_tip = joint_trajectory[0]["tip"] if joint_trajectory else robot.fkine(q_home).t
    coalescer = SegmentCoalescer(env)
 
    for frame in tqdm(joint_trajectory, desc="Drawing trajectory", smoothing=0.1):
        tip = frame["tip"]
        if np.linalg.norm(tip - prev_tip) > MIN_TRAJ_SIZE:
            color = _motion_color(frame["motion"])
            coalescer.add(prev_tip, tip, color, frame["motion"])
            prev_tip = tip.copy()
 
    coalescer.close()
    tqdm.write(f"Trajectory drawn — {coalescer.segment_count} merged segments.")
    _hold(env)
 
 
# ---------------------------------------------------------------------------
# Mode 3 — hybrid (recommended)
# ---------------------------------------------------------------------------
 
def _hybrid(env, robot, q_home, joint_trajectory):
    """
    Phase 1: Pre-draw all trajectory lines (coalesced) into the scene.
    Phase 2: Animate the robot with a *constant-size* scene.
 
    Because no new objects are added during Phase 2, env.step() stays at the
    same cost throughout playback — the progressive slowdown is eliminated.
    """
    # ── Phase 1 ──────────────────────────────────────────────────────────────
    tqdm.write("\nPhase 1/2 — pre-drawing trajectory…")
    prev_tip = joint_trajectory[0]["tip"] if joint_trajectory else robot.fkine(q_home).t
    coalescer = SegmentCoalescer(env)
 
    for frame in tqdm(joint_trajectory, desc="Pre-drawing path", smoothing=0.1):
        tip = frame["tip"]
        if np.linalg.norm(tip - prev_tip) > MIN_TRAJ_SIZE:
            color = _motion_color(frame["motion"])
            coalescer.add(prev_tip, tip, color, frame["motion"])
            prev_tip = tip.copy()
 
    coalescer.close()
    tqdm.write(f"  → {coalescer.segment_count} merged segments in scene.")
 
    # ── Phase 2 ──────────────────────────────────────────────────────────────
    tqdm.write("Phase 2/2 — animating robot…")
    time.sleep(1)
    _animate_robot(env, robot, joint_trajectory)
 
 
# ---------------------------------------------------------------------------
# Mode 1 — progressive (with coalescing)
# ---------------------------------------------------------------------------
 
def _progressive(env, robot, q_home, joint_trajectory):
    """
    Draw path as the robot moves.  Segment coalescing is applied so that
    the scene grows far more slowly than before, but the slowdown is not
    fully eliminated (new arrows are still added during playback).
    """
    tool_cyl = sg.Cylinder(radius=0.0295, length=GRIPPER_LENGTH,
                            color=[0.7, 0.7, 0.7])
    tip_cyl  = sg.Cylinder(radius=TOOL_RADIUS, length=TOOL_LENGTH,
                            color=[0.2, 0.2, 0.8])
    env.add(tool_cyl)
    env.add(tip_cyl)
 
    coalescer = SegmentCoalescer(env)
    prev_tip = joint_trajectory[0]["tip"] if joint_trajectory else robot.fkine(q_home).t
 
    try:
        t_wall = time.perf_counter()
 
        for i, frame in enumerate(tqdm(joint_trajectory,
                                       desc="Visualizing", smoothing=0.1)):
            robot.q = frame["q"]
            tip = frame["tip"]
 
            if np.linalg.norm(tip - prev_tip) > 0.003:
                coalescer.add(prev_tip, tip,
                              _motion_color(frame["motion"]), frame["motion"])
                prev_tip = tip.copy()
 
            if i % RENDER_EVERY == 0:
                T_tcp = robot.fkine(robot.q)
                tool_cyl.T = T_tcp * SE3.Tx(GRIPPER_LENGTH / 2) * SE3.Ry(np.pi / 2)
                tip_cyl.T  = T_tcp * SE3.Tx(GRIPPER_LENGTH + TOOL_LENGTH / 2) * SE3.Ry(np.pi / 2)
                env.step(frame["dt"] * RENDER_EVERY)
 
            if env.realtime:
                t_wall += frame["dt"]
                slack = t_wall - time.perf_counter()
                if slack > 0:
                    time.sleep(slack)
            else:
                t_wall = time.perf_counter()
 
    except ConnectionClosedOK:
        tqdm.write("\n[Info] Viewer closed by user.")
    except Exception as e:
        tqdm.write(f"\n[Info] Visualization stopped: {e}")
    finally:
        coalescer.close()
        tqdm.write("Playback session ended.")
 
    _hold(env)
 
 
# ---------------------------------------------------------------------------
# Pure animation loop (used by hybrid mode — no scene additions)
# ---------------------------------------------------------------------------
 
def _animate_robot(env, robot, joint_trajectory):
    """Animate the robot through the pre-solved trajectory.
    No new scene objects are created, so env.step() cost is constant."""
    tool_cyl = sg.Cylinder(radius=0.0295, length=GRIPPER_LENGTH,
                            color=[0.7, 0.7, 0.7])
    tip_cyl  = sg.Cylinder(radius=TOOL_RADIUS, length=TOOL_LENGTH,
                            color=[0.2, 0.2, 0.8])
    env.add(tool_cyl)
    env.add(tip_cyl)
 
    try:
        t_wall = time.perf_counter()
 
        for i, frame in enumerate(tqdm(joint_trajectory,
                                       desc="Animating", smoothing=0.1)):
            robot.q = frame["q"]
 
            if i % RENDER_EVERY == 0:
                T_tcp = robot.fkine(robot.q)
                tool_cyl.T = T_tcp * SE3.Tx(GRIPPER_LENGTH / 2) * SE3.Ry(np.pi / 2)
                tip_cyl.T  = T_tcp * SE3.Tx(GRIPPER_LENGTH + TOOL_LENGTH / 2) * SE3.Ry(np.pi / 2)
                env.step(frame["dt"] * RENDER_EVERY)
 
            if env.realtime:
                t_wall += frame["dt"]
                slack = t_wall - time.perf_counter()
                if slack > 0:
                    time.sleep(slack)
            else:
                t_wall = time.perf_counter()
 
    except ConnectionClosedOK:
        tqdm.write("\n[Info] Viewer closed by user.")
    except Exception as e:
        tqdm.write(f"\n[Info] Visualization stopped: {e}")
    finally:
        tqdm.write("Playback session ended.")
 
    _hold(env)
 
 
# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
 
def _motion_color(motion: str) -> list:
    return [1.0, 0.0, 0.0, 0.3] if motion == "rapid" else [0.0, 0.4, 1.0, 1.0]
 
 
def _hold(env):
    tqdm.write("Viewer running — press Ctrl+C to exit.")
    try:
        while True:
            env.step(0.1)
    except (KeyboardInterrupt, ConnectionClosedOK):
        tqdm.write("Viewer closed.")
 
 
def draw_segment(env, p1, p2, color):
    """Draw a single line segment as a zero-head Arrow."""
    p1, p2 = np.asarray(p1, float), np.asarray(p2, float)
    diff   = p2 - p1
    length = np.linalg.norm(diff)
    if length < 1e-6:
        return
 
    arrow = sg.Arrow(length=length, radius=0,
                     head_length=0, head_radius=0, color=color[:3])
 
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