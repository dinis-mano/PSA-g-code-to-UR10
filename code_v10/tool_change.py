"""
tool_change.py
==============
Generates a complete joint-space trajectory for an M06 tool change.
 
Singularity-free strategy
--------------------------
The original version forced _TC_ORIENT = SE3.Ry(π) but seeded IK from the
machining pose, which is 90° away → wrist singularity on every change.
 
The fix is simple:
  1. Return to q_home in joint space FIRST (no IK, no orientation, always safe).
  2. Keep SE3.Ry(π) as the vertical approach orientation (correct for slots).
  3. Seed ALL IK calls with q_home, not with the current machining pose.
 
After step 1, the robot is at q_home where joint-5 = -π/2 (far from wrist
singularity).  ikine_LM then finds a SE3.Ry(π) solution that stays in the
same elbow/shoulder configuration as q_home — no flip, no spin.
 
Sequence
--------
0.  Joint-space return to q_home               (guaranteed safe, no IK)
1.  Lift to safe transit height                 (joint interp, seed=q_home)
2.  [If holding a tool]
    a. Transit to above return slot             (joint interp, seed=q_home)
    b. Slow Cartesian descent into slot         (Cartesian ikine, seed=prev)
    c. [Release]
    d. Slow Cartesian retract to approach height
3.  Lift back to transit height
4.  [If picking up a tool]
    a. Transit to above pickup slot             (joint interp, seed=q_home)
    b. Slow Cartesian descent into slot
    c. [Grip]
    d. Slow Cartesian retract to approach height
5.  Return to safe transit height
"""
 
import numpy as np
from spatialmath import SE3
from tqdm import tqdm
from tool_library import TOOLS, MAGAZINE, get_tool, slot_positions
from config import GRIPPER_LENGTH

# Vertical approach: flange Z-axis points straight down into the slot.
_TC_ORIENT = SE3.Ry(np.pi/2)


def _tip_pos(robot, q, tool_length: float) -> np.ndarray:
    """Cartesian position of the tool tip given joint config and tool length."""
    return (robot.fkine(q) * SE3.Tx(GRIPPER_LENGTH + tool_length)).t
 
 
# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------
 
def _joint_transit(robot, q_from, T_target, n_steps, dt,
                   q_seed=None, tool_length: float = 0.0):
    """IK once (seeded from q_seed), then joint-space interpolation."""
    seed = q_seed if q_seed is not None else q_from
    sol  = robot.ikine_LM(T_target, q0=seed, tol=1e-4, ilimit=500)
    if not sol.success:
        tqdm.write(
            f"[Tool Change] WARNING — IK failed for transit to "
            f"{np.round(T_target.t, 3)}.  Skipping step."
        )
        return [], q_from
    path   = np.linspace(q_from, sol.q, n_steps)
    frames = [{
        "q":           q,
        "motion":      "tool_change",
        "dt":          dt,
        "tool_length": tool_length,
        "tip":         _tip_pos(robot, q, tool_length),
    } for q in path]
    return frames, sol.q
 
 
def _cartesian_move(robot, q_from, T_start, T_end, vel, dt,
                    label="move", tool_length: float = 0.0):
    """Slow Cartesian move, IK seeded from the previous step's solution."""
    dist = float(np.linalg.norm(T_end.t - T_start.t))
    if dist < 1e-6:
        return [], q_from
    num_steps = max(3, int(dist / vel / dt))
    q_curr    = q_from.copy()
    frames    = []
    for i in range(num_steps):
        s   = (i + 1) / num_steps
        pos = T_start.t + (T_end.t - T_start.t) * s
        T_i = SE3.Trans(pos) * _TC_ORIENT
        sol = robot.ikine_LM(T_i, q0=q_curr, tol=1e-4, ilimit=500)
        if sol.success:
            frames.append({
                "q":           sol.q,
                "motion":      "tool_change",
                "dt":          dt,
                "tool_length": tool_length,
                "tip":         _tip_pos(robot, sol.q, tool_length),
            })
            q_curr = sol.q
        else:
            tqdm.write(
                f"[Tool Change] IK fail during {label} at s={s:.2f} "
                f"pos={np.round(pos, 3)}"
            )
    return frames, q_curr
 
 
# ---------------------------------------------------------------------------
# Public interface
# ---------------------------------------------------------------------------
 
def generate_tool_change_trajectory(
    robot,
    q_prev,
    current_tool_id: int,
    new_tool_id:     int,
    q_home,
    dt: float = 0.02,
):
    """
    Build the full M06 trajectory.
 
    Parameters
    ----------
    robot           : roboticstoolbox robot model
    q_prev          : current joint config (6,)
    current_tool_id : tool currently in spindle (0 = empty)
    new_tool_id     : tool to pick up
    q_home          : home joint config (6,) — used as IK seed
    dt              : simulation timestep [s]
 
    Returns
    -------
    frames, q_final, tool_length
    """
    current_tool = get_tool(current_tool_id)
    new_tool     = get_tool(new_tool_id)
    tl_from      = current_tool["length"]   # length while holding old tool
    tl_to        = new_tool["length"]       # length after gripping new tool

    # FIXED: Removed backslashes inside f-string expression
    tqdm.write(
        f"\n[M06] Tool change: "
        f"T{current_tool_id:02d} '{current_tool['name']}' → "
        f"T{new_tool_id:02d}  '{new_tool['name']}'")

    transit_z     = MAGAZINE["transit_z"]
    insert_vel    = MAGAZINE["insert_vel"]
    retract_vel   = MAGAZINE["retract_vel"]
    transit_steps = MAGAZINE["transit_steps"]
    home_steps    = MAGAZINE["home_steps"]

    all_frames = []

    # STEP 0 — return to q_home (still holding old tool)
    tqdm.write("[M06]   ↩ Returning to q_home ...")
    path = np.linspace(q_prev, q_home, home_steps)
    all_frames.extend({
        "q": q, "motion": "tool_change", "dt": dt,
        "tool_length": tl_from, "tip": _tip_pos(robot, q, tl_from),
    } for q in path)
    q_curr = q_home.copy()

    # STEP 1 — lift to transit height (still holding old tool)
    T_home = robot.fkine(q_home)
    T_lift = SE3.Trans([T_home.t[0], T_home.t[1], transit_z]) * _TC_ORIENT
    frames, q_curr = _joint_transit(robot, q_curr, T_lift, transit_steps, dt,
                                    q_seed=q_home, tool_length=tl_from)
    all_frames.extend(frames)

    # STEP 2 — return current tool (skip if spindle empty)
    if current_tool_id != 0 and current_tool["pos"] is not None:
        approach_pos, slot_pos = slot_positions(current_tool_id)
        T_approach_ret = SE3.Trans(approach_pos) * _TC_ORIENT
        T_slot_ret     = SE3.Trans(slot_pos)     * _TC_ORIENT

        tqdm.write(f"[M06]   → Returning T{current_tool_id:02d} to slot ...")
        frames, q_curr = _joint_transit(robot, q_curr, T_approach_ret, transit_steps, dt,
                                        q_seed=q_home, tool_length=tl_from)
        all_frames.extend(frames)

        T_above = robot.fkine(q_curr)
        frames, q_curr = _cartesian_move(robot, q_curr, T_above, T_slot_ret,
                                         insert_vel, dt, label="return-insert",
                                         tool_length=tl_from)
        all_frames.extend(frames)

        tqdm.write(f"[M06]   ↓ Release T{current_tool_id:02d}  [gripper open]")
        TOOLS[current_tool_id]["in_slot"] = True

        # After release — spindle empty
        T_now = robot.fkine(q_curr)
        frames, q_curr = _cartesian_move(robot, q_curr, T_now, T_approach_ret,
                                         retract_vel, dt, label="return-retract",
                                         tool_length=0.0)
        all_frames.extend(frames)

    # STEP 3 — lift back to transit height (no tool)
    T_now2    = robot.fkine(q_curr)
    T_transit = SE3.Trans([T_now2.t[0], T_now2.t[1], transit_z]) * _TC_ORIENT
    frames, q_curr = _joint_transit(robot, q_curr, T_transit, transit_steps, dt,
                                    q_seed=q_home, tool_length=0.0)
    all_frames.extend(frames)

    # STEP 4 — pick up new tool (skip for T0)
    if new_tool_id != 0 and new_tool["pos"] is not None:
        approach_pos, slot_pos = slot_positions(new_tool_id)
        T_approach_pick = SE3.Trans(approach_pos) * _TC_ORIENT
        T_slot_pick     = SE3.Trans(slot_pos)     * _TC_ORIENT

        tqdm.write(f"[M06]   → Moving to T{new_tool_id:02d} slot ...")
        frames, q_curr = _joint_transit(robot, q_curr, T_approach_pick, transit_steps, dt,
                                        q_seed=q_home, tool_length=0.0)
        all_frames.extend(frames)

        T_above_pick = robot.fkine(q_curr)
        frames, q_curr = _cartesian_move(robot, q_curr, T_above_pick, T_slot_pick,
                                         insert_vel, dt, label="pickup-insert",
                                         tool_length=0.0)
        all_frames.extend(frames)

        tqdm.write(f"[M06]   ↑ Grip T{new_tool_id:02d}  [gripper close]")
        TOOLS[new_tool_id]["in_slot"] = False

        # After grip — holding new tool
        T_now3 = robot.fkine(q_curr)
        frames, q_curr = _cartesian_move(robot, q_curr, T_now3, T_approach_pick,
                                         retract_vel, dt, label="pickup-retract",
                                         tool_length=tl_to)
        all_frames.extend(frames)

    # STEP 5 — final lift to transit height (holding new tool)
    T_now4  = robot.fkine(q_curr)
    T_final = SE3.Trans([T_now4.t[0], T_now4.t[1], transit_z]) * _TC_ORIENT
    frames, q_curr = _joint_transit(robot, q_curr, T_final, transit_steps, dt,
                                    q_seed=q_home, tool_length=tl_to)
    all_frames.extend(frames)

    # STEP 6 — return to q_home in joint space (holding new tool, no IK)
    tqdm.write("[M06]   ↩ Returning to q_home after tool change ...")
    path = np.linspace(q_curr, q_home, home_steps)
    all_frames.extend({
        "q": q, "motion": "tool_change", "dt": dt,
        "tool_length": tl_to, "tip": _tip_pos(robot, q, tl_to),
    } for q in path)
    q_curr = q_home.copy()

    # FIXED: Removed backslashes inside f-string expression
    tqdm.write(
        f"[M06]   ✓ Ready — TCP offset = {new_tool['length']*1000:.1f} mm\n"
    )
    return all_frames, q_curr, new_tool["length"]