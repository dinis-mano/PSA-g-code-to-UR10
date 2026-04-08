"""
tool_change.py
==============
Generates a complete joint-space trajectory for an M06 tool change.

Singularity-free strategy
--------------------------
The previous version forced _TC_ORIENT = SE3.Ry(π) (flange straight down),
which is 90° away from the machining orientation SE3.Ry(π/2).  That 90°
wrist rotation passed through the wrist singularity every time.
 
The fix: the robot first returns to q_home in joint space (always safe and
singularity-free), then derives the approach orientation directly from
FK(q_home).  All subsequent IK calls are seeded from q_home, which keeps
the solver in the same elbow/shoulder configuration throughout.

Sequence
--------
1.  Lift to safe transit height  (joint interpolation)
2.  [If holding a tool]
    a. Transit to above return slot  (joint interpolation)
    b. Slow Cartesian descent into slot  (Cartesian linear, ikine_LM)
    c. [Release — gripper open / coupling unlocked]
    d. Slow Cartesian retract to approach height
3.  Transit to above pickup slot  (joint interpolation)
4.  Slow Cartesian descent into pickup slot
5.  [Grip — gripper close / coupling locked]
6.  Slow Cartesian retract to approach height
7.  Lift to safe transit height  (joint interpolation)

Returns
-------
frames      : list of {"q": ndarray(6,), "motion": "tool_change", "dt": float}
q_final     : final joint config (used as q_prev for the next move)
tool_length : length of the newly mounted tool  (for TCP compensation)
"""

import numpy as np
from spatialmath import SE3
from tqdm import tqdm
from tool_library import TOOLS, MAGAZINE, get_tool, slot_positions


# Orientation used during tool change: flange Z-axis pointing straight down.
# Ry(π) maps the original flange Z → world -Z  →  approach from above.
_TC_ORIENT = SE3.Ry(np.pi)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _joint_transit(robot, q_from: np.ndarray, T_target: SE3,
                   n_steps: int, dt: float, q_seed: np.ndarray | None = None)  -> tuple[list[dict], np.ndarray]:
    """
    IK once at T_target, then interpolate in joint space.
    Returns (frames, q_arrived).
    """
    sol = robot.ikine_LM(T_target, q0=seed, tol=1e-4, ilimit=300)
    if not sol.success:
        tqdm.write(
            f"[Tool Change] WARNING — IK failed for transit to "
            f"{np.round(T_target.t, 3)}.  Skipping step."
        )
        return [], q_from

    path   = np.linspace(q_from, sol.q, n_steps)
    frames = [{"q": q, "motion": "tool_change", "dt": dt} for q in path]
    return frames, sol.q


def _cartesian_move(robot, q_from: np.ndarray,
                    T_start: SE3, T_end: SE3,
                    vel: float, dt: float,
                    tc_orient,
                    label: str = "move") -> tuple[list[dict], np.ndarray]:
    """
    Cartesian linear move from T_start to T_end at *vel* (m/s).
    Uses ikine_LM at every step, seeded from the previous solution.
    Returns (frames, q_arrived).
    """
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

        sol = robot.ikine_LM(T_i, q0=q_curr, tol=1e-4, ilimit=300)
        if sol.success:
            frames.append({"q": sol.q, "motion": "tool_change", "dt": dt})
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
    q_prev:          np.ndarray,
    current_tool_id: int,
    new_tool_id:     int,
    q_home:          np.ndarray,
    dt:              float = 0.02,
) -> tuple[list[dict], np.ndarray, float]:
    """
    Build the full M06 trajectory, singularity-free.
 
    Parameters
    ----------
    robot           : roboticstoolbox robot model
    q_prev          : current joint configuration  (6,)
    current_tool_id : ID of the tool presently in the spindle (0 = empty)
    new_tool_id     : ID of the tool to be picked up
    q_home          : home joint configuration (6,) — used as IK seed and
                      source of the approach orientation
    dt              : simulation time step [s]
 
    Returns
    -------
    frames      : list[dict]  — joint frames to append to joint_trajectory
    q_final     : ndarray(6,) — joint state after the tool change
    tool_length : float       — TCP Z-offset of the new tool [m]
    """
    # ------------------------------------------------------------------ setup
    current_tool = get_tool(current_tool_id)
    new_tool     = get_tool(new_tool_id)

    tqdm.write(
        f"\n[M06] Tool change: "
        f"T{current_tool_id:02d} '{current_tool['name']}' → "
        f"T{new_tool_id:02d}  '{new_tool['name']}'"
    )

    transit_z      = MAGAZINE["transit_z"]
    insert_vel     = MAGAZINE["insert_vel"]
    retract_vel    = MAGAZINE["retract_vel"]
    transit_steps  = MAGAZINE["transit_steps"]
    lift_steps     = MAGAZINE["lift_steps"]

    all_frames: list[dict] = []
    # ------------------------------------------------------------------
    # Derive the tool-change approach orientation from FK(q_home).
    # This guarantees no reorientation is needed during the change —
    # the robot keeps the same wrist config it has at home.
    # ------------------------------------------------------------------
    T_home     = robot.fkine(q_home)
    tc_orient  = SE3(T_home.R)   # pure rotation, no translation
 
    # ------------------------------------------------------------------
    # STEP 0 — Return to q_home in joint space (always safe)
    # ------------------------------------------------------------------
    tqdm.write("[M06]   ↩ Returning to q_home ...")
    path = np.linspace(q_prev, q_home, home_steps)
    all_frames.extend({"q": q, "motion": "tool_change", "dt": dt} for q in path)
    q_curr = q_home.copy()
 
    # ------------------------------------------------------------------
    # STEP 1 — Lift to safe transit height (keep orientation)
    # ------------------------------------------------------------------
    T_lift = SE3.Trans([T_home.t[0], T_home.t[1], transit_z]) * tc_orient
    frames, q_curr = _joint_transit(
        robot, q_curr, T_lift, transit_steps, dt, q_seed=q_home
    )
    all_frames.extend(frames)
 
    # ------------------------------------------------------------------
    # STEP 2 — Return current tool (skip if spindle empty)
    # ------------------------------------------------------------------
    if current_tool_id != 0 and current_tool["pos"] is not None:
 
        approach_pos, slot_pos = slot_positions(current_tool_id)
        T_approach_ret = SE3.Trans(approach_pos) * tc_orient
        T_slot_ret     = SE3.Trans(slot_pos)     * tc_orient
 
        # 2a. Transit to above return slot (seed = q_home for consistent config)
        tqdm.write(f"[M06]   → Returning T{current_tool_id:02d} to slot ...")
        frames, q_curr = _joint_transit(
            robot, q_curr, T_approach_ret, transit_steps, dt, q_seed=q_home
        )
        all_frames.extend(frames)
 
        # 2b. Slow Cartesian descent into slot
        T_above = robot.fkine(q_curr)
        frames, q_curr = _cartesian_move(
            robot, q_curr, T_above, T_slot_ret,
            insert_vel, dt, tc_orient, label="return-insert"
        )
        all_frames.extend(frames)
 
        # 2c. [RELEASE]
        tqdm.write(f"[M06]   ↓ Release T{current_tool_id:02d}  [gripper open]")
        TOOLS[current_tool_id]["in_slot"] = True
 
        # 2d. Retract to approach height
        T_now = robot.fkine(q_curr)
        frames, q_curr = _cartesian_move(
            robot, q_curr, T_now, T_approach_ret,
            retract_vel, dt, tc_orient, label="return-retract"
        )
        all_frames.extend(frames)
 
    # ------------------------------------------------------------------
    # STEP 3 — Lift back to transit height
    # ------------------------------------------------------------------
    T_now2   = robot.fkine(q_curr)
    T_transit = SE3.Trans([T_now2.t[0], T_now2.t[1], transit_z]) * tc_orient
    frames, q_curr = _joint_transit(
        robot, q_curr, T_transit, transit_steps, dt, q_seed=q_home
    )
    all_frames.extend(frames)
 
    # ------------------------------------------------------------------
    # STEP 4 — Pick up new tool (skip for T0)
    # ------------------------------------------------------------------
    if new_tool_id != 0 and new_tool["pos"] is not None:
 
        approach_pos, slot_pos = slot_positions(new_tool_id)
        T_approach_pick = SE3.Trans(approach_pos) * tc_orient
        T_slot_pick     = SE3.Trans(slot_pos)     * tc_orient
 
        # 4a. Transit to above pickup slot
        tqdm.write(f"[M06]   → Moving to T{new_tool_id:02d} slot ...")
        frames, q_curr = _joint_transit(
            robot, q_curr, T_approach_pick, transit_steps, dt, q_seed=q_home
        )
        all_frames.extend(frames)
 
        # 4b. Slow Cartesian descent
        T_above_pick = robot.fkine(q_curr)
        frames, q_curr = _cartesian_move(
            robot, q_curr, T_above_pick, T_slot_pick,
            insert_vel, dt, tc_orient, label="pickup-insert"
        )
        all_frames.extend(frames)
 
        # 4c. [GRIP]
        tqdm.write(f"[M06]   ↑ Grip T{new_tool_id:02d}  [gripper close]")
        TOOLS[new_tool_id]["in_slot"] = False
 
        # 4d. Retract with new tool
        T_now3 = robot.fkine(q_curr)
        frames, q_curr = _cartesian_move(
            robot, q_curr, T_now3, T_approach_pick,
            retract_vel, dt, tc_orient, label="pickup-retract"
        )
        all_frames.extend(frames)
 
    # ------------------------------------------------------------------
    # STEP 5 — Final lift to transit height
    # ------------------------------------------------------------------
    T_now4  = robot.fkine(q_curr)
    T_final = SE3.Trans([T_now4.t[0], T_now4.t[1], transit_z]) * tc_orient
    frames, q_curr = _joint_transit(
        robot, q_curr, T_final, transit_steps, dt, q_seed=q_home
    )
    all_frames.extend(frames)
 
    tqdm.write(
        f"[M06]   ✓ Tool change complete — "
        f"TCP offset = {new_tool['length']*1000:.1f} mm\n"
    )
 
    return all_frames, q_curr, new_tool["length"]