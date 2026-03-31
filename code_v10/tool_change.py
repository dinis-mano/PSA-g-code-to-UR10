"""
tool_change.py
==============
Generates a complete joint-space trajectory for an M06 tool change.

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
                   n_steps: int, dt: float) -> tuple[list[dict], np.ndarray]:
    """
    IK once at T_target, then interpolate in joint space.
    Returns (frames, q_arrived).
    """
    sol = robot.ikine_LM(T_target, q0=q_from, tol=1e-4, ilimit=200)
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
                    label: str = "move") -> tuple[list[dict], np.ndarray]:
    """
    Cartesian linear move from T_start to T_end at *vel* (m/s).
    Uses ikine_LM at every step, seeded from the previous solution.
    Returns (frames, q_arrived).
    """
    dist      = float(np.linalg.norm(T_end.t - T_start.t))
    if dist < 1e-6:
        return [], q_from

    num_steps = max(3, int(dist / vel / dt))
    q_curr    = q_from.copy()
    frames    = []

    for i in range(num_steps):
        s   = (i + 1) / num_steps
        pos = T_start.t + (T_end.t - T_start.t) * s
        T_i = SE3.Trans(pos) * _TC_ORIENT

        sol = robot.ikine_LM(T_i, q0=q_curr, tol=1e-4, ilimit=200)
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
    dt:              float = 0.02,
) -> tuple[list[dict], np.ndarray, float]:
    """
    Build the full M06 trajectory.

    Parameters
    ----------
    robot           : roboticstoolbox robot model
    q_prev          : current joint configuration  (6,)
    current_tool_id : ID of the tool presently in the spindle (0 = empty)
    new_tool_id     : ID of the tool to be picked up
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
    q_curr = q_prev.copy()

    # Convenience: get current TCP position from FK
    T_now = robot.fkine(q_curr)

    # -----------------------------------------------------------------------
    # STEP 1 — Lift to safe transit height
    # -----------------------------------------------------------------------
    T_lift = SE3.Trans([T_now.t[0], T_now.t[1], transit_z]) * _TC_ORIENT
    frames, q_curr = _joint_transit(robot, q_curr, T_lift, lift_steps, dt)
    all_frames.extend(frames)

    # -----------------------------------------------------------------------
    # STEP 2 — Return current tool (skip if no tool)
    # -----------------------------------------------------------------------
    if current_tool_id != 0 and current_tool["pos"] is not None:

        approach_pos, slot_pos = slot_positions(current_tool_id)
        T_approach_ret = SE3.Trans(approach_pos) * _TC_ORIENT
        T_slot_ret     = SE3.Trans(slot_pos)     * _TC_ORIENT

        # 2a. Transit to above return slot
        tqdm.write(f"[M06]   → Returning T{current_tool_id:02d} to slot ...")
        frames, q_curr = _joint_transit(
            robot, q_curr, T_approach_ret, transit_steps, dt
        )
        all_frames.extend(frames)

        # 2b. Slow descent into slot
        T_above = robot.fkine(q_curr)          # actual pose after IK
        frames, q_curr = _cartesian_move(
            robot, q_curr, T_above, T_slot_ret,
            insert_vel, dt, label="return-insert"
        )
        all_frames.extend(frames)

        # 2c. [RELEASE] — physical action happens here
        #     In a real RTDE implementation you would call the gripper/coupling
        #     driver here (e.g. send a digital output signal).
        tqdm.write(f"[M06]   ↓ Release T{current_tool_id:02d}  [gripper open]")
        TOOLS[current_tool_id]["in_slot"] = True

        # 2d. Retract straight up to approach height
        T_above_now = robot.fkine(q_curr)
        T_approach_after = SE3.Trans(approach_pos) * _TC_ORIENT
        frames, q_curr = _cartesian_move(
            robot, q_curr, T_above_now, T_approach_after,
            retract_vel, dt, label="return-retract"
        )
        all_frames.extend(frames)

    # -----------------------------------------------------------------------
    # STEP 3 — Lift back to transit height before cross-travel
    # -----------------------------------------------------------------------
    T_now2 = robot.fkine(q_curr)
    T_transit = SE3.Trans([T_now2.t[0], T_now2.t[1], transit_z]) * _TC_ORIENT
    frames, q_curr = _joint_transit(
        robot, q_curr, T_transit, lift_steps, dt
    )
    all_frames.extend(frames)

    # -----------------------------------------------------------------------
    # STEP 4 — Pick up new tool (skip for T0 — "remove tool, no replacement")
    # -----------------------------------------------------------------------
    if new_tool_id != 0 and new_tool["pos"] is not None:

        approach_pos, slot_pos = slot_positions(new_tool_id)
        T_approach_pick = SE3.Trans(approach_pos) * _TC_ORIENT
        T_slot_pick     = SE3.Trans(slot_pos)     * _TC_ORIENT

        # 4a. Transit to above pickup slot
        tqdm.write(f"[M06]   → Moving to T{new_tool_id:02d} slot ...")
        frames, q_curr = _joint_transit(
            robot, q_curr, T_approach_pick, transit_steps, dt
        )
        all_frames.extend(frames)

        # 4b. Slow Cartesian descent into slot
        T_above_pick = robot.fkine(q_curr)
        frames, q_curr = _cartesian_move(
            robot, q_curr, T_above_pick, T_slot_pick,
            insert_vel, dt, label="pickup-insert"
        )
        all_frames.extend(frames)

        # 4c. [GRIP] — physical action happens here
        tqdm.write(f"[M06]   ↑ Grip T{new_tool_id:02d}  [gripper close]")
        TOOLS[new_tool_id]["in_slot"] = False

        # 4d. Retract with new tool
        T_above_after_pick = robot.fkine(q_curr)
        T_approach_after2  = SE3.Trans(approach_pos) * _TC_ORIENT
        frames, q_curr = _cartesian_move(
            robot, q_curr, T_above_after_pick, T_approach_after2,
            retract_vel, dt, label="pickup-retract"
        )
        all_frames.extend(frames)

    # -----------------------------------------------------------------------
    # STEP 5 — Return to safe transit height (ready for next machining move)
    # -----------------------------------------------------------------------
    T_now3  = robot.fkine(q_curr)
    T_final = SE3.Trans([T_now3.t[0], T_now3.t[1], transit_z]) * _TC_ORIENT
    frames, q_curr = _joint_transit(
        robot, q_curr, T_final, lift_steps, dt
    )
    all_frames.extend(frames)

    tqdm.write(
        f"[M06]   ✓ Tool change complete — "
        f"TCP offset = {new_tool['length']*1000:.1f} mm\n"
    )

    return all_frames, q_curr, new_tool["length"]
