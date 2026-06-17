import numpy as np
from tqdm import tqdm
from spatialmath import SE3
from config import N_INTERP, ACC, VEL, SCALE, OFFSET, GRIPPER_LENGTH, REORIENT_VEL
from tool_library import TOOLS, MAGAZINE, get_tool, slot_positions

# Vertical approach orientation for tool changes
_TC_ORIENT = SE3.Ry(np.pi/2)

def _tip(robot, q, tool_length: float) -> np.ndarray:
    # Changed from Tx to Tx to track along the true tool Z-axis
    return (robot.fkine(q) * SE3.Tx(GRIPPER_LENGTH + tool_length)).t

def _ik_target(wp_meters: np.ndarray, target_rot: SE3, tool_length: float) -> SE3:
    # Changed from Tx to Tx to apply tool offset along the tool Z-axis
    return SE3.Trans(wp_meters) * target_rot * SE3.Tx(-tool_length)

def _make_SE3(R: np.ndarray, t: np.ndarray) -> SE3:
    m = np.eye(4)
    m[:3, :3] = R
    m[:3,  3] = t
    return SE3(m, check=False)

def _minimize_discontinuity(q_prev, q_target):
    """Adjust target joint angles by multiples of 2*pi to find the configuration
    mathematically nearest to the previous joint states, avoiding wrist flips."""
    q_adj = np.array(q_target, dtype=float)
    for i in range(len(q_adj)):
        diff = q_adj[i] - q_prev[i]
        q_adj[i] -= 2 * np.pi * np.round(diff / (2 * np.pi))
    return q_adj

def _joint_transit(robot, q_from, T_target, n_steps, dt, q_seed, tool_length, status, label):
    status.set_description_str(f"[M06] {label}")
    sol = robot.ikine_LM(T_target, q0=q_seed, tol=1e-4, ilimit=500)
    if not sol.success:
        return [], q_from
    q_target = _minimize_discontinuity(q_from, sol.q)
    path = np.linspace(q_from, q_target, n_steps)
    frames = []
    for q in path:
        frames.append({
            "q": q.tolist(),
            "motion": "tool_change",
            "dt": dt,
            "tool_length": tool_length,
            "tip": _tip(robot, q, tool_length),
        })
    return frames, q_target

def _cartesian_move(robot, q_from, T_start, T_end, vel, dt, tool_length, status, label):
    dist = float(np.linalg.norm(T_end.t - T_start.t))
    if dist < 1e-6: return [], q_from
    num_steps = max(3, int(dist / vel / dt))
    q_curr = q_from.copy()
    frames = []
    for i in range(num_steps):
        s = (i + 1) / num_steps
        pos = T_start.t + (T_end.t - T_start.t) * s
        T_i = SE3.Trans(pos) * _TC_ORIENT
        status.set_description_str(f"[M06] {label} ({int(s*100)}%)")
        sol = robot.ikine_LM(T_i, q0=q_curr, tol=1e-4, ilimit=500)
        if sol.success:
            q_smooth = _minimize_discontinuity(q_curr, sol.q)
            frames.append({
                "q": q_smooth.tolist(),
                "motion": "tool_change",
                "dt": dt,
                "tool_length": tool_length,
                "tip": _tip(robot, q_smooth, tool_length),
            })
            q_curr = q_smooth
    return frames, q_curr

def trajectory(
    robot,
    raw_events,
    q_home,
    N_interp:        int   = N_INTERP,
    acc:             float = ACC,
    vel:             float = VEL,
    scale:           float = SCALE,
    offset:          tuple = OFFSET,
    progress_cb            = None,  # <-- NEW: Optional callback parameter
):
    
    current_tool_id = 0
    tool_length     = get_tool(current_tool_id)["length"]
    
    dt_step = 0.008          
    joint_trajectory: list = []
    q_prev = q_home.copy()
    T_prev = robot.fkine(q_prev)   
    T_home = T_prev                
    reported_errors: set = set()

    # FIXED GEOMETRIC STEP PARAMETERS
    LINEAR_STEP_SIZE_METERS = 0.001  
    ANGULAR_STEP_SIZE_RAD   = 0.05   

    total_events = len(raw_events)  # <-- NEW: Get total for the progress bar

    with tqdm(raw_events, desc="Solving Trajectory", smoothing=0.05) as pbar:
        with tqdm(bar_format="{desc}", desc="") as status:
            for i, event in enumerate(pbar):  # <-- NEW: Added enumerate to track index
                pos     = event.get("pos", "-")
                pos_str = (
                    f"[{pos[0]:.2f}, {pos[1]:.2f}, {pos[2]:.2f}]"
                    if isinstance(pos, np.ndarray) else str(pos)
                )
                
                # Build the description string once
                desc_text = (
                    f"[Solving] Line {event.get('line', '-')} | "
                    f"{event.get('motion', event['type'])} | pos: {pos_str}"
                )
                
                # Update terminal tqdm
                status.set_description_str(desc_text)

                # <-- NEW: Update GUI callback
                # Throttled to every 5th event or the very last event to prevent flooding the GUI event loop
                if progress_cb is not None:
                    progress_cb(i + 1, total_events, desc_text)

                # ── Dwell (G4 P...) ──────────────────────────────────────────
                if event["type"] == "dwell":
                    SERVO_DT = 0.008
                    n_hold = max(1, int(round(event["duration"] / SERVO_DT)))
                    for _ in range(n_hold):
                        joint_trajectory.append({
                            "q": q_prev.copy().tolist(),
                            "motion": "dwell",
                            "dt": SERVO_DT,
                            "tip": _tip(robot, q_prev, tool_length),
                            "tool_length": tool_length,
                        })
                    continue

                # ── Home ─────────────────────────────────────────────────────
                if event["type"] == "home":
                    adjusted_q_home = _minimize_discontinuity(q_prev, q_home)
                    path = np.linspace(q_prev, adjusted_q_home, N_interp)
                    dt_step = 2.0 / N_interp 
                    for q in path:
                        joint_trajectory.append({
                            "q": q.tolist(), "motion": "rapid", "dt": dt_step,
                            "tip": _tip(robot, q, tool_length),
                            "tool_length": tool_length,
                        })
                    q_prev = adjusted_q_home.copy()
                    T_prev = T_home
                    continue

                # ── Reorient (G17 / G18 / G19) ───────────────────────────────
                if event["type"] == "reorient":
                    phys_tip = _tip(robot, q_prev, tool_length)

                    T_slerp_start = _make_SE3(T_prev.R, phys_tip)
                    T_slerp_end   = _make_SE3(event["rot"].R, phys_tip)

                    R_diff  = T_prev.R.T @ event["rot"].R
                    cos_val = np.clip((np.trace(R_diff) - 1) / 2, -1.0, 1.0)
                    angle   = float(np.arccos(cos_val))
                    if angle < 1e-4:
                        T_prev = _make_SE3(event["rot"].R,
                                           T_prev.t - T_prev.R @ np.array([0, 0, tool_length])
                                           + event["rot"].R @ np.array([0, 0, tool_length]))
                        continue

                    num_steps = max(2, int(angle / ANGULAR_STEP_SIZE_RAD))
                    time_for_reorient = angle / 0.5 
                    dt_step = time_for_reorient / num_steps

                    for step_idx in range(num_steps):
                        s          = step_idx / max(num_steps - 1, 1)
                        T_at_tip   = T_slerp_start.interp(T_slerp_end, s)
                        T_ik_step  = T_at_tip * SE3.Tx(-tool_length)
                        sol        = robot.ikine_LM(T_ik_step, q0=q_prev,
                                                    tol=1e-4, ilimit=100)
                        if sol.success:
                            q_smooth = _minimize_discontinuity(q_prev, sol.q)
                            joint_trajectory.append({
                                "q": q_smooth.tolist(), "motion": "reorient", "dt": dt_step,
                                "tip": _tip(robot, q_smooth, tool_length),
                                "tool_length": tool_length,
                            })
                            q_prev = q_smooth
                        else:
                            reported_errors.add(
                                f"IK Fail (Reorient) at {event['line']}"
                            )

                    T_prev = T_ik_step
                    continue

                # ── Tool change (M06) ─────────────────────────────────────────
                if event["type"] == "tool_change":
                    current_tool_id = event["from_tool"]
                    new_tool_id     = event["to_tool"]
                    current_tool    = get_tool(current_tool_id)
                    new_tool        = get_tool(new_tool_id)
                    tl_from         = current_tool["length"]
                    tl_to           = new_tool["length"]

                    transit_z     = MAGAZINE["transit_z"]
                    insert_vel    = MAGAZINE["insert_vel"]
                    retract_vel   = MAGAZINE["retract_vel"]
                    transit_steps = MAGAZINE["transit_steps"]
                    home_steps    = MAGAZINE["home_steps"]
                    tc_dt         = 0.02

                    status.set_description_str(f"[M06] Returning to q_home...")
                    
                    # STEP 0 — return to q_home
                    adj_q_home = _minimize_discontinuity(q_prev, q_home)
                    path = np.linspace(q_prev, adj_q_home, home_steps)
                    for q in path:
                        joint_trajectory.append({
                            "q": q.tolist(), "motion": "tool_change", "dt": tc_dt,
                            "tool_length": tl_from, "tip": _tip(robot, q, tl_from),
                        })
                    q_curr = adj_q_home.copy()

                    # STEP 1 — lift to transit height
                    T_home = robot.fkine(q_home)
                    T_lift = SE3.Trans([T_home.t[0], T_home.t[1], transit_z]) * _TC_ORIENT
                    frames, q_curr = _joint_transit(robot, q_curr, T_lift, transit_steps, tc_dt, q_home, tl_from, status, "Lifting to transit height")
                    joint_trajectory.extend(frames)

                    # STEP 2 — return old tool
                    if current_tool_id != 0 and current_tool["pos"] is not None:
                        app_pos, slot_pos = slot_positions(current_tool_id)
                        T_app = SE3.Trans(app_pos) * _TC_ORIENT
                        T_slot = SE3.Trans(slot_pos) * _TC_ORIENT

                        frames, q_curr = _joint_transit(robot, q_curr, T_app, transit_steps, tc_dt, q_home, tl_from, status, f"Approaching slot T{current_tool_id:02d}")
                        joint_trajectory.extend(frames)

                        T_above = robot.fkine(q_curr)
                        frames, q_curr = _cartesian_move(robot, q_curr, T_above, T_slot, insert_vel, tc_dt, tl_from, status, "Inserting tool")
                        joint_trajectory.extend(frames)

                        HOLD_S = 3.0
                        n_hold = max(1, int(round(HOLD_S / 0.008)))
                        mid_hold = n_hold // 2  
                        for step_idx in range(n_hold):
                            frame = {
                                "q": q_curr.tolist(),
                                "motion": "dwell",
                                "dt": 0.008,
                                "tool_length": 0.0,        
                                "tip": _tip(robot, q_curr, 0.0),
                            }
                            if step_idx == 0:
                                frame["gripper"] = "open"  
                            joint_trajectory.append(frame)

                        TOOLS[current_tool_id]["in_slot"] = True

                        T_now = robot.fkine(q_curr)
                        frames, q_curr = _cartesian_move(robot, q_curr, T_now, T_app, retract_vel, tc_dt, 0.0, status, "Retracting empty gripper")
                        joint_trajectory.extend(frames)

                    # STEP 3 — lift to transit
                    T_now2 = robot.fkine(q_curr)
                    T_transit = SE3.Trans([T_now2.t[0], T_now2.t[1], transit_z]) * _TC_ORIENT
                    frames, q_curr = _joint_transit(robot, q_curr, T_transit, transit_steps, tc_dt, q_home, 0.0, status, "Lifting to transit height")
                    joint_trajectory.extend(frames)

                    # STEP 4 — pick up new tool
                    if new_tool_id != 0 and new_tool["pos"] is not None:
                        app_pos, slot_pos = slot_positions(new_tool_id)
                        T_app = SE3.Trans(app_pos) * _TC_ORIENT
                        T_slot = SE3.Trans(slot_pos) * _TC_ORIENT

                        frames, q_curr = _joint_transit(robot, q_curr, T_app, transit_steps, tc_dt, q_home, 0.0, status, f"Approaching slot T{new_tool_id:02d}")
                        joint_trajectory.extend(frames)

                        T_above = robot.fkine(q_curr)
                        frames, q_curr = _cartesian_move(robot, q_curr, T_above, T_slot, insert_vel, tc_dt, 0.0, status, "Moving to grip")
                        joint_trajectory.extend(frames)

                        HOLD_S = 3.0
                        n_hold = max(1, int(round(HOLD_S / 0.008)))
                        mid_hold = n_hold // 2  
                        for step_idx in range(n_hold):
                            frame = {
                                "q": q_curr.tolist(),
                                "motion": "dwell",
                                "dt": 0.008,
                                "tool_length": 0.0,        
                                "tip": _tip(robot, q_curr, 0.0),
                            }
                            if step_idx == 0:
                                frame["gripper"] = "close"  
                            joint_trajectory.append(frame)

                        TOOLS[new_tool_id]["in_slot"] = False

                        T_now3 = robot.fkine(q_curr)
                        frames, q_curr = _cartesian_move(robot, q_curr, T_now3, T_app, retract_vel, tc_dt, tl_to, status, "Extracting new tool")
                        joint_trajectory.extend(frames)

                    # STEP 5 — final lift
                    T_now4 = robot.fkine(q_curr)
                    T_final = SE3.Trans([T_now4.t[0], T_now4.t[1], transit_z]) * _TC_ORIENT
                    frames, q_curr = _joint_transit(robot, q_curr, T_final, transit_steps, tc_dt, q_home, tl_to, status, "Lifting to transit height")
                    joint_trajectory.extend(frames)

                    # STEP 6 — return to q_home
                    status.set_description_str("[M06] Returning to q_home...")
                    adj_q_home2 = _minimize_discontinuity(q_curr, q_home)
                    path = np.linspace(q_curr, adj_q_home2, home_steps)
                    for q in path:
                        joint_trajectory.append({
                            "q": q.tolist(), "motion": "tool_change", "dt": tc_dt,
                            "tool_length": tl_to, "tip": _tip(robot, q, tl_to),
                        })
                    q_curr = adj_q_home2.copy()

                    current_tool_id = new_tool_id
                    tool_length     = tl_to
                    q_prev          = q_curr
                    T_prev          = robot.fkine(q_prev)
                    continue

                # ── Move events (rapid / linear / circular) ───────────────────
                wp_meters  = event["pos"] * scale + np.asarray(offset)
                target_rot = event["rot"]

                T_ik_target = _ik_target(wp_meters, target_rot, tool_length)

                dist = np.linalg.norm(T_ik_target.t - T_prev.t)
                if dist < 1e-6:
                    T_prev = T_ik_target
                    continue

                num_steps = max(2, int(dist / LINEAR_STEP_SIZE_METERS))
                
                current_vel = event.get("vel", vel)
                if current_vel <= 0: current_vel = 0.01

                total_time = dist / current_vel
                dt_step = total_time / num_steps

                if event["motion"] == "rapid":
                    sol = robot.ikine_LM(T_ik_target, q0=q_prev)
                    if not sol.success: sol = robot.ikine_min(T_ik_target, q0=q_prev) 
                    
                    if sol.success:
                        q_target_smooth = _minimize_discontinuity(q_prev, sol.q)
                        path = np.linspace(q_prev, q_target_smooth, num_steps)
                        for q in path:
                            joint_trajectory.append({
                                "q": q.tolist(), "motion": "rapid", "dt": dt_step,
                                "tip": _tip(robot, q, tool_length),
                                "tool_length": tool_length,
                            })
                        q_prev = q_target_smooth

                else:   
                    T_start = T_prev
                    for step_idx in range(num_steps):
                        s        = step_idx / max(num_steps - 1, 1)
                        T_step   = T_start.interp(T_ik_target, s)
                        sol      = robot.ikine_LM(T_step, q0=q_prev,
                                                  tol=1e-4, ilimit=100)
                        if sol.success:
                            q_smooth = _minimize_discontinuity(q_prev, sol.q)
                            joint_trajectory.append({
                                "q": q_smooth.tolist(), "motion": event["motion"], "dt": dt_step,
                                "tip": _tip(robot, q_smooth, tool_length),
                                "tool_length": tool_length,
                            })
                            q_prev = q_smooth
                        else:
                            reported_errors.add(
                                f"IK Fail (Linear) at {event['line']}"
                            )

                T_prev = T_ik_target

            status.set_description_str("")
            status.clear()

    if reported_errors:
        tqdm.write(
            f"[Warning] {len(reported_errors)} IK failure(s):\n"
            + "\n".join(f"  {e}" for e in sorted(reported_errors))
        )

    return joint_trajectory