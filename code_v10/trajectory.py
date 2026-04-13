import numpy as np
from tqdm import tqdm
from spatialmath import SE3
from config import N_INTERP, ACC, VEL, SCALE, OFFSET, GRIPPER_LENGTH
from tool_library import TOOLS
from tool_change import generate_tool_change_trajectory  # [M06]

def trajectory(
    robot,
    raw_events,
    q_home,
    N_interp:    int   = N_INTERP,
    acc:         float = ACC,
    vel:         float = VEL,
    scale:       float = SCALE,
    offset:      tuple = OFFSET,
    ):

    joint_trajectory = []
    q_prev = q_home.copy()
    T_prev = robot.fkine(q_prev)
    # Pre-compute the home transform once so "home" events don't recompute it
    T_home      = robot.fkine(q_home)
    reported_errors: set = set()
    dt = 0.02
 
    # [M06] Active tool state
    current_tool_id = 0
    tool_length     = 0.0

    # Pre-compute the tool-tip SE3 offset (constant)
    tool_offset = SE3.Tx(GRIPPER_LENGTH + tool_length)

    with tqdm(raw_events, desc="Solving Trajectory", smoothing=0.05) as pbar:
        with tqdm(bar_format="{desc}", desc="") as status:
            for event in pbar:
                # Status line
                pos = event.get("pos", "-")
                pos_str = (
                    f"[{pos[0]:.2f}, {pos[1]:.2f}, {pos[2]:.2f}]"
                    if isinstance(pos, np.ndarray) else str(pos)
                )
                status.set_description_str(
                    f"[Solving] Line {event['line']} | "
                    f"{event.get('motion', '-')} | pos: {pos_str}"
                )

                wp_meters  = event["pos"] * scale + offset
                target_rot = event["rot"]
                T_target   = SE3.Trans(wp_meters) * target_rot
 
                dist = np.linalg.norm(T_target.t - T_prev.t)
                if dist < 1e-6:
                    continue
 
                vel      = event["vel"]
                t_move   = dist / vel
                num_steps = max(2, int(t_move / dt))
 
                # ── Reorient event (G17/G18/G19 plane change) ────────────────
                if event["type"] == "reorient":
                    T_target = SE3.Trans(T_prev.t) * event["rot"]

                    # Number of steps from rotation angle + angular velocity
                    R_diff   = T_prev.R.T @ T_target.R
                    cos_val  = np.clip((np.trace(R_diff) - 1) / 2, -1.0, 1.0)
                    angle    = float(np.arccos(cos_val))
                    if angle < 1e-4:
                        T_prev = T_target
                        continue

                    from config import REORIENT_VEL
                    num_steps = max(2, int(angle / REORIENT_VEL / dt))

                    for i in range(num_steps):
                        s      = i / max(num_steps - 1, 1)
                        T_step = T_prev.interp(T_target, s)
                        sol    = robot.ikine_LM(T_step, q0=q_prev, tol=1e-4, ilimit=100)
                        if sol.success:
                            tip = (robot.fkine(sol.q) * tool_offset).t
                            joint_trajectory.append(
                                {"q": sol.q, "motion": "reorient",
                                 "dt": dt, "tip": tip, "tool_length": tool_length}
                            )
                            q_prev = sol.q
                        else:
                            reported_errors.add(
                                f"IK Fail (Reorient) at {event['line']}"
                            )

                    T_prev = T_target
                    continue

                # ── Home event ───────────────────────────────────────────────
                if event["type"] == "home":
                    path = np.linspace(q_prev, q_home, N_interp)
                    for q in path:
                        tip = (robot.fkine(q) * tool_offset).t
                        joint_trajectory.append(
                            {"q": q, "motion": "rapid", "dt": dt, "tip": tip, "tool_length": tool_length}
                        )
                    q_prev = q_home.copy()
                    T_prev = T_home
                    continue

                # --------------------------------------------------------
                # [M06] Tool change
                # tool_change.py always returns q_home as q_tc_end, so the
                # bridge below is a no-op (linspace from q_home to q_home).
                # It is kept as a safety net.
                # --------------------------------------------------------
                if event["type"] == "tool_change":
                    tc_frames, q_tc_end, new_length = generate_tool_change_trajectory(
                        robot,
                        q_prev,
                        event["from_tool"],
                        event["to_tool"],
                        q_home=q_home,
                        dt=dt,
                    )
                    
                    # INJECT MISSING DATA: Add 'tip' and 'tool_length' to tool change frames
                    for frame in tc_frames:
                        frame["tool_length"] = tool_length # Holding the old tool until the end
                        frame["tip"] = (robot.fkine(frame["q"]) * tool_offset).t
                        
                    joint_trajectory.extend(tc_frames)

                    # Safety bridge 
                    bridge = np.linspace(q_tc_end, q_home, N_interp)
                    for q in bridge:
                        tip = (robot.fkine(q) * tool_offset).t
                        joint_trajectory.append({
                            "q": q, "motion": "tool_change", "dt": dt, 
                            "tip": tip, "tool_length": tool_length
                        })

                    q_prev          = q_home.copy()
                    T_prev          = robot.fkine(q_prev)
                    current_tool_id = event["to_tool"]
                    tool_length     = new_length
                    tool_offset     = SE3.Tx(GRIPPER_LENGTH + tool_length)
                    continue

 
                # ── Rapid move ───────────────────────────────────────────────
                if event["motion"] == "rapid":
                    sol = robot.ikine_LM(T_target, q0=q_prev)
                    if sol.success:
                        path = np.linspace(q_prev, sol.q, num_steps)
                        for q in path:
                            tip = (robot.fkine(q) * tool_offset).t
                            joint_trajectory.append(
                                {"q": q, "motion": "rapid", "dt": dt, "tip": tip, "tool_length": tool_length}
                            )
                        q_prev = sol.q
 
                # ── Linear / circular move ───────────────────────────────────
                else:
                    start_pos = T_prev.t
                    end_pos   = T_target.t
 
                    for i in range(num_steps):
                        s           = i / max(num_steps - 1, 1)
                        interp_pos  = start_pos + (end_pos - start_pos) * s
                        T_step      = SE3.Trans(interp_pos) * target_rot
                        sol         = robot.ikine_LM(
                            T_step, q0=q_prev, tol=1e-4, ilimit=100
                        )
                        if sol.success:
                            tip = (robot.fkine(sol.q) * tool_offset).t
                            joint_trajectory.append(
                                {"q": sol.q, "motion": event["motion"],
                                 "dt": dt, "tip": tip, "tool_length": tool_length}
                            )
                            q_prev = sol.q
                        else:
                            reported_errors.add(
                                f"IK Fail (Linear) at {event['line']}"
                            )
 
                T_prev = T_target
 
            status.set_description_str("")
            status.clear()
 
    if reported_errors:
        tqdm.write(
            f"[Warning] {len(reported_errors)} IK failure(s):\n"
            + "\n".join(f"  {e}" for e in sorted(reported_errors))
        )
 
    return joint_trajectory