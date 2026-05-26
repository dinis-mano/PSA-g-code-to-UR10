import numpy as np
from tqdm import tqdm
from spatialmath import SE3
from config import N_INTERP, ACC, VEL, SCALE, OFFSET, GRIPPER_LENGTH, REORIENT_VEL
from tool_change import generate_tool_change_trajectory
from tool_library import get_tool


def _tip(robot, q, tool_length: float) -> np.ndarray:
    # robot.fkine(q) is the pose of the GRIPPER END (because of robot.tool)
    # Adding Tz(tool_length) moves it to the very tip of the tool.
    return (robot.fkine(q) * SE3.Tx(GRIPPER_LENGTH + tool_length)).t

def _ik_target(wp_meters: np.ndarray, target_rot: SE3, tool_length: float) -> SE3:
    # Use Tz here
    return SE3.Trans(wp_meters) * target_rot * SE3.Tz(-tool_length)


def _make_SE3(R: np.ndarray, t: np.ndarray) -> SE3:
    m = np.eye(4)
    m[:3, :3] = R
    m[:3,  3] = t
    return SE3(m, check=False)


def trajectory(
    robot,
    raw_events,
    q_home,
    N_interp:        int   = N_INTERP,
    acc:             float = ACC,
    vel:             float = VEL,
    scale:           float = SCALE,
    offset:          tuple = OFFSET,
):
    
    current_tool_id = 0
    tool_length     = get_tool(current_tool_id)["length"]
    
    dt_step = 0.008          # safe default (overwritten before every append below)
    joint_trajectory: list = []
    q_prev = q_home.copy()
    T_prev = robot.fkine(q_prev)   # gripper-end pose (robot.tool = SE3.Tx(GRIPPER_LENGTH))
    T_home = T_prev                # cached for home events
    reported_errors: set = set()

    # ── CONSTANT SIMULATION SPEED PARAMETERS ─────────────────────────────────
    CONSTANT_SPEED_RAD_S = 0.1  # Matches your target joint movement speed
    # ────────────────────────────────────────────────────────────────────────

    # ── FIXED GEOMETRIC STEP PARAMETERS ──────────────────────────────────────
    LINEAR_STEP_SIZE_METERS = 0.005  # Sparse 5mm steps to keep calculation ultra-fast
    ANGULAR_STEP_SIZE_RAD   = 0.05   
    # ────────────────────────────────────────────────────────────────────────


    with tqdm(raw_events, desc="Solving Trajectory", smoothing=0.05) as pbar:
        with tqdm(bar_format="{desc}", desc="") as status:
            for event in pbar:
                # ── Status line ──────────────────────────────────────────────
                pos     = event.get("pos", "-")
                pos_str = (
                    f"[{pos[0]:.2f}, {pos[1]:.2f}, {pos[2]:.2f}]"
                    if isinstance(pos, np.ndarray) else str(pos)
                )
                status.set_description_str(
                    f"[Solving] Line {event.get('line', '-')} | "
                    f"{event.get('motion', event['type'])} | pos: {pos_str}"
                )

                # ── Dwell (G4 P...) ──────────────────────────────────────────
                if event["type"] == "dwell":
                    joint_trajectory.append({
                        "q": q_prev.copy(), "motion": "dwell", 
                        "duration": event["duration"], "dt": event["duration"],
                        "tip": _tip(robot, q_prev, tool_length),
                        "tool_length": tool_length,
                    })
                    continue

                # ── Home ─────────────────────────────────────────────────────
                if event["type"] == "home":
                    path = np.linspace(q_prev, q_home, N_interp)
                    dt_step = 2.0 / N_interp # Safe 2-second homing move
                    for q in path:
                        joint_trajectory.append({
                            "q": q, "motion": "rapid", "dt": dt_step,
                            "tip": _tip(robot, q, tool_length),
                            "tool_length": tool_length,
                        })
                    q_prev = q_home.copy()
                    T_prev = T_home
                    continue

                # ── Reorient (G17 / G18 / G19) ───────────────────────────────
                if event["type"] == "reorient":
                    phys_tip = _tip(robot, q_prev, tool_length)

                    # SLERP pivots around the physical tip
                    T_slerp_start = _make_SE3(T_prev.R, phys_tip)
                    T_slerp_end   = _make_SE3(event["rot"].R, phys_tip)

                    R_diff  = T_prev.R.T @ event["rot"].R
                    cos_val = np.clip((np.trace(R_diff) - 1) / 2, -1.0, 1.0)
                    angle   = float(np.arccos(cos_val))
                    if angle < 1e-4:
                        T_prev = _make_SE3(event["rot"].R,
                                           T_prev.t - T_prev.R @ np.array([tool_length, 0, 0])
                                           + event["rot"].R @ np.array([tool_length, 0, 0]))
                        continue

                    num_steps = max(2, int(angle / ANGULAR_STEP_SIZE_RAD))
                    time_for_reorient = angle / 0.5 
                    dt_step = time_for_reorient / num_steps

                    for i in range(num_steps):
                        s          = i / max(num_steps - 1, 1)
                        T_at_tip   = T_slerp_start.interp(T_slerp_end, s)
                        T_ik_step  = T_at_tip * SE3.Tx(-tool_length)
                        sol        = robot.ikine_LM(T_ik_step, q0=q_prev,
                                                    tol=1e-4, ilimit=100)
                        if sol.success:
                            joint_trajectory.append({
                                "q": sol.q, "motion": "reorient", "dt": dt_step,
                                "tip": _tip(robot, sol.q, tool_length),
                                "tool_length": tool_length,
                            })
                            q_prev = sol.q
                        else:
                            reported_errors.add(
                                f"IK Fail (Reorient) at {event['line']}"
                            )

                    # T_prev = gripper-end pose at new orientation, same physical tip
                    T_prev = T_ik_step
                    continue

                # ── Tool change (M06) ─────────────────────────────────────────
                if event["type"] == "tool_change":
                    tc_frames, q_tc_end, new_length = generate_tool_change_trajectory(
                        robot, q_prev,
                        event["from_tool"], event["to_tool"],
                        q_home=q_home, dt=dt_step,
                    )
                    joint_trajectory.extend(tc_frames)

                    current_tool_id = event["to_tool"]
                    tool_length     = new_length
                    q_prev          = q_tc_end
                    T_prev          = robot.fkine(q_prev)
                    continue

                # ── Move events (rapid / linear / circular) ───────────────────
                wp_meters  = event["pos"] * scale + np.asarray(offset)
                target_rot = event["rot"]

                # IK target: position the GRIPPER END so the TOOL TIP lands at wp_meters
                T_ik_target = _ik_target(wp_meters, target_rot, tool_length)

                dist = np.linalg.norm(T_ik_target.t - T_prev.t)
                if dist < 1e-6:
                    T_prev = T_ik_target
                    continue

                num_steps = max(2, int(dist / LINEAR_STEP_SIZE_METERS))
                
                # Fetch exact velocity requested by the G-code
                current_vel = event.get("vel", vel)
                if current_vel <= 0: current_vel = 0.01

                # Calculate exactly how much time this step needs to match the G-Code feedrate
                total_time = dist / current_vel
                dt_step = total_time / num_steps

                if event["motion"] == "rapid":
                    sol = robot.ikine_LM(T_ik_target, q0=q_prev)
                    if not sol.success: sol = robot.ikine_min(T_ik_target, q0=q_prev) 
                    
                    if sol.success:
                        path = np.linspace(q_prev, sol.q, num_steps)
                        for q in path:
                            joint_trajectory.append({
                                "q": q, "motion": "rapid", "dt": dt_step,
                                "tip": _tip(robot, q, tool_length),
                                "tool_length": tool_length,
                            })
                        q_prev = sol.q

                else:   # linear / circular — SLERP on gripper-end poses
                    T_start = T_prev
                    for i in range(num_steps):
                        s        = i / max(num_steps - 1, 1)
                        T_step   = T_start.interp(T_ik_target, s)
                        sol      = robot.ikine_LM(T_step, q0=q_prev,
                                                  tol=1e-4, ilimit=100)
                        if sol.success:
                            joint_trajectory.append({
                                "q": sol.q, "motion": event["motion"], "dt": dt_step,
                                "tip": _tip(robot, sol.q, tool_length),
                                "tool_length": tool_length,
                            })
                            q_prev = sol.q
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