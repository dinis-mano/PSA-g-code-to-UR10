import numpy as np
from tqdm import tqdm
import roboticstoolbox as rtb
from spatialmath import SE3
from config import N_INTERP, ACC, VEL, SCALE, OFFSET, MIN_STEPS_PER_METER
from tool_change import generate_tool_change_trajectory  # [M06]
 
# ---------------------------------------------------------------------------
# Why we dropped move_lin (Jacobian) for machining moves:
#
# move_lin accumulates drift *between* events, not just within them.
# The G-code produces long chains of very short arc segments (~2mm each,
# 2–3 Jacobian steps per segment).  At each segment boundary, q_prev comes
# from the Jacobian (with small drift) while T_prev is the exact theoretical
# target.  The next segment inherits that mismatch.  Over 20 arc segments
# the error compounds → the robot spirals away from the intended path.
#
# Fix: use IK-once + joint-space interpolation for ALL moves (linear, arc).
# - One IK call per segment (fast — same cost as a rapid).
# - IK seeded from q_prev keeps the elbow/shoulder config consistent.
# - No inter-segment drift because q_prev is always IK-corrected.
# - Path is joint-space (slightly curved), but for short segments (<5mm)
#   the deviation from a Cartesian straight line is sub-millimetre.
# ---------------------------------------------------------------------------
 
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
    reported_errors = set()
    dt = 0.02
 
    # [M06] Active tool state
    current_tool_id = 0
    tool_length     = 0.0
 
    with tqdm(raw_events, desc="Solving Trajectory", smoothing=0.05) as pbar:
        with tqdm(bar_format="{desc}", desc="") as status:
            for event in pbar:
                status.set_description_str(
                    f"[Solving] Line {event['line']} | "
                    f"{event.get('motion', event['type'])} | "
                    f"pos: {event.get('pos', '-')}"
                )
 
                # --------------------------------------------------------
                # Home
                # --------------------------------------------------------
                if event["type"] == "home":
                    path = np.linspace(q_prev, q_home, N_interp)
                    for q in path:
                        joint_trajectory.append({"q": q, "motion": "rapid", "dt": dt})
                    q_prev = q_home.copy()
                    T_prev = robot.fkine(q_prev)
                    continue
 
                # --------------------------------------------------------
                # [M06] Tool change
                # --------------------------------------------------------
                if event["type"] == "tool_change":
                    tc_frames, q_curr, new_length = generate_tool_change_trajectory(
                        robot,
                        q_prev,
                        event["from_tool"],
                        event["to_tool"],
                        q_home=q_home,
                        dt=dt,
                    )
                    joint_trajectory.extend(tc_frames)
                    q_prev          = q_curr
                    T_prev          = robot.fkine(q_prev)
                    current_tool_id = event["to_tool"]
                    tool_length     = new_length
                    continue
 
                # --------------------------------------------------------
                # All motion events (rapid, linear, circular)
                # --------------------------------------------------------
                wp_meters  = event["pos"] * scale + offset
                target_rot = event["rot"]
 
                # [M06] TCP compensation: offset flange by tool_length along
                # tool axis so the programmed tip lands on wp_meters.
                T_target = (
                    SE3.Trans(wp_meters)
                    * target_rot
                    * SE3.Trans([0, 0, -tool_length])
                )
 
                dist = np.linalg.norm(T_target.t - T_prev.t)
                if dist < 1e-6:
                    continue
 
                vel       = event["vel"]
                t_move    = dist / vel
                num_steps = max(
                    2,
                    int(t_move / dt),
                    int(dist * MIN_STEPS_PER_METER),
                )
 
                # IK once at target, seeded from current config.
                # Joint-space interpolation for ALL move types.
                # This is identical to the rapid logic but preserves the
                # motion label so the viewer can colour the path correctly.
                sol = robot.ikine_LM(T_target, q0=q_prev, tol=1e-4, ilimit=200)
                if sol.success:
                    path = np.linspace(q_prev, sol.q, num_steps)
                    label = event["motion"]  # "rapid" | "linear" | "circular"
                    for q in path:
                        joint_trajectory.append({"q": q, "motion": label, "dt": dt})
                    q_prev = sol.q
                else:
                    err_key = f"IK Fail ({event['motion']}) at {event['line']}"
                    if err_key not in reported_errors:
                        tqdm.write(
                            f"[IK Fail] {event['motion']} at {event['line']} "
                            f"— target: {np.round(T_target.t, 3)}"
                        )
                        reported_errors.add(err_key)
 
                T_prev = T_target
 
            status.set_description_str("")
            status.clear()
 
    return joint_trajectory