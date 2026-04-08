import numpy as np
from tqdm import tqdm
import roboticstoolbox as rtb
from spatialmath import SE3
from config import N_INTERP, ACC, VEL, SCALE, OFFSET, MIN_STEPS_PER_METER
from movements import move_lin  # fast Jacobian-based linear move
from tool_change import generate_tool_change_trajectory  # [M06]

# How often (in steps) to re-anchor Jacobian path with a full IK call.
# Prevents drift accumulating on long linear segments.
_REANCHOR_INTERVAL = 30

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

    # -- 3. Solving trajectory (IK with Speed/Acc Limits) --
    joint_trajectory = []
    q_prev = q_home.copy()
    T_prev = robot.fkine(q_prev)
    reported_errors = set()
    dt = 0.02 

    # [M06] Active tool state
    current_tool_id = 0
    tool_length     = 0.0  # TCP Z-offset [m]; 0 = no tool

    with tqdm(raw_events, desc="Solving Trajectory", smoothing=0.05) as pbar:
        with tqdm(bar_format="{desc}", desc="") as status:
            for event in pbar:
                status.set_description_str(f"[Solving] Line {event['line']} | {event.get('motion', '-')} | pos: {event.get('pos', '-')}")
        
                if event["type"] == "home":
                    # Move back to q_home using joint interpolation
                    path = np.linspace(q_prev, q_home, N_interp)
                    for q in path:
                        joint_trajectory.append({"q": q, "motion": "rapid", "dt": dt})
                    q_prev = q_home.copy()
                    T_prev = robot.fkine(q_prev)
                    continue

                # [M06] Tool change event
                # --------------------------------------------------------
                if event["type"] == "tool_change":
                    tc_frames, q_curr, new_length = generate_tool_change_trajectory(
                        robot,
                        q_prev,
                        event["from_tool"],
                        event["to_tool"],
                        q_home=q_home,   # passed so TC can derive safe orientation
                        dt=dt,
                    )
                    joint_trajectory.extend(tc_frames)

                    # Update TCP state for all subsequent moves
                    q_prev          = q_curr
                    T_prev          = robot.fkine(q_prev)
                    current_tool_id = event["to_tool"]
                    tool_length     = new_length
                    continue


                # Standard movement logic
                wp_meters = event["pos"] * scale + offset
                
                # Use the orientation that was active when this move was parsed (set by G17/G18/G19)
                target_rot = event["rot"]

                # [M06] TCP compensation: shift flange back by tool_length
                # so the programmed G-code tip position lands on wp_meters.
                T_target = (
                    SE3.Trans(wp_meters)
                    * target_rot
                    * SE3.Trans([0, 0, -tool_length])
                )
                
                dist = np.linalg.norm(T_target.t - T_prev.t)
                if dist < 1e-6: continue # Error Parameter

                vel = event["vel"]
                
                t_move = dist / vel
                num_steps = max(
                    2,
                    int(t_move / dt),
                    int(dist * MIN_STEPS_PER_METER)   # ← guarantees enough steps for long lines
                )
                
                if event["motion"] == "rapid":
                    sol = robot.ikine_LM(T_target, q0=q_prev)
                    if sol.success:
                        path = np.linspace(q_prev, sol.q, num_steps)
                        for q in path:
                            joint_trajectory.append({"q": q, "motion": "rapid", "dt": dt})
                        q_prev = sol.q
                    else:
                        tqdm.write(f"[IK Fail] Rapid at {event['line']} — target: {T_target.t}")  # ← ADD
                        reported_errors.add(f"IK Fail (Rapid) at {event['line']}")
                
                else: # caso seja linear ou circulo

                    # Linear / circular: Jacobian move_lin with periodic IK
                    # re-anchor to prevent drift accumulation on long segments.
                    q_chunk_start = q_prev
                    T_chunk_start = T_prev
                    step = 0

                   while step < num_steps:
                        # Size of next chunk
                        chunk_end = min(step + _REANCHOR_INTERVAL, num_steps)
                        chunk_len = chunk_end - step
 
                        # Interpolated target for end of this chunk
                        s_end   = chunk_end / num_steps
                        pos_end = T_prev.t + (T_target.t - T_prev.t) * s_end
                        T_chunk_end = SE3.Trans(pos_end) * target_rot
 
                        # Fast Jacobian path for this chunk
                        chunk_path = move_lin(
                            robot, T_chunk_start, T_chunk_end,
                            q_chunk_start, chunk_len
                        )
                        
                        for q in chunk_path:
                            joint_trajectory.append({"q": q, "motion": "linear", "dt": dt})
 
                        q_after_jacobian = chunk_path[-1]
 
                        # Re-anchor: correct accumulated Jacobian drift with IK
                        if chunk_end < num_steps:
                            sol = robot.ikine_LM(
                                T_chunk_end, q0=q_after_jacobian, tol=1e-4, ilimit=150
                            )
                            q_chunk_start = sol.q if sol.success else q_after_jacobian

                        else:
                            q_chunk_start = q_after_jacobian
 
                        T_chunk_start = T_chunk_end
                        step = chunk_end

                    q_prev = q_chunk_start
                
                T_prev = T_target

            status.set_description_str("")  # ← clears the status line when done
            status.clear()
    
    return(joint_trajectory)