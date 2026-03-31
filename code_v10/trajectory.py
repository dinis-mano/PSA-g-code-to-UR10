import numpy as np
from tqdm import tqdm
import roboticstoolbox as rtb
from spatialmath import SE3
from config import N_INTERP, ACC, VEL, SCALE, OFFSET, MIN_STEPS_PER_METER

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
                T_target = SE3.Trans(wp_meters) * target_rot
                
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

                    # Linear move with locked orientation
                    start_pos = T_prev.t
                    end_pos = wp_meters
                    
                    for i in range(num_steps):
                        s = i / (num_steps - 1)
                        interp_pos = start_pos + (end_pos - start_pos) * s
                        T_step = SE3.Trans(interp_pos) * target_rot
                        
                        # Using current q_prev as seed prevents the wrist from spinning sideways
                        sol = robot.ikine_LM(T_step, q0=q_prev)
                        if sol.success:
                            joint_trajectory.append({"q": sol.q, "motion": "linear", "dt": dt})
                            q_prev = sol.q
                        else:
                            reported_errors.add(f"IK Fail (Linear) at {event['line']}")
                
                T_prev = T_target

            status.set_description_str("")  # ← clears the status line when done
            status.clear()
    
    return(joint_trajectory)