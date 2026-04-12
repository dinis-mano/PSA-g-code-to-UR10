import numpy as np
from tqdm import tqdm
import roboticstoolbox as rtb
from spatialmath import SE3
from config import N_INTERP, ACC, VEL, SCALE, OFFSET, GRIPPER_LENGTH, TOOL_LENGTH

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

    # --- Mover da posição inicial para home ---
    # Calcular IK para a posição offset (tip no offset)
    T_offset = SE3.Trans(np.array(offset)) * SE3.Rx(np.pi / 2)  # orientação neutra na posição offset
    sol_offset = robot.ikine_LM(T_offset, q0=q_home)

    if sol_offset.success:
        # Começar na posição offset
        q_start = sol_offset.q
        # Interpolar da posição offset para q_home
        path = np.linspace(q_start, q_home, N_interp)
        for q in path:
            tip = robot.fkine(q).t
            joint_trajectory.append({"q": q, "motion": "rapid", "dt": dt, "tip": tip})
    else:
        tqdm.write("[Warning] Could not solve IK for offset start position — starting from home directly.")

    # -- 3. Solving trajectory (IK with Speed/Acc Limits) --
    joint_trajectory = []
    q_prev = q_home.copy()
    T_prev = robot.fkine(q_prev)
    reported_errors = set()
    dt = 0.02 

    with tqdm(raw_events, desc="Solving Trajectory", smoothing=0.05) as pbar:
        with tqdm(bar_format="{desc}", desc="") as status:
            for event in pbar:
                # Print [Solving] line
                pos = event.get('pos', '-')
                pos_str = f"[{pos[0]:.2f}, {pos[1]:.2f}, {pos[2]:.2f}]" if isinstance(pos, np.ndarray) else str(pos)
                status.set_description_str(f"[Solving] Line {event['line']} | {event.get('motion', '-')} | pos: {pos_str}")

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
                    int(t_move / dt)
                )
                if event["type"] == "home":
                    path = np.linspace(q_prev, q_home, N_interp)
                    for q in path:
                        tip = (robot.fkine(q) * SE3.Tx(GRIPPER_LENGTH + TOOL_LENGTH)).t
                        joint_trajectory.append({"q": q, "motion": "rapid", "dt": dt, "tip": tip})
                    q_prev = q_home.copy()
                    T_prev = robot.fkine(q_prev)
                    continue

                elif event["motion"] == "rapid":
                    sol = robot.ikine_LM(T_target, q0=q_prev)
                    if sol.success:
                        path = np.linspace(q_prev, sol.q, num_steps)
                        for q in path:
                            tip = (robot.fkine(q) * SE3.Tx(GRIPPER_LENGTH + TOOL_LENGTH)).t
                            joint_trajectory.append({"q": q, "motion": "rapid", "dt": dt, "tip": tip})
                        q_prev = sol.q

                else: #For linear and circular motion
                    start_pos = T_prev.t
                    end_pos   = T_target.t

                    for i in range(num_steps):
                        s = i / max(num_steps - 1, 1)
                        interp_pos = start_pos + (end_pos - start_pos) * s
 
                        T_step = SE3.Trans(interp_pos) * target_rot
                        sol = robot.ikine_LM(T_step, q0=q_prev, tol=1e-4, ilimit=100)
                        
                        if sol.success:
                            tip = (robot.fkine(sol.q) * SE3.Tx(GRIPPER_LENGTH + TOOL_LENGTH)).t  # ← sol.q, não q
                            joint_trajectory.append({"q": sol.q, "motion": event["motion"], "dt": dt, "tip": tip})
                            q_prev = sol.q
                        else:
                            reported_errors.add(f"IK Fail (Linear) at {event['line']}")

                T_prev = T_target

            status.set_description_str("")  # ← clears the status line when done
            status.clear()
    
    return(joint_trajectory)