import numpy as np
from spatialmath import SE3

def move_lin(robot, T_i, T_f, q_i, N):
    Q = np.asarray(q_i, dtype=float).reshape(6)
    path = np.zeros((N, 6))

    for n in range(N):
        T_curr = robot.fkine(Q) # Current pose in Base Frame
        
        # Interpolate the goal pose
        s = (n + 1) / N
        T_target = T_i.interp(T_f, s)
        
        # FIX: Calculate the delta in the WORLD (BASE) frame
        # We use the difference between target and current, 
        # expressed as a spatial velocity vector [dx, dy, dz, wx, wy, wz]
        v = T_curr.delta(T_target) 

        # Base-frame Jacobian
        J = robot.jacob0(Q)
        
        # Solve for dq using Damped Least Squares (to avoid 'random' jumps near singularities)
        # Instead of just pinv, we add a tiny 'damping' factor (0.01)
        # dq = J.T @ inv(J@J.T + lambda^2 * I) @ v
        lbda = 0.02
        JJT = J @ J.T
        damping = (lbda**2) * np.eye(6)
        dq = J.T @ np.linalg.solve(JJT + damping, v)
        
        Q = Q + dq
        path[n] = Q
        
    return path

def move_rapid(robot, point_f, orientation, q_i, N_interp):
    """
    IK once, then linear interpolation in JOINT space (curved Cartesian path).
    """
    point_f = np.asarray(point_f, dtype=float).reshape(3)
    q_i     = np.asarray(q_i,     dtype=float).reshape(6)

    # Use 'xyz' order to match your parse_gcode settings
    target = SE3(point_f) * SE3.RPY(orientation, order="xyz")

    sol = robot.ikine_LM(target, q0=q_i, tol=1e-4, ilimit=100)

    if not sol.success:
        return None 

    # Joint space interpolation (jtraj-style)
    return np.linspace(q_i, sol.q, N_interp)