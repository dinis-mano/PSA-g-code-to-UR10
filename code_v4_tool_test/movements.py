import numpy as np

# ------------------------------------------------------------
# Jacobian-based linear move  (Dado em RI)
# ------------------------------------------------------------
def move_lin(robot, point_i, point_f, q_i, N):
    """
    Incrementally moves from point_i to point_f in Cartesian space
    using the Jacobian pseudo-inverse at each step

    Parameters
    ----------
    robot   : DHRobot
    point_i : (3,) start position in metres
    point_f : (3,) end   position in metres
    q_i     : (6,) starting joint configuration
    N       : number of interpolation stepx
    """
    point_i = np.asarray(point_i, dtype=float).reshape(3)
    point_f = np.asarray(point_f, dtype=float).reshape(3)
    Q       = np.asarray(q_i,     dtype=float).reshape(6)

    dr   = (point_f - point_i) / N
    path = np.zeros((N, 6))

    # Equação de Rob. Idustrial
    for n in range(N):
        J  = robot.jacob0(Q)         # 6x6 Jacobian in base frame
        JI = np.linalg.pinv(J)       # Moore-Penrose pseudo-inverse

        v  = np.hstack((dr, [0.0, 0.0, 0.0]))   # [dx dy dz | 0 0 0]
        dq = JI @ v                              # (6,) joint increment

        Q        = Q + dq
        path[n]  = Q

    return path


# ------------------------------------------------------------
# Rapid move  (Inverse Kinematics)
# ------------------------------------------------------------
def move_rapid(robot, point_f, q_i, N_interp):
    """
    Computes the target joint configuration via IK for a G00 rapid move,
    then interpolates in joint space from q_i to that configuration.

    Parameters
    ----------
    robot    : DHRobot
    point_f  : (3,) target position in metres
    q_i      : (6,) current joint configuration
    N_interp : number of interpolation steps for the joint-space swing

    Returns
    -------
    path : (N_interp, 6) array of joint angles, or None if IK failed
    """
    from spatialmath import SE3

    point_f = np.asarray(point_f, dtype=float).reshape(3)
    q_i     = np.asarray(q_i,     dtype=float).reshape(6)

    # Build target pose: position only, keep tool pointing down
    target = SE3(point_f[0], point_f[1], point_f[2]) * SE3.RPY([np.pi, 0, 0])

    sol = robot.ikine_LM(target, q0=q_i, tol=1e-4, ilimit=100)

    if not sol.success:
        return None   # caller will fall back to move_lin

    q_f = sol.q

    # Linear interpolation in joint space  (simple lerp, N steps)
    path = np.array([
        q_i + (q_f - q_i) * t
        for t in np.linspace(0, 1, N_interp)
    ])

    return path