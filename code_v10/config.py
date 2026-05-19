# Console
INFO        :bool  = False   # Show [Info] on the Console
TOOL_INFO   :bool  = False    # Show [Info] on the Console

# Robot
Q_HOME             = [0, -1.5708, 1.5708, -1.5708, -1.5708, 0]

# Trajectory
SCALE       :float = 0.001
OFFSET      :tuple = (0.5, 0.0, 0.3)
VEL         :float = 0.001  # mm/min
RAPID_VEL   :float = 0.003  # mm/min
ACC         :float = 0.03
N_INTERP    :int   = 75
N_ARC       :int   = 20
MIN_TRAJ_SIZE :float = 0.001

# Tool compensation
GRIPPER_LENGTH: float = 0.10112  # m
#TOOL_LENGTH = 0.12931  # m
TOOL_RADIUS = 0.010  # m

INITIAL_TOOL_ID = 0

REORIENT_VEL   :float = 0.5  # rad/s — angular speed for G17/G18/G19 wrist rotation

RENDER_EVERY   :int   = 3
COALESCE_ANGLE :float = 3.0