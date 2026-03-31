# Console
INFO        :bool  = False   # Show [Info] on the Console

# Robot
Q_HOME             = [0, -1.5708, 1.5708, -1.5708, -1.5708, 0]

# Trajectory
SCALE       :float = 0.001
OFFSET      :tuple = (0.5, 0.0, 0.3)
VEL         :float = 0.1  # m/s
RAPID_VEL   :float = 0.3  # m/s
ACC         :float = 0.3
N_INTERP    :int   = 50
N_ARC       :int   = 20
MIN_STEPS_PER_METER = 200  # increase for smoother long lines
