import os
import sys
import json

# Determine if the application is running as a script or a compiled PyInstaller .exe
if getattr(sys, 'frozen', False):
    # Running inside PyInstaller bundle; look in the directory of the .exe file
    BASE_DIR = os.path.dirname(sys.executable)
else:
    # Running as a normal Python script
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))

json_path = os.path.join(BASE_DIR, "config.json")

# Fallback defaults if the JSON file is missing
DEFAULT_SETTINGS = {
    "INFO": False, "TOOL_INFO": True,
    "Q_HOME": [0, -1.5708, 1.5708, -1.5708, -1.5708, 0],
    "SCALE": 0.001, "OFFSET": [0.5, 0.0, 0.3],
    "VEL": 3000.0, "RAPID_VEL": 9000.0, "ACC": 0.3,
    "N_INTERP": 75, "N_ARC": 20, "MIN_TRAJ_SIZE": 0.001,
    "GRIPPER_LENGTH": 0.10112, "TOOL_RADIUS": 0.010,
    "INITIAL_TOOL_ID": 0, "REORIENT_VEL": 0.5,
    "RENDER_EVERY": 3, "COALESCE_ANGLE": 3.0
}

if os.path.exists(json_path):
    with open(json_path, 'r') as f:
        config_data = json.load(f)
else:
    print(f"[Warning] config.json not found at {json_path}. Using default settings.")
    config_data = DEFAULT_SETTINGS

# Expose the dictionary keys as global constants so your other modules don't break
INFO            = config_data.get("INFO", False)
TOOL_INFO       = config_data.get("TOOL_INFO", True)
Q_HOME          = config_data.get("Q_HOME", [0, -1.5708, 1.5708, -1.5708, -1.5708, 0])
SCALE           = config_data.get("SCALE", 0.001)

# Dynamically invert the X coordinate to make it symmetric to what is inside config.json
_raw_offset     = config_data.get("OFFSET", [0.5, 0.0, 0.3])
OFFSET          = (-_raw_offset[0], _raw_offset[1], _raw_offset[2])

VEL             = config_data.get("VEL", 3000.0)
RAPID_VEL       = config_data.get("RAPID_VEL", 9000.0)
ACC             = config_data.get("ACC", 0.3)
N_INTERP        = config_data.get("N_INTERP", 75)
N_ARC           = config_data.get("N_ARC", 20)
MIN_TRAJ_SIZE   = config_data.get("MIN_TRAJ_SIZE", 0.001)
GRIPPER_LENGTH  = config_data.get("GRIPPER_LENGTH", 0.10112)
TOOL_RADIUS     = config_data.get("TOOL_RADIUS", 0.010)
INITIAL_TOOL_ID = config_data.get("INITIAL_TOOL_ID", 0)
REORIENT_VEL    = config_data.get("REORIENT_VEL", 0.5)
RENDER_EVERY    = config_data.get("RENDER_EVERY", 3)
COALESCE_ANGLE  = config_data.get("COALESCE_ANGLE", 3.0)