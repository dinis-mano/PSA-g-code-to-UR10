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

# Fallback defaults to ensure the app works even without the config.json file
DEFAULT_SETTINGS = {
    "INFO": False,
    "TOOL_INFO": False,
    "Q_HOME": [0, -1.5708, 1.5708, -1.5708, -1.5708, 0],
    "SCALE": 0.001,
    "OFFSET": [-0.99872, -0.05770, 0.08030],
    "VEL": 0.01,
    "RAPID_VEL": 0.01,
    "ACC": 0.3,
    "N_INTERP": 75,
    "N_ARC": 20,
    "MIN_TRAJ_SIZE": 0.001,
    "GRIPPER_LENGTH": 0.100,
    "TOOL_RADIUS": 0.010,
    "INITIAL_TOOL_ID": 0,
    "REORIENT_VEL": 0.5,
    "RENDER_EVERY": 5,
    "COALESCE_ANGLE": 1.0,
    "ROBOT_IP": "192.168.56.2",
    "UPLOAD_METHOD": "sftp",
    "SFTP_USERNAME": "root",
    "SFTP_PASSWORD": "easybot",
    "ROBOT_UPDATE_TIMING": 125,
    "LINEAR_STEP_SIZE_METERS": 0.001,
    "ANGULAR_STEP_SIZE_RAD": 0.05
}

if os.path.exists(json_path):
    with open(json_path, 'r') as f:
        config_data = json.load(f)
else:
    print(f"[Warning] config.json not found at {json_path}. Using default settings.")
    config_data = DEFAULT_SETTINGS

# --- EXPOSE GLOBALS ---
INFO            = config_data.get("INFO", DEFAULT_SETTINGS["INFO"])
TOOL_INFO       = config_data.get("TOOL_INFO", DEFAULT_SETTINGS["TOOL_INFO"])
Q_HOME          = config_data.get("Q_HOME", DEFAULT_SETTINGS["Q_HOME"])
SCALE           = config_data.get("SCALE", DEFAULT_SETTINGS["SCALE"])

# Custom Offset Logic (Maintained)
_raw_offset     = config_data.get("OFFSET", DEFAULT_SETTINGS["OFFSET"])
OFFSET          = (-_raw_offset[0]-0.057, -_raw_offset[1]-0.008, _raw_offset[2]-0.030)

VEL             = config_data.get("VEL", DEFAULT_SETTINGS["VEL"])
RAPID_VEL       = config_data.get("RAPID_VEL", DEFAULT_SETTINGS["RAPID_VEL"])
ACC             = config_data.get("ACC", DEFAULT_SETTINGS["ACC"])
N_INTERP        = config_data.get("N_INTERP", DEFAULT_SETTINGS["N_INTERP"])
N_ARC           = config_data.get("N_ARC", DEFAULT_SETTINGS["N_ARC"])
MIN_TRAJ_SIZE   = config_data.get("MIN_TRAJ_SIZE", DEFAULT_SETTINGS["MIN_TRAJ_SIZE"])
GRIPPER_LENGTH  = config_data.get("GRIPPER_LENGTH", DEFAULT_SETTINGS["GRIPPER_LENGTH"])
TOOL_RADIUS     = config_data.get("TOOL_RADIUS", DEFAULT_SETTINGS["TOOL_RADIUS"])
INITIAL_TOOL_ID = config_data.get("INITIAL_TOOL_ID", DEFAULT_SETTINGS["INITIAL_TOOL_ID"])
REORIENT_VEL    = config_data.get("REORIENT_VEL", DEFAULT_SETTINGS["REORIENT_VEL"])
RENDER_EVERY    = config_data.get("RENDER_EVERY", DEFAULT_SETTINGS["RENDER_EVERY"])
COALESCE_ANGLE  = config_data.get("COALESCE_ANGLE", DEFAULT_SETTINGS["COALESCE_ANGLE"])

ROBOT_IP                = config_data.get("ROBOT_IP", DEFAULT_SETTINGS["ROBOT_IP"])
UPLOAD_METHOD           = config_data.get("UPLOAD_METHOD", DEFAULT_SETTINGS["UPLOAD_METHOD"])
SFTP_USERNAME           = config_data.get("SFTP_USERNAME", DEFAULT_SETTINGS["SFTP_USERNAME"])
SFTP_PASSWORD           = config_data.get("SFTP_PASSWORD", DEFAULT_SETTINGS["SFTP_PASSWORD"])
ROBOT_UPDATE_TIMING     = config_data.get("ROBOT_UPDATE_TIMING", DEFAULT_SETTINGS["ROBOT_UPDATE_TIMING"])
LINEAR_STEP_SIZE_METERS = config_data.get("LINEAR_STEP_SIZE_METERS", DEFAULT_SETTINGS["LINEAR_STEP_SIZE_METERS"])
ANGULAR_STEP_SIZE_RAD   = config_data.get("ANGULAR_STEP_SIZE_RAD", DEFAULT_SETTINGS["ANGULAR_STEP_SIZE_RAD"])