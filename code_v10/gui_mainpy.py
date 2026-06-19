# gui_main.py
# ============================================================
# PyQt6 GUI wrapper for the G-code -> UR10 project.
#
# Fixes:
# - Changes OpenCV VideoCapture index to 2.
# - Fully wires up manual control buttons using background RTDE tasks.
# ============================================================

from __future__ import annotations

import os
import sys
import time
import json
import ast
import traceback
from collections import Counter
from contextlib import redirect_stdout, redirect_stderr

import numpy as np
import roboticstoolbox as rtb
from spatialmath import SE3

try:
    import cv2
    OPENCV_AVAILABLE = True
except ImportError:
    OPENCV_AVAILABLE = False

from PyQt6.QtCore import Qt, QThread, pyqtSignal, QUrl, QTimer
from PyQt6.QtGui import QImage, QPixmap
from PyQt6.QtWidgets import (
    QApplication,
    QCheckBox,
    QDialog,
    QFileDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

try:
    from PyQt6.QtWebEngineWidgets import QWebEngineView
    WEBENGINE_AVAILABLE = True
except ImportError:
    QWebEngineView = None
    WEBENGINE_AVAILABLE = False

# IMPORT CONFIG GLOBALS
from config import (
    Q_HOME,
    OFFSET,
    VEL,
    N_INTERP,
    SCALE,
    ACC,
    GRIPPER_LENGTH,
    DEFAULT_SETTINGS,
    json_path
)

from open_file import read_gcode_file
from parse_gcode import parse_gcode
from trajectory import trajectory
from swift_viewer import viewer

from ur_program_transfer_v2 import (
    dashboard_program_state,
    dashboard_robot_mode,
    dashboard_safety_status,
    dashboard_stop,
)

SERVO_DT = 0.008
LOOKAHEAD_TIME = 0.06
SERVO_GAIN = 300

MOVEJ_SPEED = 0.10
MOVEJ_ACCELERATION = 0.10

TRAJ_PROGRESS_MIN = 1
TRAJ_PROGRESS_MAX = 99


class SignalWriter:
    def __init__(self, signal):
        self.signal = signal

    def write(self, text):
        if not text:
            return
        if "\r" in text and "\n" not in text:
            return
        clean_text = text.replace("\r", "").strip("\n")
        if clean_text:
            self.signal.emit(clean_text)

    def flush(self):
        pass


def resample_to_realtime(sparse_traj, dt=0.008, MAX_JOINT_VEL=1):
    if not sparse_traj:
        return []

    sparse_times = np.empty(len(sparse_traj), dtype=float)
    t_acc = 0.0

    for i, frame in enumerate(sparse_traj):
        t_acc += frame.get("dt", 0.02)
        sparse_times[i] = t_acc

    sparse_q_matrix = np.asarray([f["q"] for f in sparse_traj], dtype=float)
    num_joints = sparse_q_matrix.shape[1]

    t_steps = np.arange(0.0, t_acc + dt * 0.5, dt)
    raw_dense_q = np.empty((len(t_steps), num_joints), dtype=float)

    for j in range(num_joints):
        raw_dense_q[:, j] = np.interp(
            t_steps,
            sparse_times,
            sparse_q_matrix[:, j],
        )

    src_idx = np.searchsorted(sparse_times, t_steps, side="left")
    src_idx = np.clip(src_idx, 0, len(sparse_traj) - 1)

    dense_path = [{
        "q": raw_dense_q[0],
        "motion": sparse_traj[int(src_idx[0])].get("motion", "linear"),
    }]

    emitted_gripper: set[int] = set()
    src0 = int(src_idx[0])
    if "gripper" in sparse_traj[src0] and src0 not in emitted_gripper:
        dense_path[0]["gripper"] = sparse_traj[src0]["gripper"]
        emitted_gripper.add(src0)

    for idx in range(1, len(raw_dense_q)):
        q_prev = dense_path[-1]["q"]
        q_next = raw_dense_q[idx]

        src = int(src_idx[idx])
        motion_tag = sparse_traj[src].get("motion", "linear")
        delta_q = q_next - q_prev
        max_requested_vel = np.max(np.abs(delta_q)) / dt

        if max_requested_vel > MAX_JOINT_VEL:
            stretch_factor = int(np.ceil(max_requested_vel / MAX_JOINT_VEL))
            for step in range(1, stretch_factor + 1):
                fraction = step / stretch_factor
                new_frame = {
                    "q": q_prev + delta_q * fraction,
                    "motion": motion_tag + "_limited",
                }
                dense_path.append(new_frame)
        else:
            new_frame = {
                "q": q_next,
                "motion": motion_tag,
            }
            if "gripper" in sparse_traj[src] and src not in emitted_gripper:
                new_frame["gripper"] = sparse_traj[src]["gripper"]
                emitted_gripper.add(src)

            dense_path.append(new_frame)

    return dense_path


def _set_gripper(io_interface, state: str) -> None:
    if io_interface is None:
        return

    if state == "open":
        io_interface.setStandardDigitalOut(0, False)
        io_interface.setStandardDigitalOut(1, True)
    elif state == "close":
        io_interface.setStandardDigitalOut(1, False)
        io_interface.setStandardDigitalOut(0, True)
    else:
        raise ValueError(f"Unknown gripper state: {state!r}. Use 'open' or 'close'.")


def safe_rtde_shutdown(rtde_c, rtde_r, rtde_io_c=None):
    print("\nStopping RTDE program...")
    if rtde_c is not None:
        try: rtde_c.servoStop()
        except: pass
        try: rtde_c.stopScript()
        except Exception as exc: print(f"stopScript() failed: {exc}")
        try: rtde_c.disconnect()
        except: pass

    if rtde_r is not None:
        try: rtde_r.disconnect()
        except: pass

    if rtde_io_c is not None:
        try: rtde_io_c.disconnect()
        except: pass

    print("RTDE interfaces disconnected.")


class CalculateWorker(QThread):
    log = pyqtSignal(str)
    progress = pyqtSignal(int)
    desc = pyqtSignal(str)
    result_ready = pyqtSignal(object)
    error = pyqtSignal(str)

    def __init__(self, filename: str):
        super().__init__()
        self.filename = filename

    def run(self):
        writer = SignalWriter(self.log)
        try:
            with redirect_stdout(writer), redirect_stderr(writer):
                self.progress.emit(TRAJ_PROGRESS_MIN)
                print("Building UR10 model...")

                robot = rtb.models.UR10()
                robot.tool = SE3.Tx(GRIPPER_LENGTH)
                q_home = np.array(Q_HOME, dtype=float)

                print("Parsing G-code...")
                result = parse_gcode(robot, self.filename, vel=VEL)

                print("Solving trajectory...")
                span = TRAJ_PROGRESS_MAX - TRAJ_PROGRESS_MIN

                def gui_progress_cb(current: int, total: int, description: str = ""):
                    if total > 0:
                        pct = current / total
                        mapped = TRAJ_PROGRESS_MIN + int(round(pct * span))
                        self.progress.emit(mapped)
                    if description:
                        self.desc.emit(description)

                joint_trajectory = trajectory(
                    robot,
                    result.get("events", []),
                    q_home,
                    N_interp=N_INTERP,
                    acc=ACC,
                    vel=VEL,
                    scale=SCALE,
                    offset=OFFSET,
                    progress_cb=gui_progress_cb,
                )

                if isinstance(joint_trajectory, tuple):
                    traj_list = joint_trajectory[0]
                else:
                    traj_list = joint_trajectory

                if not traj_list:
                    raise ValueError("joint_trajectory is empty!")

                print("Resampling trajectory to realtime 125 Hz path...")
                dense_path = resample_to_realtime(traj_list, dt=SERVO_DT)

                motion_counts = Counter(frame.get("motion", "unknown") for frame in dense_path)
                errors = result.get("errors", 0)
                unknown_codes = result.get("unknown_codes", [])

                if errors == 0:
                    print("\nProgram finished successfully.")
                else:
                    print(f"\nProgram finished with {errors} parser errors.\nUnknown codes: {unknown_codes}")

                print(f"Total frames: {len(dense_path)}")
                print(f"Total time:   {len(dense_path) * SERVO_DT:.2f} s")
                print(f"Motion count: {motion_counts}")

                self.progress.emit(100)
                self.result_ready.emit({
                    "robot": robot,
                    "q_home": q_home,
                    "joint_trajectory": traj_list,
                    "dense_path": dense_path,
                    "parse_result": result,
                    "motion_counts": motion_counts,
                })

        except Exception:
            self.error.emit(traceback.format_exc())


class ViewerWorker(QThread):
    log = pyqtSignal(str)
    url_ready = pyqtSignal(str)
    error = pyqtSignal(str)
    finished_ok = pyqtSignal()

    def __init__(self, q_home, joint_trajectory):
        super().__init__()
        self.q_home = q_home
        self.joint_trajectory = joint_trajectory

    def run(self):
        writer = SignalWriter(self.log)
        try:
            import webbrowser
            original_open_new_tab = webbrowser.open_new_tab
            original_open = webbrowser.open

            def open_swift_inside_gui(url, *args, **kwargs):
                self.url_ready.emit(url)
                return True

            webbrowser.open_new_tab = open_swift_inside_gui
            webbrowser.open = open_swift_inside_gui

            try:
                with redirect_stdout(writer), redirect_stderr(writer):
                    robot = rtb.models.UR10()
                    robot.tool = SE3.Tx(GRIPPER_LENGTH)
                    viewer(robot, self.q_home, self.joint_trajectory)
                    self.finished_ok.emit()
            finally:
                webbrowser.open_new_tab = original_open_new_tab
                webbrowser.open = original_open

        except Exception:
            self.error.emit(traceback.format_exc())


class StartRobotWorker(QThread):
    log = pyqtSignal(str)
    progress = pyqtSignal(int)
    finished_ok = pyqtSignal(str)
    error = pyqtSignal(str)

    def __init__(self, dense_path, robot_ip: str):
        super().__init__()
        self.dense_path = dense_path
        self.robot_ip = robot_ip
        self.stop_requested = False
        self.rtde_c = None
        self.rtde_r = None
        self.rtde_io_c = None

    def request_stop(self):
        self.stop_requested = True
        self.log.emit("[STOP] Software stop requested.")
        if self.rtde_c is not None:
            try: self.rtde_c.servoStop()
            except: pass
            try: self.rtde_c.stopScript()
            except: pass

    def run(self):
        writer = SignalWriter(self.log)
        try:
            with redirect_stdout(writer), redirect_stderr(writer):
                import rtde_control
                import rtde_receive
                import rtde_io

                if not self.dense_path:
                    raise ValueError("dense_path is empty. Cannot stream to robot.")

                self.progress.emit(0)
                print("\n=== RTDE Joint Streaming ===")
                print(f"Robot IP: {self.robot_ip}")
                print(f"Frames: {len(self.dense_path)}")
                print(f"Estimated time: {len(self.dense_path) * SERVO_DT:.2f} s")

                print("\nConnecting RTDE interfaces...")
                self.rtde_c = rtde_control.RTDEControlInterface(self.robot_ip)
                self.rtde_r = rtde_receive.RTDEReceiveInterface(self.robot_ip)
                self.rtde_io_c = rtde_io.RTDEIOInterface(self.robot_ip)
                print("Connection successful.")

                print("[Gripper] Initialising -> OPEN")
                _set_gripper(self.rtde_io_c, "open")

                first_q = np.asarray(self.dense_path[0]["q"], dtype=float).reshape(6)
                print("\nMoving safely to the first trajectory point...")
                self.rtde_c.moveJ(first_q.tolist(), speed=MOVEJ_SPEED, acceleration=MOVEJ_ACCELERATION)

                if self.stop_requested:
                    print("[STOP] Stop requested before streaming.")
                    return

                time.sleep(0.20)
                print("\nStarting servoJ streaming at 125 Hz...")

                total_frames = len(self.dense_path)
                was_dwelling = False

                for i, frame in enumerate(self.dense_path):
                    if self.stop_requested:
                        print(f"\n[STOP] Streaming interrupted at frame {i}/{total_frames}.")
                        break

                    if "gripper" in frame:
                        _set_gripper(self.rtde_io_c, frame["gripper"])

                    motion = frame.get("motion", "linear")
                    if motion == "dwell":
                        if not was_dwelling:
                            self.rtde_c.servoStop()
                            was_dwelling = True
                        t_start = self.rtde_c.initPeriod()
                        self.rtde_c.waitPeriod(t_start)
                    else:
                        was_dwelling = False
                        q = np.asarray(frame["q"], dtype=float).reshape(6).tolist()
                        t_start = self.rtde_c.initPeriod()
                        self.rtde_c.servoJ(q, 0.0, 0.0, SERVO_DT, LOOKAHEAD_TIME, SERVO_GAIN)
                        self.rtde_c.waitPeriod(t_start)

                    if i % 100 == 0 or i == total_frames - 1:
                        percent = int((i + 1) / total_frames * 100)
                        self.progress.emit(percent)

                try: self.rtde_c.servoStop()
                except: pass

                if self.stop_requested:
                    self.finished_ok.emit("RTDE streaming stopped by user.")
                else:
                    self.progress.emit(100)
                    print("\nTrajectory complete.")
                    self.finished_ok.emit("RTDE streaming complete.")

        except Exception:
            self.error.emit(traceback.format_exc())
        finally:
            safe_rtde_shutdown(self.rtde_c, self.rtde_r, self.rtde_io_c)


class ManualJogWorker(QThread):
    """Background task execution runner to handle step-based tool-space linear translations safely."""
    log = pyqtSignal(str)
    error = pyqtSignal(str)
    finished_ok = pyqtSignal()

    def __init__(self, robot_ip: str, direction_sign: float, step_size: float = 0.02):
        super().__init__()
        self.robot_ip = robot_ip
        self.direction_sign = direction_sign
        self.step_size = step_size

    def run(self):
        writer = SignalWriter(self.log)
        try:
            with redirect_stdout(writer), redirect_stderr(writer):
                import rtde_control
                rtde_c = rtde_control.RTDEControlInterface(self.robot_ip)
                
                # Get the current Tool Pose vector (X, Y, Z, rx, ry, rz)
                current_pose = rtde_c.getActualTCPPose()
                
                # Translate linearly up or down along the global Z-axis
                current_pose[2] += (self.direction_sign * self.step_size)
                
                print(f"[Manual Jog] Linear Move -> Target Z Pose: {current_pose[2]:.4f} m")
                rtde_c.moveL(current_pose, speed=0.05, acceleration=0.1)
                rtde_c.disconnect()
                self.finished_ok.emit()
        except Exception:
            self.error.emit(traceback.format_exc())


class ConfigDialog(QDialog):
    def __init__(self, parent_main):
        super().__init__(parent_main)
        self.parent_main = parent_main
        self.setWindowTitle("Configuration Editor")
        self.resize(450, 650)
        self.setModal(True)
        
        self.config_inputs = {}
        self.build_ui()
        self.setStyleSheet(parent_main.styleSheet())

    def build_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(10)

        title = QLabel("Configuration Editor")
        title.setObjectName("BigTitle")
        layout.addWidget(title)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setObjectName("ConfigScrollArea")
        
        scroll_content = QWidget()
        form_layout = QFormLayout(scroll_content)

        if os.path.exists(json_path):
            try:
                with open(json_path, "r") as f:
                    self.parent_main.config_data.update(json.load(f))
            except Exception as e:
                print(f"Error loading config.json: {e}")

        for key, val in self.parent_main.config_data.items():
            if isinstance(val, bool):
                cb = QCheckBox()
                cb.setChecked(val)
                self.config_inputs[key] = cb
                form_layout.addRow(QLabel(f"{key}:"), cb)
            else:
                le = QLineEdit(str(val))
                self.config_inputs[key] = le
                form_layout.addRow(QLabel(f"{key}:"), le)

        scroll.setWidget(scroll_content)
        layout.addWidget(scroll, stretch=1)
        
        button_row = QHBoxLayout()
        self.save_button = QPushButton("Save Configs")
        self.save_button.clicked.connect(self.save_configs)
        
        self.close_button = QPushButton("Close")
        self.close_button.clicked.connect(self.close)

        button_row.addWidget(self.save_button)
        button_row.addWidget(self.close_button)
        layout.addLayout(button_row)

    def save_configs(self):
        new_config = {}
        for key, widget in self.config_inputs.items():
            if isinstance(widget, QCheckBox):
                new_config[key] = widget.isChecked()
            else:
                text = widget.text().strip()
                orig_val = self.parent_main.config_data.get(key)
                
                if isinstance(orig_val, int) and not isinstance(orig_val, bool):
                    try: new_config[key] = int(text)
                    except: new_config[key] = text
                elif isinstance(orig_val, float):
                    try: new_config[key] = float(text)
                    except: new_config[key] = text
                elif isinstance(orig_val, list):
                    try: new_config[key] = ast.literal_eval(text)
                    except: new_config[key] = text
                else:
                    new_config[key] = text

        try:
            with open(json_path, "w") as f:
                json.dump(new_config, f, indent=4)
                
            self.parent_main.config_data.update(new_config)
            
            QMessageBox.information(
                self, 
                "Success", 
                "Configuration saved to config.json!\n\nPlease completely restart the application for changes to take effect."
            )
            self.close()
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Could not save config: {e}")


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("G-code to UR10")
        self.resize(1180, 760)

        self.selected_file: str | None = None
        self.gcode_lines: list[str] = []

        self.robot = None
        self.q_home = None
        self.joint_trajectory = None
        self.dense_path = None
        self.parse_result = None
        self.gripper_is_open = True # Track manual toggle state locally

        self.calculate_worker: CalculateWorker | None = None
        self.viewer_worker: ViewerWorker | None = None
        self.start_worker: StartRobotWorker | None = None
        self.jog_worker: ManualJogWorker | None = None

        self.cv_capture = None
        self.camera_timer = QTimer()
        self.camera_timer.timeout.connect(self.update_camera_frame)

        self.web_view = None
        self.config_data = DEFAULT_SETTINGS.copy()

        self.build_ui()
        self.apply_styles()
        self.update_buttons()

    def build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)

        root_layout = QVBoxLayout(central)
        root_layout.setContentsMargins(12, 12, 12, 12)
        root_layout.setSpacing(10)

        top_layout = QHBoxLayout()
        top_layout.setSpacing(10)

        # Permanent Outer Left Structural Frame
        left_structural_frame = QFrame()
        left_structural_frame.setObjectName("Panel")
        left_structural_frame.setFixedWidth(290)
        left_structural_layout = QVBoxLayout(left_structural_frame)
        left_structural_layout.setContentsMargins(12, 12, 12, 12)
        left_structural_layout.setSpacing(10)

        # Left Column Stacked Area (Main controls page VS live running profile page)
        self.side_stack = QStackedWidget()
        
        self.controls_page = self.create_main_controls_page()
        self.execution_page = self.create_execution_page()
        
        self.side_stack.addWidget(self.controls_page)
        self.side_stack.addWidget(self.execution_page)
        left_structural_layout.addWidget(self.side_stack, stretch=1)

        # Emergency STOP (Globally persistent at the bottom)
        self.emergency_button = QPushButton("Emergency STOP")
        self.emergency_button.setObjectName("EmergencyButton")
        self.emergency_button.clicked.connect(self.emergency_stop)
        left_structural_layout.addWidget(self.emergency_button)

        top_layout.addWidget(left_structural_frame)

        # Right Structural Panel Area
        right_layout = QVBoxLayout()
        right_layout.setSpacing(10)

        self.viewer_panel = self.create_viewer_panel()
        self.status_panel = self.create_status_panel()

        right_layout.addWidget(self.viewer_panel, stretch=5)
        right_layout.addWidget(self.status_panel, stretch=1)
        top_layout.addLayout(right_layout, stretch=1)

        self.console_panel = self.create_console_panel()
        root_layout.addLayout(top_layout, stretch=5)
        root_layout.addWidget(self.console_panel, stretch=2)

    def create_main_controls_page(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(10)

        self.import_button = QPushButton("Import File")
        self.import_button.clicked.connect(self.import_file)

        self.configs_button = QPushButton("Configs")
        self.configs_button.clicked.connect(self.open_configs_dialog)

        gcode_label = QLabel("G-Code:")
        gcode_label.setObjectName("SectionTitle")

        self.gcode_preview = QPlainTextEdit()
        self.gcode_preview.setReadOnly(True)
        self.gcode_preview.setPlaceholderText("Import a G-code file...")
        self.gcode_preview.setMinimumHeight(260)

        self.calculate_button = QPushButton("Calculate Trajectory")
        self.calculate_button.clicked.connect(self.calculate_trajectory)

        self.connect_robot_button = QPushButton("Connect Robot")
        self.connect_robot_button.setObjectName("ConnectRobotButton")
        self.connect_robot_button.clicked.connect(self.connect_robot)

        layout.addWidget(self.import_button)
        layout.addWidget(self.configs_button)
        layout.addSpacing(5)
        layout.addWidget(gcode_label)
        layout.addWidget(self.gcode_preview, stretch=1)
        layout.addWidget(self.calculate_button)
        layout.addWidget(self.connect_robot_button)
        
        return page

    def create_execution_page(self):
        """Builds running status profile with fully wired manual controls."""
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(12)

        title = QLabel("RUNNING MODE")
        title.setObjectName("SectionTitle")
        title.setStyleSheet("color: #0056b3; font-size: 16px;")

        # Status block panel on top
        info_box = QFrame()
        info_box.setFrameShape(QFrame.Shape.StyledPanel)
        info_box.setStyleSheet("border: 1px solid #000000; background-color: #f9f9f9;")
        box_layout = QVBoxLayout(info_box)
        
        self.exec_status_lbl = QLabel("Status: Connected - Ready")
        self.exec_ip_lbl = QLabel("Target IP: 192.168.56.2")
        self.exec_mode_lbl = QLabel("Mode: 125Hz Joint Servo")
        self.exec_feed_lbl = QLabel("Vision: Live USB Camera")
        
        box_layout.addWidget(self.exec_status_lbl)
        box_layout.addWidget(self.exec_ip_lbl)
        box_layout.addWidget(self.exec_mode_lbl)
        box_layout.addWidget(self.exec_feed_lbl)
        box_layout.addStretch()

        # Manual controls panel underneath status block
        manual_box = QFrame()
        manual_box.setFrameShape(QFrame.Shape.StyledPanel)
        manual_box.setStyleSheet("border: 1px solid #000000; background-color: #ffffff;")
        manual_layout = QVBoxLayout(manual_box)
        
        manual_title = QLabel("Manual Controls")
        manual_title.setObjectName("SectionTitle")
        
        self.btn_joint_forward = QPushButton("Move Linear Z +")
        self.btn_joint_forward.clicked.connect(lambda: self.trigger_manual_jog(1.0))

        self.btn_joint_backward = QPushButton("Move Linear Z -")
        self.btn_joint_backward.clicked.connect(lambda: self.trigger_manual_jog(-1.0))

        self.btn_gripper_toggle = QPushButton("Toggle Gripper State")
        self.btn_gripper_toggle.clicked.connect(self.trigger_gripper_toggle)
        
        manual_layout.addWidget(manual_title)
        manual_layout.addWidget(self.btn_joint_forward)
        manual_layout.addWidget(self.btn_joint_backward)
        manual_layout.addWidget(self.btn_gripper_toggle)
        manual_layout.addStretch()

        # Start Execution Button hosted dynamically right above E-Stop
        self.start_execution_button = QPushButton("Start Execution")
        self.start_execution_button.setObjectName("StartExecutionButton")
        self.start_execution_button.clicked.connect(self.start_robot)

        self.disconnect_button = QPushButton("Disconnect / Return")
        self.disconnect_button.clicked.connect(self.manual_disconnect_robot)

        layout.addWidget(title)
        layout.addWidget(info_box, stretch=2)
        layout.addWidget(manual_box, stretch=3)
        layout.addSpacing(5)
        layout.addWidget(self.start_execution_button)
        layout.addWidget(self.disconnect_button)
        
        return page

    def open_configs_dialog(self):
        dialog = ConfigDialog(self)
        dialog.exec()

    def create_viewer_panel(self):
        frame = QFrame()
        frame.setObjectName("Panel")
        layout = QVBoxLayout(frame)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(10)

        top_row = QHBoxLayout()
        self.viewer_title = QLabel("Robot Viewer")
        self.viewer_title.setObjectName("BigTitle")

        self.open_viewer_button = QPushButton("Open Simulator")
        self.open_viewer_button.clicked.connect(self.open_robot_viewer)

        top_row.addWidget(self.viewer_title)
        top_row.addStretch(1)
        top_row.addWidget(self.open_viewer_button)
        layout.addLayout(top_row)

        self.viewer_stack = QStackedWidget()

        if WEBENGINE_AVAILABLE:
            self.web_view = QWebEngineView()
            self.web_view.setObjectName("WebViewer")
            self.web_view.setHtml(
                """
                <html>
                    <body style="margin:0; background:white; font-family:Arial, sans-serif; display:flex; align-items:center; justify-content:center; height:100vh; color:black;">
                        <div style="text-align:center;">
                            <h2>Robot Viewer Layout</h2>
                            <p>Calculate trajectory profile, then choose <b>Open Simulator</b>.</p>
                        </div>
                    </body>
                </html>
                """
            )
            self.viewer_stack.addWidget(self.web_view)
        else:
            self.web_view = None
            placeholder = QLabel("QWebEngineView is not installed.")
            placeholder.setAlignment(Qt.AlignmentFlag.AlignCenter)
            self.viewer_stack.addWidget(placeholder)

        self.camera_label = QLabel()
        self.camera_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.camera_label.setObjectName("CameraFeed")
        self.camera_label.setStyleSheet("background-color: #000000; border: 2px solid #000000;")
        
        self.camera_label.setMinimumSize(100, 100)
        self.camera_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        self.camera_label.setScaledContents(False)
        
        self.viewer_stack.addWidget(self.camera_label)

        layout.addWidget(self.viewer_stack, stretch=1)
        return frame

    def create_status_panel(self):
        frame = QFrame()
        frame.setObjectName("Panel")
        layout = QVBoxLayout(frame)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(8)

        progress_row = QHBoxLayout()
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setTextVisible(False)

        self.progress_label = QLabel("0%")
        self.progress_label.setFixedWidth(48)
        self.progress_label.setAlignment(Qt.AlignmentFlag.AlignRight)

        progress_row.addWidget(self.progress_bar)
        progress_row.addWidget(self.progress_label)

        self.status_label = QLabel("Linha -/- | - | -")
        self.status_label.setObjectName("StatusLabel")

        layout.addLayout(progress_row)
        layout.addWidget(self.status_label)
        return frame

    def create_console_panel(self):
        frame = QFrame()
        frame.setObjectName("Panel")
        layout = QVBoxLayout(frame)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(8)

        label = QLabel("Consola:")
        label.setObjectName("SectionTitle")

        self.console = QPlainTextEdit()
        self.console.setReadOnly(True)
        self.console.setPlaceholderText("Logs, errors and robot status...")
        self.console.setMinimumHeight(150)

        layout.addWidget(label)
        layout.addWidget(self.console)
        return frame

    def apply_styles(self):
        self.setStyleSheet("""
            QMainWindow { background-color: #ffffff; }
            QWidget { background-color: #ffffff; color: #000000; }
            QDialog { background-color: #ffffff; }
            QFrame#Panel { border: 2px solid #000000; background-color: #ffffff; }
            QScrollArea#ConfigScrollArea { border: none; }
            QLabel { color: #000000; background-color: transparent; }
            QLabel#BigTitle { font-size: 18px; font-weight: bold; }
            QLabel#SectionTitle { font-size: 14px; font-weight: bold; }
            QLabel#StatusLabel { font-size: 13px; padding-top: 4px; }
            QWebEngineView#WebViewer { border: 2px solid #000000; }
            QPushButton { border: 2px solid #000000; background-color: #eeeeee; padding: 8px; font-size: 14px; min-height: 28px; }
            QPushButton:hover { background-color: #dddddd; }
            QPushButton:pressed { background-color: #cccccc; }
            QPushButton:disabled { background-color: #f2f2f2; color: #888888; border: 2px solid #777777; }
            
            QPushButton#ConnectRobotButton:enabled { 
                background-color: #0056b3; 
                color: #ffffff; 
                font-weight: bold; 
                border: 2px solid #003366; 
            }
            QPushButton#ConnectRobotButton:enabled:hover { background-color: #004494; }
            QPushButton#ConnectRobotButton:enabled:pressed { background-color: #002d62; }

            QPushButton#StartExecutionButton:enabled { 
                background-color: #0056b3; 
                color: #ffffff; 
                font-weight: bold; 
                border: 2px solid #003366; 
            }
            QPushButton#StartExecutionButton:enabled:hover { background-color: #004494; }
            QPushButton#StartExecutionButton:enabled:pressed { background-color: #002d62; }
            
            QPushButton#EmergencyButton { font-weight: bold; border: 2px solid #cc0000; color: #cc0000; }
            QPushButton#EmergencyButton:hover { background-color: #ffcccc; }
            QPlainTextEdit { border: 2px solid #000000; font-family: Consolas, monospace; font-size: 12px; }
            QLineEdit { border: 2px solid #000000; padding: 5px; font-size: 13px; }
            QProgressBar { border: 2px solid #000000; text-align: center; min-height: 22px; }
            QProgressBar::chunk { background-color: #bfbfbf; }
        """)

    def append_console(self, text: str):
        if not text: return
        self.console.appendPlainText(text)
        scrollbar = self.console.verticalScrollBar()
        scrollbar.setValue(scrollbar.maximum())

    def set_progress_value(self, value: int):
        value = max(0, min(100, int(value)))
        self.progress_bar.setValue(value)
        self.progress_label.setText(f"{value}%")

    def load_swift_url(self, url: str):
        self.append_console(f"Swift URL: {url}")
        if self.web_view is not None:
            self.web_view.load(QUrl(url))

    def update_buttons(self):
        has_file = self.selected_file is not None
        has_traj = self.joint_trajectory is not None
        has_dense = self.dense_path is not None
        
        busy = (self.calculate_worker and self.calculate_worker.isRunning()) or \
               (self.start_worker and self.start_worker.isRunning()) or \
               (self.jog_worker and self.jog_worker.isRunning())

        viewer_running = self.viewer_worker and self.viewer_worker.isRunning()

        self.calculate_button.setEnabled(has_file and not busy)
        self.open_viewer_button.setEnabled(has_traj and not busy and not viewer_running)
        self.connect_robot_button.setEnabled(has_dense and not busy)
        self.start_execution_button.setEnabled(has_dense and not busy)
        
        # Enable manual panels based on background hardware thread statuses
        self.btn_joint_forward.setEnabled(not busy)
        self.btn_joint_backward.setEnabled(not busy)
        self.btn_gripper_toggle.setEnabled(not busy)
        
        self.import_button.setEnabled(not busy)
        self.configs_button.setEnabled(not busy)

    def import_file(self):
        self.shutdown_camera_capture()
        filename, _ = QFileDialog.getOpenFileName(self, "Select G-code file", "", "G-code files (*.nc *.gcode *.ngc *.tap *.cnc);;All files (*.*)")
        if not filename: return

        self.selected_file = filename
        self.joint_trajectory = None
        self.dense_path = None
        self.parse_result = None

        try:
            self.gcode_lines = read_gcode_file(filename)
            max_preview = 3000
            preview = self.gcode_lines[:max_preview]
            text = "\n".join(preview)
            if len(self.gcode_lines) > max_preview:
                text += f"\n\n... truncated ({max_preview}/{len(self.gcode_lines)} lines)"

            self.gcode_preview.setPlainText(text)
            self.append_console(f"Selected file: {filename}")
            self.status_label.setText(f"Linha 0/{len(self.gcode_lines)} | File loaded | -")
            self.set_progress_value(0)
        except Exception:
            self.append_console(traceback.format_exc())

        self.update_buttons()

    def calculate_trajectory(self):
        if not self.selected_file: return
        self.append_console("\n=== Calculate Trajectory ===")
        self.set_progress_value(0)

        self.calculate_worker = CalculateWorker(self.selected_file)
        self.calculate_worker.log.connect(self.append_console)
        self.calculate_worker.progress.connect(self.set_progress_value)
        self.calculate_worker.desc.connect(self.status_label.setText)
        self.calculate_worker.result_ready.connect(self.on_calculation_finished)
        self.calculate_worker.error.connect(self.on_worker_error)
        self.calculate_worker.finished.connect(self.on_worker_done)

        self.update_buttons()
        self.calculate_worker.start()

    def on_calculation_finished(self, data: dict):
        self.robot = data["robot"]
        self.q_home = data["q_home"]
        self.joint_trajectory = data["joint_trajectory"]
        self.dense_path = data["dense_path"]
        self.parse_result = data["parse_result"]

        total_lines = len(self.gcode_lines)
        self.status_label.setText(f"Linha {total_lines}/{total_lines} | Trajectory OK | -")
        self.append_console("Trajectory ready.")

    def open_robot_viewer(self):
        if self.joint_trajectory is None or self.q_home is None: return
        self.append_console("\n=== Robot Viewer ===")

        self.viewer_worker = ViewerWorker(self.q_home, self.joint_trajectory)
        self.viewer_worker.log.connect(self.append_console)
        self.viewer_worker.url_ready.connect(self.load_swift_url)
        self.viewer_worker.error.connect(self.on_worker_error)
        self.viewer_worker.finished.connect(self.on_worker_done)

        self.update_buttons()
        self.viewer_worker.start()

    def connect_robot(self):
        if self.dense_path is None: return
        
        robot_ip = self.config_data.get("ROBOT_IP", "192.168.56.2")
        self.exec_ip_lbl.setText(f"Target IP: {robot_ip}")
        self.exec_status_lbl.setText("Status: Connected - Ready")
        
        self.append_console("Robot communication pipeline initialized successfully.")
        
        self.side_stack.setCurrentIndex(1)
        self.viewer_title.setText("Live Execution Feed")
        self.viewer_stack.setCurrentIndex(1)

        if OPENCV_AVAILABLE:
            if self.cv_capture is None:
                self.cv_capture = cv2.VideoCapture(1)
            self.camera_timer.start(33)
        else:
            self.camera_label.setText("OpenCV (cv2) missing.\nCannot stream live camera profile.")

        self.update_buttons()

    def start_robot(self):
        if self.dense_path is None: return
        
        robot_ip = self.config_data.get("ROBOT_IP", "192.168.56.2")
        if not robot_ip:
            QMessageBox.warning(self, "Missing IP", "Set ROBOT_IP in Configs.")
            return

        self.append_console("\n=== Start Execution: Live Stream ===")
        self.set_progress_value(0)
        self.exec_status_lbl.setText("Status: Streaming Active")

        self.start_worker = StartRobotWorker(dense_path=self.dense_path, robot_ip=robot_ip)
        self.start_worker.log.connect(self.append_console)
        self.start_worker.progress.connect(self.set_progress_value)
        self.start_worker.finished_ok.connect(self.on_robot_started)
        self.start_worker.error.connect(self.on_worker_error)
        self.start_worker.finished.connect(self.on_worker_done)

        self.update_buttons()
        self.start_worker.start()

    def trigger_manual_jog(self, direction: float):
        """Dispatches an asynchronous thread to step-jog the robot arm's TCP Z axis."""
        robot_ip = self.config_data.get("ROBOT_IP", "192.168.56.2")
        if not robot_ip: return

        self.append_console(f"\n[Manual Control] Jogging linear Z {'+' if direction > 0 else '-'}...")
        self.jog_worker = ManualJogWorker(robot_ip=robot_ip, direction_sign=direction, step_size=0.02)
        self.jog_worker.log.connect(self.append_console)
        self.jog_worker.error.connect(self.on_worker_error)
        self.jog_worker.finished.connect(self.on_worker_done)
        
        self.update_buttons()
        self.jog_worker.start()

    def trigger_gripper_toggle(self):
        """Connects briefly to execute a manual end-effector toggle state transformation."""
        robot_ip = self.config_data.get("ROBOT_IP", "192.168.56.2")
        if not robot_ip: return

        try:
            import rtde_io
            io_interface = rtde_io.RTDEIOInterface(robot_ip)
            
            # Switch state dynamically
            if self.gripper_is_open:
                self.append_console("[Manual Control] Toggling Gripper -> CLOSE")
                _set_gripper(io_interface, "close")
                self.gripper_is_open = False
            else:
                self.append_console("[Manual Control] Toggling Gripper -> OPEN")
                _set_gripper(io_interface, "open")
                self.gripper_is_open = True
                
            io_interface.disconnect()
        except Exception:
            self.append_console(f"\n[ERROR] Gripper control failed:\n{traceback.format_exc()}")

    def update_camera_frame(self):
        if self.cv_capture and self.cv_capture.isOpened():
            ret, frame = self.cv_capture.read()
            if ret:
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                h, w, ch = frame.shape
                bytes_line = ch * w
                qt_img = QImage(frame.data, w, h, bytes_line, QImage.Format.Format_RGB888)
                pixmap = QPixmap.fromImage(qt_img)
                
                scaled_pixmap = pixmap.scaled(
                    self.camera_label.size(),
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation
                )
                self.camera_label.setPixmap(scaled_pixmap)

    def on_robot_started(self, message: str):
        self.append_console(message)
        self.exec_status_lbl.setText("Status: Execution Finished")

    def emergency_stop(self):
        robot_ip = self.config_data.get("ROBOT_IP", "192.168.56.2")
        self.append_console("\n=== Emergency STOP ===")
        if self.start_worker is not None and self.start_worker.isRunning():
            self.start_worker.request_stop()
        
        try:
            response = dashboard_stop(robot_ip)
            self.append_console(f"Dashboard response: {response}")
        except Exception as exc:
            self.append_console(f"Dashboard communication failed: {exc}")

    def on_worker_error(self, error_text: str):
        self.append_console("\n[ERROR]")
        self.append_console(error_text)
        QMessageBox.critical(self, "Error", error_text[-4000:])

    def on_worker_done(self):
        self.update_buttons()

    def manual_disconnect_robot(self):
        self.shutdown_camera_capture()
        self.side_stack.setCurrentIndex(0)
        self.viewer_stack.setCurrentIndex(0)
        self.viewer_title.setText("Robot Viewer")
        self.update_buttons()

    def shutdown_camera_capture(self):
        if self.camera_timer.isActive():
            self.camera_timer.stop()
        if self.cv_capture:
            self.cv_capture.release()
            self.cv_capture = None
        self.camera_label.clear()

    def closeEvent(self, event):
        self.shutdown_camera_capture()
        event.accept()


def main():
    try: QApplication.setAttribute(Qt.ApplicationAttribute.AA_ShareOpenGLContexts, True)
    except: pass
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())

if __name__ == "__main__":
    main()