# gui_main.py
# ============================================================
# PyQt6 GUI wrapper for the existing G-code -> UR10 project.
#
# This version:
# - Keeps the existing parse_gcode.py / trajectory.py logic.
# - Keeps Swift embedded with QWebEngineView.
# - Does NOT change swift_viewer.py.
# - Keep env.launch(realtime=False) inside swift_viewer.py.
# - "Start Robot" streams joint positions via RTDE servoJ.
# - No .script file is generated/uploaded.
# ============================================================

from __future__ import annotations

import sys
import time
import traceback
from collections import Counter
from contextlib import redirect_stdout, redirect_stderr

import numpy as np
import roboticstoolbox as rtb
from spatialmath import SE3

from PyQt6.QtCore import Qt, QThread, pyqtSignal, QUrl
from PyQt6.QtWidgets import (
    QApplication,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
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

from config import (
    Q_HOME,
    OFFSET,
    VEL,
    N_INTERP,
    SCALE,
    ACC,
    GRIPPER_LENGTH,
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


DEFAULT_ROBOT_IP = "192.168.56.2"

SERVO_DT = 0.008
LOOKAHEAD_TIME = 0.06
SERVO_GAIN = 300

MOVEJ_SPEED = 0.10
MOVEJ_ACCELERATION = 0.10


class SignalWriter:
    """Redirects print/tqdm output from a worker thread into the GUI console."""

    def __init__(self, signal):
        self.signal = signal
        self.buffer = ""

    def write(self, text):
        if not text:
            return

        text = text.replace("\r", "\n")
        self.buffer += text

        while "\n" in self.buffer:
            line, self.buffer = self.buffer.split("\n", 1)
            if line.strip():
                self.signal.emit(line.rstrip())

    def flush(self):
        if self.buffer.strip():
            self.signal.emit(self.buffer.rstrip())
        self.buffer = ""


def resample_to_realtime(sparse_traj, dt=0.008, MAX_JOINT_VEL=1):
    """Expands a sparse trajectory into a dense array of exact dt steps."""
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
    """
    Drive the two-output gripper via UR standard digital outputs.

    Wiring:
        DO 0 -> CLOSE
        DO 1 -> OPEN
    """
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
    """Stop RTDE script safely and disconnect interfaces."""
    print("\nStopping RTDE program...")

    if rtde_c is not None:
        try:
            rtde_c.servoStop()
        except Exception:
            pass

        try:
            rtde_c.stopScript()
        except Exception as exc:
            print(f"stopScript() failed: {exc}")

        try:
            rtde_c.disconnect()
        except Exception:
            pass

    if rtde_r is not None:
        try:
            rtde_r.disconnect()
        except Exception:
            pass

    if rtde_io_c is not None:
        try:
            rtde_io_c.disconnect()
        except Exception:
            pass

    print("RTDE interfaces disconnected.")


class CalculateWorker(QThread):
    log = pyqtSignal(str)
    progress = pyqtSignal(int)
    result_ready = pyqtSignal(object)
    error = pyqtSignal(str)

    def __init__(self, filename: str):
        super().__init__()
        self.filename = filename

    def run(self):
        writer = SignalWriter(self.log)

        try:
            with redirect_stdout(writer), redirect_stderr(writer):
                self.progress.emit(5)
                print("Building UR10 model...")

                robot = rtb.models.UR10()
                robot.tool = SE3.Tx(GRIPPER_LENGTH)

                q_home = np.array(Q_HOME, dtype=float)

                self.progress.emit(15)
                print("Parsing G-code...")

                result = parse_gcode(
                    robot,
                    self.filename,
                    vel=VEL,
                )

                self.progress.emit(45)
                print("Solving trajectory...")

                joint_trajectory = trajectory(
                    robot,
                    result.get("events", []),
                    q_home,
                    N_interp=N_INTERP,
                    acc=ACC,
                    vel=VEL,
                    scale=SCALE,
                    offset=OFFSET,
                )

                if isinstance(joint_trajectory, tuple):
                    traj_list = joint_trajectory[0]
                else:
                    traj_list = joint_trajectory

                if not traj_list:
                    raise ValueError("joint_trajectory is empty!")

                self.progress.emit(85)
                print("Resampling trajectory to realtime 125 Hz path...")

                dense_path = resample_to_realtime(
                    traj_list,
                    dt=SERVO_DT,
                )

                motion_counts = Counter(
                    frame.get("motion", "unknown")
                    for frame in dense_path
                )

                errors = result.get("errors", 0)
                unknown_codes = result.get("unknown_codes", [])

                if errors == 0:
                    print("\nProgram finished successfully.")
                else:
                    print(
                        f"\nProgram finished with {errors} parser errors.\n"
                        f"Unknown codes: {unknown_codes}"
                    )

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
    """
    Opens the existing Swift viewer, but captures the browser URL and sends
    it to the GUI so QWebEngineView can show it inside the main window.

    This does NOT change env.launch(realtime=False) inside swift_viewer.py.
    """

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

                    viewer(
                        robot,
                        self.q_home,
                        self.joint_trajectory,
                    )

                    self.finished_ok.emit()

            finally:
                webbrowser.open_new_tab = original_open_new_tab
                webbrowser.open = original_open

        except Exception:
            self.error.emit(traceback.format_exc())


class StartRobotWorker(QThread):
    """
    Streams the dense joint trajectory directly to the UR10 via RTDE servoJ.

    No .script file is generated or uploaded.
    """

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
        """Software stop request from the GUI."""
        self.stop_requested = True
        self.log.emit("[STOP] Software stop requested.")

        if self.rtde_c is not None:
            try:
                self.rtde_c.servoStop()
            except Exception:
                pass

            try:
                self.rtde_c.stopScript()
            except Exception:
                pass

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
                print("No .script file will be uploaded.")
                print(f"Frames: {len(self.dense_path)}")
                print(f"Estimated time: {len(self.dense_path) * SERVO_DT:.2f} s")

                print("\nDashboard status before RTDE connection:")
                try:
                    print("  robotmode:", dashboard_robot_mode(self.robot_ip))
                    print("  safetystatus:", dashboard_safety_status(self.robot_ip))
                    print("  programState:", dashboard_program_state(self.robot_ip))
                except Exception as exc:
                    print(f"  [Warning] Could not read Dashboard status: {exc}")

                print("\nConnecting RTDE interfaces...")

                self.rtde_c = rtde_control.RTDEControlInterface(self.robot_ip)
                self.rtde_r = rtde_receive.RTDEReceiveInterface(self.robot_ip)
                self.rtde_io_c = rtde_io.RTDEIOInterface(self.robot_ip)

                print("Connection successful.")

                print("[Gripper] Initialising -> OPEN")
                _set_gripper(self.rtde_io_c, "open")

                first_q = np.asarray(self.dense_path[0]["q"], dtype=float).reshape(6)

                print("\nMoving safely to the first trajectory point...")
                self.rtde_c.moveJ(
                    first_q.tolist(),
                    speed=MOVEJ_SPEED,
                    acceleration=MOVEJ_ACCELERATION,
                )

                if self.stop_requested:
                    print("[STOP] Stop requested before streaming.")
                    return

                time.sleep(0.20)

                print("\nStarting servoJ streaming at 125 Hz...")
                print("Use the physical E-stop for real emergencies.")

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
                        self.rtde_c.servoJ(
                            q,
                            0.0,
                            0.0,
                            SERVO_DT,
                            LOOKAHEAD_TIME,
                            SERVO_GAIN,
                        )
                        self.rtde_c.waitPeriod(t_start)

                    if i % 100 == 0 or i == total_frames - 1:
                        percent = int((i + 1) / total_frames * 100)
                        self.progress.emit(percent)

                try:
                    self.rtde_c.servoStop()
                except Exception:
                    pass

                if self.stop_requested:
                    self.finished_ok.emit("RTDE streaming stopped by user.")
                else:
                    self.progress.emit(100)
                    print("\nTrajectory complete.")
                    self.finished_ok.emit("RTDE streaming complete.")

        except Exception:
            self.error.emit(traceback.format_exc())

        finally:
            safe_rtde_shutdown(
                self.rtde_c,
                self.rtde_r,
                self.rtde_io_c,
            )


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

        self.calculate_worker: CalculateWorker | None = None
        self.viewer_worker: ViewerWorker | None = None
        self.start_worker: StartRobotWorker | None = None

        self.web_view = None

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

        self.left_stack = QStackedWidget()
        self.left_stack.setFixedWidth(270)

        self.main_page = self.create_main_controls_page()
        self.configs_page = self.create_configs_page()

        self.left_stack.addWidget(self.main_page)
        self.left_stack.addWidget(self.configs_page)

        top_layout.addWidget(self.left_stack)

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
        frame = QFrame()
        frame.setObjectName("Panel")

        layout = QVBoxLayout(frame)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(10)

        self.import_button = QPushButton("Import File")
        self.import_button.clicked.connect(self.import_file)

        self.configs_button = QPushButton("Configs")
        self.configs_button.clicked.connect(
            lambda: self.left_stack.setCurrentWidget(self.configs_page)
        )

        gcode_label = QLabel("G-Code:")
        gcode_label.setObjectName("SectionTitle")

        self.gcode_preview = QPlainTextEdit()
        self.gcode_preview.setReadOnly(True)
        self.gcode_preview.setPlaceholderText("Import a G-code file...")
        self.gcode_preview.setMinimumHeight(260)

        self.calculate_button = QPushButton("Calculate Trajectory")
        self.calculate_button.clicked.connect(self.calculate_trajectory)

        self.start_robot_button = QPushButton("Start Robot")
        self.start_robot_button.clicked.connect(self.start_robot)

        layout.addWidget(self.import_button)
        layout.addWidget(self.configs_button)
        layout.addSpacing(10)
        layout.addWidget(gcode_label)
        layout.addWidget(self.gcode_preview, stretch=1)
        layout.addWidget(self.calculate_button)
        layout.addWidget(self.start_robot_button)

        return frame

    def create_configs_page(self):
        frame = QFrame()
        frame.setObjectName("Panel")

        layout = QVBoxLayout(frame)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(10)

        title = QLabel("Configs")
        title.setObjectName("BigTitle")

        ip_label = QLabel("IP:")
        self.ip_edit = QLineEdit(DEFAULT_ROBOT_IP)

        execution_label = QLabel("Execution:")
        self.execution_mode_label = QLabel("RTDE joint streaming")
        self.execution_mode_label.setObjectName("SectionTitle")

        servo_label = QLabel(f"servoJ: {SERVO_DT:.3f} s | gain {SERVO_GAIN}")

        manual_label = QLabel("Manual Control:")
        manual_label.setObjectName("SectionTitle")

        manual_grid = QGridLayout()
        manual_grid.setSpacing(8)

        self.z_plus_button = QPushButton("Z+")
        self.z_minus_button = QPushButton("-Z")
        self.x_plus_button = QPushButton("X+")
        self.x_minus_button = QPushButton("-X")
        self.y_plus_button = QPushButton("Y+")
        self.y_minus_button = QPushButton("Y-")

        manual_buttons = [
            self.z_plus_button,
            self.z_minus_button,
            self.x_plus_button,
            self.x_minus_button,
            self.y_plus_button,
            self.y_minus_button,
        ]

        for button in manual_buttons:
            button.setEnabled(False)
            button.setToolTip(
                "Manual jogging is only a visual placeholder for now. "
                "It needs a separate RTDE speedJ/jog implementation."
            )

        manual_grid.addWidget(self.z_plus_button, 0, 1)
        manual_grid.addWidget(self.z_minus_button, 0, 2)
        manual_grid.addWidget(self.x_plus_button, 1, 1)
        manual_grid.addWidget(self.y_plus_button, 2, 0)
        manual_grid.addWidget(self.y_minus_button, 2, 2)
        manual_grid.addWidget(self.x_minus_button, 3, 1)

        self.emergency_button = QPushButton("Emergency STOP")
        self.emergency_button.setObjectName("EmergencyButton")
        self.emergency_button.clicked.connect(self.emergency_stop)

        self.back_button = QPushButton("Back")
        self.back_button.clicked.connect(
            lambda: self.left_stack.setCurrentWidget(self.main_page)
        )

        layout.addWidget(title)

        layout.addWidget(ip_label)
        layout.addWidget(self.ip_edit)

        layout.addSpacing(8)
        layout.addWidget(execution_label)
        layout.addWidget(self.execution_mode_label)
        layout.addWidget(servo_label)

        layout.addSpacing(18)
        layout.addWidget(manual_label)
        layout.addLayout(manual_grid)

        layout.addStretch(1)
        layout.addWidget(self.emergency_button)
        layout.addWidget(self.back_button)

        return frame

    def create_viewer_panel(self):
        frame = QFrame()
        frame.setObjectName("Panel")

        layout = QVBoxLayout(frame)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(10)

        top_row = QHBoxLayout()

        title = QLabel("Robot Viewer")
        title.setObjectName("BigTitle")

        self.open_viewer_button = QPushButton("Open Swift Viewer")
        self.open_viewer_button.clicked.connect(self.open_robot_viewer)

        top_row.addWidget(title)
        top_row.addStretch(1)
        top_row.addWidget(self.open_viewer_button)

        layout.addLayout(top_row)

        if WEBENGINE_AVAILABLE:
            self.web_view = QWebEngineView()
            self.web_view.setObjectName("WebViewer")
            self.web_view.setHtml(
                """
                <html>
                    <body style="
                        margin:0;
                        background:white;
                        font-family:Arial, sans-serif;
                        display:flex;
                        align-items:center;
                        justify-content:center;
                        height:100vh;
                        color:black;
                    ">
                        <div style="text-align:center;">
                            <h2>Robot Viewer</h2>
                            <p>Calculate the trajectory, then press
                            <b>Open Swift Viewer</b>.</p>
                            <p>The Swift page will load here.</p>
                        </div>
                    </body>
                </html>
                """
            )
            layout.addWidget(self.web_view, stretch=1)

        else:
            self.web_view = None

            self.viewer_placeholder = QLabel(
                "QWebEngineView is not available.\n\n"
                "Install it with:\n"
                "uv pip install PyQt6-WebEngine"
            )
            self.viewer_placeholder.setAlignment(Qt.AlignmentFlag.AlignCenter)
            self.viewer_placeholder.setObjectName("ViewerPlaceholder")
            self.viewer_placeholder.setSizePolicy(
                QSizePolicy.Policy.Expanding,
                QSizePolicy.Policy.Expanding,
            )
            layout.addWidget(self.viewer_placeholder, stretch=1)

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
            QMainWindow {
                background-color: #ffffff;
            }

            QWidget {
                background-color: #ffffff;
                color: #000000;
            }

            QFrame#Panel {
                border: 2px solid #000000;
                background-color: #ffffff;
            }

            QLabel {
                color: #000000;
                background-color: transparent;
            }

            QLabel#BigTitle {
                font-size: 18px;
                font-weight: bold;
                color: #000000;
            }

            QLabel#SectionTitle {
                font-size: 14px;
                font-weight: bold;
                color: #000000;
            }

            QLabel#StatusLabel {
                font-size: 13px;
                color: #000000;
                padding-top: 4px;
            }

            QLabel#ViewerPlaceholder {
                border: 2px solid #000000;
                background-color: #ffffff;
                font-size: 15px;
                color: #000000;
            }

            QWebEngineView#WebViewer {
                border: 2px solid #000000;
                background-color: #ffffff;
            }

            QPushButton {
                border: 2px solid #000000;
                background-color: #eeeeee;
                color: #000000;
                padding: 8px;
                font-size: 14px;
                min-height: 28px;
            }

            QPushButton:hover {
                background-color: #dddddd;
            }

            QPushButton:pressed {
                background-color: #cccccc;
            }

            QPushButton:disabled {
                background-color: #f2f2f2;
                color: #888888;
                border: 2px solid #777777;
            }

            QPushButton#EmergencyButton {
                border: 2px solid #000000;
                background-color: #eeeeee;
                color: #000000;
                font-weight: bold;
            }

            QPushButton#EmergencyButton:hover {
                background-color: #dddddd;
            }

            QPlainTextEdit {
                border: 2px solid #000000;
                background-color: #ffffff;
                color: #000000;
                font-family: Consolas, monospace;
                font-size: 12px;
            }

            QLineEdit {
                border: 2px solid #000000;
                background-color: #ffffff;
                color: #000000;
                padding: 5px;
                font-size: 13px;
            }

            QProgressBar {
                border: 2px solid #000000;
                background-color: #ffffff;
                color: #000000;
                text-align: center;
                min-height: 22px;
            }

            QProgressBar::chunk {
                background-color: #bfbfbf;
            }
        """)

    def append_console(self, text: str):
        if not text:
            return

        self.console.appendPlainText(text)
        scrollbar = self.console.verticalScrollBar()
        scrollbar.setValue(scrollbar.maximum())

    def set_progress_value(self, value: int):
        value = max(0, min(100, int(value)))
        self.progress_bar.setValue(value)
        self.progress_label.setText(f"{value}%")

    def load_swift_url(self, url: str):
        self.append_console(f"Swift viewer URL: {url}")

        if self.web_view is not None:
            self.web_view.load(QUrl(url))
        else:
            self.append_console(
                "QWebEngineView is not installed. "
                "Install PyQt6-WebEngine to embed the viewer."
            )

    def update_buttons(self):
        has_file = self.selected_file is not None
        has_traj = self.joint_trajectory is not None
        has_dense = self.dense_path is not None

        calculate_busy = (
            self.calculate_worker is not None
            and self.calculate_worker.isRunning()
        )

        start_busy = (
            self.start_worker is not None
            and self.start_worker.isRunning()
        )

        viewer_running = (
            self.viewer_worker is not None
            and self.viewer_worker.isRunning()
        )

        busy = calculate_busy or start_busy

        self.calculate_button.setEnabled(has_file and not busy)
        self.open_viewer_button.setEnabled(has_traj and not busy and not viewer_running)
        self.start_robot_button.setEnabled(has_dense and not busy)

        self.import_button.setEnabled(not busy)
        self.configs_button.setEnabled(not busy)
        self.back_button.setEnabled(not busy)

    def import_file(self):
        filename, _ = QFileDialog.getOpenFileName(
            self,
            "Select G-code file",
            "",
            "G-code files (*.nc *.gcode *.ngc *.tap *.cnc);;All files (*.*)",
        )

        if not filename:
            return

        self.selected_file = filename
        self.joint_trajectory = None
        self.dense_path = None
        self.parse_result = None

        try:
            self.gcode_lines = read_gcode_file(filename)

            max_preview_lines = 3000
            preview_lines = self.gcode_lines[:max_preview_lines]

            text = "\n".join(preview_lines)

            if len(self.gcode_lines) > max_preview_lines:
                text += (
                    f"\n\n... preview truncated "
                    f"({max_preview_lines}/{len(self.gcode_lines)} lines shown)"
                )

            self.gcode_preview.setPlainText(text)

            self.append_console(f"Selected file: {filename}")
            self.append_console(f"G-code lines: {len(self.gcode_lines)}")

            self.status_label.setText(
                f"Linha 0/{len(self.gcode_lines)} | File loaded | -"
            )

            self.set_progress_value(0)

            if self.web_view is not None:
                self.web_view.setHtml(
                    """
                    <html>
                        <body style="
                            margin:0;
                            background:white;
                            font-family:Arial, sans-serif;
                            display:flex;
                            align-items:center;
                            justify-content:center;
                            height:100vh;
                            color:black;
                        ">
                            <div style="text-align:center;">
                                <h2>Robot Viewer</h2>
                                <p>File loaded. Now press
                                <b>Calculate Trajectory</b>.</p>
                            </div>
                        </body>
                    </html>
                    """
                )

        except Exception:
            self.append_console(traceback.format_exc())
            QMessageBox.critical(
                self,
                "File error",
                "Could not read the selected file.",
            )

        self.update_buttons()

    def calculate_trajectory(self):
        if not self.selected_file:
            QMessageBox.warning(
                self,
                "No file",
                "Import a G-code file first.",
            )
            return

        self.append_console("\n=== Calculate Trajectory ===")
        self.set_progress_value(0)

        self.calculate_worker = CalculateWorker(self.selected_file)
        self.calculate_worker.log.connect(self.append_console)
        self.calculate_worker.progress.connect(self.set_progress_value)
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
        total_frames = len(self.dense_path)

        final_tip = "-"
        try:
            last_tip = np.asarray(
                self.joint_trajectory[-1].get("tip", []),
                dtype=float,
            )
            if last_tip.size >= 3:
                final_tip = (
                    f"{last_tip[0]:.3f} "
                    f"{last_tip[1]:.3f} "
                    f"{last_tip[2]:.3f}"
                )
        except Exception:
            pass

        self.status_label.setText(
            f"Linha {total_lines}/{total_lines} | Trajectory OK | {final_tip}"
        )

        self.append_console("Trajectory ready.")
        self.append_console(f"Dense frames ready for RTDE streaming: {total_frames}")

        if self.web_view is not None:
            self.web_view.setHtml(
                """
                <html>
                    <body style="
                        margin:0;
                        background:white;
                        font-family:Arial, sans-serif;
                        display:flex;
                        align-items:center;
                        justify-content:center;
                        height:100vh;
                        color:black;
                    ">
                        <div style="text-align:center;">
                            <h2>Trajectory Ready</h2>
                            <p>Press <b>Open Swift Viewer</b> to load
                            the simulator here.</p>
                            <p>Press <b>Start Robot</b> to stream joints via RTDE.</p>
                        </div>
                    </body>
                </html>
                """
            )

    def open_robot_viewer(self):
        if self.joint_trajectory is None or self.q_home is None:
            QMessageBox.warning(
                self,
                "No trajectory",
                "Calculate the trajectory first.",
            )
            return

        if not WEBENGINE_AVAILABLE:
            QMessageBox.warning(
                self,
                "Missing PyQt6-WebEngine",
                "Install PyQt6-WebEngine first:\n\n"
                "uv pip install PyQt6-WebEngine",
            )
            return

        self.append_console("\n=== Robot Viewer ===")
        self.append_console("Opening Swift viewer inside the GUI...")
        self.append_console(
            "Note: swift_viewer.py must keep env.launch(realtime=False)."
        )

        self.viewer_worker = ViewerWorker(
            self.q_home,
            self.joint_trajectory,
        )

        self.viewer_worker.log.connect(self.append_console)
        self.viewer_worker.url_ready.connect(self.load_swift_url)
        self.viewer_worker.error.connect(self.on_worker_error)
        self.viewer_worker.finished.connect(self.on_worker_done)

        self.update_buttons()
        self.viewer_worker.start()

    def start_robot(self):
        if self.dense_path is None:
            QMessageBox.warning(
                self,
                "No trajectory",
                "Calculate the trajectory first.",
            )
            return

        robot_ip = self.ip_edit.text().strip()

        if not robot_ip:
            QMessageBox.warning(
                self,
                "Missing IP",
                "Set the robot IP in Configs first.",
            )
            return

        total_frames = len(self.dense_path)
        estimated_time = total_frames * SERVO_DT

        confirm = QMessageBox.question(
            self,
            "Start RTDE streaming?",
            (
                "This will move the robot to the first trajectory point and "
                "then stream all joint positions directly via RTDE servoJ.\n\n"
                "No .script file will be uploaded.\n\n"
                f"Frames: {total_frames}\n"
                f"Estimated time: {estimated_time:.2f} s\n\n"
                "Make sure the robot is in Remote Control mode and the work "
                "area is clear.\n\n"
                "Continue?"
            ),
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        )

        if confirm != QMessageBox.StandardButton.Yes:
            return

        self.append_console("\n=== Start Robot: RTDE Streaming ===")
        self.set_progress_value(0)

        self.start_worker = StartRobotWorker(
            dense_path=self.dense_path,
            robot_ip=robot_ip,
        )

        self.start_worker.log.connect(self.append_console)
        self.start_worker.progress.connect(self.set_progress_value)
        self.start_worker.finished_ok.connect(self.on_robot_started)
        self.start_worker.error.connect(self.on_worker_error)
        self.start_worker.finished.connect(self.on_worker_done)

        self.update_buttons()
        self.start_worker.start()

    def on_robot_started(self, message: str):
        self.append_console(message)
        QMessageBox.information(
            self,
            "RTDE streaming",
            message,
        )

    def emergency_stop(self):
        robot_ip = self.ip_edit.text().strip()

        confirm = QMessageBox.warning(
            self,
            "Emergency STOP",
            (
                "This sends a software stop request.\n\n"
                "If RTDE streaming is active, the GUI will request servoStop() "
                "and stopScript().\n\n"
                "This is NOT a physical emergency stop.\n"
                "For real danger, use the physical E-stop.\n\n"
                "Send software stop now?"
            ),
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        )

        if confirm != QMessageBox.StandardButton.Yes:
            return

        self.append_console("\n=== Emergency STOP ===")

        if self.start_worker is not None and self.start_worker.isRunning():
            self.start_worker.request_stop()
            self.append_console("RTDE software stop requested.")

        if robot_ip:
            try:
                response = dashboard_stop(robot_ip)
                self.append_console(f"Dashboard stop response: {response}")
            except Exception as exc:
                self.append_console(f"Dashboard stop failed or unavailable: {exc}")

    def on_worker_error(self, error_text: str):
        self.append_console("\n[ERROR]")
        self.append_console(error_text)

        QMessageBox.critical(
            self,
            "Error",
            error_text[-4000:],
        )

    def on_worker_done(self):
        self.update_buttons()


def main():
    try:
        QApplication.setAttribute(
            Qt.ApplicationAttribute.AA_ShareOpenGLContexts,
            True,
        )
    except Exception:
        pass

    app = QApplication(sys.argv)

    window = MainWindow()
    window.show()

    sys.exit(app.exec())


if __name__ == "__main__":
    main()
