from __future__ import annotations
import subprocess
from pathlib import Path
import sys
from dataclasses import dataclass
from enum import Enum

from PyQt6.QtCore import Qt, QSize, QThread
from PyQt6.QtGui import QColor, QFont, QPalette
from PyQt6.QtWidgets import (
    QApplication,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QProgressBar,
    QSizePolicy,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

try:
    from PyQt6.QtMultimedia import QAudioOutput, QMediaPlayer
    from PyQt6.QtMultimediaWidgets import QVideoWidget
    MULTIMEDIA_AVAILABLE = True
except ImportError:
    MULTIMEDIA_AVAILABLE = False
    QAudioOutput = None
    QMediaPlayer = None
    QVideoWidget = None


class RobotConnectionState(str, Enum):
    CONNECTED = "Connected"
    DISCONNECTED = "Disconnected"


@dataclass(slots=True)
class UiTheme:
    background: str = "#d7d7d7"
    panel_gradient_start: str = "#bfbfbf"
    panel_gradient_end: str = "#9fa3a8"
    border: str = "#0b0b0b"
    text: str = "#111111"
    success: str = "#00b050"
    button_green_1: str = "#74e37f"
    button_green_2: str = "#3fd75c"
    button_blue_1: str = "#d9f2ff"
    button_blue_2: str = "#a9d7ee"
    button_red_1: str = "#ff2a2a"
    button_red_2: str = "#c90000"
    progress_chunk: str = "#9dc7eb"
    video_background: str = "#9fc4d7"


class BeveledPanel(QFrame):
    def __init__(self, title: str | None = None, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("BeveledPanel")
        self.setFrameShape(QFrame.Shape.NoFrame)

        self._outer_layout = QVBoxLayout(self)
        self._outer_layout.setContentsMargins(0, 0, 0, 0)
        self._outer_layout.setSpacing(0)

        if title:
            self._title_label = QLabel(title)
            self._title_label.setObjectName("PanelTitle")
            self._title_label.setFixedHeight(26)
            self._title_label.setAlignment(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft)
            self._title_label.setContentsMargins(10, 0, 0, 0)
            self._outer_layout.addWidget(self._title_label)
        else:
            self._title_label = None

        self.content_widget = QWidget()
        self.content_widget.setObjectName("PanelContent")
        self._outer_layout.addWidget(self.content_widget, 1)

        self.content_layout = QVBoxLayout(self.content_widget)
        self.content_layout.setContentsMargins(14, 14, 14, 14)
        self.content_layout.setSpacing(12)


class StatusPanel(BeveledPanel):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent=parent)
        self.content_layout.setSpacing(6)

        self.status_label = QLabel()
        self.robot_label = QLabel()

        for label in (self.status_label, self.robot_label):
            label.setObjectName("StatusLabel")
            label.setTextFormat(Qt.TextFormat.RichText)
            self.content_layout.addWidget(label)

        self.set_status("Ready")
        self.set_robot_state(RobotConnectionState.DISCONNECTED)

    def set_status(self, text: str) -> None:
        self.status_label.setText(f"Status: <span class='ok'>{text}</span>")

    def set_robot_state(self, state: RobotConnectionState) -> None:
        self.robot_label.setText(f"Robot: <span class='ok'>{state.value}</span>")


class MediaPlaceholder(QWidget):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        label = QLabel("Simulation area\n(Swift opens in a separate window)")
        label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        label.setObjectName("VideoPlaceholder")
        layout.addWidget(label)


class VideoPanel(BeveledPanel):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent=parent)
        self.player = None
        self.audio_output = None

        if MULTIMEDIA_AVAILABLE:
            self.video_widget = QVideoWidget()
            self.video_widget.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
            self.content_layout.addWidget(self.video_widget)

            self.player = QMediaPlayer(self)
            self.audio_output = QAudioOutput(self)
            self.player.setAudioOutput(self.audio_output)
            self.player.setVideoOutput(self.video_widget)
        else:
            self.video_widget = MediaPlaceholder()
            self.content_layout.addWidget(self.video_widget)

    def set_video_source(self, source) -> None:
        if not MULTIMEDIA_AVAILABLE or self.player is None:
            return
        self.player.setSource(source)

    def play(self) -> None:
        if MULTIMEDIA_AVAILABLE and self.player is not None:
            self.player.play()

    def stop(self) -> None:
        if MULTIMEDIA_AVAILABLE and self.player is not None:
            self.player.stop()


class StartButton(QPushButton):
    def __init__(self, text: str = "Start", parent: QWidget | None = None) -> None:
        super().__init__(text, parent)
        self.setMinimumHeight(96)
        self.setObjectName("StartButton")


class IndicatorProgressBar(QProgressBar):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setRange(0, 100)
        self.setValue(0)
        self.setTextVisible(True)
        self.setFormat("%p%")
        self.setObjectName("ProgressBar")
        self.setMinimumHeight(28)


class ConsolePanel(BeveledPanel):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(title="Console:", parent=parent)
        self.console = QTextEdit()
        self.console.setObjectName("ConsoleEdit")
        self.console.setReadOnly(True)
        self.console.setPlainText("Ready.")
        self.content_layout.addWidget(self.console)

    def append_message(self, message: str) -> None:
        self.console.append(message)

    def clear_messages(self) -> None:
        self.console.clear()


class ControlPanel(BeveledPanel):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent=parent)
        self.content_layout.setContentsMargins(18, 18, 18, 18)
        self.content_layout.setSpacing(18)

        progress_row = QHBoxLayout()
        progress_row.setSpacing(12)

        progress_label = QLabel("Progress:")
        progress_label.setObjectName("InfoLabel")
        progress_label.setFixedWidth(120)

        self.progress_bar = IndicatorProgressBar()

        progress_row.addWidget(progress_label)
        progress_row.addWidget(self.progress_bar, 1)
        self.content_layout.addLayout(progress_row)

        middle_row = QHBoxLayout()
        middle_row.setSpacing(18)

        info_column = QVBoxLayout()
        info_column.setSpacing(18)

        self.line_label = QLabel("Line: 0/0")
        self.line_label.setObjectName("InfoLabel")

        self.coordinates_label = QLabel("Coordinates X: 0.00  Y: 0.00  Z: 0.00")
        self.coordinates_label.setObjectName("InfoLabel")

        info_column.addWidget(self.line_label)
        info_column.addWidget(self.coordinates_label)
        info_column.addStretch(1)

        self.emergency_button = self._create_button("Emergency Stop", "EmergencyButton", QSize(240, 96))

        middle_row.addLayout(info_column, 1)
        middle_row.addWidget(
            self.emergency_button,
            0,
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
        )

        self.content_layout.addLayout(middle_row)
        self.content_layout.addStretch(1)

    @staticmethod
    def _create_button(text: str, object_name: str, size: QSize) -> QPushButton:
        button = QPushButton(text)
        button.setObjectName(object_name)
        button.setFixedSize(size)
        return button

    def set_progress(self, value: int) -> None:
        self.progress_bar.setValue(max(0, min(100, value)))

    def set_line_info(self, current: int, total: int) -> None:
        self.line_label.setText(f"Line: {current}/{total}")

    def set_coordinates(self, x: float, y: float, z: float) -> None:
        self.coordinates_label.setText(f"Coordinates X: {x:.2f}  Y: {y:.2f}  Z: {z:.2f}")


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.theme = UiTheme()
        self.setWindowTitle("UR10 Control UI")
        self.resize(1280, 760)
        self.setMinimumSize(1120, 680)

        self.selected_file: str | None = None
        self.worker_thread: QThread | None = None
        self.worker = None

        self._apply_palette()
        self._build_ui()
        self._apply_stylesheet()
        self._connect_signals()
        self._load_demo_state()

    def _apply_palette(self) -> None:
        palette = self.palette()
        palette.setColor(QPalette.ColorRole.Window, QColor(self.theme.background))
        self.setPalette(palette)

    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)

        root_layout = QGridLayout(central)
        root_layout.setContentsMargins(28, 22, 28, 22)
        root_layout.setHorizontalSpacing(28)
        root_layout.setVerticalSpacing(24)

        left_column = self._build_left_column()
        right_column = self._build_right_column()

        root_layout.addLayout(left_column, 0, 0)
        root_layout.addLayout(right_column, 0, 1)
        root_layout.setColumnStretch(0, 1)
        root_layout.setColumnStretch(1, 1)

    def _build_left_column(self) -> QVBoxLayout:
        layout = QVBoxLayout()
        layout.setSpacing(18)

        top_buttons = QHBoxLayout()
        top_buttons.setSpacing(18)

        self.connect_button = self._make_large_button("Connect", "PrimaryGreenButton")
        self.load_gcode_button = self._make_large_button("Load G-code", "PrimaryBlueButton")

        top_buttons.addWidget(self.connect_button)
        top_buttons.addWidget(self.load_gcode_button)

        self.status_panel = StatusPanel()
        self.start_button = StartButton()
        self.console_panel = ConsolePanel()

        layout.addLayout(top_buttons)
        layout.addWidget(self.status_panel)
        layout.addWidget(self.start_button)
        layout.addWidget(self.console_panel, 1)

        return layout

    def _build_right_column(self) -> QVBoxLayout:
        layout = QVBoxLayout()
        layout.setSpacing(24)

        self.control_panel = ControlPanel()
        self.video_panel = VideoPanel()

        self.control_panel.setMinimumHeight(215)
        self.video_panel.setMinimumHeight(430)

        layout.addWidget(self.control_panel)
        layout.addWidget(self.video_panel, 1)
        layout.setStretch(0, 3)
        layout.setStretch(1, 7)

        return layout

    @staticmethod
    def _make_large_button(text: str, object_name: str) -> QPushButton:
        button = QPushButton(text)
        button.setObjectName(object_name)
        button.setMinimumSize(240, 94)
        return button

    def _connect_signals(self) -> None:
        self.connect_button.clicked.connect(self._toggle_connection)
        self.load_gcode_button.clicked.connect(self._load_gcode_file)
        self.start_button.clicked.connect(self._start_backend)
        self.control_panel.emergency_button.clicked.connect(self._handle_emergency_stop)

    def _load_demo_state(self) -> None:
        self.status_panel.set_status("Ready")
        self.status_panel.set_robot_state(RobotConnectionState.CONNECTED)
        self.control_panel.set_progress(0)
        self.control_panel.set_line_info(0, 0)
        self.control_panel.set_coordinates(0.0, 0.0, 0.0)

    def _toggle_connection(self) -> None:
        current_text = self.status_panel.robot_label.text()
        if RobotConnectionState.CONNECTED.value in current_text:
            self.status_panel.set_robot_state(RobotConnectionState.DISCONNECTED)
            self.console_panel.append_message("Robot disconnected.")
        else:
            self.status_panel.set_robot_state(RobotConnectionState.CONNECTED)
            self.console_panel.append_message("Robot connected.")

    def _load_gcode_file(self) -> None:
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Select G-code file",
            "",
            "G-code Files (*.nc *.gcode *.txt);;All Files (*)",
        )

        if not file_path:
            return

        self.selected_file = file_path
        self.console_panel.append_message(f"Loaded G-code file: {file_path}")
        self.status_panel.set_status("G-code loaded")

    def _start_backend(self) -> None:
        if not self.selected_file:
            QMessageBox.warning(self, "No file selected", "Please load a G-code file first.")
            return

        if self.worker_thread is not None:
            QMessageBox.information(self, "Already running", "A job is already running.")
            return

        self.console_panel.append_message("Starting backend...")
        self.status_panel.set_status("Starting")
        self.control_panel.set_progress(0)
        self.control_panel.set_line_info(0, 0)

        from code_v10.worker import BackendWorker

        self.worker_thread = QThread()
        self.worker = BackendWorker(self.selected_file)
        self.worker.moveToThread(self.worker_thread)

        self.worker_thread.started.connect(self.worker.run)

        self.worker.log_message.connect(self.console_panel.append_message)
        self.worker.progress_changed.connect(self.control_panel.set_progress)
        self.worker.line_changed.connect(self.control_panel.set_line_info)
        self.worker.coordinates_changed.connect(self.control_panel.set_coordinates)
        self.worker.status_changed.connect(self.status_panel.set_status)
        self.worker.simulation_file_ready.connect(self._launch_simulation_process)
        self.worker.finished_ok.connect(self._cleanup_worker)
        self.worker.failed.connect(self._handle_worker_error)

        self.worker_thread.start()

    def _launch_simulation_process(self, trajectory_file: str) -> None:
        try:
            project_root = Path(__file__).resolve().parent.parent
            python_exe = sys.executable

            subprocess.Popen(
                [
                    python_exe,
                    "-m",
                    "code_v10.run_swift_sim",
                    trajectory_file,
                ],
                cwd=str(project_root),
            )

            self.console_panel.append_message("Swift simulation launched in separate process.")

        except Exception as exc:
            self.console_panel.append_message(f"Failed to launch simulation: {exc}")
            self.status_panel.set_status("Simulation error")
    def _handle_emergency_stop(self) -> None:
        self.status_panel.set_status("Emergency stop active")
        self.console_panel.append_message("Emergency stop triggered.")

        if self.worker is not None:
            self.worker.request_stop()

    def _cleanup_worker(self) -> None:
        self.console_panel.append_message("Worker finished.")

        if self.worker_thread is not None:
            self.worker_thread.quit()
            self.worker_thread.wait()

        self.worker_thread = None
        self.worker = None

    def _handle_worker_error(self, error_text: str) -> None:
        self.console_panel.append_message("Worker crashed.")
        self.console_panel.append_message(error_text)
        self.status_panel.set_status("Error")

        if self.worker_thread is not None:
            self.worker_thread.quit()
            self.worker_thread.wait()

        self.worker_thread = None
        self.worker = None

    def _apply_stylesheet(self) -> None:
        theme = self.theme
        stylesheet = f"""
            QWidget {{
                background: {theme.background};
                color: {theme.text};
                font-family: Arial, Helvetica, sans-serif;
                font-size: 16px;
            }}

            QLabel {{
                background: transparent;
            }}

            QFrame#BeveledPanel {{
                border: 3px solid {theme.border};
                background: qlineargradient(
                    x1: 0, y1: 0, x2: 1, y2: 0,
                    stop: 0 {theme.panel_gradient_start},
                    stop: 1 {theme.panel_gradient_end}
                );
            }}

            QWidget#PanelContent {{
                background: qlineargradient(
                    x1: 0, y1: 0, x2: 1, y2: 0,
                    stop: 0 {theme.panel_gradient_start},
                    stop: 1 {theme.panel_gradient_end}
                );
            }}

            QLabel#PanelTitle {{
                background: #83878d;
                border-bottom: 3px solid {theme.border};
                font-size: 18px;
                padding-left: 6px;
            }}

            QLabel#StatusLabel .ok {{
                color: {theme.success};
            }}

            QLabel#StatusLabel {{
                font-size: 18px;
            }}

            QLabel#InfoLabel {{
                font-size: 17px;
            }}

            QTextEdit#ConsoleEdit {{
                border: none;
                background: transparent;
                font-size: 16px;
            }}

            QLabel#VideoPlaceholder {{
                background: {theme.video_background};
                font-size: 18px;
                border: none;
            }}

            QPushButton {{
                border: 1px solid rgba(0, 0, 0, 0.25);
                padding: 10px 14px;
            }}

            QPushButton:hover {{
                border: 1px solid rgba(0, 0, 0, 0.4);
            }}

            QPushButton:pressed {{
                padding-top: 12px;
                padding-left: 16px;
            }}

            QPushButton#PrimaryGreenButton,
            QPushButton#StartButton {{
                background: qlineargradient(
                    x1: 0, y1: 0, x2: 0, y2: 1,
                    stop: 0 {theme.button_green_1},
                    stop: 1 {theme.button_green_2}
                );
                font-size: 22px;
            }}

            QPushButton#PrimaryBlueButton {{
                background: qlineargradient(
                    x1: 0, y1: 0, x2: 0, y2: 1,
                    stop: 0 {theme.button_blue_1},
                    stop: 1 {theme.button_blue_2}
                );
                font-size: 22px;
            }}

            QPushButton#EmergencyButton {{
                background: qlineargradient(
                    x1: 0, y1: 0, x2: 0, y2: 1,
                    stop: 0 #ff2d2d,
                    stop: 1 #df0000
                );
                font-size: 18px;
                font-weight: 500;
            }}

            QProgressBar#ProgressBar {{
                border: 2px solid #bfc3c7;
                background: #e5e5e5;
                text-align: right;
                padding-right: 10px;
                color: #111111;
            }}

            QProgressBar#ProgressBar::chunk {{
                background: {theme.progress_chunk};
                margin: 2px;
            }}

            QVideoWidget {{
                background: {theme.video_background};
                border: none;
            }}
        """
        self.setStyleSheet(stylesheet)


def main() -> int:
    app = QApplication(sys.argv)
    app.setStyle("Fusion")

    font = QFont("Arial", 11)
    app.setFont(font)

    window = MainWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())