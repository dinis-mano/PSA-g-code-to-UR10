from __future__ import annotations

import pickle
import tempfile
import traceback
from pathlib import Path

import numpy as np
import roboticstoolbox as rtb
from PyQt6.QtCore import QObject, pyqtSignal, pyqtSlot

from code_v10.config import Q_HOME, OFFSET, VEL, N_INTERP, SCALE, ACC
from code_v10.parse_gcode import parse_gcode
from code_v10.trajectory import trajectory


class BackendWorker(QObject):
    log_message = pyqtSignal(str)
    progress_changed = pyqtSignal(int)
    line_changed = pyqtSignal(int, int)
    coordinates_changed = pyqtSignal(float, float, float)
    status_changed = pyqtSignal(str)
    finished_ok = pyqtSignal()
    failed = pyqtSignal(str)
    simulation_file_ready = pyqtSignal(str)

    def __init__(self, file_path: str) -> None:
        super().__init__()
        self.file_path = file_path
        self.stop_requested = False

    def request_stop(self) -> None:
        self.stop_requested = True
        self.log_message.emit("Emergency stop requested.")
        self.status_changed.emit("Stopping...")

    @pyqtSlot()
    def run(self) -> None:
        try:
            self.status_changed.emit("Building robot...")
            self.log_message.emit(f"Selected file: {self.file_path}")

            robot = rtb.models.URDF.UR10()
            q_home = np.array(Q_HOME)
            offset = OFFSET

            if self.stop_requested:
                self.status_changed.emit("Stopped")
                self.log_message.emit("Run stopped before parsing.")
                self.finished_ok.emit()
                return

            self.status_changed.emit("Parsing G-code...")
            result = parse_gcode(
                robot,
                self.file_path,
                vel=VEL,
                progress_callback=self._on_parse_progress,
                message_callback=self._log,
                stop_callback=self._should_stop,
            )

            if self.stop_requested:
                self.status_changed.emit("Stopped")
                self.log_message.emit("Run stopped during parsing.")
                self.finished_ok.emit()
                return

            events = result.get("events", [])
            errors = result.get("errors", 0)
            unknown = result.get("unknown_codes", [])

            self.log_message.emit(f"Parsed events: {len(events)}")
            if errors:
                self.log_message.emit(f"Finished parsing with {errors} errors.")
            if unknown:
                self.log_message.emit(f"Unknown codes: {unknown}")

            self.status_changed.emit("Solving trajectory...")
            joint_trajectory = trajectory(
                robot,
                events,
                q_home,
                N_interp=N_INTERP,
                acc=ACC,
                vel=VEL,
                scale=SCALE,
                offset=offset,
                progress_callback=self._on_traj_progress,
                message_callback=self._log,
                stop_callback=self._should_stop,
            )

            if self.stop_requested:
                self.status_changed.emit("Stopped")
                self.log_message.emit("Run stopped during trajectory generation.")
                self.finished_ok.emit()
                return

            self.log_message.emit(f"Generated trajectory frames: {len(joint_trajectory)}")

            temp_dir = Path(tempfile.gettempdir())
            traj_file = temp_dir / "psa_ur10_trajectory.pkl"

            with traj_file.open("wb") as f:
                pickle.dump(joint_trajectory, f)

            self.log_message.emit(f"Saved trajectory file: {traj_file}")
            self.simulation_file_ready.emit(str(traj_file))

            self.status_changed.emit("Finished")
            self.log_message.emit("Trajectory test finished successfully.")
            self.log_message.emit("Ready to launch simulation.")
            self.progress_changed.emit(100)
            self.finished_ok.emit()

        except Exception:
            self.failed.emit(traceback.format_exc())

    def _should_stop(self) -> bool:
        return self.stop_requested

    def _log(self, message: str) -> None:
        self.log_message.emit(message)

    def _on_parse_progress(self, current_line: int, total_lines: int, xyz) -> None:
        if total_lines > 0:
            percent = int((current_line / total_lines) * 35)
            self.progress_changed.emit(percent)

        self.line_changed.emit(current_line, total_lines)
        self.coordinates_changed.emit(float(xyz[0]), float(xyz[1]), float(xyz[2]))

    def _on_traj_progress(self, current_event: int, total_events: int, xyz) -> None:
        if total_events > 0:
            percent = 35 + int((current_event / total_events) * 55)
            self.progress_changed.emit(percent)

        self.coordinates_changed.emit(float(xyz[0]), float(xyz[1]), float(xyz[2]))