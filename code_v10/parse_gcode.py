import re
import numpy as np
import roboticstoolbox as rtb
from tqdm import tqdm
from spatialmath import SE3
from open_file import read_gcode_file
from config import VEL, N_ARC, INFO, RAPID_VEL

# -- Backend constants --
BACKEND_SWIFT  = "swift"
BACKEND_RTDE   = "rtde"
BACKEND_SCRIPT = "script"

def parse_gcode(
    robot,
    filename:    str,
    vel:         float = VEL,
    N_arc:       float = N_ARC,
    dry_run = False,
    ):

    gcode_data = read_gcode_file(filename)
    current_position, previous_position = np.zeros(3), np.zeros(3)
    stop_code = False
    unknown_codes, raw_events = [], []
    errors = 0
    modal_motion = None
    imperic_values = False
    incremental_mode = False

    target_rot  = SE3.Ry(90, 'deg')   # default: G17, tool horizontal
    active_plane = "G17"               # tracks which plane is active for arcs

    # Arc centre offsets — ALL THREE reset after each arc
    i_val, j_val, k_val = 0.0, 0.0, 0.0

    # [M06] Tool tracking
    current_tool_id = 0
    pending_tool_id = 0

    for line_idx, line_content in enumerate(tqdm(gcode_data, desc="Parsing G-code", smoothing=0.1)):

        if stop_code: break

        line = line_content.strip()
        if not line or line.startswith(("%", "(", "O")): continue
        if ";" in line: line = line[:line.index(";")]
        line = re.sub(r'\(.*?\)', '', line).strip()
        if not line: continue

        line_parts = line.upper().split()
        n_val = next((p for p in line_parts if p.startswith("N")), f"Line {line_idx+1}")
        line_parts = [c for c in line_parts if not c.startswith("N")]

        for command in line_parts:

            # Home
            if command in ("G53", "G28"):
                raw_events.append({"type": "home", "line": n_val})
                current_position[:] = 0.0
                previous_position[:] = 0.0
                continue

            # Motion mode
            if command in ("G0", "G00", "G1", "G01", "G2", "G02", "G3", "G03"):
                modal_motion = command
                continue

            # Stop
            if command in ("M30", "M02", "M2"):
                stop_code = True
                continue

            # [M06] Tool word
            if command.startswith("T") and command[1:].isdigit():
                pending_tool_id = int(command[1:])
                if INFO: tqdm.write(f"[Info] {n_val}: T{pending_tool_id:02d} selected")
                continue

            # [M06] Tool change
            if command in ("M06", "M6"):
                if pending_tool_id == current_tool_id:
                    tqdm.write(f"[Warning] {n_val}: T{pending_tool_id:02d} already in spindle. Skipping.")
                else:
                    raw_events.append({
                        "type":      "tool_change",
                        "from_tool": current_tool_id,
                        "to_tool":   pending_tool_id,
                        "line":      n_val,
                    })
                    current_tool_id = pending_tool_id
                    if INFO: tqdm.write(f"[Info] {n_val}: M06 → T{current_tool_id:02d}")
                continue

            # Metric / Imperial
            if command == "G20":
                imperic_values = True
                if INFO: tqdm.write(f"[Info] {n_val}: Inch mode")
                continue
            if command == "G21":
                imperic_values = False
                if INFO: tqdm.write(f"[Info] {n_val}: Metric mode")
                continue

            # -----------------------------------------------------------
            # Work plane — sets BOTH active_plane (for arc maths)
            # AND target_rot (TCP orientation during machining)
            # -----------------------------------------------------------
            if command == "G17":
                active_plane = "G17"
                target_rot   = SE3.Ry(90, 'deg')    # tool horizontal (→ -X)
                if INFO: tqdm.write(f"[Info] {n_val}: Plane XY (G17)")
                continue
            if command == "G18":
                active_plane = "G18"
                target_rot   = SE3.Rx(90, 'deg')    # tool forward
                if INFO: tqdm.write(f"[Info] {n_val}: Plane XZ (G18)")
                continue
            if command == "G19":
                active_plane = "G19"
                target_rot   = SE3.Rz(-90, 'deg')   # tool sideways
                if INFO: tqdm.write(f"[Info] {n_val}: Plane YZ (G19)")
                continue

            # Positioning mode
            if command == "G90":
                incremental_mode = False
                if INFO: tqdm.write(f"[Info] {n_val}: Absolute (G90)")
                continue
            if command == "G91":
                incremental_mode = True
                if INFO: tqdm.write(f"[Info] {n_val}: Incremental (G91)")
                continue

            # Silently ignore CNC overhead codes with no robot equivalent
            if command in ("G94", "G95", "G96", "G97",
                           "G54","G55","G56","G57","G58","G59",
                           "G40","G41","G42","G43","G44","G49",
                           "G80","G98","G99","G61","G64",
                           "G04","G09"):
                continue
            if command in ("M7","M07","M8","M08","M9","M09",
                           "M48","M49","M0","M00","M1","M01"):
                continue

            INCH_TO_MM = 25.4

            match command[0]:
                case "X":
                    val = float(command[1:]) * (INCH_TO_MM if imperic_values else 1.0)
                    current_position[0] = current_position[0] + val if incremental_mode else val
                case "Y":
                    val = float(command[1:]) * (INCH_TO_MM if imperic_values else 1.0)
                    current_position[1] = current_position[1] + val if incremental_mode else val
                case "Z":
                    val = float(command[1:]) * (INCH_TO_MM if imperic_values else 1.0)
                    current_position[2] = current_position[2] + val if incremental_mode else val
                case "I":
                    i_val = float(command[1:]) * (INCH_TO_MM if imperic_values else 1.0)
                case "J":
                    j_val = float(command[1:]) * (INCH_TO_MM if imperic_values else 1.0)
                case "K":
                    # K = Z-axis arc offset, needed for G18 (XZ) and G19 (YZ) arcs.
                    # Previously ignored with 'pass' — that caused G19 arcs to be
                    # computed as 360° XY circles (the "Fibonacci spiral" bug).
                    k_val = float(command[1:]) * (INCH_TO_MM if imperic_values else 1.0)
                case "F":
                    new_vel = float(command[1:]) / 1000   # mm/min → m/s
                    vel = min(new_vel, VEL)
                    if INFO: tqdm.write(f"[Info] {n_val}: Feed → {vel:.4f} m/s")
                case "S":
                    tqdm.write(f"[Warning] {n_val}: No spindle. Ignoring '{command}'")
                case "M":
                    mnum = int(command[1:])
                    if mnum in (3, 4, 5):
                        tqdm.write(f"[Warning] {n_val}: No spindle. Ignoring '{command}'")
                    elif mnum not in (0,1,2,6,7,8,9,30,48,49):
                        tqdm.write(f"[Error] {n_val}: Unknown M-code '{command}'")
                        errors += 1
                        if command not in unknown_codes: unknown_codes.append(command)
                case "G":
                    tqdm.write(f"[Error] {n_val}: Unknown G-code '{command}'")
                    errors += 1
                    if command not in unknown_codes: unknown_codes.append(command)
                case _:
                    tqdm.write(f"[Error] {n_val}: Unknown token '{command}'")
                    errors += 1
                    if command not in unknown_codes: unknown_codes.append(command)

        # Straight-line moves (G0 / G1)
        if (modal_motion in ("G0", "G00", "G1", "G01") and
                not np.array_equal(current_position, previous_position)):
            raw_events.append({
                "type":   "move",
                "motion": "linear" if modal_motion in ("G1", "G01") else "rapid",
                "pos":    current_position.copy(),
                "rot":    target_rot,
                "vel":    vel if modal_motion in ("G1", "G01") else RAPID_VEL,
                "line":   n_val,
            })
            previous_position = current_position.copy()

        # Arc moves — plane-aware (G17/G18/G19)
        elif (modal_motion in ("G2", "G02", "G3", "G03") and
                not np.array_equal(current_position, previous_position)):

            arc_points = generate_arc(
                start     = previous_position,
                end       = current_position,
                i_offset  = i_val,
                j_offset  = j_val,
                k_offset  = k_val,
                direction = modal_motion,
                N_arc     = N_arc,
                plane     = active_plane,   # ← critical: pass the active plane
            )
            for pt in arc_points:
                raw_events.append({
                    "type":   "move",
                    "motion": "circular",
                    "pos":    pt.copy(),
                    "rot":    target_rot,
                    "vel":    vel,
                    "line":   n_val,
                })

            previous_position = current_position.copy()
            i_val, j_val, k_val = 0.0, 0.0, 0.0   # reset all three

    if dry_run:
        return {"events": raw_events, "errors": errors, "unknown_codes": unknown_codes}
    return {"events": raw_events, "errors": errors, "unknown_codes": unknown_codes}


def generate_arc(start, end, i_offset, j_offset, k_offset, direction, N_arc, plane="G17"):
    """
    Approximate an arc as N_arc linear waypoints, respecting the active plane.

    G17  XY plane  — centre offset by (I, J);  arc in X/Y, Z interpolated linearly
    G18  XZ plane  — centre offset by (I, K);  arc in X/Z, Y interpolated linearly
    G19  YZ plane  — centre offset by (J, K);  arc in Y/Z, X interpolated linearly

    G2 = clockwise (angle decreasing), G3 = counter-clockwise (angle increasing).
    Clockwise/CCW definition is from the positive normal of the active plane:
      G17: viewed from +Z  G18: viewed from +Y  G19: viewed from +X
    """

    if plane == "G18":
        # ---- XZ plane ----
        cx = start[0] + i_offset
        cz = start[2] + k_offset
        r  = np.linalg.norm([start[0]-cx, start[2]-cz])
        if r < 1e-9: return [end.copy()]
        sa = np.arctan2(start[2]-cz, start[0]-cx)
        ea = np.arctan2(end[2]-cz,   end[0]-cx)
        if direction in ("G2","G02"):
            if ea >= sa: ea -= 2*np.pi
        else:
            if ea <= sa: ea += 2*np.pi
        angles = np.linspace(sa, ea, N_arc)
        pts = []
        for idx, a in enumerate(angles):
            s = idx / (N_arc - 1)
            y = start[1] + (end[1]-start[1]) * s
            pts.append(np.array([cx + r*np.cos(a), y, cz + r*np.sin(a)]))
        return pts

    elif plane == "G19":
        # ---- YZ plane ----
        # Centre: start + (J, K) offsets in the Y and Z directions
        cy = start[1] + j_offset
        cz = start[2] + k_offset
        r  = np.linalg.norm([start[1]-cy, start[2]-cz])
        if r < 1e-9: return [end.copy()]
        sa = np.arctan2(start[2]-cz, start[1]-cy)
        ea = np.arctan2(end[2]-cz,   end[1]-cy)
        if direction in ("G2","G02"):
            if ea >= sa: ea -= 2*np.pi
        else:
            if ea <= sa: ea += 2*np.pi
        angles = np.linspace(sa, ea, N_arc)
        pts = []
        for idx, a in enumerate(angles):
            s = idx / (N_arc - 1)
            x = start[0] + (end[0]-start[0]) * s
            pts.append(np.array([x, cy + r*np.cos(a), cz + r*np.sin(a)]))
        return pts

    else:
        # ---- G17: XY plane (default) ----
        cx = start[0] + i_offset
        cy = start[1] + j_offset
        r  = np.linalg.norm([start[0]-cx, start[1]-cy])
        if r < 1e-9: return [end.copy()]
        sa = np.arctan2(start[1]-cy, start[0]-cx)
        ea = np.arctan2(end[1]-cy,   end[0]-cx)
        if direction in ("G2","G02"):
            if ea >= sa: ea -= 2*np.pi
        else:
            if ea <= sa: ea += 2*np.pi
        angles = np.linspace(sa, ea, N_arc)
        pts = []
        for idx, a in enumerate(angles):
            s = idx / (N_arc - 1)
            z = start[2] + (end[2]-start[2]) * s
            pts.append(np.array([cx + r*np.cos(a), cy + r*np.sin(a), z]))
        return pts