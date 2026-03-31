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
    incremental_mode = False  # G90 = absolute (default), G91 = incremental
    target_rot = SE3.Ry(90, 'deg')  # default: tool tip down (G17 equivalent)
    i_val, j_val = 0.0, 0.0   # default values of circle interpolation

    #  [M06] Tool tracking — must be initialised before the loop
    current_tool_id = 0   # spindle starts empty
    pending_tool_id = 0   # set by T-word, consumed by M06

    for line_idx, line_content in enumerate(tqdm(gcode_data, desc="Parsing G-code", smoothing=0.1)):

        # Stop Command
        if stop_code: break

        # Remove extra Spaces
        line = line_content.strip()

        # Remove Comments
        if not line or line.startswith(("%", "(", "O")): continue
        if ";" in line: line = line[:line.index(";")]
        line = re.sub(r'\(.*?\)', '', line).strip()
        if not line: continue

        line_parts = line.upper().split()

        # Get Line number & commands (command)
        n_val = next((p for p in line_parts if p.startswith("N")), f"Line {line_idx+1}")
        line_parts = [command for command in line_parts if not command.startswith("N")]

        for command in line_parts:
            # Comandos de códigos especificos

            # Home Position
            if command in ("G53", "G28"):
                raw_events.append({"type": "home", "line": n_val})
                current_position[:] = 0.0
                previous_position[:] = 0.0
                continue

            # Drawing mode:  Rapid    ,   Linear   ,  Cicle +   ,   Circle -
            if command in ("G0", "G00", "G1", "G01", "G2", "G02", "G3", "G03"): 
                modal_motion = command
                continue
            
            # Stop Code
            if command in ("M30", "M02", "M2"): 
                stop_code = True
                continue

            # [M06] Tool selection word — T<number> (e.g. T01, T2, T12)
            # Must appear before M06 on the same line or on a prior line.
            if command.startswith("T") and command[1:].isdigit():
                pending_tool_id = int(command[1:])
                if INFO:
                    tqdm.write(
                        f"[Info] {n_val}: Tool T{pending_tool_id:02d} "
                        f"selected (not yet changed)"
                    )
                continue

            # [M06] Tool change command — M06 or M6
            if command in ("M06", "M6"):
                if pending_tool_id == current_tool_id:
                    tqdm.write(
                        f"[Warning] {n_val}: M06 requested but "
                        f"T{pending_tool_id:02d} is already in the spindle. "
                        f"Skipping tool change."
                    )
                else:
                    raw_events.append({
                        "type":         "tool_change",
                        "from_tool":    current_tool_id,
                        "to_tool":      pending_tool_id,
                        "line":         n_val,
                    })
                    current_tool_id = pending_tool_id
                    if INFO:
                        tqdm.write(
                            f"[Info] {n_val}: M06 — changing to "
                            f"T{current_tool_id:02d}"
                        )
                continue

            # Metric/Inperial Coordenates
            if command in ("G20"):
                imperic_values = True
                if INFO: tqdm.write(f"[Info] {n_val}: Modo polegadas ativado (G20)")
                continue
            if command in ("G21"):
                imperic_values = False
                if INFO: tqdm.write(f"[Info] {n_val}: Modo métrico ativado (G21) — posições serão convertidas para polegadas")
                continue
            
            # Work plane (Tip Rotation)
            if command in ("G17",):
                target_rot = SE3.Ry(90, 'deg')
                if INFO: tqdm.write(f"[Info] {n_val}: Plane XY selected (G17) — tool tip down")
                continue
            if command in ("G18",):
                target_rot = SE3.Rx(90, 'deg')
                if INFO: tqdm.write(f"[Info] {n_val}: Plane XZ selected (G18) — tool tip forward")
                continue
            if command in ("G19",):
                target_rot = SE3.Rz(-90, 'deg')
                if INFO: tqdm.write(f"[Info] {n_val}: Plane YZ selected (G19) — tool tip sideways")
                continue
            
            # Position method
            if command in ("G90",):
                incremental_mode = False
                if INFO: tqdm.write(f"[Info] {n_val}: Absolute positioning (G90)")
                continue
            if command in ("G91",):
                incremental_mode = True
                if INFO: tqdm.write(f"[Info] {n_val}: Incremental positioning (G91)")
                continue

            # Fator de conversão: 1 polegada = 25.4 mm
            INCH_TO_MM = 25.4

            match command[0]:
                # Comandos onde é necessário retirar o valor

                # Retirar valores de posição
                case "X":
                    val = float(command[1:]) * (INCH_TO_MM if imperic_values else 1.0)
                    current_position[0] = current_position[0] + val if incremental_mode else val
                case "Y":
                    val = float(command[1:]) * (INCH_TO_MM if imperic_values else 1.0)
                    current_position[1] = current_position[1] + val if incremental_mode else val
                case "Z":
                    val = float(command[1:]) * (INCH_TO_MM if imperic_values else 1.0)
                    current_position[2] = current_position[2] + val if incremental_mode else val

                # Retirar Valores para arcos
                case "I":
                    i_val = float(command[1:]) * (INCH_TO_MM if imperic_values else 1.0)
                case "J":
                    j_val = float(command[1:]) * (INCH_TO_MM if imperic_values else 1.0)
                case "K":
                    pass
                
                # Velocidade de avanço
                case "F": 
                    # Ensure that velocity is never more taht the max speed
                    if float(command[1:])/1000 > VEL:
                        vel = VEL
                    else:
                        vel = float(command[1:])/1000
                    
                    if INFO: tqdm.write(f"[Info] {n_val}: Velocity updated to {float(command[1:])/1000} m/s '{command}'")

                # Controlo da arvore (para corte, como tal inutil)
                case "S": 
                    tqdm.write(f"[Warning] {n_val}: Machine does not have a spindle. Ignoring command '{command}'")
                case "M":
                    if int(command[1:]) in (3, 4, 5):
                        tqdm.write(f"[Warning] {n_val}: Machine does not have a spindle. Ignoring command '{command}'")

                case _:
                    tqdm.write(f"[Error] {n_val}: Unknown G-code token '{command}'")
                    errors += 1
                    if command not in unknown_codes: 
                        unknown_codes.append(command)

        # Movimentos em linha reta
        if (modal_motion in ("G0", "G00", "G1", "G01") and 
            not np.array_equal(current_position, previous_position)):
            raw_events.append({
                "type": "move", 
                "motion": "linear" if modal_motion in ("G1", "G01") else "rapid",
                "pos": current_position.copy(), 
                "rot": target_rot,
                "vel": vel if modal_motion in ("G1", "G01") else RAPID_VEL,
                "line": n_val
            })
            previous_position = current_position.copy()
        
        # Movimentos circulares (arcos)
        elif (modal_motion in ("G2", "G02", "G3", "G03") and 
            not np.array_equal(current_position, previous_position)):
            
            arc_points = generate_arc(
                start     = previous_position,
                end       = current_position,
                i_offset  = i_val,
                j_offset  = j_val,
                direction = modal_motion,
                N_arc     = N_arc,
            )

            for pt in arc_points:
                raw_events.append({
                    "type":   "move",
                    "motion": "circular",   # arcs are just many linear steps
                    "pos":    pt.copy(),
                    "rot":    target_rot,
                    "vel":    vel,
                    "line":   n_val
                })
            
            # Reset Valores
            previous_position = current_position.copy()
            i_val, j_val = 0.0, 0.0   # reset after use

    if dry_run: 
        return {"events": raw_events, "errors": errors, "unknown_codes": unknown_codes}

    return {
        "events": raw_events, 
        "errors": errors, 
        "unknown_codes": unknown_codes
    }

def generate_arc(start, end, i_offset, j_offset, direction, N_arc):
    """Approximate an arc as N linear waypoints."""
    # Center of the arc = current position + (I, J) offset
    center = np.array([start[0] + i_offset, start[1] + j_offset, start[2]])

    start_angle = np.arctan2(start[1] - center[1], start[0] - center[0])
    end_angle   = np.arctan2(end[1]   - center[1], end[0]   - center[0])

    # G02 = clockwise → end_angle must be less than start_angle
    # G03 = counter-clockwise → end_angle must be greater than start_angle
    if direction in ("G2", "G02"):
        if end_angle >= start_angle:
            end_angle -= 2 * np.pi
    else:
        if end_angle <= start_angle:
            end_angle += 2 * np.pi

    radius = np.linalg.norm([start[0] - center[0], start[1] - center[1]])
    angles = np.linspace(start_angle, end_angle, N_arc)

    points = []
    for idx, angle in enumerate(angles):
        # Interpolate Z linearly across the arc (handles helical moves too)
        s = idx / (N_arc - 1)
        z = start[2] + (end[2] - start[2]) * s
        points.append(np.array([
            center[0] + radius * np.cos(angle),
            center[1] + radius * np.sin(angle),
            z
        ]))

    return points