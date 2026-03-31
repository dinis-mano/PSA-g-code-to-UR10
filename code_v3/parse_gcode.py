import numpy as np
from open_file import read_gcode_file
from robot_parameters import build_ur10
from movements import move_lin, move_rapid
from tqdm import tqdm


def parse_gcode(filename: str, N_interp: int = 50, scale: float = 0.001, offset=(0, 0, 0)):
    """
    Parameters
    ----------
    filename  : path to the .nc / .gcode file
    N_interp  : Jacobian steps per linear segment
    scale     : G-code unit → metres  (0.001 = mm → m)
    offset    : (x, y, z) metres - places the workpiece inside the robot's reach
    """
    gcode_data = read_gcode_file(filename)
    robot      = build_ur10()
    offset     = np.asarray(offset, dtype=float)

    import re

    current_position  = np.array([0.0, 0.0, 0.0])
    previous_position = np.array([0.0, 0.0, 0.0])

    stop_code     = False
    unknown_codes = []
    errors        = 0
    modal_motion  = None   # tracks last active G0 / G1

    # Each event is a dict:
    #   {"type": "move",        "pos": np.array([x,y,z])}
    #   {"type": "home"}                                      ← G53
    #   {"type": "tool_change", "tool": int}                  ← Txx M6
    raw_events = []

    print('Leitura do Ficheiro')
    #with tqdm(total=len(gcode_data)) as pbar:
    for line_file in range(1, len(gcode_data)):
        # Stop Code (M30 or M02)
        if stop_code:
            # Need to add return Home and stop spin
            break
        
        # Get actual line
        line = gcode_data[line_file].strip()     # line = N120 G00 X5 Y5 ; point B

        # If empty line, skip
        if not line:
            continue

        # Strip inline comments
        if ";" in line:
            line = line[:line.index(";")] # Remover tudo após ;
        
        # Remover texto entre parentesis
        line = re.sub(r'\(.*?\)', '', line).strip()

        # Saltar linhas vazias ou comentários %
        if not line or line.startswith("%"):
            continue

        line_parts = line.upper().split()

        # Remove N-codes (line numbers)
        line_parts = [cmd for cmd in line_parts if not cmd.startswith("N")]

        # ── G53 → robot returns to machine zero (home) ───────────────────────
        if "G53" in line_parts:
            # Fix!!!!
            # Goes imideatly to [0, 0, 0], without steps
            raw_events.append({"type": "home"}) # Update dev_tools 
            current_position  = np.array([0.0, 0.0, 0.0])
            previous_position = np.array([0.0, 0.0, 0.0])
            continue

        # ── Update modal motion code ──────────────────────────────────────────
        for cmd in line_parts:
            if cmd in ("G0", "G00", "G1", "G01"):
                modal_motion = cmd
                break

        # ── Parse commands (cmd) ──────────────────────────────────────────────
        for cmd in line_parts:     # cmd = X5.0 ou cmd = G01

            # Stop Code
            if cmd in ("M30", "M02"):
                stop_code = True
                break
            
            # Empty Command
            if not cmd:
                continue
        
            # Get position
            if cmd[0] == "X":
                    current_position[0] = float(cmd[1:])
            elif cmd[0] == "Y":
                    current_position[1] = float(cmd[1:])
            elif cmd[0] == "Z":
                    current_position[2] = float(cmd[1:])
            else:
                # In case the command is not understood
                errors += 1
                if cmd[0] not in {'I', 'J'}:
                    if cmd not in unknown_codes:
                        unknown_codes.append(cmd)

        # ── Record move event if position changed ─────────────────────────────
        if (modal_motion in ("G0", "G00", "G1", "G01")
                and not np.array_equal(current_position, previous_position)):
            is_rapid = modal_motion in ("G0", "G00")
            raw_events.append({
                "type":   "move",
                "motion": "rapid" if is_rapid else "linear",
                "pos":    current_position.copy(),
            })
            previous_position = current_position.copy()
            
            #pbar.update(1)

    # ── Count and report events ───────────────────────────────────────────────
    n_moves       = sum(1 for e in raw_events if e["type"] == "move")
    n_homes       = sum(1 for e in raw_events if e["type"] == "home")
    n_toolchanges = sum(1 for e in raw_events if e["type"] == "tool_change")
    print(f"  Move waypoints : {n_moves}")
    print(f"  Home events    : {n_homes}")
    print(f"  Tool changes   : {n_toolchanges}")


    # ── Build joint trajectory, handling all event types ─────────────────────
    HOME_Q  = np.zeros(6)                  # joint-space home configuration
    home_cartesian = offset.copy()         # Cartesian home = the offset origin

    tool_path      = [HOME_Q.copy()]
    tool_path_info = [{"type": "start", "tool": None}]  # metadata per frame

    current_tool = None
    prev_wp      = home_cartesian.copy()
    total_events = len(raw_events)

    print(f"  Running move_lin  ({N_interp} steps/segment) ...")


    print('Processamento dos dados')
    #with tqdm(total=len(gcode_data), smoothing=0.1) as pbar:
    for idx, event in enumerate(raw_events):

        # ── Home event ────────────────────────────────────────────────────────
        if event["type"] == "home":
            print(f"\n  [G53] Returning to home position")
            path_segment = move_lin(robot, prev_wp, home_cartesian,
                                    tool_path[-1], N_interp)
            for q in path_segment:
                tool_path.append(q)
                tool_path_info.append({"type": "home", "tool": current_tool})
            prev_wp = home_cartesian.copy()

        # ── Move event ────────────────────────────────────────────────────────
        elif event["type"] == "move":
            wp     = event["pos"] * scale + offset
            motion = event["motion"]   # "rapid" (G00) or "linear" (G01)

            n_moves_done  = sum(1 for e in raw_events[:idx+1] if e["type"] == "move")
            n_moves_total = sum(1 for e in raw_events          if e["type"] == "move")
            
            print(
                f"  {'G00 rapid' if motion == 'rapid' else 'G01 linear'}"
                f"  {n_moves_done:>4}/{n_moves_total}  "
                f"X={wp[0]:.4f}  Y={wp[1]:.4f}  Z={wp[2]:.4f}",
                end="\r",
            )

            if motion == "rapid":
                #G00: IK jump → joint-space interpolation
                path_segment = move_rapid(robot, wp, tool_path[-1], N_interp)
                if path_segment is None:
                    #IK failed – fall back to Jacobian move
                    #print(f"\n  [G00] IK failed at {wp}, falling back to move_lin")
                    path_segment = move_lin(robot, prev_wp, wp,
                                            tool_path[-1], N_interp)
            else:
                #G01: Jacobian-based straight Cartesian line
                path_segment = move_lin(robot, prev_wp, wp,
                                        tool_path[-1], N_interp)

            for q in path_segment:
                tool_path.append(q)
                tool_path_info.append({
                    "type":   motion,   # "rapid" or "linear"
                    "tool":   current_tool,
                })
            prev_wp = wp
        #pbar.update(1)

    print()  # newline after \r progress line

    return {
        "robot":         robot,
        "errors":        errors,
        "unknown_codes": unknown_codes,
        "tool_path":     np.array(tool_path),
        "tool_path_info": tool_path_info,
    }

