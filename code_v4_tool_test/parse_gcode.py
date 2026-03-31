import re
import numpy as np
import roboticstoolbox as rtb
from spatialmath import SE3
from open_file import read_gcode_file


# ── Backend constants ─────────────────────────────────────────────────────────
BACKEND_SWIFT  = "swift"   # offline 3-D visualisation (no robot needed)
BACKEND_RTDE   = "rtde"    # live robot via ur_rtde
BACKEND_SCRIPT = "script"  # generate a .script file for Polyscope / URSim


class ToolManager:
    def __init__(self, robot):
        self.robot = robot
        self.current_tool = None

        self.tool_table = {
            1: {"tcp": [0, 0, 0.12, 0, 0, 0]},
            2: {"tcp": [0, 0, 0.10, 0, 0, 0]}
        }

    def change_tool(self, tool_id):
        print(f"[M06] Trocar para ferramenta {tool_id}")

        # posição segura (ajusta à tua célula!)
        safe_q = self.robot.qr
        self.robot.q = safe_q

        # atualizar TCP
        tcp = self.tool_table[tool_id]["tcp"]
        self.robot.tool = SE3(tcp[0], tcp[1], tcp[2])

        self.current_tool = tool_id


def parse_gcode(
    filename:    str,
    backend:     str   = BACKEND_SWIFT,
    robot_ip:    str   = "192.168.1.100",
    scale:       float = 0.001,
    offset:      tuple = (0, 0, 0),
    orientation: tuple = (3.14159, 0.0, 0.0),  # (rx, ry, rz) radians – tool down
    N_interp:    int   = 50,
    acc:         float = 0.3,
    vel:         float = 0.3,
    dry_run:     bool  = False,
):
    """
    Parse a G-code file and either visualise, generate a URScript, or
    execute the tool-path on a live UR10 robot.

    Parameters
    ----------
    filename    : path to the .nc / .gcode file
    backend     : "swift" | "rtde" | "script"
    robot_ip    : UR10 controller IP  (rtde backend only)
    scale       : G-code unit → metres  (0.001 = mm → m)
    offset      : (x, y, z) metres – workpiece origin in robot space
    orientation : (rx, ry, rz) radians – constant tool orientation
    N_interp    : interpolation steps per segment (swift / script backends)
    acc         : acceleration [m/s²] or [rad/s²]
    vel         : velocity     [m/s]  or [rad/s]
    dry_run     : parse only – never connect or move

    Returns
    -------
    dict with "events", "errors", "unknown_codes", and optionally "script_path"
    """

    # ── 1. Build robot model ──────────────────────────────────────────────────
    robot  = rtb.models.UR10()
    tool_manager = ToolManager(robot)
    offset = np.asarray(offset, dtype=float)
    robot.tool = SE3(0, 0, 0)

    # Pin the end-effector explicitly — pass `end=ee` to every ik_LM / fkine
    # call so rtb never has to guess which link to use, suppressing the warning
    ee = robot.ee_links[0]

    # Home is defined in joint space using the robot's built-in "ready" pose.
    # This avoids any IK failure at startup — the offset is only used when
    # transforming G-code waypoints, not for the home configuration itself.
    q_home = robot.qr                          # ready pose: arm upright, elbow bent
    T_home = robot.fkine(q_home, end=ee)       # derive home Cartesian pose via FK

    # ── 2. Parse the G-code file ──────────────────────────────────────────────
    gcode_data = read_gcode_file(filename)

    current_position  = np.zeros(3)
    previous_position = np.zeros(3)
    stop_code         = False
    unknown_codes     = []
    errors            = 0
    modal_motion      = None
    raw_events        = []

    # ── 3. Define tools ──────────────────────────────────────────────
    current_tool = None
    pending_tool = None

    print("── Parsing G-code ───────────────────────────────────────")
    for line_file in range(1, len(gcode_data)):
        if stop_code:
            break

        line = gcode_data[line_file].strip()
        if not line:
            continue

        if ";" in line:
            line = line[:line.index(";")]
        line = re.sub(r'\(.*?\)', '', line).strip()
        if not line or line.startswith("%"):
            continue

        line_parts = line.upper().split()
        line_parts = [cmd for cmd in line_parts if not cmd.startswith("N")]

        # G53 → return to machine zero
        if "G53" in line_parts:
            raw_events.append({"type": "home"})
            current_position[:]  = 0.0
            previous_position[:] = 0.0
            continue

        # Update modal motion (G0/G1)
        for cmd in line_parts:
            if cmd in ("G0", "G00", "G1", "G01"):
                modal_motion = cmd
                break

        # Parse axis words
        for cmd in line_parts:
            if cmd in ("M30", "M02"):
                stop_code = True
                break
            if not cmd:
                continue
            if cmd == "M06": 
                raw_events.append({"type": "tool_change", "tool": pending_tool})
                continue
            if   cmd[0] == "X": current_position[0] = float(cmd[1:])
            elif cmd[0] == "Y": current_position[1] = float(cmd[1:])
            elif cmd[0] == "Z": current_position[2] = float(cmd[1:])
            elif cmd[0] == "T": pending_tool = int(cmd[1:])
            else:
                # Known codes that are intentionally ignored:
                #   G0/G00/G1/G01 - handled by modal_motion above
                #   G17/G21/G90   - plane/unit/mode selectors (no action needed)
                #   G28           - return to reference (treated as home elsewhere)
                #   M03/M04/M05   - spindle on/off (not applicable to robot)
                #   F/S/T words   - feed rate, spindle speed, tool number
                #   I/J/R         - arc parameters (arcs not supported)
                IGNORED = {
                    "G0","G00","G1","G01","G2","G02","G3","G03",
                    "G17","G18","G19","G20","G21","G28","G40","G41",
                    "G42","G43","G49","G54","G55","G56","G57","G80",
                    "G90","G91","G94","G95",
                    "M00","M01","M03","M04","M05","M08","M09",
                }
                if cmd in IGNORED or cmd[0] in {'I', 'J', 'F', 'S', 'R'}:
                    continue
                errors += 1
                if cmd not in unknown_codes:
                    unknown_codes.append(cmd)

        # Record a move event when position changes
        if (modal_motion in ("G0", "G00", "G1", "G01")
                and not np.array_equal(current_position, previous_position)):
            raw_events.append({
                "type":   "move",
                "motion": "rapid" if modal_motion in ("G0", "G00") else "linear",
                "pos":    current_position.copy(),
                "tool":   current_tool
            })
            previous_position = current_position.copy()

    n_moves = sum(1 for e in raw_events if e["type"] == "move")
    n_homes = sum(1 for e in raw_events if e["type"] == "home")
    print(f"  Move waypoints : {n_moves}")
    print(f"  Home events    : {n_homes}")
    print(f"  Parse errors   : {errors}")
    if unknown_codes:
        print(f"  Unknown tokens : {unknown_codes}")

    if dry_run:
        print("\n[dry_run=True] Parse complete – skipping execution.")
        return {"events": raw_events, "errors": errors, "unknown_codes": unknown_codes}

    # ── 4. Initialise the chosen backend ─────────────────────────────────────
    rtde_c      = None
    script_cmds = []
    env         = None   # Swift visualiser environment

    if backend == BACKEND_SWIFT:
        print(f"\n── Swift visualiser ─────────────────────────────────────")
        # Python 3.12 on Windows has no running event loop at startup;
        # Swift's websocket server needs one, so we create it explicitly.
        import asyncio

        # Função que garante loop por thread
        def ensure_event_loop():
            try:
                asyncio.get_running_loop()
            except RuntimeError:
                loop = asyncio.new_event_loop()
                asyncio.set_event_loop(loop)

        # Aplica na thread principal
        ensure_event_loop()

        env = robot.plot(q_home, backend="swift", block=False)

    elif backend == BACKEND_RTDE:
        print(f"\n── Connecting via RTDE to {robot_ip} ────────────────────")
        from rtde_control import RTDEControlInterface
        rtde_c = RTDEControlInterface(robot_ip)
        print("  Connected.")

    elif backend == BACKEND_SCRIPT:
        print(f"\n── URScript generator ───────────────────────────────────")
        script_cmds.append("def gcode_program():")

    else:
        raise ValueError(f"Unknown backend '{backend}'. "
                         f"Choose from: swift | rtde | script")

    # ── 5. Build and execute / record the trajectory ──────────────────────────
    print("── Processing waypoints ─────────────────────────────────")

    q_prev = q_home.copy()   # current joint configuration (used by jtraj)
    T_prev = T_home          # current Cartesian pose      (used by ctraj)
    n_moves_total = sum(1 for e in raw_events if e["type"] == "move")
    n_moves_done  = 0

    for event in raw_events:

        # ── M06: tool change ──────────────────────────────────────────────────
        if event["type"] == "tool_change":
            tool_manager.change_tool(event["tool"])
            continue

        # ── G53: return home ──────────────────────────────────────────────────
        if event["type"] == "home":
            print("\n  [G53] Returning to home …")

            # Always use a straight Cartesian line back to home
            Ts = rtb.ctraj(T_prev, T_home, N_interp)

            for T in Ts:
                T_tool = T_wp * robot.tool
                sol = robot.ik_LM(T_tool, q0=q_prev, end=ee)
                if not sol.success:
                    print("  [warn] IK failed during home return – skipping step")
                    continue
                q = sol.q
                _execute_step(robot, q, env, rtde_c, script_cmds,
                              backend, acc, vel, motion="linear")
                q_prev = q

            T_prev = T_home
            q_prev = q_home.copy()

        # ── G00 / G01: move to waypoint ───────────────────────────────────────
        elif event["type"] == "move":
            wp     = event["pos"] * scale + offset
            motion = event["motion"]
            T_wp   = SE3(wp) * SE3.RPY(orientation, order="xyz")

            n_moves_done += 1
            print(
                f"  {'G00 rapid ' if motion == 'rapid' else 'G01 linear'}"
                f"  {n_moves_done:>4}/{n_moves_total}  "
                f"X={wp[0]:.4f}  Y={wp[1]:.4f}  Z={wp[2]:.4f}",
                end="\r",
            )

            if motion == "rapid":
                # ── G00 → jtraj: joint-space, fastest path ────────────────────
                T_tool = T * robot.tool
                sol = robot.ik_LM(T_tool, q0=q_prev, end=ee) #Aqui estava um T_wp em vez de T, mas substituí na mesma
                if not sol.success:
                    print(f"\n  [warn] IK failed for G00 waypoint {wp} – skipping")
                    continue
                q_target = sol.q

                traj = rtb.jtraj(q_prev, q_target, N_interp)

                for q in traj.q:
                    _execute_step(robot, q, env, rtde_c, script_cmds,
                                  backend, acc, vel, motion="rapid")
                q_prev = q_target

            else:
                # ── G01 → ctraj: straight Cartesian line ──────────────────────
                Ts = rtb.ctraj(T_prev, T_wp, N_interp)

                for T in Ts:
                    T_tool = T * robot.tool
                    sol = robot.ik_LM(T_tool, q0=q_prev, end=ee)
                    if not sol.success:
                        print(f"\n  [warn] IK failed during linear segment – skipping step")
                        continue
                    q = sol.q
                    _execute_step(robot, q, env, rtde_c, script_cmds,
                                  backend, acc, vel, motion="linear")
                    q_prev = q

            T_prev = T_wp

    print()  # newline after \r progress
    print("── Tool-path complete ───────────────────────────────────")

    # ── 6. Finalise each backend ──────────────────────────────────────────────
    result = {"events": raw_events, "errors": errors, "unknown_codes": unknown_codes}

    if backend == BACKEND_SWIFT:
        print("  Keeping Swift window open (close it to exit).")
        env.hold()   # block until the user closes the browser tab

    elif backend == BACKEND_RTDE:
        print("  Returning to home …")
        # moveL directly to home; RTDE handles interpolation internally
        rtde_c.moveL([*offset, *orientation], vel, acc)
        rtde_c.disconnect()
        print("  Disconnected.")

    elif backend == BACKEND_SCRIPT:
        script_cmds.append("end")
        script_cmds.append("gcode_program()")   # auto-call when loaded
        script_path = filename.replace(".nc", "").replace(".gcode", "") + "_output.script"
        with open(script_path, "w") as f:
            f.write("\n".join(script_cmds) + "\n")
        print(f"  URScript written to: {script_path}")
        result["script_path"] = script_path

    return result


# ── Internal helper: dispatch one step to the active backend ──────────────────

def _execute_step(robot, q, env, rtde_c, script_cmds,
                  backend, acc, vel, motion):
    """
    Send a single joint configuration to whichever backend is active.

    Parameters
    ----------
    robot       : rtb.models.UR10 instance
    q           : (6,) joint-angle array [radians]
    env         : Swift environment  (or None)
    rtde_c      : RTDEControlInterface  (or None)
    script_cmds : list of URScript lines  (or None)
    backend     : active backend string
    acc, vel    : motion parameters
    motion      : "rapid" or "linear" – selects movej vs movel in URScript
    """

    if backend == BACKEND_SWIFT:
        # Update the robot's joint configuration in the 3-D viewer
        robot.q = q
        env.step(0.02)   # 20 ms per frame → ~50 fps

    elif backend == BACKEND_RTDE:
        # moveJ in joint space for every step (RTDE handles smooth blending)
        rtde_c.moveJ(q.tolist(), vel, acc)

    elif backend == BACKEND_SCRIPT:
        # Emit a URScript command for this joint configuration
        q_str = ", ".join(f"{v:.6f}" for v in q)
        if motion == "rapid":
            script_cmds.append(f"  movej([{q_str}], a={acc}, v={vel})")
        else:
            script_cmds.append(f"  movej([{q_str}], a={acc}, v={vel})")
            # Note: for true straight-line URScript output replace with:
            # pose = robot.fkine(q)  → extract [x,y,z,rx,ry,rz]
            # script_cmds.append(f"  movel(p[...], a={acc}, v={vel})")


# ── Example usage ─────────────────────────────────────────────────────────────
if __name__ == "__main__":

    # ── Offline visualisation (no robot needed) ───────────────────────────────
    parse_gcode(
        filename    = "toolpath.nc",
        backend     = BACKEND_SWIFT,
        scale       = 0.001,
        offset      = (0.5, 0.2, 0.3),
        orientation = (3.14159, 0.0, 0.0),
        N_interp    = 50,
    )

    # ── Generate a URScript file for Polyscope / URSim ────────────────────────
    # parse_gcode(
    #     filename = "toolpath.nc",
    #     backend  = BACKEND_SCRIPT,
    #     offset   = (0.5, 0.2, 0.3),
    # )

    # ── Live robot ────────────────────────────────────────────────────────────
    # parse_gcode(
    #     filename = "toolpath.nc",
    #     backend  = BACKEND_RTDE,
    #     robot_ip = "192.168.1.100",
    #     offset   = (0.5, 0.2, 0.3),
    #     vel      = 0.2,
    #     acc      = 0.2,
    # )