import numpy as np
import matplotlib.pyplot as plt
import roboticstoolbox as rtb
from open_file import pick_file
from parse_gcode import parse_gcode

# ------------------------------------------------------------
# Run
# ------------------------------------------------------------
if __name__ == "__main__":

    # Open file-explorer dialog
    print("Opening file explorer...")
    filename = pick_file()
    print(f"Selected: {filename}\n")

    result = parse_gcode(
        filename,
        N_interp = 10,
        scale    = 0.001,
        offset   = (0, 0, 0)
    )

    print("\n--- Summary ---")
    print("Errors        :", result["errors"])
    print("Unknown codes :", result["unknown_codes"])
    print("Tool path shape:", result["tool_path"].shape)
    print("Final joint configuration:")
    print(result["tool_path"][-1])

    robot      = result["robot"]
    tool_path  = result["tool_path"]
    path_info  = result["tool_path_info"]

    # Assign a distinct colour to each tool number (None = no tool yet)
    TOOL_COLOURS = ["red", "cyan", "lime", "orange", "magenta", "yellow"]
    tool_ids     = sorted({info["tool"] for info in path_info})
    colour_map   = {t: TOOL_COLOURS[i % len(TOOL_COLOURS)]
                    for i, t in enumerate(tool_ids)}



    # ──────────────────────────── CLAUDE DOWN ─────────────────────────────────
    # ── Open the pyplot environment ───────────────────────────────────────────
    from roboticstoolbox.backends.PyPlot import PyPlot

    print("\nLaunching visualisation... (close the window to exit)")
    env = PyPlot()
    env.launch(name="UR10 - G-code trajectory")

    robot.q = tool_path[0]
    env.add(robot, eeframe=False, jointaxes=False)

    ax = env.ax

    # ── Set axis limits to show the full UR10 workspace ───────────────────────
    # UR10 max reach ≈ 1.3 m; ±1.4 m covers the full sphere.
    # Z starts just below the base and goes up to full reach.
    REACH = 1.4
    ax.set_xlim(-REACH, REACH)
    ax.set_ylim(-REACH, REACH)
    ax.set_zlim(-0.1,   REACH)
    ax.set_box_aspect([1, 1, 0.8])   # slightly squash Z so it feels natural
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_zlabel("Z (m)")
    ax.view_init(elev=25, azim=-60)  # isometric-ish starting angle

    # ── Fallback: repaint robot artists directly via matplotlib ──────────────
    # This ensures colours apply even if env.add() kwargs differ by RTB version
    for artist in ax.get_children():
        t = type(artist).__name__
        if t == "Line3D":
            lbl = artist.get_label() if hasattr(artist, "get_label") else ""
            # Joint spheres are drawn as very short lines with a marker
            if artist.get_marker() not in ("None", "none", None, ""):
                artist.set_color([0.1, 0.4, 0.9])   # blue joints
            else:
                artist.set_color([0.5, 0.5, 0.5])   # grey links

    # One trail line per tool for G01 linear moves (solid, coloured per tool)
    # One shared dashed grey line for all G00 rapid moves
    trail_lines  = {}   # tool_id → Line3D  (linear)
    trail_coords = {}   # tool_id → [xs, ys, zs]

    rapid_line, = ax.plot([], [], [],
                          color="grey", linewidth=0.8,
                          linestyle="--", zorder=4,
                          label="G00 rapid")
    rapid_coords = [[], [], []]
    ax.legend(fontsize=7)

    def get_linear_trail(tool_id):
        if tool_id not in trail_lines:
            colour = colour_map.get(tool_id, "white")
            label  = f"Tool {tool_id} (G01)" if tool_id is not None else "G01 (no tool)"
            line,  = ax.plot([], [], [],
                             color=colour, linewidth=1.2,
                             linestyle="-", zorder=5,
                             label=label)
            trail_lines[tool_id]  = line
            trail_coords[tool_id] = [[], [], []]
            ax.legend(fontsize=7)
        return trail_lines[tool_id], trail_coords[tool_id]
    
    print("\nPress Enter to start Animation... ")
    input()

    # ── Frame-by-frame loop ───────────────────────────────────────────────────
    for frame_idx, q in enumerate(tool_path):
        robot.q = q

        info       = path_info[frame_idx] if frame_idx < len(path_info) else {}
        event_type = info.get("type", "linear")
        tool_id    = info.get("tool")

        pos = robot.fkine(q).t

        if event_type == "rapid":
            # Dashed grey trail for G00
            rapid_coords[0].append(pos[0])
            rapid_coords[1].append(pos[1])
            rapid_coords[2].append(pos[2])
            rapid_line.set_data_3d(rapid_coords[0], rapid_coords[1], rapid_coords[2])

        elif event_type == "linear":
            # Solid coloured trail for G01, one colour per tool
            line, coords = get_linear_trail(tool_id)
            coords[0].append(pos[0])
            coords[1].append(pos[1])
            coords[2].append(pos[2])
            line.set_data_3d(coords[0], coords[1], coords[2])

        env.step(0.05)

    print("\nAnimation complete. Press Enter to close...")
    input()
