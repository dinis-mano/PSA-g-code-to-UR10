"""
tool_library.py
===============
Defines the tool magazine (warehouse) and the properties of each tool.
 
Coordinate system: robot base frame, metres.
 
Warehouse layout (top view):
    The magazine is a linear rack located to the side of the robot.
    Each slot has a known Cartesian position (tool-tip when seated).
    The robot approaches each slot vertically (Z-axis down), picks or
    deposits the tool, and retracts straight up before transiting.
 
              Base (origin)
                  |
        Y+        |
        ←─────────┼───────────────────────────── X+
                  |
                  |
                  |     WORKPIECE ZONE
                  |     offset=(0.5, 0.0, 0.3)
                  |
                  |──────────── TOOL MAGAZINE ──────────────
                  |   [T1] [T2] [T3] [T4] [T5] [T6]
                  |    y=0.10 → spaced 0.10 m apart, x=0.70
"""
 
import numpy as np
 
# ---------------------------------------------------------------------------
# Magazine kinematics
# ---------------------------------------------------------------------------
MAGAZINE = {
    # Z height of the seated tool-tip inside the slot (metres, robot base frame)
    "slot_z": 0.25,
    # How far above the slot to hover before/after insert (metres)
    "approach_clearance": 0.08,
    # Safe transit Z — robot moves at this height between slots and workpiece
    "transit_z": 0.55,
    # Cartesian speed for slow insert / extract moves (m/s)
    "insert_vel": 0.015,
    # Cartesian speed for retract after pick/deposit (m/s)
    "retract_vel": 0.04,
    # Joint-space interpolation steps for fast transits
    "transit_steps": 40,
    # Joint-space steps for return to q_home at start of tool change
    "home_steps": 50,
}
 
# ---------------------------------------------------------------------------
# Tool definitions
# ---------------------------------------------------------------------------
# Each entry:
#   name    : human-readable label
#   length  : tool length from flange face to tip [m]
#             (used for TCP compensation in trajectory.py)
#   radius  : tool radius [m] — stored for future radius-compensation support
#   pos     : [x, y, z] position of tool TIP when seated in slot
#             (robot base frame, metres). None for the "no tool" entry.
#   in_slot : whether the tool is currently in the magazine
#             (becomes False when the robot picks it up, True on deposit)
 
TOOLS: dict[int, dict] = {
    # T0 — "no tool" (spindle empty)
    0: {
        "name":    "No Tool",
        "length":  0.000,
        "radius":  0.000,
        "pos":     None,
        "in_slot": False,
    },
    # T1 … T6 — physical tools seated in the magazine
    # x = 0.70 m (forward), y spaced 0.10 m apart, z = slot_z
    1: {
        "name":    "Drill Ø6 mm",
        "length":  0.082,
        "radius":  0.003,
        "pos":     [0.90, 0.60, MAGAZINE["slot_z"]],
        "in_slot": True,
    },
    2: {
        "name":    "End Mill Ø8 mm",
        "length":  0.096,
        "radius":  0.004,
        "pos":     [0.90, 0.62, MAGAZINE["slot_z"]],
        "in_slot": True,
    },
    3: {
        "name":    "Ball End Mill Ø6 mm",
        "length":  0.091,
        "radius":  0.003,
        "pos":     [0.90, 0.64, MAGAZINE["slot_z"]],
        "in_slot": True,
    },
    4: {
        "name":    "Face Mill Ø25 mm",
        "length":  0.072,
        "radius":  0.0125,
        "pos":     [0.90, 0.66, MAGAZINE["slot_z"]],
        "in_slot": True,
    },
    5: {
        "name":    "Chamfer Mill 45°",
        "length":  0.085,
        "radius":  0.005,
        "pos":     [0.90, 0.68, MAGAZINE["slot_z"]],
        "in_slot": True,
    },
    6: {
        "name":    "Tapping Head M6",
        "length":  0.110,
        "radius":  0.003,
        "pos":     [0.90, 0.70, MAGAZINE["slot_z"]],
        "in_slot": True,
    },
    7: {
        "name":    "Caneta Standard",
        "length":  0.12931,
        "radius":  0.010,
        "pos":     [0.90, 0.72, MAGAZINE["slot_z"]],
        "in_slot": True,
    },
}
 
 
# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------
 
def get_tool(tool_id: int) -> dict:
    """
    Return the tool definition dict for *tool_id*.
    Raises ValueError if the ID is not in the library.
    """
    if tool_id not in TOOLS:
        raise ValueError(
            f"Tool T{tool_id:02d} is not defined in the tool library. "
            f"Available IDs: {list(TOOLS.keys())}"
        )
    return TOOLS[tool_id]
 
 
def slot_positions(tool_id: int) -> tuple[np.ndarray, np.ndarray]:
    """
    Return (approach_pos, slot_pos) for *tool_id* in the magazine.
    approach_pos is MAGAZINE['approach_clearance'] above slot_pos.
    Raises ValueError if the tool has no physical slot.
    """
    tool = get_tool(tool_id)
    if tool["pos"] is None:
        raise ValueError(f"Tool T{tool_id:02d} has no physical slot.")
    slot_pos     = np.array(tool["pos"], dtype=float)
    approach_pos = slot_pos.copy()
    approach_pos[2] += MAGAZINE["approach_clearance"]
    return approach_pos, slot_pos
 
 
def list_tools() -> None:
    """Print a formatted table of all tools in the library."""
    print("\n  ┌────┬────────────────────────┬──────────┬──────────┬──────────┐")
    print(  "  │ ID │ Name                   │ Length   │ Radius   │ In slot  │")
    print(  "  ├────┼────────────────────────┼──────────┼──────────┼──────────┤")
    for tid, tool in TOOLS.items():
        slot = "Yes" if tool["in_slot"] else "No "
        print(
            f"  │ T{tid} │ {tool['name']:<22} │"
            f" {tool['length']*1000:>5.1f} mm │"
            f" {tool['radius']*1000:>5.2f} mm │"
            f"  {slot}     │"
        )
    print(  "  └────┴────────────────────────┴──────────┴──────────┴──────────┘")
 