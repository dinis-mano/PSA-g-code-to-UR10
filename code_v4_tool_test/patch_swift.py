"""
patch_swift.py
--------------
Patches swift-sim's SwiftRoute.py for Python 3.12 compatibility.

Python 3.12 no longer creates a default event loop in background threads.
Swift's websocket server starts in a thread and calls
asyncio.get_running_loop(), which raises RuntimeError: no running event loop.

Run this once:
    python patch_swift.py
"""

import sys
import pathlib
import shutil

def find_swift_route():
    for p in sys.path:
        candidate = pathlib.Path(p) / "swift" / "SwiftRoute.py"
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        "Could not find swift/SwiftRoute.py — is swift-sim installed?"
    )

def patch(path: pathlib.Path):
    src = path.read_text(encoding="utf-8")

    # ── Already patched? ──────────────────────────────────────────────────────
    if "PYTHON312_ASYNCIO_PATCH" in src:
        print("SwiftRoute.py is already patched — nothing to do.")
        return

    # ── Find the SwiftSocket __init__ definition ──────────────────────────────
    marker = "class SwiftSocket:"
    if marker not in src:
        print("ERROR: Could not find 'class SwiftSocket:' in SwiftRoute.py")
        print("       Swift may have changed its internals — manual patch needed.")
        sys.exit(1)

    # ── Back up the original ──────────────────────────────────────────────────
    backup = path.with_suffix(".py.bak")
    shutil.copy2(path, backup)
    print(f"Backup saved to: {backup}")

    # ── Insert an asyncio import and a loop-creation call at the top of
    #    SwiftSocket.__init__ so the thread always has an event loop ───────────
    #
    #  We look for the first `def __init__` inside SwiftSocket and insert
    #  two lines after its first `"""` docstring end (or after the def line
    #  itself if there is no docstring).
    #
    #  Safest: patch at the module level — replace the class definition line
    #  with a tiny mixin that sets the loop before __init__ runs.
    #
    #  Even simpler: add `asyncio.set_event_loop(asyncio.new_event_loop())`
    #  as the very first statement inside the __init__ body.

    # Find the __init__ inside SwiftSocket
    class_pos = src.index(marker)
    init_search_start = class_pos
    init_marker = "    def __init__(self"
    init_pos = src.index(init_marker, init_search_start)

    # Find the end of the def line (the colon)
    colon_pos = src.index(":", init_pos)
    after_colon = colon_pos + 1

    # Skip past the newline after the colon
    newline_pos = src.index("\n", after_colon)
    after_newline = newline_pos + 1

    # Check whether there is a docstring next
    stripped_next = src[after_newline:after_newline + 80].lstrip()
    if stripped_next.startswith('"""') or stripped_next.startswith("'''"):
        # Skip past the closing docstring
        quote = stripped_next[:3]
        doc_start = src.index(quote, after_newline)
        doc_end   = src.index(quote, doc_start + 3) + 3
        insert_at = src.index("\n", doc_end) + 1
    else:
        insert_at = after_newline

    # Detect indentation from the next real line
    line_end  = src.index("\n", insert_at)
    line_text = src[insert_at:line_end]
    indent    = len(line_text) - len(line_text.lstrip())
    pad       = " " * indent

    patch_lines = (
        f"{pad}# PYTHON312_ASYNCIO_PATCH — added by patch_swift.py\n"
        f"{pad}import asyncio as _asyncio\n"
        f"{pad}try:\n"
        f"{pad}    _asyncio.get_event_loop()\n"
        f"{pad}except RuntimeError:\n"
        f"{pad}    _asyncio.set_event_loop(_asyncio.new_event_loop())\n"
        f"{pad}# END PATCH\n"
    )

    patched = src[:insert_at] + patch_lines + src[insert_at:]
    path.write_text(patched, encoding="utf-8")
    print(f"Patched: {path}")
    print("Done — restart Python and try robot.plot() again.")


if __name__ == "__main__":
    route = find_swift_route()
    print(f"Found SwiftRoute.py at: {route}")
    patch(route)
