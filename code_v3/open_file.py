from pathlib import Path
import tkinter as tk
from tkinter import filedialog

# ------------------------------------------------------------
# File picker
# ------------------------------------------------------------
def pick_file() -> str:
    """Open a file-explorer dialog and return the chosen path."""

    # Iniciar window no topo para explorer
    root = tk.Tk()
    root.withdraw()                          # hide the empty Tk window
    root.attributes("-topmost", True)        # bring dialog to front

    # Obter path
    path = filedialog.askopenfilename(
        title="Select G-code file",
        filetypes=[
            ("G-code files", "*.nc *.gcode *.ngc *.tap *.cnc"),
            ("All files",    "*.*"),
        ],
    )

    # Fechar window
    root.destroy()

    # Se nenhum ficheiro, fechar window
    if not path:
        raise SystemExit("No file selected. Exiting.")
    return path


# ------------------------------------------------------------
# Read G-code file
# ------------------------------------------------------------
def read_gcode_file(filename: str) -> list[str]:
    path = Path(filename)

    if not path.exists():
        raise FileNotFoundError(f"Could not open file: {filename}")

    # Get every line in file
    with path.open("r", encoding="utf-8") as f:
        return [line.rstrip("\n") for line in f]

