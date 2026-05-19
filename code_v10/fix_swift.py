import swift, pathlib, re

swift_dir = pathlib.Path(swift.__file__).parent

for f in swift_dir.rglob("*.py"):
    text = f.read_text(encoding="utf-8", errors="ignore")
    if "retrieve" in text:
        lines = text.splitlines()
        for i, line in enumerate(lines):
            if "retrieve" in line:
                start = max(0, i - 2)
                end = min(len(lines), i + 15)
                print(f"\n=== {f} : line {i+1} ===")
                print("\n".join(lines[start:end]))