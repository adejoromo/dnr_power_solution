import subprocess, sys
from pathlib import Path
ROOT = Path(r"c:\Users\Victoria Adejoro\Documents\dnr_power_solution")
result = subprocess.run(
    [sys.executable, "-m", "pytest", "tests/", "--tb=short", "-q", "--no-header"],
    capture_output=True, text=True, cwd=str(ROOT)
)
out = ROOT / "tmp" / "results.txt"
out.parent.mkdir(exist_ok=True)
out.write_text(result.stdout + "\n" + result.stderr, encoding="utf-8")
print("Done. Exit code:", result.returncode)
