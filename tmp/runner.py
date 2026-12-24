"""Run verify_e2e.py and tests via subprocess, capture to file."""
import subprocess, sys
from pathlib import Path

ROOT = Path(r"c:\Users\Victoria Adejoro\Documents\dnr_power_solution")
OUT  = ROOT / "tmp" / "run_results.txt"

lines = []

# Run e2e verification
r1 = subprocess.run(
    [sys.executable, str(ROOT / "tmp" / "verify_e2e.py")],
    capture_output=True, text=True, cwd=str(ROOT)
)
lines.append("=== E2E VERIFICATION ===")
lines.append(r1.stdout)
if r1.stderr:
    lines.append("STDERR:\n" + r1.stderr)

# Run pytest
r2 = subprocess.run(
    [sys.executable, "-m", "pytest", "tests/", "--tb=short", "-q", "--no-header"],
    capture_output=True, text=True, cwd=str(ROOT)
)
lines.append("\n=== PYTEST ===")
lines.append(r2.stdout)
if r2.stderr:
    lines.append("STDERR:\n" + r2.stderr)

content = "\n".join(lines)
OUT.write_text(content, encoding="utf-8")
print("Written to", OUT)
print(content[:6000])
