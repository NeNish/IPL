"""Run the whole pipeline end to end:  python run_all.py"""
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STAGES = ["etl.py", "models.py", "analytics.py", "export_dashboard.py", "figures.py"]

for s in STAGES:
    t = time.time()
    print(f"\n=== {s} ===")
    subprocess.run([sys.executable, str(ROOT / "src" / s)], check=True)
    print(f"--- {s} done in {time.time() - t:.1f}s")
subprocess.run([sys.executable, "-m", "pytest", "-q", str(ROOT / "tests")], check=True)
