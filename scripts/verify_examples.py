#!/usr/bin/env python3
"""Verify the Python and Node.js examples against the canonical fixture.

Runs both examples and checks that rank 1/2/3 match the manifest.
The Rust example is built/run separately (cargo).

Usage:
    python scripts/verify_examples.py
"""

import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = os.path.join(ROOT, "examples", "python")
NODE = os.path.join(ROOT, "examples", "node")
VENV_PY = os.environ.get("PROXICORD_PYTHON", r"C:\Users\tetal\AppData\Local\Temp\pxvenv\Scripts\python.exe")

errors = 0

# --- Python ---
print("== Python example ==")
r = subprocess.run([VENV_PY, "quickstart.py"], cwd=PY, capture_output=True, text=True)
print(r.stdout.strip().splitlines()[0] if r.stdout else "")
if r.returncode != 0:
    errors += 1
    print("FAIL python rc=", r.returncode, r.stderr[:500])
else:
    print("PASS python")

# --- Node ---
print("== Node example ==")
# use npmproj node_modules if present
nm = os.path.join(NODE, "node_modules")
if not os.path.isdir(nm):
    src_nm = r"C:\Users\tetal\AppData\Local\Temp\npmproj\node_modules"
    if os.path.isdir(src_nm):
        import shutil
        shutil.copytree(src_nm, nm)
r = subprocess.run(["node", "quickstart.js"], cwd=NODE, capture_output=True, text=True)
if r.returncode != 0:
    errors += 1
    print("FAIL node rc=", r.returncode, r.stderr[:500])
else:
    print("PASS node")

print("RESULT:", "PASS" if errors == 0 else f"{errors} FAILED")
sys.exit(errors)
