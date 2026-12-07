"""CI check on Windows: the engine keeps up in real time, and daemon_vc.py starts and reaches OFF.

usage: python smoke_test.py APP_DIR   (APP_DIR holds daemon_vc.py and natural_vc.py)
"""

import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

app = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(app))
from natural_vc import BLOCK, NaturalEngine  # noqa: E402

# A buzzy 110 Hz "voice" with a syllable-rate envelope, 5 s.
t = np.arange(16000 * 5) / 16000
x = (0.3 * np.sign(np.sin(2 * np.pi * 110 * t)) * (0.5 + 0.5 * np.sin(2 * np.pi * 3 * t))).astype(np.float32)
engine = NaturalEngine()
engine.set_target(250.0, 1.15)
t0 = time.perf_counter()
y = np.concatenate([engine.process_chunk(x[i : i + BLOCK]) for i in range(0, len(x) - BLOCK, BLOCK)])
rtf = (time.perf_counter() - t0) / 5
print(f"engine: {len(y)} samples, rms {y.std():.3f}, real-time factor {rtf:.3f}")
assert len(y) > 70000 and y.std() > 0.01 and rtf < 0.5

proc = subprocess.Popen(
    [sys.executable, str(app / "daemon_vc.py")],
    stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
)
proc.stdin.write('{"cmd":"get_state"}\n')
proc.stdin.flush()
deadline = time.monotonic() + 60
status = None
while time.monotonic() < deadline:
    line = proc.stdout.readline()
    if not line:
        break
    event = json.loads(line)
    print("daemon:", line.strip())
    if event.get("type") == "state":
        status = event["status"]
        if status in ("off", "error"):
            break
proc.stdin.write('{"cmd":"quit"}\n')
proc.stdin.flush()
proc.wait(timeout=30)
assert status == "off", f"daemon status {status!r}"
print("daemon: reached OFF and quit")
