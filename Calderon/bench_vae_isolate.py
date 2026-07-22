"""Isolate matmul precision vs old baseline (same epochs/batch)."""
from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PY = sys.executable
TIME_RE = re.compile(
    r"Total training time \(epochs only[^:]*:\s*([0-9.]+)\s*s",
)
ARGS = [
    "--no-save",
    "--epochs",
    "40",
    "--n-samples",
    "8192",
    "--batch-size",
    "128",
    "--checkpoint-every",
    "1000",
    "--background-model",
    "none",
    "--seed",
    "0",
]


def run(label: str, script: str, extra: list[str]) -> None:
    env = os.environ.copy()
    env.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    env["PYTHONPATH"] = str(ROOT) + (
        os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""
    )
    cmd = [PY, str(ROOT / script), *ARGS, *extra]
    print(f"\n=== {label} ===", flush=True)
    proc = subprocess.run(cmd, cwd=str(ROOT), env=env, text=True, capture_output=True)
    out = (proc.stdout or "") + "\n" + (proc.stderr or "")
    for line in out.splitlines():
        if any(k in line for k in ("Matmul", "BENCH_", "Total training", "Train/val", "Error", "Traceback")):
            print(line)
    m = TIME_RE.search(out)
    if proc.returncode != 0 or not m:
        print(f"FAILED exit={proc.returncode}")
        print("\n".join(out.splitlines()[-30:]))
        return
    print(f"-> {float(m.group(1)):.3f} s ({float(m.group(1))/40*1000:.1f} ms/epoch)")


def main() -> None:
    run("OLD nested JIT", "autoencoder/_bench_old_train_autoencoder_grf_cracks.py", [])
    run("NEW matmul=default", "autoencoder/train_autoencoder_grf_cracks.py", ["--matmul-precision", "default"])
    run("NEW matmul=high", "autoencoder/train_autoencoder_grf_cracks.py", ["--matmul-precision", "high"])
    run("NEW matmul=highest", "autoencoder/train_autoencoder_grf_cracks.py", ["--matmul-precision", "highest"])


if __name__ == "__main__":
    main()
