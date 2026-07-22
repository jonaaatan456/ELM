"""Compare steady-state VAE train-loop time: committed baseline vs current improvements.

Runs both scripts with the same CLI (warmup excluded from the printed total in both).
"""
from __future__ import annotations

import os
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PY = sys.executable
TIME_RE = re.compile(
    r"Total training time \(epochs only[^:]*:\s*([0-9.]+)\s*s",
)

COMMON = [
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
    "none",  # skip KL build; isolate train-loop cost
    "--seed",
    "0",
]


def run_one(label: str, script: Path, extra: list[str] | None = None) -> float | None:
    cmd = [PY, str(script), *COMMON, *(extra or [])]
    env = os.environ.copy()
    env.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    # Scripts live under autoencoder/; ensure package root is importable.
    env["PYTHONPATH"] = str(ROOT) + (
        os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""
    )
    print("\n" + "=" * 72)
    print(f"RUN: {label}")
    print("CMD:", " ".join(cmd))
    print("=" * 72, flush=True)
    t0 = time.perf_counter()
    proc = subprocess.run(
        cmd,
        cwd=str(ROOT),
        env=env,
        text=True,
        capture_output=True,
    )
    wall = time.perf_counter() - t0
    out = (proc.stdout or "") + "\n" + (proc.stderr or "")
    # Keep the user-visible log reasonably short.
    for line in out.splitlines():
        if any(
            k in line
            for k in (
                "JAX",
                "Matmul",
                "GPU tip",
                "BENCH_",
                "Train/val",
                "Warmup",
                "Starting training",
                "epoch ",
                "Total training time",
                "Skipped",
                "Error",
                "Traceback",
                "RESOURCE_EXHAUSTED",
                "ILLEGAL_ADDRESS",
            )
        ):
            print(line)
    if proc.returncode != 0:
        print(f"\n[FAILED] {label} exit={proc.returncode} wall={wall:.1f}s")
        # Print last 40 lines of combined output for diagnosis.
        print("--- tail ---")
        print("\n".join(out.splitlines()[-40:]))
        return None
    m = TIME_RE.search(out)
    if not m:
        print(f"\n[FAILED] {label}: could not parse Total training time")
        return None
    train_s = float(m.group(1))
    print(f"\n[{label}] train_loop={train_s:.3f}s  (process wall {wall:.1f}s)")
    return train_s


def main() -> int:
    old = ROOT / "autoencoder" / "_bench_old_train_autoencoder_grf_cracks.py"
    new = ROOT / "autoencoder" / "train_autoencoder_grf_cracks.py"
    if not old.is_file() or not new.is_file():
        print("Missing old/new trainer scripts.", file=sys.stderr)
        return 1

    results: dict[str, float] = {}
    t_old = run_one("OLD baseline", old)
    if t_old is not None:
        results["old_bs128"] = t_old
    t_new = run_one("NEW improved", new, ["--matmul-precision", "high"])
    if t_new is not None:
        results["new_bs128"] = t_new
    t_new256 = run_one(
        "NEW improved (batch 256)",
        new,
        ["--matmul-precision", "high", "--batch-size", "256"],
    )
    if t_new256 is not None:
        results["new_bs256"] = t_new256

    print("\n" + "=" * 72)
    print("SUMMARY (40 timed epochs after 1 warmup; n_samples=8192, bg=none)")
    print("=" * 72)
    for k, v in results.items():
        print(f"  {k:12s}  {v:8.3f} s   ({v / 40.0 * 1000:.1f} ms/epoch)")
    if "old_bs128" in results and "new_bs128" in results:
        old_v = results["old_bs128"]
        new_v = results["new_bs128"]
        speedup = old_v / new_v if new_v > 0 else float("nan")
        print(f"\n  speedup (old/new @ batch 128): {speedup:.2f}x")
    return 0 if results else 1


if __name__ == "__main__":
    raise SystemExit(main())
