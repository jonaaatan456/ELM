from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def convert_one(npz_path: Path, mat_path: Path | None = None) -> Path:
    try:
        from scipy.io import savemat  # type: ignore
    except Exception as e:  # pragma: no cover
        raise ImportError("Converting to .mat requires scipy (scipy.io.savemat).") from e

    npz_path = npz_path.resolve()
    if mat_path is None:
        mat_path = npz_path.with_suffix(".mat")
    else:
        mat_path = mat_path.resolve()

    data = np.load(npz_path, allow_pickle=False)
    out = {k: np.asarray(v) for k, v in data.items()}
    savemat(str(mat_path), out)
    return mat_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert ELM results .npz file(s) to MATLAB .mat format."
    )
    parser.add_argument(
        "inputs",
        nargs="*",
        default=[],
        help="Input .npz files. If omitted, converts all 'elm_error_results*.npz' in current folder.",
    )
    args = parser.parse_args()

    if args.inputs:
        inputs = [Path(p) for p in args.inputs]
    else:
        inputs = sorted(Path(".").glob("elm_error_results*.npz"))

    if not inputs:
        raise FileNotFoundError("No .npz files found to convert.")

    for p in inputs:
        out = convert_one(p)
        print(f"Converted: {p} -> {out}")


if __name__ == "__main__":
    main()

