import numpy as np
from pathlib import Path


def scalarize(value):
    if isinstance(value, np.ndarray):
        if value.shape == ():
            return value.item()
        return value
    return value


def print_nested_dict(d, indent="  "):
    for key in sorted(d.keys()):
        value = scalarize(d[key])
        if isinstance(value, dict):
            print(f"{indent}{key}:")
            print_nested_dict(value, indent + "  ")
        else:
            if isinstance(value, np.ndarray):
                print(f"{indent}{key}: ndarray shape={value.shape}, dtype={value.dtype}")
            else:
                print(f"{indent}{key}: {value!r}")


path = Path("grf_crack_vae_model_ep10000_simpler_cracks_8_best.npz")
zf = np.load(path, allow_pickle=True)

print(f"Checkpoint: {path.resolve()}")
print("=== Top-level NPZ keys ===")
for key in sorted(zf.files):
    value = scalarize(zf[key])
    if key in ("params", "model_config"):
        print(f"  {key}: object (large, printed below)")
    elif isinstance(value, np.ndarray):
        print(f"  {key}: ndarray shape={value.shape}, dtype={value.dtype}")
    else:
        print(f"  {key}: {value!r}")

print("\n=== model_config ===")
if "model_config" in zf.files:
    mc = dict(zf["model_config"][0])
    print_nested_dict(mc, indent="  ")
else:
    print("  <missing>")

print("\n=== dataset_config (if present) ===")
if "model_config" in zf.files:
    dc = dict(zf["model_config"][0]).get("dataset_config", {})
    if isinstance(dc, dict) and dc:
        print_nested_dict(dc, indent="  ")
    else:
        print("  <missing>")
else:
    print("  <missing>")