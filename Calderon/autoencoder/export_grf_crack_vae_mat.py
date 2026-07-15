"""
Export GRF+crack VAE round-trips and latent samples for MATLAB plotting.

Uses the same shared physical background as training (``*_fixed_background.npz`` next to
the model checkpoint, or path stored in the checkpoint). Only crack patterns differ across
samples; ``dataset_seed`` controls crack RNG (from checkpoint by default).

Run from the Calderon directory, e.g.:

  python autoencoder/export_grf_crack_vae_mat.py \\
      --vae-model-path autoencoder/grf_crack_vae_model.npz \\
      --out autoencoder/grf_crack_vae_samples.mat

MATLAB (after loading the .mat file):

  load('grf_crack_vae_samples.mat');
  figure; imagesc(squeeze(X_raw(1,:,:))); axis image; colorbar;
  title('Generated physical');
"""
from __future__ import annotations

import argparse
import sys
from argparse import Namespace
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from scipy.io import savemat

_CALDERON = Path(__file__).resolve().parents[1]
if str(_CALDERON) not in sys.path:
    sys.path.insert(0, str(_CALDERON))

from autoencoder.autoencoder_shared import load_checkpoint
from autoencoder.train_autoencoder_grf_cracks import (
    _cfg_scalar,
    build_dataset,
    dataset_config_from_model_config,
    load_training_shared_background,
)


def _apply_dataset_config_to_args(args: Namespace, dc: dict) -> list[str]:
    """Mirror inverse-script sync: fill generation flags from VAE checkpoint metadata."""
    applied: list[str] = []

    def _set(attr: str, key: str, conv=None):
        if key not in dc:
            return
        val = _cfg_scalar(dc[key])
        if conv is not None:
            val = conv(val)
        setattr(args, attr, val)
        applied.append(key)

    _set("background_model", "background_model", str)
    _set("kl_rank", "kl_rank", int)
    _set("corr_len_px", "corr_len_px", float)
    _set("sigma", "sigma", float)
    _set("base_conductivity", "base_conductivity", float)
    _set("crack_strength", "crack_strength", float)
    _set("crack_mode", "crack_mode", str)
    _set("crack_model", "crack_model", str)
    _set("n_cracks", "n_cracks", int)
    _set("crack_width_px", "crack_width_px", float)
    _set("crack_segment_len_px", "crack_segment_len_px", float)
    _set("crack_steps_min", "crack_steps_min", int)
    _set("crack_steps_max", "crack_steps_max", int)
    _set("crack_n_vertices_min", "crack_n_vertices_min", int)
    _set("crack_n_vertices_max", "crack_n_vertices_max", int)
    _set("crack_seg_len_min", "crack_seg_len_min", float)
    _set("crack_seg_len_max", "crack_seg_len_max", float)
    _set("crack_branch_prob", "crack_branch_prob", float)
    _set("crack_polyline_angle_std", "crack_polyline_angle_std", float)

    if "grf_abs_clip" in dc:
        gac = _cfg_scalar(dc["grf_abs_clip"])
        if gac is None or (isinstance(gac, float) and np.isnan(gac)):
            args.grf_abs_clip = None
        else:
            args.grf_abs_clip = float(gac)
        applied.append("grf_abs_clip")

    pth = str(dc.get("fixed_background_path", "") or "").strip()
    if pth and not str(getattr(args, "fixed_background_npz", "") or "").strip():
        bg_file = Path(pth)
        if bg_file.is_file():
            args.fixed_background_npz = str(bg_file.resolve())
            applied.append("fixed_background_npz")
        else:
            print(f"Warning: fixed_background_path not found: {bg_file}")

    if dc.get("use_fixed_background"):
        args.fixed_background = bool(_cfg_scalar(dc["use_fixed_background"]))
        applied.append("use_fixed_background")
    if "fixed_background_seed" in dc:
        args.fixed_background_seed = int(_cfg_scalar(dc["fixed_background_seed"]))
        applied.append("fixed_background_seed")
    if "dataset_seed" in dc:
        args.seed = int(_cfg_scalar(dc["dataset_seed"]))
        applied.append("dataset_seed")

    return applied


def _default_generation_args() -> Namespace:
    return Namespace(
        seed=0,
        n_samples=16,
        p=64,
        background_model="kl_eig",
        kl_rank=100,
        corr_len_px=2.0,
        sigma=0.1,
        grf_abs_clip=0.1,
        base_conductivity=0.0,
        crack_strength=1.0,
        crack_mode="replace_high",
        crack_model="polyline",
        n_cracks=1,
        crack_width_px=3.0,
        crack_segment_len_px=30.0,
        crack_steps_min=10,
        crack_steps_max=30,
        crack_n_vertices_min=3,
        crack_n_vertices_max=6,
        crack_seg_len_min=8.0,
        crack_seg_len_max=25.0,
        crack_branch_prob=0.06,
        crack_polyline_angle_std=0.25,
        fixed_background=False,
        fixed_background_seed=None,
        fixed_background_npz="",
    )


def _to_vae_norm(x_raw: np.ndarray, data_min: float, data_max: float) -> np.ndarray:
    span = max(float(data_max) - float(data_min), 1e-8)
    return ((x_raw - float(data_min)) / span).astype(np.float32)


def _to_physical(x_norm: np.ndarray, data_min: float, data_max: float) -> np.ndarray:
    span = float(data_max) - float(data_min)
    return (float(data_min) + span * x_norm).astype(np.float32)


def _encode_batch(model, x_norm_flat: np.ndarray, batch_size: int) -> np.ndarray:
    n = int(x_norm_flat.shape[0])
    out = []
    for start in range(0, n, batch_size):
        xb = jnp.asarray(x_norm_flat[start : start + batch_size], dtype=jnp.float32)
        zb = model.encode(xb)
        out.append(np.asarray(zb, dtype=np.float32))
    return np.concatenate(out, axis=0)


def _decode_batch(model, z: np.ndarray, batch_size: int) -> np.ndarray:
    n = int(z.shape[0])
    out = []
    for start in range(0, n, batch_size):
        zb = jnp.asarray(z[start : start + batch_size], dtype=jnp.float32)
        xb = model.decode(zb)
        out.append(np.asarray(xb, dtype=np.float32))
    return np.concatenate(out, axis=0)


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Load GRF+crack VAE, generate training-style fields, encode/decode them, "
            "sample latent vectors, and save images for MATLAB."
        )
    )
    parser.add_argument(
        "--vae-model-path",
        type=str,
        required=True,
        help="Path to grf_crack VAE checkpoint (.npz or .eqx).",
    )
    parser.add_argument(
        "--out",
        type=str,
        default="grf_crack_vae_samples.mat",
        help="Output .mat path.",
    )
    parser.add_argument(
        "--n-recon",
        type=int,
        default=16,
        help="Number of generated crack images for encode/decode round-trip.",
    )
    parser.add_argument(
        "--n-latent",
        type=int,
        default=16,
        help="Number of images sampled from N(0, z-init-std^2) in latent space.",
    )
    parser.add_argument(
        "--dataset-seed",
        type=int,
        default=32004,
        help=(
            "RNG seed for crack/background generation. Default: use dataset_seed from the "
            "VAE checkpoint (same as training). Set explicitly to override."
        ),
    )
    parser.add_argument(
        "--latent-seed",
        type=int,
        default=358353,
        help="RNG seed for latent-space Gaussian samples.",
    )
    parser.add_argument(
        "--z-init-std",
        type=float,
        default=1.0,
        help="Std of latent samples (mean zero).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Batch size for JAX encode/decode.",
    )
    parser.add_argument(
        "--fixed-background-npz",
        type=str,
        default="",
        help=(
            "Path to *_fixed_background.npz from training (key 'background'). "
            "If omitted, resolved from checkpoint metadata or next to the model file."
        ),
    )
    parser.add_argument(
        "--no-sync-from-checkpoint",
        action="store_true",
        help="Do not read dataset_config from the VAE checkpoint; use CLI defaults only.",
    )
    args = parser.parse_args()

    vae_path = Path(args.vae_model_path)
    if not vae_path.is_file():
        raise FileNotFoundError(f"VAE checkpoint not found: {vae_path.resolve()}")

    ckpt = load_checkpoint(vae_path)
    model = ckpt["model_obj"]
    model_cfg = dict(ckpt.get("model_config", {}))
    p = int(model.p)
    nz = int(model.latent_dim)
    model_type = str(ckpt["model_type"])

    data_min = float(model_cfg.get("data_min", 0.0))
    data_max = float(model_cfg.get("data_max", 1.0))
    if data_max <= data_min:
        data_max = data_min + 1.0
        print(
            "Warning: checkpoint data_max <= data_min; using data_max = data_min + 1."
        )

    gen_args = _default_generation_args()
    gen_args.p = p
    gen_args.n_samples = int(args.n_recon)

    dc: dict = {}
    if not args.no_sync_from_checkpoint:
        dc = dataset_config_from_model_config(model_cfg)
        if dc:
            applied = _apply_dataset_config_to_args(gen_args, dc)
            print(
                "Synced generation flags from checkpoint dataset_config: "
                + ", ".join(applied)
            )
        else:
            print(
                "Note: checkpoint has no dataset_config; using script defaults for generation."
            )

    if args.dataset_seed is not None:
        gen_args.seed = int(args.dataset_seed)
        print(f"Using --dataset-seed override: {gen_args.seed}")

    bg_shared, bg_npz_path, bg_mode = load_training_shared_background(
        gen_args,
        vae_path,
        model_cfg=model_cfg,
        dataset_config=dc,
        cli_npz=str(args.fixed_background_npz or ""),
    )
    if not bg_npz_path:
        print(f"Warning: shared background {bg_mode}")
    print(
        f"Generating {gen_args.n_samples} crack fields | "
        f"background_model={gen_args.background_model} | shared_background={bg_mode} | "
        f"crack={gen_args.crack_model} | crack_seed={gen_args.seed}"
    )
    x_norm_batch, batch_min, batch_max, fixed_bg_np = build_dataset(
        gen_args, shared_background=bg_shared
    )
    x_norm_batch = np.asarray(x_norm_batch, dtype=np.float32)
    batch_min = float(batch_min)
    batch_max = float(batch_max)
    span_batch = max(batch_max - batch_min, 1e-8)

    # Recover physical fields from build_dataset's per-batch normalization.
    x_raw = (x_norm_batch * span_batch + batch_min).astype(np.float32)
    # Re-normalize with global training scales stored in the checkpoint.
    x_vae_norm = _to_vae_norm(x_raw, data_min, data_max)

    print(f"Encoding/decoding {x_vae_norm.shape[0]} images (p={p}, latent_dim={nz})...")
    z_enc = _encode_batch(model, x_vae_norm, int(args.batch_size))
    x_recon_norm = _decode_batch(model, z_enc, int(args.batch_size))
    x_recon_phys = _to_physical(x_recon_norm, data_min, data_max)

    n_latent = int(args.n_latent)
    key = jax.random.PRNGKey(int(args.latent_seed))
    z_sample = (
        float(args.z_init_std)
        * jax.random.normal(key, (n_latent, nz), dtype=jnp.float32)
    )
    z_sample_np = np.asarray(z_sample, dtype=np.float32)
    x_latent_norm = _decode_batch(model, z_sample_np, int(args.batch_size))
    x_latent_phys = _to_physical(x_latent_norm, data_min, data_max)

    def _reshape_img(x_flat: np.ndarray) -> np.ndarray:
        return x_flat.reshape(-1, p, p)

    out_path = Path(args.out)
    payload = {
        "p": np.int32(p),
        "latent_dim": np.int32(nz),
        "model_type": np.asarray(model_type),
        "vae_model_path": np.asarray(str(vae_path.resolve())),
        "data_min": np.float32(data_min),
        "data_max": np.float32(data_max),
        "dataset_seed": np.int32(gen_args.seed),
        "latent_seed": np.int32(args.latent_seed),
        "z_init_std": np.float32(args.z_init_std),
        "n_recon": np.int32(x_raw.shape[0]),
        "n_latent": np.int32(n_latent),
        # Generated like training, then VAE-normalized with checkpoint scales.
        "X_raw": _reshape_img(x_raw),
        "X_vae_norm": _reshape_img(x_vae_norm),
        "Z_encoded": z_enc,
        "X_recon_norm": _reshape_img(x_recon_norm),
        "X_recon_phys": _reshape_img(x_recon_phys),
        # Pure latent samples z ~ N(0, std^2).
        "Z_sample": z_sample_np,
        "X_latent_norm": _reshape_img(x_latent_norm),
        "X_latent_phys": _reshape_img(x_latent_phys),
        # Per-batch min/max from build_dataset (diagnostic only).
        "batch_data_min": np.float32(batch_min),
        "batch_data_max": np.float32(batch_max),
        "use_fixed_background": np.asarray(True),
        "fixed_background_npz": np.asarray(
            str(getattr(gen_args, "fixed_background_npz", "") or "")
        ),
        "background_shared": (
            np.asarray(fixed_bg_np, dtype=np.float32).reshape(p, p)
            if fixed_bg_np is not None
            else np.empty((0, 0), dtype=np.float32)
        ),
    }
    savemat(out_path, payload)
    print(f"Saved {out_path.resolve()}")
    print(
        "Arrays: X_raw, X_vae_norm, X_recon_norm, X_recon_phys (encode/decode); "
        "X_latent_norm, X_latent_phys (latent samples). All images are (N, p, p)."
    )


if __name__ == "__main__":
    main()
