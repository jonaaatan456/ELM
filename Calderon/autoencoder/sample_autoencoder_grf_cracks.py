from pathlib import Path
import argparse
import sys
from types import SimpleNamespace

_SCRIPT_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SCRIPT_DIR.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import jax
import jax.numpy as jnp
import numpy as np
from scipy.io import savemat

from autoencoder.autoencoder_shared import (
    decode_by_model_type,
    encode_by_model_type,
    load_checkpoint,
)
from autoencoder.train_autoencoder_grf_cracks import (
    build_covariance_kl_basis,
    combine_background_and_cracks,
    dataset_config_from_model_config,
    generate_background_sample,
    generate_crack_mask,
    generate_crack_mask_polyline_variable,
    generate_crack_mask_realistic,
    generate_crack_mask_segments,
    load_training_shared_background,
)
try:
    import matplotlib.pyplot as plt
except ImportError:  # pragma: no cover
    plt = None


def _gen_args_from_dataset_config(dc: dict, p: int) -> SimpleNamespace:
    gac = dc.get("grf_abs_clip", None)
    if gac is None or (isinstance(gac, float) and np.isnan(gac)):
        grf_abs_clip = None
    else:
        grf_abs_clip = max(0.0, float(gac))
    fbs = dc.get("fixed_background_seed")
    return SimpleNamespace(
        p=int(p),
        seed=int(dc.get("dataset_seed", 0)),
        background_model=str(dc.get("background_model", "kl_eig")),
        corr_len_px=float(dc.get("corr_len_px", 2.0)),
        sigma=float(dc.get("sigma", 0.1)),
        kl_rank=int(dc.get("kl_rank", 10)),
        grf_abs_clip=grf_abs_clip,
        base_conductivity=float(dc.get("base_conductivity", 0.0)),
        fixed_background_seed=int(fbs) if fbs is not None else None,
        fixed_background=False,
        fixed_background_npz="",
    )


def generate_true_grf_crack_samples(
    *,
    n_samples: int,
    true_seed: int,
    p: int,
    model_config: dict,
    model_path: Path,
    fixed_background_npz: str = "",
) -> np.ndarray:
    """Sample physical GRF+crack fields using the VAE training dataset recipe."""
    dc = dataset_config_from_model_config(model_config)
    if not dc:
        raise ValueError(
            "Checkpoint model_config has no dataset_config; cannot generate true GRF+crack samples."
        )

    background_model = str(dc.get("background_model", "kl_eig"))
    abs_clip = dc.get("grf_abs_clip", None)
    abs_clip_f = None if abs_clip is None else max(0.0, float(abs_clip))
    offset = float(dc.get("conductivity_offset", dc.get("base_conductivity", 0.0)))
    if abs_clip_f is not None and "conductivity_offset" not in dc:
        offset = float(dc.get("base_conductivity", 0.0)) + abs_clip_f

    kl_evals = kl_evecs = None
    if background_model == "kl_eig":
        kl_rank = int(dc.get("kl_rank", 10))
        corr_len_px = float(dc.get("corr_len_px", 2.0))
        kl_evals, kl_evecs = build_covariance_kl_basis(
            p=int(p), corr_len_px=corr_len_px, kl_rank=kl_rank
        )

    use_fixed_bg = bool(dc.get("use_fixed_background", False)) or bool(
        str(dc.get("fixed_background_path", "") or "").strip()
    )
    bg_shared = None
    if use_fixed_bg:
        gen_args = _gen_args_from_dataset_config(dc, p)
        bg_shared, _bg_path, bg_desc = load_training_shared_background(
            gen_args,
            model_path=model_path,
            model_cfg=model_config,
            dataset_config=dc,
            cli_npz=fixed_background_npz,
        )
        print(f"True-sample shared background: {bg_desc}")

    rng = np.random.default_rng(int(true_seed))
    imgs: list[np.ndarray] = []
    for _ in range(int(n_samples)):
        if use_fixed_bg:
            bg = bg_shared
        else:
            bg = generate_background_sample(
                background_model=background_model,
                p=int(p),
                corr_len_px=float(dc.get("corr_len_px", 2.0)),
                sigma=float(dc.get("sigma", 0.1)),
                kl_rank=int(dc.get("kl_rank", 10)),
                abs_clip=abs_clip_f,
                rng=rng,
                conductivity_offset=offset,
                kl_evals=kl_evals,
                kl_evecs=kl_evecs,
            )
        crack_model = str(dc.get("crack_model", "polyline"))
        if crack_model == "realistic":
            crack = generate_crack_mask_realistic(
                p=int(p),
                n_cracks=int(dc.get("n_cracks", 1)),
                crack_width_px=float(dc.get("crack_width_px", 3.0)),
                segment_len_px=float(dc.get("crack_segment_len_px", 30.0)),
                n_steps_range=(
                    int(dc.get("crack_steps_min", 10)),
                    int(dc.get("crack_steps_max", 30)),
                ),
                rng=rng,
                branch_prob=float(dc.get("crack_branch_prob", 0.06)),
            )
        elif crack_model == "segments":
            crack = generate_crack_mask_segments(
                p=int(p),
                n_cracks=int(dc.get("n_cracks", 1)),
                crack_width_px=float(dc.get("crack_width_px", 3.0)),
                n_vertices_range=(
                    int(dc.get("crack_n_vertices_min", 3)),
                    int(dc.get("crack_n_vertices_max", 6)),
                ),
                rng=rng,
                segment_len_range=(
                    float(dc.get("crack_seg_len_min", 8.0)),
                    float(dc.get("crack_seg_len_max", 25.0)),
                ),
            )
        elif crack_model == "polyline_variable":
            crack = generate_crack_mask_polyline_variable(
                p=int(p),
                n_cracks=int(dc.get("n_cracks", 1)),
                crack_width_px=float(dc.get("crack_width_px", 3.0)),
                segment_len_range=(
                    float(dc.get("crack_seg_len_min", 8.0)),
                    float(dc.get("crack_seg_len_max", 25.0)),
                ),
                n_steps_range=(
                    int(dc.get("crack_steps_min", 10)),
                    int(dc.get("crack_steps_max", 30)),
                ),
                rng=rng,
                angle_std=float(dc.get("crack_polyline_angle_std", 0.25)),
            )
        else:
            crack = generate_crack_mask(
                p=int(p),
                n_cracks=int(dc.get("n_cracks", 1)),
                crack_width_px=float(dc.get("crack_width_px", 3.0)),
                segment_len_px=float(dc.get("crack_segment_len_px", 30.0)),
                n_steps_range=(
                    int(dc.get("crack_steps_min", 10)),
                    int(dc.get("crack_steps_max", 30)),
                ),
                rng=rng,
                angle_std=float(dc.get("crack_polyline_angle_std", 0.25)),
            )
        field = combine_background_and_cracks(
            background=bg,
            crack_mask=crack,
            crack_strength=float(dc.get("crack_strength", 1.0)),
            crack_mode=str(dc.get("crack_mode", "replace_high")),
        )
        imgs.append(np.asarray(field, dtype=np.float32).reshape(int(p), int(p)))
    return np.stack(imgs, axis=0)


def encode_decode_true_images(
    params,
    model_type: str,
    x_true_norm: np.ndarray,
    *,
    p: int,
    model_config: dict,
    batch_size: int = 64,
) -> tuple[np.ndarray, np.ndarray]:
    """Encode normalized true images to z, decode back to reconstructed images."""
    x_flat = np.asarray(x_true_norm, dtype=np.float32).reshape(x_true_norm.shape[0], -1)
    n = int(x_flat.shape[0])
    batch_size = max(1, int(batch_size))
    z_parts: list[np.ndarray] = []
    recon_parts: list[np.ndarray] = []
    for s in range(0, n, batch_size):
        e = min(s + batch_size, n)
        xb = jnp.asarray(x_flat[s:e], dtype=jnp.float32)
        zb = encode_by_model_type(
            params, model_type, xb, p, model_config=model_config
        )
        xb_recon = decode_by_model_type(
            params, model_type, zb, p=p, model_config=model_config
        )
        z_parts.append(np.asarray(zb, dtype=np.float32))
        recon_parts.append(np.asarray(xb_recon, dtype=np.float32))
    z_true = np.concatenate(z_parts, axis=0)
    x_recon_norm = np.concatenate(recon_parts, axis=0).reshape(n, int(p), int(p))
    return z_true, x_recon_norm


def main():
    parser = argparse.ArgumentParser(
        description="Sample new GRF+crack conductivity images from a trained VAE decoder."
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=Path("grf_crack_vae_model.npz"),
        help="Path to trained model checkpoint (.npz or .eqx).",
    )
    parser.add_argument(
        "--dataset-path",
        type=Path,
        default=None,
        help="Optional dataset path used only to recover p if not in checkpoint.",
    )
    parser.add_argument("--n-samples", type=int, default=56)
    parser.add_argument("--seed", type=int, default=112243)
    parser.add_argument(
        "--true-seed",
        type=int,
        default=None,
        help="RNG seed for ground-truth GRF+crack samples (default: --seed + 1000003).",
    )
    parser.add_argument(
        "--fixed-background-npz",
        type=str,
        default="",
        help="Optional path to *_fixed_background.npz (overrides checkpoint metadata).",
    )
    parser.add_argument("--output-prefix", type=str, default="grf_crack_vae_generated")
    parser.add_argument(
        "--encode-batch-size",
        type=int,
        default=64,
        help="Batch size for encode→decode of true images.",
    )
    parser.add_argument(
        "--no-plot",
        action="store_true",
        help="Skip matplotlib preview (samples are still saved).",
    )
    args = parser.parse_args()

    n_samples = int(args.n_samples)
    seed = int(args.seed)
    true_seed = int(args.true_seed) if args.true_seed is not None else seed + 1_000_003
    bundle = load_checkpoint(model_path=args.model_path, dataset_path=args.dataset_path)
    p = int(bundle["p"])
    latent_dim = int(bundle["latent_dim"])
    print(f"Latent dimension: {latent_dim}")
    model_type = str(bundle["model_type"])
    params = bundle["params"]
    model_config = dict(bundle.get("model_config", {}))

    key = jax.random.PRNGKey(seed)
    z = 1.0 * jax.random.normal(key, (n_samples, latent_dim))
    x_gen = decode_by_model_type(params, model_type, z, p=p, model_config=model_config)
    x_gen_norm = np.asarray(x_gen, dtype=np.float32).reshape((n_samples, p, p))

    data_min = float(model_config.get("data_min", 0.0))
    data_max = float(model_config.get("data_max", 1.0))
    x_gen_phys = data_min + (data_max - data_min) * x_gen_norm
    x_true_phys = generate_true_grf_crack_samples(
        n_samples=n_samples,
        true_seed=true_seed,
        p=p,
        model_config=model_config,
        model_path=Path(args.model_path),
        fixed_background_npz=str(args.fixed_background_npz or ""),
    )
    span = max(data_max - data_min, 1e-8)
    x_true_norm = np.clip((x_true_phys - data_min) / span, 0.0, 1.0).astype(np.float32)

    z_true, x_true_recon_norm = encode_decode_true_images(
        params,
        model_type,
        x_true_norm,
        p=p,
        model_config=model_config,
        batch_size=int(args.encode_batch_size),
    )
    x_true_recon_phys = data_min + (data_max - data_min) * x_true_recon_norm

    print(
        f"Generated {n_samples} decoder samples (seed={seed}) and "
        f"true GRF+crack samples (seed={true_seed}); "
        f"encoded and reconstructed true images (encode→decode)"
    )

    out_prefix = Path(args.output_prefix)
    out_npz = out_prefix.with_suffix(".npz")
    out_mat = out_prefix.with_suffix(".mat")
    z_np = np.asarray(z, dtype=np.float32)
    np.savez_compressed(
        out_npz,
        Z=z_np,
        X_generated=x_gen_phys,
        X_generated_norm=x_gen_norm,
        X_true=x_true_phys,
        X_true_norm=x_true_norm,
        Z_true=z_true,
        X_true_reconstructed=x_true_recon_phys,
        X_true_reconstructed_norm=x_true_recon_norm,
        p=np.asarray(p, dtype=np.int32),
        latent_dim=np.asarray(latent_dim, dtype=np.int32),
        model_type=np.asarray(model_type),
        seed=np.asarray(seed, dtype=np.int32),
        true_seed=np.asarray(true_seed, dtype=np.int32),
        n_samples=np.asarray(n_samples, dtype=np.int32),
        data_min=np.asarray(data_min, dtype=np.float32),
        data_max=np.asarray(data_max, dtype=np.float32),
    )
    print(f"Saved generated samples: {out_npz.resolve()}")

    savemat(
        str(out_mat),
        {
            "X_generated": x_gen_phys.astype(np.float64),
            "X_generated_norm": x_gen_norm.astype(np.float64),
            "X_true": x_true_phys.astype(np.float64),
            "X_true_norm": x_true_norm.astype(np.float64),
            "Z_true": z_true.astype(np.float64),
            "X_true_reconstructed": x_true_recon_phys.astype(np.float64),
            "X_true_reconstructed_norm": x_true_recon_norm.astype(np.float64),
            "X_flat": x_gen_phys.reshape(n_samples, -1).astype(np.float64),
            "X_true_flat": x_true_phys.reshape(n_samples, -1).astype(np.float64),
            "X_true_reconstructed_flat": x_true_recon_phys.reshape(n_samples, -1).astype(
                np.float64
            ),
            "Z": z_np.astype(np.float64),
            "p": np.asarray(p, dtype=np.int32),
            "latent_dim": np.asarray(latent_dim, dtype=np.int32),
            "seed": np.asarray(seed, dtype=np.int32),
            "true_seed": np.asarray(true_seed, dtype=np.int32),
            "n_samples": np.asarray(n_samples, dtype=np.int32),
            "data_min": np.asarray(data_min, dtype=np.float64),
            "data_max": np.asarray(data_max, dtype=np.float64),
        },
    )
    print(f"Saved MATLAB file: {out_mat.resolve()}")

    if args.no_plot or plt is None:
        if plt is None and not args.no_plot:
            print("Matplotlib is not installed; skipping preview.")
        return

    n = x_gen_phys.shape[0]
    cols = int(np.ceil(np.sqrt(n)))
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(2 * cols, 2 * rows))
    axes = np.atleast_1d(axes).reshape(rows, cols)

    vmin = float(np.min(x_gen_phys))
    vmax = float(np.max(x_gen_phys))
    for i in range(rows * cols):
        ax = axes[i // cols, i % cols]
        if i < n:
            ax.imshow(x_gen_phys[i], cmap="viridis", vmin=vmin, vmax=vmax)
        ax.axis("off")
    fig.suptitle("Generated GRF+crack conductivity samples (physical scale)")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
