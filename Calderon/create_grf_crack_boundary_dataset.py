"""
Build a supervised dataset for GRF+crack VAE latent → boundary FEM surrogate training.

For each sample j:
  1. Generate physical conductivity on the P×P grid (shared training background + random crack),
     **or** (with --fem-on-decoded and --latent-prior-frac > 0) sample z ~ N(0,I), decode to σ.
  2. Encode with the GRF-crack VAE → z_latent (global data_min/data_max), unless z was sampled.
  3. Build FEM conductivity: either raw a (--fem-on-raw) or decode(z) + optional post-scale
     (--fem-on-decoded, matches latent inverse).
  4. Solve Calderon FEM and store boundary values U|_{∂Ω}.

Saved arrays (compatible with train_network_boundary_grf_cracks.py):
  - a            : (J, Na)   generated physical conductivity
  - z_latent     : (J, Nz)   VAE latent codes
  - a_decoded    : (J, Na)   decode(z) in physical units (when --fem-on-decoded)
  - a_fem        : (J, Na)   conductivity passed to FEM
  - U_cells      : (L, J, Nbnd)
  - background_shared : (P, P) when fixed-background mode is used

Requires a trained GRF-crack VAE checkpoint. Full dataset build also needs Matrices.npz
from assemble_matrices.py. Use ``--preview 5`` to inspect samples before a long FEM run.
"""
from __future__ import annotations

import argparse
import sys
import time
from argparse import Namespace
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

_CALDERON = Path(__file__).resolve().parent
if str(_CALDERON) not in sys.path:
    sys.path.insert(0, str(_CALDERON))

from autoencoder.autoencoder_shared import load_checkpoint
from autoencoder.train_autoencoder_grf_cracks import (
    _cfg_scalar,
    build_dataset,
    dataset_config_from_model_config,
    load_training_shared_background,
    maybe_sync_target_dataset_from_vae,
)
from create_ellipse_param_boundary_dataset import solve_boundary_batched
from inverse_reconstruction_grf_cracks_fem_latent import soft_scale_above_threshold

try:
    import matplotlib.pyplot as plt
except ImportError:  # pragma: no cover
    plt = None


def _apply_dataset_config_to_args(args: Namespace, dc: dict) -> list[str]:
    applied: list[str] = []
    key_map = {
        "dataset_seed": "seed",
        "p": "p",
        "background_model": "background_model",
        "kl_rank": "kl_rank",
        "corr_len_px": "corr_len_px",
        "sigma": "sigma",
        "grf_abs_clip": "grf_abs_clip",
        "base_conductivity": "base_conductivity",
        "crack_strength": "crack_strength",
        "crack_mode": "crack_mode",
        "crack_model": "crack_model",
        "n_cracks": "n_cracks",
        "crack_width_px": "crack_width_px",
        "crack_segment_len_px": "crack_segment_len_px",
        "crack_steps_min": "crack_steps_min",
        "crack_steps_max": "crack_steps_max",
        "crack_n_vertices_min": "crack_n_vertices_min",
        "crack_n_vertices_max": "crack_n_vertices_max",
        "crack_seg_len_min": "crack_seg_len_min",
        "crack_seg_len_max": "crack_seg_len_max",
        "crack_branch_prob": "crack_branch_prob",
        "crack_polyline_angle_std": "crack_polyline_angle_std",
        "fixed_background_seed": "fixed_background_seed",
    }
    for dc_key, attr in key_map.items():
        if dc_key in dc:
            setattr(args, attr, _cfg_scalar(dc[dc_key]))
            applied.append(attr)
    if "use_fixed_background" in dc:
        args.fixed_background = bool(_cfg_scalar(dc["use_fixed_background"]))
        applied.append("use_fixed_background")
    return applied


def _default_generation_args() -> Namespace:
    return Namespace(
        seed=0,
        n_samples=5000,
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
        fixed_background=True,
        fixed_background_seed=None,
        fixed_background_npz="",
    )


def physical_from_build_dataset(
    x_norm: np.ndarray,
    batch_min: float,
    batch_max: float,
) -> np.ndarray:
    """Invert per-dataset min–max from ``build_dataset`` back to physical conductivity."""
    span = max(float(batch_max) - float(batch_min), 1e-8)
    return (np.asarray(x_norm, dtype=np.float32) * span + float(batch_min)).astype(np.float32)


def encode_physical_to_latent(
    model_obj,
    a_phys: np.ndarray,
    *,
    data_min: float,
    data_max: float,
    batch_size: int,
    progress: bool = False,
) -> np.ndarray:
    """Encode physical fields with the VAE using checkpoint global scales."""
    model_param_dtype = jax.tree_util.tree_leaves(model_obj.params)[0].dtype
    inv_scale = max(float(data_max) - float(data_min), 1e-8)
    n = int(a_phys.shape[0])
    batch_size = max(1, int(batch_size))
    z_parts: list[np.ndarray] = []
    for s in range(0, n, batch_size):
        e = min(s + batch_size, n)
        a_norm = ((a_phys[s:e] - data_min) / inv_scale).astype(np.float32)
        xb = jnp.asarray(a_norm, dtype=model_param_dtype)
        z_parts.append(np.asarray(model_obj.encode(xb), dtype=np.float32))
        if progress:
            print(
                f"  VAE encode (latent pairs): {e}/{n} samples completed",
                flush=True,
            )
    return np.concatenate(z_parts, axis=0)


def decode_latent_to_physical(
    model_obj,
    z_latent: np.ndarray,
    *,
    data_min: float,
    data_max: float,
    batch_size: int,
    progress: bool = False,
) -> np.ndarray:
    """Decode latent codes to physical conductivity (inverse of encode scaling)."""
    model_param_dtype = jax.tree_util.tree_leaves(model_obj.params)[0].dtype
    inv_scale = max(float(data_max) - float(data_min), 1e-8)
    n = int(z_latent.shape[0])
    batch_size = max(1, int(batch_size))
    a_parts: list[np.ndarray] = []
    for s in range(0, n, batch_size):
        e = min(s + batch_size, n)
        zb = jnp.asarray(z_latent[s:e], dtype=model_param_dtype)
        a_norm = model_obj.decode(zb)
        a_phys = float(data_min) + inv_scale * np.asarray(a_norm, dtype=np.float32)
        a_parts.append(a_phys.astype(np.float32))
        if progress:
            print(
                f"  VAE decode: {e}/{n} samples completed",
                flush=True,
            )
    return np.concatenate(a_parts, axis=0)


def assign_latent_prior_indices(
    j_count: int,
    latent_prior_frac: float,
    *,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Randomly assign indices to latent-prior vs GRF+crack branches."""
    n_prior = int(round(j_count * float(latent_prior_frac)))
    n_prior = min(max(n_prior, 0), j_count)
    rng = np.random.default_rng(int(seed))
    if n_prior == 0:
        return np.array([], dtype=np.int64), np.arange(j_count, dtype=np.int64)
    if n_prior == j_count:
        return np.arange(j_count, dtype=np.int64), np.array([], dtype=np.int64)
    prior_idx = np.sort(rng.choice(j_count, size=n_prior, replace=False).astype(np.int64))
    is_prior = np.zeros(j_count, dtype=bool)
    is_prior[prior_idx] = True
    grf_idx = np.where(~is_prior)[0].astype(np.int64)
    return prior_idx, grf_idx


def apply_post_scale_batch(
    a_phys: np.ndarray,
    *,
    p: int,
    dtype,
    threshold: float,
    factor: float,
    sharpness: float,
    progress: bool = False,
) -> np.ndarray:
    """Apply soft post-scaling to a batch of flattened P×P conductivities."""
    j_count = int(a_phys.shape[0])
    na = int(a_phys.shape[1])
    if na != p * p:
        raise ValueError(f"Expected Na={p * p}, got {na}.")

    @jax.jit
    def _scale_one(a_vec):
        return soft_scale_above_threshold(
            jnp.asarray(a_vec, dtype=dtype).reshape(-1),
            threshold=float(threshold),
            scale=float(factor),
            sharpness=float(sharpness),
        )

    out = np.zeros((j_count, na), dtype=np.float64 if dtype == jnp.float64 else np.float32)
    log_every = max(1, j_count // 20) if progress else 0
    for j in range(j_count):
        out[j] = np.asarray(_scale_one(a_phys[j]), dtype=out.dtype)
        if log_every and ((j + 1) % log_every == 0 or j + 1 == j_count):
            print(f"  Post-scale: {j + 1}/{j_count} samples", flush=True)
    return out


def plot_grf_crack_samples_preview(
    a_phys: np.ndarray,
    p: int,
    n_show: int,
    *,
    background_shared: np.ndarray | None = None,
    crack_model: str = "",
    seed: int = 0,
    save_path: str | Path | None = None,
) -> None:
    """Plot physical conductivity samples (shared background + varying cracks)."""
    if plt is None:
        raise ImportError(
            "matplotlib is required for --preview. Install with: pip install matplotlib"
        )

    n = min(int(n_show), int(a_phys.shape[0]))
    if n <= 0:
        return

    show_bg = background_shared is not None
    n_panels = n + (1 if show_bg else 0)
    cols = min(5, n_panels)
    rows = int(np.ceil(n_panels / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(2.5 * cols, 2.4 * rows), constrained_layout=True)
    axes = np.atleast_2d(axes)

    panels: list[tuple[np.ndarray, str]] = []
    if show_bg:
        panels.append(
            (np.asarray(background_shared, dtype=np.float32).reshape(p, p), "Shared background")
        )
    for i in range(n):
        panels.append((a_phys[i].reshape(p, p), f"Crack sample {i + 1}"))

    vmin = min(float(np.min(img)) for img, _ in panels)
    vmax = max(float(np.max(img)) for img, _ in panels)
    if vmax <= vmin:
        vmax = vmin + 1e-6

    im = None
    for idx, (img, title) in enumerate(panels):
        ax = axes[idx // cols, idx % cols]
        im = ax.imshow(img, cmap="viridis", vmin=vmin, vmax=vmax)
        ax.set_title(title)
        ax.axis("off")
    for idx in range(len(panels), rows * cols):
        axes[idx // cols, idx % cols].axis("off")

    if im is not None:
        fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.88, label="Conductivity (physical)")
    subtitle = f"P={p}, seed={seed}"
    if crack_model:
        subtitle += f", crack_model={crack_model}"
    fig.suptitle(f"GRF+crack dataset preview ({n} samples)\n{subtitle}", fontsize=11)

    if save_path:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=150, bbox_inches="tight")
        print(f"Saved preview figure: {out.resolve()}")
    plt.show()


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Generate GRF+crack conductivity samples on the VAE training background, "
            "solve FEM on the boundary, and save (a, U_cells[, z_latent])."
        )
    )
    parser.add_argument("--j-count", type=int, default=5000, help="Number of crack samples J.")
    parser.add_argument("--seed", type=int, default=3425, help="RNG seed for crack masks (dataset_seed).")
    parser.add_argument("--use-double-precision", action="store_true")
    parser.add_argument("--matrices-path", type=str, default="Matrices.npz")
    parser.add_argument("--out", type=str, default="Dataset_grf_crack_boundary.npz")
    parser.add_argument(
        "--vae-model-path",
        type=str,
        required=True,
        help="Trained GRF-crack VAE checkpoint (.npz or .eqx).",
    )
    parser.add_argument(
        "--fixed-background-npz",
        type=str,
        default="",
        help="Override path to *_fixed_background.npz (else resolved from VAE checkpoint).",
    )
    parser.add_argument(
        "--no-sync-from-vae",
        action="store_true",
        help="Do not copy dataset_config from the VAE checkpoint.",
    )
    parser.add_argument(
        "--p",
        type=int,
        default=0,
        help="Grid size (0 = use VAE checkpoint p). Must match Matrices.npz.",
    )
    parser.add_argument(
        "--fem-chunk-size",
        type=int,
        default=256,
        help="FEM batch size along J.",
    )
    parser.add_argument(
        "--encode-batch-size",
        type=int,
        default=512,
        help="Batch size for VAE encoding when --encode-z.",
    )
    parser.add_argument(
        "--no-encode-z",
        action="store_true",
        help="Skip z_latent in the dataset; train script can encode from 'a' later.",
    )
    parser.add_argument( ### Need to use this flag!!!
        "--fem-on-decoded",
        action="store_true",
        help=(
            "FEM on decode(z_latent) with optional --post-scale (aligned with latent inverse). "
            "Pipeline: generate a → encode z → decode → post-scale → FEM. Implies z_latent is saved."
        ),
    )
    parser.add_argument(
        "--latent-prior-frac",
        type=float,
        default=0.0,
        help=(
            "With --fem-on-decoded only: fraction of J with z ~ N(0,I), decode(z), FEM "
            "(random indices; array 'a' stores decode(z) for those samples). Remainder use "
            "GRF+crack → encode → decode → FEM."
        ),
    )
    parser.add_argument(
        "--latent-prior-seed",
        type=int,
        default=None,
        help="RNG seed for latent-prior index shuffle and z sampling (default: --seed + 9176).",
    )
    parser.add_argument(
        "--fem-on-raw",
        action="store_true",
        help=(
            "FEM on generated physical images a (default if neither fem flag is set). "
            "With --post-scale, scales a before FEM, not decode(z)."
        ),
    )
    parser.add_argument(
        "--post-scale",
        action="store_true",
        help="Apply soft post-scaling before FEM (on decode(z) if --fem-on-decoded, else on raw a).",
    )
    parser.add_argument("--post-scale-threshold", type=float, default=0.8)
    parser.add_argument("--post-scale-factor", type=float, default=10.0)
    parser.add_argument("--post-scale-sharpness", type=float, default=50.0)
    parser.add_argument(
        "--no-save-images",
        action="store_true",
        help="Omit conductivity 'a' from output (not recommended).",
    )
    parser.add_argument(
        "--preview",
        type=int,
        default=0,
        metavar="N",
        help=(
            "Plot N generated crack/conductivity fields and exit (no FEM, no dataset file). "
            "Use this to verify generation before a large --j-count run."
        ),
    )
    parser.add_argument(
        "--preview-save",
        type=str,
        default="",
        help="Optional path to save the preview figure (e.g. grf_crack_preview.png).",
    )
    parser.add_argument(
        "--no-progress",
        action="store_true",
        help="Disable per-chunk FEM / encode progress prints.",
    )
    parser.add_argument(
        "--no-save",
        action="store_true",
        help=(
            "Do not write the output .npz (useful for timing runs without "
            "overwriting an existing dataset)."
        ),
    )
    args = parser.parse_args()
    show_progress = not bool(args.no_progress)
    no_save = bool(args.no_save)
    preview_n = max(0, int(args.preview))
    fem_on_decoded = bool(args.fem_on_decoded)
    fem_on_raw = bool(args.fem_on_raw)
    if fem_on_decoded and fem_on_raw:
        raise ValueError("Use only one of --fem-on-decoded or --fem-on-raw.")
    if not fem_on_decoded and not fem_on_raw:
        fem_on_raw = True
    encode_z = fem_on_decoded or (not bool(args.no_encode_z))
    if fem_on_decoded and bool(args.no_encode_z):
        raise ValueError("--fem-on-decoded requires latent codes; omit --no-encode-z.")
    latent_prior_frac = float(args.latent_prior_frac)
    if latent_prior_frac < 0.0 or latent_prior_frac > 1.0:
        raise ValueError("--latent-prior-frac must be in [0, 1].")
    if latent_prior_frac > 0.0 and not fem_on_decoded:
        raise ValueError("--latent-prior-frac requires --fem-on-decoded.")

    use_double_precision = bool(args.use_double_precision)
    jax.config.update("jax_enable_x64", use_double_precision)
    dtype = jnp.float64 if use_double_precision else jnp.float32
    dtype_np = np.float64 if use_double_precision else np.float32
    print(
        f"Double precision: {'ON (float64)' if use_double_precision else 'OFF (float32)'}"
    )
    if no_save:
        print("Saving disabled (--no-save): no dataset file will be written.")

    vae_path = Path(args.vae_model_path)
    if not vae_path.is_file():
        raise FileNotFoundError(f"VAE checkpoint not found: {vae_path.resolve()}")

    ckpt = load_checkpoint(vae_path)
    model_obj = ckpt["model_obj"]
    model_cfg = dict(ckpt.get("model_config", {}))
    nz = int(model_obj.latent_dim)
    p_vae = int(model_obj.p)
    data_min = float(model_cfg.get("data_min", 0.0))
    data_max = float(model_cfg.get("data_max", 1.0))
    if data_max <= data_min:
        data_max = data_min + 1.0
        print("Warning: checkpoint data_max <= data_min; using data_max = data_min + 1.")

    gen_args = _default_generation_args()
    j_total = preview_n if preview_n > 0 else int(args.j_count)
    n_prior = int(round(j_total * latent_prior_frac)) if fem_on_decoded else 0
    n_prior = min(max(n_prior, 0), j_total)
    n_grf = j_total - n_prior
    prior_seed = (
        int(args.latent_prior_seed)
        if args.latent_prior_seed is not None
        else int(args.seed) + 9176
    )
    gen_args.n_samples = j_total if preview_n > 0 else n_grf
    gen_args.seed = int(args.seed)
    gen_args.p = int(args.p) if int(args.p) > 0 else p_vae

    dc: dict = {}
    if not args.no_sync_from_vae:
        dc = dataset_config_from_model_config(model_cfg)
        if dc:
            applied = _apply_dataset_config_to_args(gen_args, dc)
            print(
                "Synced generation flags from VAE dataset_config: "
                + ", ".join(applied)
            )
        else:
            print("Note: checkpoint has no dataset_config; using script defaults.")
        maybe_sync_target_dataset_from_vae(gen_args, model_cfg)

    if int(gen_args.p) != p_vae:
        raise ValueError(
            f"Grid p={int(gen_args.p)} does not match VAE p={p_vae}. "
            "Omit --p or align Matrices.npz with the VAE."
        )

    bg_shared, bg_path, bg_desc = load_training_shared_background(
        gen_args,
        vae_path,
        model_cfg=model_cfg,
        dataset_config=dc,
        cli_npz=str(args.fixed_background_npz or ""),
    )
    print(f"Shared background: {bg_desc}")

    n_stages = 4 if fem_on_decoded else (3 if encode_z else 2)
    fem_source = "decoded" if fem_on_decoded else "raw"
    print(
        f"FEM conductivity source: {fem_source} "
        f"({'decode(z)' + (' + post-scale' if args.post_scale else '') if fem_on_decoded else 'generated a'})",
        flush=True,
    )
    if fem_on_decoded and n_prior > 0:
        print(
            f"Mixed dataset: {n_grf} GRF+crack + {n_prior} latent-prior z~N(0,I) "
            f"(frac={latent_prior_frac:.3g}, prior_seed={prior_seed})",
            flush=True,
        )

    # Generation clock: GRF build + encode/decode/post-scale + FEM.
    # Excludes VAE/background/matrix loads, preview plotting, and npz save.
    gen_elapsed_s = 0.0
    t_gen_clock = time.perf_counter()

    batch_min = float(data_min)
    batch_max = float(data_max)
    a_grf: np.ndarray | None = None
    if n_grf > 0 or preview_n > 0:
        t_gen = time.perf_counter()
        print(
            f"[1/{n_stages}] Generating {gen_args.n_samples} GRF+crack conductivity fields "
            f"(P={gen_args.p})...",
            flush=True,
        )
        x_norm, batch_min, batch_max, fixed_bg_out = build_dataset(
            gen_args, shared_background=bg_shared
        )
        a_grf = physical_from_build_dataset(x_norm, float(batch_min), float(batch_max))
        print(
            f"[1/{n_stages}] Done: {a_grf.shape[0]} GRF+crack images in "
            f"{time.perf_counter() - t_gen:.1f}s.",
            flush=True,
        )
    else:
        fixed_bg_out = (
            np.asarray(bg_shared, dtype=np.float32).reshape(int(gen_args.p), int(gen_args.p))
            if bg_shared is not None
            else None
        )

    a_phys = a_grf if preview_n > 0 or n_grf == j_total else None
    j_count = j_total
    p = int(gen_args.p)
    na = p * p
    if a_phys is not None and int(a_phys.shape[1]) != na:
        raise ValueError(f"Expected Na={p * p}, got {int(a_phys.shape[1])}.")
    if a_grf is not None and int(a_grf.shape[1]) != na:
        raise ValueError(f"Expected Na={p * p}, got {int(a_grf.shape[1])}.")

    if preview_n > 0:
        assert a_phys is not None
        gen_elapsed_s += time.perf_counter() - t_gen_clock
        print(
            f"Total generation time (preview fields only, excl. load/plot/save): "
            f"{gen_elapsed_s:.3f} s ({gen_elapsed_s / 60.0:.3f} min)",
            flush=True,
        )
        print(f"Preview mode: plotting {min(preview_n, j_count)} sample(s) (no FEM).")
        plot_grf_crack_samples_preview(
            a_phys,
            p,
            preview_n,
            background_shared=fixed_bg_out,
            crack_model=str(gen_args.crack_model),
            seed=int(gen_args.seed),
            save_path=str(args.preview_save).strip() or None,
        )
        return

    use_post_scale = bool(args.post_scale)
    if use_post_scale:
        print(
            f"Post-scaling before FEM: threshold={args.post_scale_threshold}, "
            f"factor={args.post_scale_factor}, sharpness={args.post_scale_sharpness}",
            flush=True,
        )

    z_latent_np: np.ndarray | None = None
    a_decoded_np: np.ndarray | None = None
    a_stored_np: np.ndarray | None = None
    sample_source_np: np.ndarray | None = None
    encode_batch = max(1, int(args.encode_batch_size))
    stage_idx = 1

    def _stage_label() -> str:
        nonlocal stage_idx
        stage_idx += 1
        return f"[{stage_idx}/{n_stages}]"

    if fem_on_decoded and encode_z:
        prior_idx, grf_idx = assign_latent_prior_indices(
            j_count, latent_prior_frac, seed=prior_seed
        )
        z_latent_np = np.zeros((j_count, nz), dtype=np.float32)
        a_stored_np = np.zeros((j_count, na), dtype=np.float32)
        sample_source_np = np.zeros(j_count, dtype=np.int8)

        if n_grf > 0:
            assert a_grf is not None
            print(
                f"{_stage_label()} VAE encode (GRF+crack): {n_grf} samples, Nz={nz}, "
                f"data_min={data_min:.4g}, data_max={data_max:.4g}, batch={encode_batch}",
                flush=True,
            )
            t_enc = time.perf_counter()
            z_grf = encode_physical_to_latent(
                model_obj,
                a_grf.astype(np.float32),
                data_min=data_min,
                data_max=data_max,
                batch_size=encode_batch,
                progress=show_progress,
            )
            z_latent_np[grf_idx] = z_grf
            a_stored_np[grf_idx] = a_grf.astype(np.float32)
            sample_source_np[grf_idx] = 0
            print(
                f"  Done: {n_grf}/{n_grf} encoded GRF+crack fields in "
                f"{time.perf_counter() - t_enc:.1f}s.",
                flush=True,
            )

        if n_prior > 0:
            print(
                f"{_stage_label()} Latent prior z ~ N(0,I): {n_prior} samples, Nz={nz}...",
                flush=True,
            )
            t_prior = time.perf_counter()
            rng_prior = np.random.default_rng(prior_seed)
            z_prior = rng_prior.standard_normal((n_prior, nz)).astype(np.float32)
            a_prior_dec = decode_latent_to_physical(
                model_obj,
                z_prior,
                data_min=data_min,
                data_max=data_max,
                batch_size=encode_batch,
                progress=show_progress,
            )
            z_latent_np[prior_idx] = z_prior
            a_stored_np[prior_idx] = a_prior_dec
            sample_source_np[prior_idx] = 1
            print(
                f"  Done: {n_prior}/{n_prior} prior latents decoded in "
                f"{time.perf_counter() - t_prior:.1f}s.",
                flush=True,
            )

        print(
            f"{_stage_label()} VAE decode(z) → physical conductivity for all J={j_count} "
            f"(batch={encode_batch})...",
            flush=True,
        )
        t_dec = time.perf_counter()
        a_decoded_np = decode_latent_to_physical(
            model_obj,
            z_latent_np,
            data_min=data_min,
            data_max=data_max,
            batch_size=encode_batch,
            progress=show_progress,
        )
        print(
            f"  Done: decoded {j_count} fields in {time.perf_counter() - t_dec:.1f}s.",
            flush=True,
        )
        a_for_fem = a_decoded_np
        if use_post_scale:
            a_for_fem = apply_post_scale_batch(
                a_decoded_np,
                p=p,
                dtype=dtype,
                threshold=float(args.post_scale_threshold),
                factor=float(args.post_scale_factor),
                sharpness=float(args.post_scale_sharpness),
                progress=show_progress,
            )
        a_phys = a_stored_np
    elif fem_on_decoded:
        raise RuntimeError("fem_on_decoded requires z_latent encoding.")
    else:
        assert a_grf is not None or n_grf == j_count
        if a_grf is None:
            raise RuntimeError("Internal error: missing GRF+crack fields for fem-on-raw.")
        a_phys = a_grf
        a_for_fem = a_phys.astype(dtype_np, copy=False)
        if use_post_scale:
            a_for_fem = apply_post_scale_batch(
                a_phys.astype(dtype_np, copy=False),
                p=p,
                dtype=dtype,
                threshold=float(args.post_scale_threshold),
                factor=float(args.post_scale_factor),
                sharpness=float(args.post_scale_sharpness),
                progress=show_progress,
            )

    # Pause generation clock while loading FEM matrices from disk.
    gen_elapsed_s += time.perf_counter() - t_gen_clock

    matrices_path = Path(args.matrices_path)
    if not matrices_path.is_file():
        raise FileNotFoundError(
            f"{matrices_path} not found. Run assemble_matrices.py first."
        )

    print(f"Loading FEM matrices: {matrices_path.resolve()}")
    mat = np.load(matrices_path, allow_pickle=False)
    b_mat = jnp.asarray(mat["b_mat"], dtype=dtype)
    m_vec = jnp.asarray(mat["m_vec"], dtype=dtype)
    boundary_edges = np.asarray(mat["boundary_edges"])
    elements = jnp.asarray(mat["elements"], dtype=jnp.int32)
    na_mat = int(mat["na"])
    if na_mat != na:
        raise ValueError(f"Matrices na={na_mat} != dataset Na={na}.")
    has_dense = bool(np.asarray(mat["has_dense_a_cells"])) if "has_dense_a_cells" in mat else False
    use_compact = all(k in mat for k in ["grad_inner", "coeff0", "quad_coeff", "pixel_idx"])
    if not has_dense and not use_compact:
        raise ValueError("Matrices file has neither dense A_cells nor compact stiffness data.")

    if has_dense:
        a_cells = jnp.asarray(mat["A_cells"], dtype=dtype)
        grad_inner = coeff0 = quad_coeff = pixel_idx = None
    else:
        a_cells = None
        grad_inner = jnp.asarray(mat["grad_inner"], dtype=dtype)
        coeff0 = jnp.asarray(mat["coeff0"], dtype=dtype)
        quad_coeff = jnp.asarray(mat["quad_coeff"], dtype=dtype)
        pixel_idx = jnp.asarray(mat["pixel_idx"], dtype=jnp.int32)

    l_count = int(b_mat.shape[1])
    boundary_nodes = np.unique(boundary_edges.reshape(-1)).astype(np.int32)
    boundary_nodes_jax = jnp.asarray(boundary_nodes)
    nbnd = int(boundary_nodes.shape[0])

    t_gen_clock = time.perf_counter()
    print(
        f"{_stage_label()} FEM on {fem_source} conductivity: J={j_count}, L={l_count}, "
        f"Nbnd={nbnd}, chunk={int(args.fem_chunk_size)}",
        flush=True,
    )
    t_fem = time.perf_counter()
    a_jax = jnp.asarray(a_for_fem, dtype=dtype)
    u_cells = solve_boundary_batched(
        a_samples=a_jax,
        chunk_size=int(args.fem_chunk_size),
        dense=has_dense,
        a_cells=a_cells,
        b_mat=b_mat,
        m_vec=m_vec,
        boundary_nodes_jax=boundary_nodes_jax,
        elements=elements,
        grad_inner=grad_inner,
        coeff0=coeff0,
        quad_coeff=quad_coeff,
        pixel_idx=pixel_idx,
        progress=show_progress,
    )
    u_cells_np = np.asarray(u_cells, dtype=dtype_np)
    print(
        f"  Done: {j_count}/{j_count} boundary targets U_cells[:, j, :] "
        f"in {time.perf_counter() - t_fem:.1f}s.",
        flush=True,
    )

    if encode_z and fem_on_raw:
        print(
            f"{_stage_label()} VAE encode: J={j_count}, Nz={nz}, batch={encode_batch}",
            flush=True,
        )
        t_enc = time.perf_counter()
        z_latent_np = encode_physical_to_latent(
            model_obj,
            a_phys.astype(np.float32),
            data_min=data_min,
            data_max=data_max,
            batch_size=encode_batch,
            progress=show_progress,
        )
        print(
            f"  Done: {j_count}/{j_count} latent vectors in "
            f"{time.perf_counter() - t_enc:.1f}s.",
            flush=True,
        )

    if encode_z:
        u_desc = fem_source
        if fem_on_decoded:
            u_desc += " post-scaled decode(z)" if use_post_scale else " decode(z)"
        print(
            f"Training pairs (z_j, U_j): {j_count}/{j_count} — U from {u_desc}.",
            flush=True,
        )

    gen_elapsed_s += time.perf_counter() - t_gen_clock
    print(
        f"Total generation time (build/encode/decode/FEM, excl. load/save): "
        f"{gen_elapsed_s:.3f} s ({gen_elapsed_s / 60.0:.3f} min)",
        flush=True,
    )

    if no_save:
        print("Skipped dataset save (--no-save).", flush=True)
        print(
            f"Dataset summary: {j_count} samples | FEM on {fem_source}"
            + (f" | z_latent computed" if encode_z else " | no z_latent"),
            flush=True,
        )
        print(f"  U_cells {u_cells_np.shape} (L, J, Nbnd)")
        if a_phys is not None:
            print(f"  a {np.asarray(a_phys).shape} (generated physical)")
        if a_decoded_np is not None:
            print(f"  a_decoded {a_decoded_np.shape} (decode(z))")
        print(f"  a_fem {np.asarray(a_for_fem).shape} (passed to FEM)")
        if z_latent_np is not None:
            print(f"  z_latent {z_latent_np.shape}")
        if sample_source_np is not None:
            n_p = int(np.sum(sample_source_np == 1))
            print(
                f"  sample_source {sample_source_np.shape} "
                f"(0=GRF+crack, 1=latent prior); prior count={n_p}"
            )
        return

    out_path = Path(args.out)
    payload: dict = {
        "U_cells": u_cells_np,
        "boundary_nodes": boundary_nodes,
        "input_type": np.asarray("vae_latent"),
        "dataset_type": np.asarray("grf_crack"),
        "J": np.int32(j_count),
        "Na": np.int32(na),
        "P": np.int32(p),
        "L": np.int32(l_count),
        "Nbnd": np.int32(nbnd),
        "Nz": np.int32(nz),
        "seed": np.int32(args.seed),
        "dataset_seed": np.int32(gen_args.seed),
        "use_double_precision": np.asarray(use_double_precision),
        "matrices_path": np.asarray(str(matrices_path.resolve())),
        "vae_model_path": np.asarray(str(vae_path.resolve())),
        "data_min": np.float32(data_min),
        "data_max": np.float32(data_max),
        "batch_phys_min": np.float32(batch_min),
        "batch_phys_max": np.float32(batch_max),
        "use_post_scale": np.asarray(use_post_scale),
        "post_scale_threshold": np.float32(args.post_scale_threshold),
        "post_scale_factor": np.float32(args.post_scale_factor),
        "post_scale_sharpness": np.float32(args.post_scale_sharpness),
        "fem_conductivity_source": np.asarray(fem_source),
        "fem_on_decoded": np.asarray(fem_on_decoded),
        "latent_prior_frac": np.float32(latent_prior_frac),
        "latent_prior_seed": np.int32(prior_seed),
        "n_latent_prior": np.int32(n_prior),
        "n_grf_crack": np.int32(n_grf),
        "fixed_background_npz": np.asarray(str(bg_path or "")),
        "use_fixed_background": np.asarray(True),
    }
    if sample_source_np is not None:
        payload["sample_source"] = sample_source_np
    if fixed_bg_out is not None:
        payload["background_shared"] = np.asarray(fixed_bg_out, dtype=np.float32).reshape(p, p)
    if not bool(args.no_save_images):
        payload["a"] = np.asarray(a_phys, dtype=np.float32)
        payload["a_fem"] = np.asarray(a_for_fem, dtype=dtype_np)
    if a_decoded_np is not None:
        payload["a_decoded"] = a_decoded_np
    if z_latent_np is not None:
        payload["z_latent"] = z_latent_np

    print(f"Writing {out_path}...", flush=True)
    t_save = time.perf_counter()
    np.savez_compressed(out_path, **payload)
    print(f"Saved {out_path.resolve()} in {time.perf_counter() - t_save:.1f}s")
    print(
        f"Dataset summary: {j_count} samples | FEM on {fem_source}"
        + (f" | z_latent saved" if encode_z else " | no z_latent"),
        flush=True,
    )
    print(f"  U_cells {u_cells_np.shape} (L, J, Nbnd)")
    if "a" in payload:
        print(f"  a {payload['a'].shape} (generated physical)")
    if "a_decoded" in payload:
        print(f"  a_decoded {payload['a_decoded'].shape} (decode(z))")
    if "a_fem" in payload:
        print(f"  a_fem {payload['a_fem'].shape} (passed to FEM)")
    if z_latent_np is not None:
        print(f"  z_latent {z_latent_np.shape}")
    if sample_source_np is not None:
        n_p = int(np.sum(sample_source_np == 1))
        print(f"  sample_source {sample_source_np.shape} (0=GRF+crack, 1=latent prior); prior count={n_p}")


if __name__ == "__main__":
    main()
