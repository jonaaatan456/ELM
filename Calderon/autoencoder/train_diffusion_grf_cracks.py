"""Train a DDPM denoiser on the same GRF+crack dataset as train_autoencoder_grf_cracks.py.

Stable-Diffusion-style *latent* diffusion (recommended for FEM inversion):
  - Load a frozen conv-VAE checkpoint (.eqx).
  - Encode normalized conductivities to encoder means z in R^{latent_dim}.
  - Standardize z per dimension using the training set (disable with --no-latent-standardize).
  - Train an MLP epsilon-predictor on (z_t, t).
  - At inference / later optimization: sample or optimize z, then decode with the same VAE.

If the VAE was trained with a saved fixed background, this script **by default** loads the same
``*_fixed_background.npz`` listed in the VAE ``model_config`` before building the diffusion dataset
(override with ``--no-sync-fixed-background-from-vae``, or point to any npz with ``--fixed-background-npz``).

Pixel-space DDPM (optional):
  - Train a small conv epsilon-predictor on noisy images in [0, 1] (same normalization as the VAE dataset).
  - For a fixed npz background without a VAE, pass ``--fixed-background-npz`` explicitly.

Checkpoint: ``<save_prefix>_diffusion.eqx`` + ``<save_prefix>_diffusion.eqx.meta.pkl``.
"""
from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax

from autoencoder_shared import load_eqx_checkpoint
from train_autoencoder_grf_cracks import (
    build_dataset,
    plot_dataset_preview,
    maybe_sync_target_dataset_from_vae,
)

try:
    import matplotlib.pyplot as plt
except ImportError:  # pragma: no cover
    plt = None


def linear_beta_schedule(timesteps: int, beta_start: float, beta_end: float) -> jnp.ndarray:
    return jnp.linspace(beta_start, beta_end, timesteps, dtype=jnp.float32)


def make_ddpm_constants(betas: jnp.ndarray):
    alphas = 1.0 - betas
    alphas_cumprod = jnp.cumprod(alphas)
    alphas_cumprod_prev = jnp.concatenate([jnp.ones((1,), dtype=betas.dtype), alphas_cumprod[:-1]])
    sqrt_ac = jnp.sqrt(alphas_cumprod)
    sqrt_ac_prev = jnp.sqrt(alphas_cumprod_prev)
    sqrt_om_ac = jnp.sqrt(1.0 - alphas_cumprod)
    sqrt_om_ac_prev = jnp.sqrt(1.0 - alphas_cumprod_prev)
    posterior_variance = betas * (1.0 - alphas_cumprod_prev) / jnp.maximum(1.0 - alphas_cumprod, 1e-20)
    posterior_log_clipped = jnp.log(jnp.maximum(posterior_variance, 1e-20))
    return {
        "betas": betas,
        "alphas": alphas,
        "alphas_cumprod": alphas_cumprod,
        "alphas_cumprod_prev": alphas_cumprod_prev,
        "sqrt_ac": sqrt_ac,
        "sqrt_ac_prev": sqrt_ac_prev,
        "sqrt_om_ac": sqrt_om_ac,
        "sqrt_om_ac_prev": sqrt_om_ac_prev,
        "posterior_log_variance_clipped": posterior_log_clipped,
    }


def q_sample(x0: jnp.ndarray, t: jnp.ndarray, noise: jnp.ndarray, const: dict) -> jnp.ndarray:
    """x_t = sqrt(ab_t) x0 + sqrt(1-ab_t) noise. x0 (B,D), t (B,) int, noise same as x0."""
    sa = const["sqrt_ac"][t][:, None]
    so = const["sqrt_om_ac"][t][:, None]
    return sa * x0 + so * noise


def sinusoidal_time_embedding(t: jnp.ndarray, dim: int) -> jnp.ndarray:
    """t: (B,) float32 timesteps."""
    half = dim // 2
    freqs = jnp.exp(
        -jnp.log(jnp.asarray(10000.0, dtype=jnp.float32))
        * jnp.arange(half, dtype=jnp.float32)
        / jnp.maximum(float(half), 1.0)
    )
    ang = t[:, None] * freqs[None, :]
    return jnp.concatenate([jnp.sin(ang), jnp.cos(ang)], axis=-1)


class LatentDenoiser(eqx.Module):
    """MLP epsilon predictor on (z, t)."""

    sinu_dim: int = eqx.field(static=True)
    t_block: eqx.nn.MLP
    main: eqx.nn.MLP

    def __init__(
        self,
        latent_dim: int,
        *,
        sinu_dim: int = 32,
        t_width: int = 128,
        main_width: int = 512,
        main_depth: int = 4,
        key: jax.Array,
    ):
        k1, k2 = jax.random.split(key, 2)
        self.sinu_dim = sinu_dim
        self.t_block = eqx.nn.MLP(
            sinu_dim,
            t_width,
            t_width,
            2,
            activation=jax.nn.silu,
            final_activation=jax.nn.silu,
            key=k1,
        )
        self.main = eqx.nn.MLP(
            latent_dim + t_width,
            latent_dim,
            main_width,
            main_depth,
            activation=jax.nn.silu,
            final_activation=lambda u: u,
            key=k2,
        )

    def __call__(self, x: jnp.ndarray, t: jnp.ndarray) -> jnp.ndarray:
        # eqx.nn.MLP expects shape (in_size,) per sample, not (B, in_size).
        def one(z: jnp.ndarray, ti: jnp.ndarray) -> jnp.ndarray:
            te = sinusoidal_time_embedding(ti.reshape((1,)), self.sinu_dim)[0]
            te = self.t_block(te)
            return self.main(jnp.concatenate([z, te], axis=-1))

        return jax.vmap(one)(x, t)


class PixelDenoiser(eqx.Module):
    """Lightweight U-style conv epsilon predictor on (B, H, W, 1). Time via broadcast channels."""

    t_width: int = eqx.field(static=True)
    t_mlp: eqx.nn.MLP
    in_conv: eqx.nn.Conv2d
    down1: eqx.nn.Conv2d
    down2: eqx.nn.Conv2d
    mid1: eqx.nn.Conv2d
    mid2: eqx.nn.Conv2d
    up1: eqx.nn.Conv2d
    up2: eqx.nn.Conv2d
    out_conv: eqx.nn.Conv2d

    def __init__(self, base_ch: int = 32, t_width: int = 64, *, key: jax.Array):
        keys = jax.random.split(key, 9)
        self.t_width = int(t_width)
        self.t_mlp = eqx.nn.MLP(32, t_width, 128, 2, activation=jax.nn.silu, key=keys[0])
        self.in_conv = eqx.nn.Conv2d(1 + t_width, base_ch, kernel_size=3, padding="SAME", key=keys[1])
        self.down1 = eqx.nn.Conv2d(base_ch, base_ch * 2, kernel_size=4, stride=2, padding=1, key=keys[2])
        self.down2 = eqx.nn.Conv2d(base_ch * 2, base_ch * 4, kernel_size=4, stride=2, padding=1, key=keys[3])
        c_mid = base_ch * 4
        self.mid1 = eqx.nn.Conv2d(c_mid, c_mid, kernel_size=3, padding="SAME", key=keys[4])
        self.mid2 = eqx.nn.Conv2d(c_mid, c_mid, kernel_size=3, padding="SAME", key=keys[5])
        self.up1 = eqx.nn.Conv2d(c_mid + base_ch * 2, base_ch * 2, kernel_size=3, padding="SAME", key=keys[6])
        self.up2 = eqx.nn.Conv2d(base_ch * 2 + base_ch, base_ch, kernel_size=3, padding="SAME", key=keys[7])
        self.out_conv = eqx.nn.Conv2d(base_ch, 1, kernel_size=3, padding="SAME", key=keys[8])

    def __call__(self, x: jnp.ndarray, t: jnp.ndarray) -> jnp.ndarray:
        b, h, w, _ = x.shape

        def time_emb(ti: jnp.ndarray) -> jnp.ndarray:
            te = sinusoidal_time_embedding(ti.reshape((1,)), 32)[0]
            return self.t_mlp(te)

        te = jax.vmap(time_emb)(t)
        te_map = jnp.broadcast_to(te[:, None, None, :], (b, h, w, self.t_width))
        h0 = jax.nn.silu(self.in_conv(jnp.concatenate([x, te_map], axis=-1)))
        d1 = jax.nn.silu(self.down1(h0))
        d2 = jax.nn.silu(self.down2(d1))
        m = jax.nn.silu(self.mid1(d2))
        m = jax.nn.silu(self.mid2(m))
        u1 = jax.image.resize(m, (b, d1.shape[1], d1.shape[2], m.shape[3]), method="nearest")
        u1 = jnp.concatenate([u1, d1], axis=-1)
        u1 = jax.nn.silu(self.up1(u1))
        u2 = jax.image.resize(u1, (b, h0.shape[1], h0.shape[2], u1.shape[3]), method="nearest")
        u2 = jnp.concatenate([u2, h0], axis=-1)
        u2 = jax.nn.silu(self.up2(u2))
        return self.out_conv(u2)


class LatentDiffusionState(eqx.Module):
    denoiser: LatentDenoiser


class PixelDiffusionState(eqx.Module):
    denoiser: PixelDenoiser


def init_train_state(space: str, latent_dim: int, T: int, *, key: jax.Array, mlp_width: int, mlp_depth: int):
    del T  # unused; kept for API symmetry with meta
    if space == "latent":
        den = LatentDenoiser(
            latent_dim,
            main_width=mlp_width,
            main_depth=mlp_depth,
            key=key,
        )
        return LatentDiffusionState(denoiser=den)
    den = PixelDenoiser(base_ch=32, t_width=64, key=key)
    return PixelDiffusionState(denoiser=den)


def encode_dataset_vae(vae, x_np: np.ndarray, batch_size: int, p: int) -> np.ndarray:
    out = []
    for i in range(0, x_np.shape[0], batch_size):
        xb = jnp.asarray(x_np[i : i + batch_size], dtype=jnp.float32)
        z = vae.encode(xb)
        out.append(np.asarray(z, dtype=np.float32))
    return np.concatenate(out, axis=0)


def p_sample_step_latent(
    model: LatentDenoiser,
    x: jnp.ndarray,
    t_index: int,
    key: jax.Array,
    const: dict,
) -> jnp.ndarray:
    """One reverse DDPM step, batch x (B,D), scalar timestep t_index in [0, T-1]."""
    betas = const["betas"]
    alphas = const["alphas"]
    alphas_cumprod = const["alphas_cumprod"]
    alphas_cumprod_prev = const["alphas_cumprod_prev"]
    posterior_log_variance_clipped = const["posterior_log_variance_clipped"]

    b = x.shape[0]
    t = jnp.full((b,), float(t_index), dtype=jnp.float32)
    eps = model(x, t)
    beta_t = betas[t_index]
    alpha_t = alphas[t_index]
    alpha_bar_t = alphas_cumprod[t_index]
    alpha_bar_prev = alphas_cumprod_prev[t_index]

    c0 = 1.0 / jnp.sqrt(alpha_t)
    c1 = (1.0 - alpha_t) / jnp.sqrt(jnp.maximum(1.0 - alpha_bar_t, 1e-20))
    mean = c0 * (x - c1 * eps)

    if t_index == 0:
        return mean

    logvar = posterior_log_variance_clipped[t_index]
    noise = jax.random.normal(key, x.shape)
    return mean + jnp.exp(0.5 * logvar) * noise


def p_sample_step_pixel(
    model: PixelDenoiser,
    x: jnp.ndarray,
    t_index: int,
    key: jax.Array,
    const: dict,
) -> jnp.ndarray:
    betas = const["betas"]
    alphas = const["alphas"]
    alphas_cumprod = const["alphas_cumprod"]
    alphas_cumprod_prev = const["alphas_cumprod_prev"]
    posterior_log_variance_clipped = const["posterior_log_variance_clipped"]

    b = x.shape[0]
    t = jnp.full((b,), float(t_index), dtype=jnp.float32)
    eps = model(x, t)
    beta_t = betas[t_index]
    alpha_t = alphas[t_index]
    alpha_bar_t = alphas_cumprod[t_index]

    c0 = 1.0 / jnp.sqrt(alpha_t)
    c1 = (1.0 - alpha_t) / jnp.sqrt(jnp.maximum(1.0 - alpha_bar_t, 1e-20))
    mean = c0 * (x - c1 * eps)

    if t_index == 0:
        return mean

    logvar = posterior_log_variance_clipped[t_index]
    noise = jax.random.normal(key, x.shape)
    return mean + jnp.exp(0.5 * logvar) * noise


def sample_ddpm_latent(
    model: LatentDenoiser,
    const: dict,
    shape: tuple[int, int],
    key: jax.Array,
) -> jnp.ndarray:
    """Sample latent vectors (B, D)."""
    b, d = shape
    x = jax.random.normal(key, (b, d), dtype=jnp.float32)
    T = int(const["betas"].shape[0])
    k = key
    for ti in range(T - 1, -1, -1):
        k, sk = jax.random.split(k)
        x = p_sample_step_latent(model, x, ti, sk, const)
    return x


def sample_ddpm_pixel(
    model: PixelDenoiser,
    const: dict,
    shape: tuple[int, int, int, int],
    key: jax.Array,
) -> jnp.ndarray:
    """Sample images (B, H, W, 1) in [0,1]-ish range (Gaussian start, sigmoid not applied)."""
    b, h, w, c = shape
    x = jax.random.normal(key, (b, h, w, c), dtype=jnp.float32)
    T = int(const["betas"].shape[0])
    k = key
    for ti in range(T - 1, -1, -1):
        k, sk = jax.random.split(k)
        x = p_sample_step_pixel(model, x, ti, sk, const)
    return x


def save_diffusion_checkpoint(
    path: Path,
    state: LatentDiffusionState | PixelDiffusionState,
    meta: dict,
) -> None:
    path = Path(path)
    eqx.tree_serialise_leaves(path, state)
    with open(path.with_suffix(path.suffix + ".meta.pkl"), "wb") as f:
        pickle.dump(meta, f)


def load_diffusion_checkpoint(path: Path) -> tuple[LatentDiffusionState | PixelDiffusionState, dict]:
    path = Path(path)
    meta_path = path.with_suffix(path.suffix + ".meta.pkl")
    if not meta_path.exists():
        raise FileNotFoundError(meta_path)
    with open(meta_path, "rb") as f:
        meta = pickle.load(f)
    space = str(meta["space"])
    latent_dim = int(meta.get("latent_dim", 0))
    key0 = jax.random.PRNGKey(0)
    if space == "latent":
        template = LatentDiffusionState(
            LatentDenoiser(
                latent_dim,
                main_width=int(meta.get("mlp_width", 512)),
                main_depth=max(2, int(meta.get("mlp_depth", 4))),
                key=key0,
            )
        )
    else:
        template = PixelDiffusionState(PixelDenoiser(base_ch=32, t_width=64, key=key0))
    state = eqx.tree_deserialise_leaves(path, template)
    return state, meta


def _cfg_bool(x) -> bool:
    if x is None:
        return False
    if hasattr(x, "item"):
        try:
            return bool(np.asarray(x).item())
        except Exception:
            return bool(x)
    return bool(x)


def _cfg_str(x) -> str:
    if x is None:
        return ""
    if isinstance(x, bytes):
        return x.decode()
    try:
        a = np.asarray(x)
        if a.shape == ():
            return str(a.item())
    except Exception:
        pass
    return str(x).strip()


def maybe_sync_fixed_background_from_vae(args, vae) -> None:
    """Sync diffusion dataset CLI from VAE ``model_config`` (dataset_config + fixed background)."""
    if getattr(args, "no_sync_fixed_background_from_vae", False):
        args.no_sync_target_from_vae = True
    mc = vae.model_config if isinstance(vae.model_config, dict) else dict(vae.model_config)
    maybe_sync_target_dataset_from_vae(args, mc)
    if str(getattr(args, "fixed_background_npz", "") or "").strip():
        args.fixed_background = True
    seed_meta = mc.get("fixed_background_seed")
    if getattr(args, "fixed_background_seed", None) is None and seed_meta is not None:
        args.fixed_background_seed = int(np.asarray(seed_meta).item())


def main() -> None:
    print("JAX backend:", jax.default_backend())
    print("JAX devices:", jax.devices())
    parser = argparse.ArgumentParser(
        description="Train DDPM on GRF+crack fields (latent diffusion with frozen VAE, or pixel diffusion)."
    )
    parser.add_argument("--p", type=int, default=64)
    parser.add_argument("--n-samples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=0)

    parser.add_argument("--epochs", type=int, default=2000)
    parser.add_argument("--checkpoint-every", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument(
        "--lr",
        type=float,
        default=1e-5,
        help="Adam learning rate (plain SGD was too slow for this denoiser; Adam is used).",
    )
    parser.add_argument(
        "--grad-clip",
        type=float,
        default=1.0,
        help="Global L2 norm for gradient clipping (0 disables clipping).",
    )
    parser.add_argument(
        "--lr-decay-rate",
        type=float,
        default=0.8,
        help="Unused (kept for CLI compatibility).",
    )
    parser.add_argument(
        "--lr-decay-every",
        type=int,
        default=500,
        help="Unused (kept for CLI compatibility).",
    )

    parser.add_argument(
        "--diffusion-space",
        type=str,
        choices=["latent", "pixel"],
        default="latent",
        help="latent: DDPM on VAE encoder means (Stable-Diffusion-style). pixel: DDPM on normalized images.",
    )
    parser.add_argument(
        "--vae-eqx-path",
        type=str,
        default="",
        help="Path to frozen conv-VAE .eqx checkpoint (required for --diffusion-space latent).",
    )
    parser.add_argument(
        "--no-latent-standardize",
        action="store_true",
        help="Disable per-dimension standardization of VAE latents (not recommended).",
    )
    parser.add_argument("--mlp-width", type=int, default=512, help="Latent denoiser hidden width.")
    parser.add_argument("--mlp-depth", type=int, default=4, help="Latent denoiser MLP depth (>=2).")

    parser.add_argument("--timesteps", type=int, default=1000, help="DDPM chain length T.")
    parser.add_argument("--beta-start", type=float, default=1e-4)
    parser.add_argument("--beta-end", type=float, default=0.02)

    parser.add_argument("--save-prefix", type=str, default="grf_crack_ddpm")
    parser.add_argument("--plot", action="store_true")

    # --- same dataset knobs as train_autoencoder_grf_cracks.py ---
    parser.add_argument(
        "--background-model",
        type=str,
        choices=["none", "fft_grf", "kl_grf", "kl_eig"],
        default="kl_eig",
    )
    parser.add_argument("--kl-rank", type=int, default=10)
    parser.add_argument("--fixed-background", action="store_true")
    parser.add_argument("--fixed-background-seed", type=int, default=None)
    parser.add_argument(
        "--fixed-background-npz",
        type=str,
        default="",
        help=(
            "Load shared background from *_fixed_background.npz. If empty, uses the VAE checkpoint path when syncing."
        ),
    )
    parser.add_argument(
        "--no-sync-fixed-background-from-vae",
        action="store_true",
        help="Do not auto-set --fixed-background-npz from the VAE checkpoint (latent mode only).",
    )
    parser.add_argument("--corr-len-px", type=float, default=2.0)
    parser.add_argument("--sigma", type=float, default=0.05)
    parser.add_argument("--grf-abs-clip", type=float, default=0.15)
    parser.add_argument("--base-conductivity", type=float, default=0.15)
    parser.add_argument("--crack-strength", type=float, default=1.0)
    parser.add_argument("--crack-mode", type=str, choices=["subtractive", "replace_low", "replace_high"], default="replace_high")
    parser.add_argument(
        "--crack-model",
        type=str,
        choices=["polyline", "polyline_variable", "realistic", "segments"],
        default="polyline",
    )
    parser.add_argument("--n-cracks", type=int, default=1)
    parser.add_argument("--crack-width-px", type=float, default=3.0)
    parser.add_argument("--crack-segment-len-px", type=float, default=10)
    parser.add_argument("--crack-steps-min", type=int, default=10)
    parser.add_argument("--crack-steps-max", type=int, default=30)
    parser.add_argument("--crack-n-vertices-min", type=int, default=3)
    parser.add_argument("--crack-n-vertices-max", type=int, default=6)
    parser.add_argument("--crack-seg-len-min", type=float, default=8.0)
    parser.add_argument("--crack-seg-len-max", type=float, default=25.0)
    parser.add_argument("--crack-branch-prob", type=float, default=0.06)

    parser.add_argument("--n-preview-samples", type=int, default=8, help="If >0, save PNG of DDPM samples after training.")
    args = parser.parse_args()

    dtype = jnp.float32
    dtype_np = np.float32
    space = str(args.diffusion_space)
    if space == "latent" and not str(args.vae_eqx_path).strip():
        raise SystemExit("--vae-eqx-path is required for --diffusion-space latent")

    vae = None
    vae_path_resolved = ""
    if space == "latent":
        vae_path = Path(str(args.vae_eqx_path).strip())
        if not vae_path.is_file():
            raise FileNotFoundError(f"VAE checkpoint not found: {vae_path}")
        vae_path_resolved = str(vae_path.resolve())
        print(f"Loading frozen VAE (for latent + dataset sync): {vae_path_resolved}")
        ck = load_eqx_checkpoint(vae_path)
        vae = ck["model"]
        if int(vae.p) != int(args.p):
            raise ValueError(f"VAE p={vae.p} does not match --p={int(args.p)}")
        maybe_sync_fixed_background_from_vae(args, vae)

    print("Generating GRF+crack dataset (same pipeline as conv VAE training)...")
    x_data_np, x_min, x_max, _fixed_bg = build_dataset(args)
    if bool(args.plot):
        plot_dataset_preview(x_data_np=x_data_np, p=int(args.p), n_show=10)

    n_samples = x_data_np.shape[0]
    n_train = int(0.9 * n_samples)
    x_train_np = x_data_np[:n_train].astype(dtype_np)
    x_val_np = x_data_np[n_train:].astype(dtype_np)
    p = int(args.p)
    T = max(2, int(args.timesteps))
    betas = linear_beta_schedule(T, float(args.beta_start), float(args.beta_end))
    const = make_ddpm_constants(betas)

    latent_mean = latent_std = None
    if space == "latent":
        assert vae is not None
        latent_dim = int(vae.latent_dim)
        print(f"Encoding dataset to latents (dim={latent_dim})...")
        z_train = encode_dataset_vae(vae, x_train_np, int(args.batch_size), p)
        z_val = encode_dataset_vae(vae, x_val_np, int(args.batch_size), p)
        if not bool(args.no_latent_standardize):
            latent_mean = np.mean(z_train, axis=0, dtype=np.float64).astype(np.float32)
            latent_std = np.std(z_train, axis=0, dtype=np.float64).astype(np.float32) + np.float32(1e-6)
            z_train = (z_train - latent_mean) / latent_std
            z_val = (z_val - latent_mean) / latent_std
            print("Latent standardization enabled (train-set mean/std).")
        train_arr = z_train
        val_arr = z_val
    else:
        vae = None
        latent_dim = 0
        train_arr = x_train_np
        val_arr = x_val_np

    key = jax.random.PRNGKey(int(args.seed))
    key_m, key_train = jax.random.split(key, 2)
    state = init_train_state(
        space,
        latent_dim if space == "latent" else 0,
        T,
        key=key_m,
        mlp_width=int(args.mlp_width),
        mlp_depth=max(2, int(args.mlp_depth)),
    )

    lr_adam = float(args.lr)
    gclip = float(args.grad_clip)
    if gclip > 0.0:
        optim = optax.chain(optax.clip_by_global_norm(gclip), optax.adam(lr_adam))
    else:
        optim = optax.adam(lr_adam)

    if space == "latent":

        def forward_mse(model: LatentDiffusionState, x0: jnp.ndarray, key_loss: jax.Array) -> jnp.ndarray:
            b = x0.shape[0]
            key_t, key_eps = jax.random.split(key_loss, 2)
            t = jax.random.randint(key_t, (b,), 0, T, dtype=jnp.int32).astype(jnp.float32)
            noise = jax.random.normal(key_eps, x0.shape, dtype=dtype)
            xt = q_sample(x0, t.astype(jnp.int32), noise, const)
            eps_hat = model.denoiser(xt, t)
            return jnp.mean((eps_hat - noise) ** 2)

        @eqx.filter_value_and_grad
        def loss_fn(model: LatentDiffusionState, x0: jnp.ndarray, key_loss: jax.Array):
            return forward_mse(model, x0, key_loss)

        @eqx.filter_jit
        def train_step(
            model: LatentDiffusionState,
            opt_state,
            x0: jnp.ndarray,
            key_step: jax.Array,
        ):
            loss, grads = loss_fn(model, x0, key_step)
            params = eqx.filter(model, eqx.is_array)
            grads = eqx.filter(grads, eqx.is_array)
            updates, new_opt_state = optim.update(grads, opt_state, params)
            return eqx.apply_updates(model, updates), new_opt_state, loss

        @eqx.filter_jit
        def eval_loss(model: LatentDiffusionState, x0: jnp.ndarray, key_ev: jax.Array):
            return forward_mse(model, x0, key_ev)

    else:

        def forward_mse(model: PixelDiffusionState, x0: jnp.ndarray, key_loss: jax.Array) -> jnp.ndarray:
            b = x0.shape[0]
            key_t, key_eps = jax.random.split(key_loss, 2)
            t = jax.random.randint(key_t, (b,), 0, T, dtype=jnp.int32).astype(jnp.float32)
            noise = jax.random.normal(key_eps, x0.shape, dtype=dtype)
            xt = q_sample(x0, t.astype(jnp.int32), noise, const)
            xtn = xt.reshape(b, p, p, 1)
            eps_hat = model.denoiser(xtn, t).reshape(b, -1)
            return jnp.mean((eps_hat - noise) ** 2)

        @eqx.filter_value_and_grad
        def loss_fn(model: PixelDiffusionState, x0: jnp.ndarray, key_loss: jax.Array):
            return forward_mse(model, x0, key_loss)

        @eqx.filter_jit
        def train_step(
            model: PixelDiffusionState,
            opt_state,
            x0: jnp.ndarray,
            key_step: jax.Array,
        ):
            loss, grads = loss_fn(model, x0, key_step)
            params = eqx.filter(model, eqx.is_array)
            grads = eqx.filter(grads, eqx.is_array)
            updates, new_opt_state = optim.update(grads, opt_state, params)
            return eqx.apply_updates(model, updates), new_opt_state, loss

        @eqx.filter_jit
        def eval_loss(model: PixelDiffusionState, x0: jnp.ndarray, key_ev: jax.Array):
            return forward_mse(model, x0, key_ev)

    opt_state = optim.init(eqx.filter(state, eqx.is_array))

    out_prefix = Path(args.save_prefix)
    ckpt_path = out_prefix.with_name(f"{out_prefix.name}_diffusion.eqx")
    batch_size = max(1, int(args.batch_size))
    epochs = max(1, int(args.epochs))
    n_train_eff = (train_arr.shape[0] // batch_size) * batch_size
    if n_train_eff == 0:
        raise ValueError("batch_size larger than training set.")
    num_batches = n_train_eff // batch_size

    x_train = jnp.asarray(train_arr[:n_train_eff], dtype=dtype)
    x_val_full = jnp.asarray(val_arr, dtype=dtype)

    train_hist: list[float] = []
    val_hist: list[float] = []

    meta_base = {
        "kind": "ddpm",
        "space": space,
        "T": T,
        "p": p,
        "latent_dim": latent_dim,
        "vae_eqx_path": vae_path_resolved,
        "fixed_background_npz": str(getattr(args, "fixed_background_npz", "") or ""),
        "latent_standardize": (not bool(args.no_latent_standardize)) if space == "latent" else False,
        "latent_mean": latent_mean,
        "latent_std": latent_std,
        "data_min": float(np.asarray(x_min).item()),
        "data_max": float(np.asarray(x_max).item()),
        "beta_start": float(args.beta_start),
        "beta_end": float(args.beta_end),
        "mlp_width": int(args.mlp_width),
        "mlp_depth": int(args.mlp_depth),
        "optimizer": "adam",
        "adam_lr": float(args.lr),
        "grad_clip": float(args.grad_clip),
        "train_hist": train_hist,
        "val_hist": val_hist,
    }

    try:
        for ep in range(1, epochs + 1):
            key_train, sk_perm = jax.random.split(key_train)
            perm = jax.random.permutation(sk_perm, n_train_eff)
            x_perm = x_train[perm]
            ep_loss = 0.0
            for bi in range(num_batches):
                xb = x_perm[bi * batch_size : (bi + 1) * batch_size]
                key_train, sk = jax.random.split(key_train)
                state, opt_state, lb = train_step(state, opt_state, xb, sk)
                ep_loss += float(lb)

            ep_loss /= max(1, num_batches)
            key_train, skv = jax.random.split(key_train)
            vb = min(x_val_full.shape[0], batch_size)
            val_l = float(eval_loss(state, x_val_full[:vb], skv))
            train_hist.append(ep_loss)
            val_hist.append(val_l)

            if ep == 1 or ep % 10 == 0 or ep == epochs:
                print(
                    f"epoch {ep:5d}/{epochs} | train_mse={ep_loss:.6e} | val_mse={val_l:.6e} | "
                    f"adam_lr={lr_adam:.3e}"
                )
            if ep % int(args.checkpoint_every) == 0 and ep < epochs:
                meta_ck = dict(meta_base)
                meta_ck["train_hist"] = list(train_hist)
                meta_ck["val_hist"] = list(val_hist)
                meta_ck["epoch"] = ep
                save_diffusion_checkpoint(ckpt_path, state, meta_ck)
                print(f"Saved checkpoint: {ckpt_path.resolve()}")
    except KeyboardInterrupt:
        print("Interrupted; saving current state...")

    meta_base["train_hist"] = list(train_hist)
    meta_base["val_hist"] = list(val_hist)
    meta_base["epoch"] = epochs
    save_diffusion_checkpoint(ckpt_path, state, meta_base)
    print(f"Saved diffusion model: {ckpt_path.resolve()}")

    n_prev = int(args.n_preview_samples)
    if plt is not None and n_prev > 0:
        key_s = jax.random.PRNGKey(int(args.seed) + 999)
        if space == "latent":
            assert isinstance(state, LatentDiffusionState) and vae is not None
            z_s = sample_ddpm_latent(state.denoiser, const, (n_prev, latent_dim), key_s)
            if latent_mean is not None and latent_std is not None:
                zm = jnp.asarray(latent_mean, dtype=dtype)
                zs = jnp.asarray(latent_std, dtype=dtype)
                z_s = z_s * zs[None, :] + zm[None, :]
            x_hat = vae.decode(z_s)
            ims = np.asarray(x_hat).reshape(n_prev, p, p)
        else:
            assert isinstance(state, PixelDiffusionState)
            x_hat = sample_ddpm_pixel(state.denoiser, const, (n_prev, p, p, 1), key_s)
            ims = np.asarray(x_hat).reshape(n_prev, p, p)
        fig, axes = plt.subplots(2, (n_prev + 1) // 2, figsize=(2.4 * ((n_prev + 1) // 2), 5.0), constrained_layout=True)
        axes = np.atleast_2d(axes)
        for i in range(n_prev):
            ax = axes.ravel()[i]
            ax.imshow(ims[i], cmap="viridis", vmin=float(ims.min()), vmax=float(ims.max()))
            ax.set_title(f"sample {i + 1}")
            ax.axis("off")
        for j in range(n_prev, axes.size):
            axes.ravel()[j].axis("off")
        fig.suptitle(f"DDPM samples ({space})")
        png_path = out_prefix.with_name(f"{out_prefix.name}_diffusion_samples.png")
        fig.savefig(png_path, dpi=150)
        plt.close(fig)
        print(f"Saved sample figure: {png_path.resolve()}")


if __name__ == "__main__":
    main()
