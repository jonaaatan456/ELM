"""
Compare ellipse interpolation in pixel space vs latent space (VAE).

Each phase uses a 1x3 panel: fixed left/right endpoints, animated middle.

  Pixel:  [A]  |  (1-t)*A + t*B  |  [B]
  Latent: [decode(encode A)]  |  decode((1-t)*z_A + t*z_B)  |  [decode(encode B)]

Requires a trained VAE/AE checkpoint (same as inverse reconstruction).
"""
from __future__ import annotations

from pathlib import Path
import argparse

import jax
import jax.numpy as jnp
import numpy as np
from scipy.io import savemat

from autoencoder.autoencoder_shared import load_checkpoint
from autoencoder.train_autoencoder import (
    make_pixel_centers,
    sample_ellipse_params,
    ellipse_images_from_params,
)

try:
    import matplotlib.pyplot as plt
except ImportError as exc:  # pragma: no cover
    raise SystemExit("matplotlib is required for live plotting.") from exc


def sample_ellipse_image(
    key,
    grid_centers,
    *,
    a_range: tuple[float, float],
    b_range: tuple[float, float],
) -> tuple[np.ndarray, np.ndarray]:
    """Return (image flat Na,), (params (5,))."""
    params = sample_ellipse_params(1, a_range=a_range, b_range=b_range, key=key)[0]
    img = np.asarray(ellipse_images_from_params(grid_centers, params[None, :])[0], dtype=np.float32)
    return img, np.asarray(params, dtype=np.float32)


def encode_flat(model_obj, x_flat: np.ndarray) -> np.ndarray:
    param_dtype = jax.tree_util.tree_leaves(model_obj.params)[0].dtype
    z = model_obj.encode(jnp.asarray(x_flat[None, :], dtype=param_dtype))
    return np.asarray(z[0], dtype=np.float32)


def decode_flat(model_obj, z: np.ndarray) -> np.ndarray:
    param_dtype = jax.tree_util.tree_leaves(model_obj.params)[0].dtype
    x = model_obj.decode(jnp.asarray(z[None, :], dtype=param_dtype))
    return np.asarray(x[0], dtype=np.float32)


def _to_panel(img: np.ndarray, p: int) -> np.ndarray:
    return np.clip(np.asarray(img, dtype=np.float32), 0.0, 1.0).reshape(p, p)


def build_middle_history(frames: np.ndarray, middle_at_t, p: int) -> np.ndarray:
    """Stack middle frames as (p, p, n_frames) for MATLAB-friendly layout."""
    hist = np.zeros((p, p, len(frames)), dtype=np.float32)
    for i, t in enumerate(frames):
        hist[:, :, i] = _to_panel(middle_at_t(float(t)), p)
    return hist


def run_live_three_panel(
    *,
    suptitle: str,
    p: int,
    frames: np.ndarray,
    left_img: np.ndarray,
    right_img: np.ndarray,
    middle_hist: np.ndarray,
    left_title: str,
    middle_title: str,
    right_title: str,
    pause: float,
) -> plt.Figure:
    """Animate middle panel; left and right stay fixed."""
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), constrained_layout=True)

    left_panel = _to_panel(left_img, p)
    right_panel = _to_panel(right_img, p)

    axes[0].imshow(left_panel, cmap="gray", vmin=0.0, vmax=1.0)
    axes[0].set_title(left_title)
    axes[0].axis("off")

    im_mid = axes[1].imshow(middle_hist[:, :, 0], cmap="gray", vmin=0.0, vmax=1.0)
    axes[1].set_title(f"{middle_title}\nt = {float(frames[0]):.3f}")
    axes[1].axis("off")

    axes[2].imshow(right_panel, cmap="gray", vmin=0.0, vmax=1.0)
    axes[2].set_title(right_title)
    axes[2].axis("off")

    fig.suptitle(suptitle)
    fig.canvas.draw()
    fig.canvas.flush_events()

    for i, t in enumerate(frames):
        im_mid.set_data(middle_hist[:, :, i])
        axes[1].set_title(f"{middle_title}\nt = {float(t):.3f}")
        fig.canvas.draw()
        fig.canvas.flush_events()
        plt.pause(pause)

    return fig


def save_interpolation_mat(
    path: Path,
    *,
    p: int,
    frames: np.ndarray,
    seed_a: int,
    seed_b: int,
    theta0: np.ndarray,
    theta1: np.ndarray,
    a0: np.ndarray,
    a1: np.ndarray,
    a0_hat: np.ndarray,
    a1_hat: np.ndarray,
    z0: np.ndarray,
    z1: np.ndarray,
    vae_path: str,
    pixel_left: np.ndarray | None = None,
    pixel_right: np.ndarray | None = None,
    pixel_middle_hist: np.ndarray | None = None,
    latent_left: np.ndarray | None = None,
    latent_right: np.ndarray | None = None,
    latent_middle_hist: np.ndarray | None = None,
) -> None:
    payload: dict = {
        "p": np.asarray(p, dtype=np.int32),
        "t_frames": np.asarray(frames, dtype=np.float32),
        "n_frames": np.asarray(len(frames), dtype=np.int32),
        "seed_a": np.asarray(seed_a, dtype=np.int64),
        "seed_b": np.asarray(seed_b, dtype=np.int64),
        "theta0": np.asarray(theta0, dtype=np.float32),
        "theta1": np.asarray(theta1, dtype=np.float32),
        "a0": _to_panel(a0, p),
        "a1": _to_panel(a1, p),
        "a0_hat": _to_panel(a0_hat, p),
        "a1_hat": _to_panel(a1_hat, p),
        "z0": np.asarray(z0, dtype=np.float32),
        "z1": np.asarray(z1, dtype=np.float32),
        "vae_model_path": np.asarray(vae_path),
        "has_pixel": np.asarray(pixel_middle_hist is not None),
        "has_latent": np.asarray(latent_middle_hist is not None),
    }
    if pixel_middle_hist is not None:
        payload["pixel_left"] = _to_panel(pixel_left, p)
        payload["pixel_right"] = _to_panel(pixel_right, p)
        payload["pixel_middle_hist"] = np.asarray(pixel_middle_hist, dtype=np.float32)
    if latent_middle_hist is not None:
        payload["latent_left"] = _to_panel(latent_left, p)
        payload["latent_right"] = _to_panel(latent_right, p)
        payload["latent_middle_hist"] = np.asarray(latent_middle_hist, dtype=np.float32)
    savemat(path, payload)
    print(f"Saved {path.resolve()}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Live 3-panel comparison: pixel vs latent interpolation between two ellipses."
    )
    parser.add_argument("--vae-model-path", type=str, required=True)
    parser.add_argument("--seed", type=int, default=252, help="PRNG seed for ellipse A.")
    parser.add_argument(
        "--seed-b",
        type=int,
        default=2765,
        help="PRNG seed for ellipse B (default: --seed + 1).",
    )
    parser.add_argument("--n-frames", type=int, default=60, help="Interpolation steps per phase.")
    parser.add_argument("--pause", type=float, default=0.05, help="Seconds between frames.")
    parser.add_argument("--ellipse-a-min", type=float, default=0.12)
    parser.add_argument("--ellipse-a-max", type=float, default=0.45)
    parser.add_argument("--ellipse-b-min", type=float, default=0.12)
    parser.add_argument("--ellipse-b-max", type=float, default=0.45)
    parser.add_argument(
        "--skip-pixel",
        action="store_true",
        help="Skip pixel-space interpolation.",
    )
    parser.add_argument(
        "--skip-latent",
        action="store_true",
        help="Skip latent-space interpolation.",
    )
    parser.add_argument(
        "--out",
        type=str,
        default="ellipse_interpolation.mat",
        help="MAT-file with all frames for MATLAB playback.",
    )
    parser.add_argument(
        "--no-live-plot",
        action="store_true",
        help="Only save .mat (no matplotlib animation).",
    )
    args = parser.parse_args()

    vae_path = Path(args.vae_model_path)
    if not vae_path.exists():
        raise FileNotFoundError(f"VAE checkpoint not found: {vae_path}")

    ckpt = load_checkpoint(vae_path)
    model_obj = ckpt["model_obj"]
    p = int(model_obj.p)
    nz = int(model_obj.latent_dim)
    model_type = str(model_obj.model_type)
    print(f"Loaded {vae_path.name} | type={model_type} | p={p} | latent_dim={nz}")

    a_range = (float(args.ellipse_a_min), float(args.ellipse_a_max))
    b_range = (float(args.ellipse_b_min), float(args.ellipse_b_max))
    seed_a = int(args.seed)
    seed_b = int(args.seed + 1) if args.seed_b is None else int(args.seed_b)

    grid_centers = make_pixel_centers(p)
    key_a = jax.random.PRNGKey(seed_a)
    key_b = jax.random.PRNGKey(seed_b)
    a0, theta0 = sample_ellipse_image(key_a, grid_centers, a_range=a_range, b_range=b_range)
    a1, theta1 = sample_ellipse_image(key_b, grid_centers, a_range=a_range, b_range=b_range)
    print(f"Ellipse A seed={seed_a} | params={theta0}")
    print(f"Ellipse B seed={seed_b} | params={theta1}")

    z0 = encode_flat(model_obj, a0)
    z1 = encode_flat(model_obj, a1)
    a0_hat = decode_flat(model_obj, z0)
    a1_hat = decode_flat(model_obj, z1)
    print(f"||z_B - z_A|| = {np.linalg.norm(z1 - z0):.6f}")
    print(f"recon L2 A: {np.mean((a0_hat - a0) ** 2):.6e} | B: {np.mean((a1_hat - a1) ** 2):.6e}")

    n_frames = max(2, int(args.n_frames))
    frames = np.linspace(0.0, 1.0, n_frames, dtype=np.float32)
    pause = float(args.pause)

    pixel_middle_hist = None
    latent_middle_hist = None

    if not bool(args.skip_pixel):

        def pixel_at_t(t: float) -> np.ndarray:
            return (1.0 - t) * a0 + t * a1

        print("\n--- Pixel-space interpolation (originals on sides) ---")
        pixel_middle_hist = build_middle_history(frames, pixel_at_t, p)

    if not bool(args.skip_latent):

        def latent_decode_at_t(t: float) -> np.ndarray:
            z = (1.0 - t) * z0 + t * z1
            return decode_flat(model_obj, z)

        print("\n--- Latent-space interpolation (decoded endpoints on sides) ---")
        latent_middle_hist = build_middle_history(frames, latent_decode_at_t, p)

    save_interpolation_mat(
        Path(args.out),
        p=p,
        frames=frames,
        seed_a=seed_a,
        seed_b=seed_b,
        theta0=theta0,
        theta1=theta1,
        a0=a0,
        a1=a1,
        a0_hat=a0_hat,
        a1_hat=a1_hat,
        z0=z0,
        z1=z1,
        vae_path=str(vae_path.resolve()),
        pixel_left=a0,
        pixel_right=a1,
        pixel_middle_hist=pixel_middle_hist,
        latent_left=a0_hat,
        latent_right=a1_hat,
        latent_middle_hist=latent_middle_hist,
    )

    do_live = not bool(args.no_live_plot)
    if do_live and plt is not None:
        plt.ion()
        figs: list[plt.Figure] = []

        if pixel_middle_hist is not None:
            figs.append(
                run_live_three_panel(
                    suptitle="Pixel space: linear blend in image space",
                    p=p,
                    frames=frames,
                    left_img=a0,
                    right_img=a1,
                    middle_hist=pixel_middle_hist,
                    left_title="Ellipse A",
                    middle_title="(1-t) A + t B",
                    right_title="Ellipse B",
                    pause=pause,
                )
            )

        if latent_middle_hist is not None:
            figs.append(
                run_live_three_panel(
                    suptitle="Latent space: decode linear blend of latent codes",
                    p=p,
                    frames=frames,
                    left_img=a0_hat,
                    right_img=a1_hat,
                    middle_hist=latent_middle_hist,
                    left_title="decode(encode(A))",
                    middle_title="decode((1-t) z_A + t z_B)",
                    right_title="decode(encode(B))",
                    pause=pause,
                )
            )

        print("\nDone. Close figure windows to exit.")
        if figs:
            plt.ioff()
            plt.show()
    else:
        print("\nDone (saved only). In MATLAB: visualize_ellipse_interpolation")


if __name__ == "__main__":
    main()
