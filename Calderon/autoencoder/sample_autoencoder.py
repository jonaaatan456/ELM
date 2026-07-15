from pathlib import Path
import argparse
import sys

_SCRIPT_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SCRIPT_DIR.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import jax
import jax.numpy as jnp
import numpy as np
from scipy.io import savemat
from autoencoder.autoencoder_shared import decode_by_model_type, load_checkpoint
from autoencoder.train_autoencoder import (
    disk_images_from_centers,
    ellipse_images_from_params,
    make_pixel_centers,
    sample_disk_centers,
    sample_ellipse_params,
)

try:
    import matplotlib.pyplot as plt
except ImportError:  # pragma: no cover
    plt = None


def mlp_forward(params, x, final_sigmoid=False):
    h = x
    for i, lyr in enumerate(params):
        h = h @ lyr["w"] + lyr["b"]
        if i < len(params) - 1:
            h = jax.nn.relu(h)
        elif final_sigmoid:
            h = jax.nn.sigmoid(h)
    return h


def conv2d_same(x, params):
    y = jax.lax.conv_general_dilated(
        x,
        params["w"],
        window_strides=(1, 1),
        padding="SAME",
        dimension_numbers=("NHWC", "HWIO", "NHWC"),
    )
    return y + params["b"]


def upsample2x(x):
    return jnp.repeat(jnp.repeat(x, 2, axis=1), 2, axis=2)


def resize_to(x, h, w):
    return jax.image.resize(x, (x.shape[0], h, w, x.shape[3]), method="nearest")


def decode_mlp(params, z):
    return mlp_forward(params["dec"], z, final_sigmoid=True)


def decode_conv(params, z, p):
    bsz = z.shape[0]
    flat_dim = int(params["dec_fc"]["b"].shape[0])
    d = jax.nn.relu(z @ params["dec_fc"]["w"] + params["dec_fc"]["b"])

    # New architecture: flat_dim = 6*6*128.
    if ("dec_conv3" in params) and ("dec_out" in params) and (flat_dim % 36 == 0):
        c2 = flat_dim // (6 * 6)
        d = d.reshape((bsz, 6, 6, c2))
        d = resize_to(d, 12, 12)
        d = jax.nn.relu(conv2d_same(d, params["dec_conv1"]))
        d = resize_to(d, 25, 25)
        d = jax.nn.relu(conv2d_same(d, params["dec_conv2"]))
        d = resize_to(d, 50, 50)
        d = jax.nn.relu(conv2d_same(d, params["dec_conv3"]))
        d = resize_to(d, 100, 100)
        d = jax.nn.sigmoid(conv2d_same(d, params["dec_out"]))
    else:
        # Backward-compatible path for old conv checkpoints:
        # flat_dim = (p//4)*(p//4)*c2 with two upsampling stages.
        h2 = p // 4
        c2_old = flat_dim // (h2 * h2)
        d = d.reshape((bsz, h2, h2, c2_old))
        d = upsample2x(d)
        d = jax.nn.relu(conv2d_same(d, params["dec_conv1"]))
        d = upsample2x(d)
        d = jax.nn.sigmoid(conv2d_same(d, params["dec_conv2"]))
    return d.reshape((bsz, p * p))


def generate_true_shape_samples(
    *,
    n_samples: int,
    true_seed: int,
    p: int,
    model_config: dict,
    dataset_path: Path | None = None,
) -> np.ndarray:
    """Sample ``n_samples`` ground-truth disk/ellipse images like VAE training data."""
    shape_type = str(
        model_config.get("trained_shape_type", model_config.get("shape_type", "ellipse"))
    )
    smooth_sharpness = float(model_config.get("shape_smooth_sharpness", 0.0))
    radius = 0.35
    ellipse_a_range = (0.12, 0.45)
    ellipse_b_range = (0.12, 0.45)

    if dataset_path is not None and dataset_path.is_file():
        ds = np.load(dataset_path, allow_pickle=False)
        if "radius" in ds.files:
            radius = float(np.asarray(ds["radius"]).reshape(()))
        if "ellipse_a_range" in ds.files:
            ellipse_a_range = tuple(np.asarray(ds["ellipse_a_range"], dtype=np.float64).reshape(-1))
        if "ellipse_b_range" in ds.files:
            ellipse_b_range = tuple(np.asarray(ds["ellipse_b_range"], dtype=np.float64).reshape(-1))
        if "shape_smooth_sharpness" in ds.files:
            smooth_sharpness = float(np.asarray(ds["shape_smooth_sharpness"]).reshape(()))
        if "shape_type" in ds.files:
            shape_type = str(np.asarray(ds["shape_type"]).reshape(()))

    grid_centers = make_pixel_centers(p)
    key = jax.random.PRNGKey(int(true_seed))
    if shape_type == "disk":
        shape_params = sample_disk_centers(int(n_samples), float(radius), key)
        x_true = disk_images_from_centers(
            grid_centers, shape_params, jnp.asarray(radius), smooth_sharpness
        )
    elif shape_type == "ellipse":
        ellipse_params = sample_ellipse_params(
            int(n_samples), ellipse_a_range, ellipse_b_range, key
        )
        x_true = ellipse_images_from_params(
            grid_centers, ellipse_params, smooth_sharpness
        )
    else:
        raise ValueError(f"Unsupported shape_type for true samples: {shape_type!r}")
    return np.asarray(x_true, dtype=np.float32).reshape((int(n_samples), p, p))


def main():
    
    n_samples = 30
    seed = 113
    seed = 3253
    true_seed = seed + 1_000_003
    output_prefix = "disk_ae_generated"
    plot = True
    #model_path = Path("autoencoder/vae_disk_final.npz")
    model_path = Path("ellipse_ae_model_ep10000.npz")
    dataset_path = Path("ellipse_ae_dataset.npz")

    bundle = load_checkpoint(model_path=model_path, dataset_path=dataset_path)
    p = int(bundle["p"])
    latent_dim = int(bundle["latent_dim"])
    model_type = bundle["model_type"]
    params = bundle["params"]
    model_config = bundle["model_config"]
    print(model_type)
    print(latent_dim)

    key = jax.random.PRNGKey(seed)
    z = jax.random.normal(key, (int(n_samples), latent_dim))
    x_gen = decode_by_model_type(params, model_type, z, p=p, model_config=model_config)

    x_gen_np = np.asarray(x_gen, dtype=np.float32).reshape((-1, p, p))
    x_true_np = generate_true_shape_samples(
        n_samples=int(n_samples),
        true_seed=int(true_seed),
        p=p,
        model_config=dict(model_config),
        dataset_path=dataset_path,
    )
    print(f"Generated {n_samples} decoder samples (seed={seed}) and true samples (seed={true_seed})")

    out_prefix = Path(output_prefix)
    out_npz = out_prefix.with_suffix(".npz")
    out_mat = out_prefix.with_suffix(".mat")
    z_np = np.asarray(z, dtype=np.float32)
    np.savez_compressed(
        out_npz,
        Z=z_np,
        X_generated=x_gen_np,
        X_true=x_true_np,
        p=np.asarray(p),
        latent_dim=np.asarray(latent_dim),
        model_type=np.asarray(model_type),
        seed=np.asarray(seed, dtype=np.int32),
        true_seed=np.asarray(true_seed, dtype=np.int32),
        n_samples=np.asarray(n_samples, dtype=np.int32),
    )
    print(f"Saved generated samples: {out_npz.resolve()}")

    savemat(
        str(out_mat),
        {
            "X_generated": x_gen_np.astype(np.float64),
            "X_true": x_true_np.astype(np.float64),
            "X_flat": x_gen_np.reshape(n_samples, -1).astype(np.float64),
            "X_true_flat": x_true_np.reshape(n_samples, -1).astype(np.float64),
            "Z": z_np.astype(np.float64),
            "p": np.asarray(p, dtype=np.int32),
            "latent_dim": np.asarray(latent_dim, dtype=np.int32),
            "seed": np.asarray(seed, dtype=np.int32),
            "true_seed": np.asarray(true_seed, dtype=np.int32),
            "n_samples": np.asarray(n_samples, dtype=np.int32),
        },
    )
    print(f"Saved MATLAB file: {out_mat.resolve()}")

    if plot and plt is not None:
        n = x_gen_np.shape[0]
        cols = int(np.ceil(np.sqrt(n)))
        rows = int(np.ceil(n / cols))
        fig, axes = plt.subplots(rows, cols, figsize=(2 * cols, 2 * rows))
        axes = np.atleast_1d(axes).reshape(rows, cols)
        for i in range(rows * cols):
            ax = axes[i // cols, i % cols]
            if i < n:
                ax.imshow(x_gen_np[i], cmap="gray", vmin=0, vmax=1)
            ax.axis("off")
        plt.tight_layout()
        out_png = out_prefix.with_suffix(".png")
        plt.savefig(out_png, dpi=150)
        print(f"Saved image grid: {out_png.resolve()}")
        plt.show()
    elif plot:
        print("Plot requested, but matplotlib is not installed.")


if __name__ == "__main__":
    main()
