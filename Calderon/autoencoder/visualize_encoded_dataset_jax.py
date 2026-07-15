from pathlib import Path
import argparse

import jax
import jax.numpy as jnp
import numpy as np
from disk_ae_shared import encode_by_model_type, load_checkpoint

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


def conv2d_stride2_k4_p1(x, params):
    y = jax.lax.conv_general_dilated(
        x,
        params["w"],
        window_strides=(2, 2),
        padding=((1, 1), (1, 1)),
        dimension_numbers=("NHWC", "HWIO", "NHWC"),
    )
    return y + params["b"]


def encode_mlp(params, x):
    if "enc_shared" in params:
        h = mlp_forward(params["enc_shared"], x, final_sigmoid=False)
        return mlp_forward(params["enc_mu"], h, final_sigmoid=False)  # VAE mean
    return mlp_forward(params["enc"], x, final_sigmoid=False)


def encode_conv(params, x_flat, p):
    bsz = x_flat.shape[0]
    x = x_flat.reshape((bsz, p, p, 1))
    h = jax.nn.relu(conv2d_stride2_k4_p1(x, params["enc_conv1"]))
    h = jax.nn.relu(conv2d_stride2_k4_p1(h, params["enc_conv2"]))
    h = jax.nn.relu(conv2d_stride2_k4_p1(h, params["enc_conv3"]))
    h = jax.nn.relu(conv2d_stride2_k4_p1(h, params["enc_conv4"]))
    h_flat = h.reshape((bsz, -1))
    if "enc_mu" in params:
        return h_flat @ params["enc_mu"]["w"] + params["enc_mu"]["b"]  # VAE mean
    return h_flat @ params["enc_fc"]["w"] + params["enc_fc"]["b"]


def pca_2d(z):
    zc = z - np.mean(z, axis=0, keepdims=True)
    u, s, _ = np.linalg.svd(zc, full_matrices=False)
    z2 = u[:, :2] * s[:2]
    return z2


def pca_3d(z):
    zc = z - np.mean(z, axis=0, keepdims=True)
    u, s, _ = np.linalg.svd(zc, full_matrices=False)
    k = min(3, u.shape[1], s.shape[0])
    z3 = np.zeros((z.shape[0], 3), dtype=np.float32)
    if k > 0:
        z3[:, :k] = (u[:, :k] * s[:k]).astype(np.float32)
    return z3


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=str, default="disk_ae_model_ep3000.npz")
    parser.add_argument("--dataset-path", type=str, default="disk_ae_dataset.npz")
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--max-samples", type=int, default=0, help="0 means use all")
    parser.add_argument("--output-prefix", type=str, default="encoded_dataset")
    parser.add_argument("--plot", action="store_true")
    args = parser.parse_args()

    model_path = Path(args.model_path)
    dataset_path = Path(args.dataset_path)
    bundle = load_checkpoint(model_path=model_path, dataset_path=dataset_path)
    data = bundle["data"]
    model_type = bundle["model_type"]
    p = int(bundle["p"])
    x_all = np.asarray(data["X"], dtype=np.float32)
    disk_centers = np.asarray(data["disk_centers"], dtype=np.float32)
    params = bundle["params"]

    if args.max_samples > 0:
        n = min(int(args.max_samples), x_all.shape[0])
        x_all = x_all[:n]
        disk_centers = disk_centers[:n]

    n_samples = x_all.shape[0]
    batch_size = int(args.batch_size)
    z_list = []

    print(f"Encoding dataset with model_type={model_type}, samples={n_samples}")
    for s in range(0, n_samples, batch_size):
        e = min(s + batch_size, n_samples)
        xb = jnp.asarray(x_all[s:e], dtype=jnp.float32)
        z_b = encode_by_model_type(params, model_type, xb, p)
        z_list.append(np.asarray(z_b, dtype=np.float32))

    z = np.concatenate(z_list, axis=0)  # (N, latent_dim)
    z2 = pca_2d(z)
    z3 = pca_3d(z)
    latent_dim = z.shape[1]

    out_prefix = Path(args.output_prefix)
    out_npz = out_prefix.with_suffix(".npz")
    np.savez_compressed(
        out_npz,
        Z=z,
        Z_pca2=z2,
        Z_pca3=z3,
        disk_centers=disk_centers,
        model_type=np.asarray(model_type),
        latent_dim=np.asarray(latent_dim),
        p=np.asarray(p),
    )
    print(f"Saved encoded dataset: {out_npz.resolve()}")

    if args.plot and plt is not None:
        fig = plt.figure(figsize=(12, 5), constrained_layout=True)
        ax0 = fig.add_subplot(1, 2, 1, projection="3d")
        sc0 = ax0.scatter(
            z3[:, 0], z3[:, 1], z3[:, 2], c=disk_centers[:, 0], s=6, cmap="viridis"
        )
        ax0.set_title("Encoded dataset (PCA to 3D)")
        ax0.set_xlabel("PC1")
        ax0.set_ylabel("PC2")
        ax0.set_zlabel("PC3")
        fig.colorbar(sc0, ax=ax0, label="disk center x", shrink=0.7)

        if latent_dim >= 3:
            d1, d2, d3 = 0, 1, 2
        elif latent_dim == 2:
            d1, d2, d3 = 0, 1, 1
        else:
            d1, d2, d3 = 0, 0, 0
        ax1 = fig.add_subplot(1, 2, 2, projection="3d")
        sc1 = ax1.scatter(
            z[:, d1], z[:, d2], z[:, d3], c=disk_centers[:, 1], s=6, cmap="plasma"
        )
        ax1.set_title(f"Latent dims ({d1}, {d2}, {d3})")
        ax1.set_xlabel(f"z[{d1}]")
        ax1.set_ylabel(f"z[{d2}]")
        ax1.set_zlabel(f"z[{d3}]")
        fig.colorbar(sc1, ax=ax1, label="disk center y", shrink=0.7)

        out_png = out_prefix.with_suffix(".png")
        plt.savefig(out_png, dpi=150)
        print(f"Saved latent plot: {out_png.resolve()}")
        plt.show()
    elif args.plot:
        print("Plot requested, but matplotlib is not installed.")


if __name__ == "__main__":
    main()
