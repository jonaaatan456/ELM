from pathlib import Path
import argparse

import jax
import jax.numpy as jnp
import numpy as np
from autoencoder.autoencoder_shared import load_checkpoint

def generate_network_parameters(
    m_hidden: int, z_samples: jnp.ndarray, key, pc_distribution: str = "uniform"
):
    """
    Random-feature ELM setup in latent space.
    z_samples: (J, Nz)
    returns:
      b:      (M, Nz)
      c:      (M,)
      m_relu: (J, M)
    """
    _, nz = z_samples.shape
    key_b, key_pc = jax.random.split(key)

    b = jax.random.normal(key_b, shape=(m_hidden, nz))
    b = b / jnp.maximum(jnp.linalg.norm(b, axis=1, keepdims=True), 1e-12)

    if pc_distribution == "uniform":
        pc = jax.random.uniform(
            key_pc, shape=(m_hidden, nz), minval=-1.0, maxval=1.0
        )
    elif pc_distribution == "normal":
        print("Using normal distribution for random feature centers pc.")
        pc = jax.random.normal(key_pc, shape=(m_hidden, nz))
    else:
        raise ValueError(
            f"Unsupported pc distribution: {pc_distribution}. Use 'uniform' or 'normal'."
        )
    c = -jnp.sum(b * pc, axis=1)  # (M,)

    m_relu = jnp.maximum(z_samples @ b.T + c[None, :], 0.0)  # (J, M)
    return b, c, m_relu

@jax.jit
def train_network_all(m_relu: jnp.ndarray, u_cells: jnp.ndarray):
    """
    Train all boundary ELMs with one shared KKT solve.
    m_relu: (J, M)
    u_cells: (L, J, Nbnd)
    returns:
      W_all: (L, M, Nbnd)
      v_all: (L, Nbnd)
    """
    n = m_relu.shape[0]  # J
    l_count = u_cells.shape[0]
    nbnd = u_cells.shape[2]
    one_n = jnp.ones((n, 1), dtype=m_relu.dtype)

    a = jnp.block(
        [
            [m_relu @ m_relu.T, one_n],
            [one_n.T, jnp.zeros((1, 1), dtype=m_relu.dtype)],
        ]
    )  # (J+1, J+1)

    # (L, J, Nbnd) -> (J, L*Nbnd)
    u_flat = jnp.transpose(u_cells, (1, 0, 2)).reshape(n, l_count * nbnd)
    rhs = jnp.concatenate(
        [u_flat, jnp.zeros((1, l_count * nbnd), dtype=u_flat.dtype)], axis=0
    )

    x = jnp.linalg.solve(a, rhs)  # (J+1, L*Nbnd)
    lam_flat = x[:n, :]
    v_flat = x[n, :]

    lam = lam_flat.reshape(n, l_count, nbnd)  # (J, L, Nbnd)
    w = jnp.tensordot(m_relu.T, lam, axes=(1, 0))  # (M, L, Nbnd)
    w_all = jnp.transpose(w, (1, 0, 2))  # (L, M, Nbnd)
    v_all = v_flat.reshape(l_count, nbnd)
    return w_all, v_all


def encode_in_batches(model_obj, x_images, batch_size, model_dtype=None):
    n = int(x_images.shape[0])
    z_batches = []
    for s in range(0, n, batch_size):
        e = min(s + batch_size, n)
        xb = x_images[s:e]
        if model_dtype is not None:
            xb = xb.astype(model_dtype)
        z_batches.append(np.asarray(model_obj.encode(xb)))
    return np.concatenate(z_batches, axis=0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--use-double-precision", action="store_true")
    parser.add_argument("--dataset-path", type=str, default="Dataset_boundary.npz")
    parser.add_argument("--out", type=str, default="ELM_boundary_latent.npz")
    parser.add_argument("--hidden-multiplier", type=int, default=4)
    parser.add_argument("--seed", type=int, default=12515)
    parser.add_argument("--vae-model-path", type=str, default=None)
    parser.add_argument("--encode-batch-size", type=int, default=512)
    parser.add_argument(
        "--pc-distribution",
        type=str,
        choices=["uniform", "normal"],
        default="normal",
        help="Distribution for random feature centers pc.",
    )
    args = parser.parse_args()

    use_double_precision = bool(args.use_double_precision)
    jax.config.update("jax_enable_x64", use_double_precision)
    dtype = jnp.float64 if use_double_precision else jnp.float32
    dtype_np = np.float64 if use_double_precision else np.float32
    print(
        f"Double precision: {'ON (float64)' if use_double_precision else 'OFF (float32)'}"
    )

    dataset_path = Path(args.dataset_path)
    if not dataset_path.exists():
        raise FileNotFoundError(
            f"{dataset_path} not found. Run latent_create_data_boundary_jax.py first."
        )

    dataset = np.load(dataset_path, allow_pickle=False)
    if "U_cells" not in dataset:
        raise KeyError("Dataset does not contain 'U_cells'.")
    if "z_latent" in dataset:
        z = jnp.asarray(dataset["z_latent"], dtype=dtype)  # (J, Nz)
    else:
        if "a" not in dataset:
            raise KeyError("Dataset must contain either 'z_latent' or raw 'a'.")
        vae_model_path = args.vae_model_path
        if vae_model_path is None:
            if "vae_model_path" in dataset:
                vae_model_path = str(dataset["vae_model_path"])
            else:
                raise ValueError(
                    "Dataset has raw 'a' only; provide --vae-model-path to encode."
                )
        vae_model_path = Path(vae_model_path)
        if not vae_model_path.exists():
            raise FileNotFoundError(f"VAE model not found: {vae_model_path}")
        ckpt = load_checkpoint(vae_model_path)
        model_obj = ckpt["model_obj"]
        p_data = int(dataset["P"]) if "P" in dataset else int(round(np.sqrt(dataset["a"].shape[1])))
        if int(model_obj.p) != p_data:
            raise ValueError(
                f"VAE grid mismatch: model p={int(model_obj.p)} but dataset P={p_data}."
            )
        print("Encoding raw dataset parameters to latent space...")
        a_raw = np.asarray(dataset["a"], dtype=dtype_np)
        model_param_dtype = jax.tree_util.tree_leaves(model_obj.params)[0].dtype
        z = jnp.asarray(
            encode_in_batches(
                model_obj=model_obj,
                x_images=a_raw,
                batch_size=max(1, int(args.encode_batch_size)),
                model_dtype=model_param_dtype,
            ),
            dtype=dtype,
        )
    u_cells = jnp.asarray(dataset["U_cells"], dtype=dtype)  # (L, J, Nbnd)

    j_count = int(z.shape[0])
    nz = int(z.shape[1])
    hidden_multiplier = int(args.hidden_multiplier)
    if hidden_multiplier <= 0:
        raise ValueError("--hidden-multiplier must be positive.")
    m_hidden = hidden_multiplier * j_count
    l_count = int(u_cells.shape[0])
    nbnd = int(u_cells.shape[2])

    if int(u_cells.shape[1]) != j_count:
        raise ValueError(
            f"Mismatch: z_latent has J={j_count}, but U_cells has J={u_cells.shape[1]}."
        )

    print(
        f"Generating random latent ELM features (J={j_count}, Nz={nz}, M={m_hidden})..."
    )
    key = jax.random.PRNGKey(int(args.seed))
    b, c, m_relu = generate_network_parameters(
        m_hidden=m_hidden,
        z_samples=z,
        key=key,
        pc_distribution=str(args.pc_distribution),
    )

    print(
        f"Training one latent ELM per Neumann data (L={l_count}, shared batched solve)..."
    )
    w_all_jax, v_all_jax = train_network_all(m_relu, u_cells)
    w_all = np.asarray(w_all_jax, dtype=dtype_np)
    v_all = np.asarray(v_all_jax, dtype=dtype_np)

    out_path = Path(args.out)
    np.savez_compressed(
        out_path,
        W_cells=w_all,  # (L, M, Nbnd)
        v_cell=v_all,  # (L, Nbnd)
        b=np.asarray(b, dtype=dtype_np),  # (M, Nz)
        c=np.asarray(c, dtype=dtype_np),  # (M,)
        M=np.asarray(m_hidden),
        Nz=np.asarray(nz),
        J=np.asarray(j_count),
        L=np.asarray(l_count),
        Nbnd=np.asarray(nbnd),
        hidden_multiplier=np.asarray(hidden_multiplier),
        pc_distribution=np.asarray(str(args.pc_distribution)),
        use_double_precision=np.asarray(use_double_precision),
    )
    print(f"Saved {out_path.resolve()}")


if __name__ == "__main__":
    main()
