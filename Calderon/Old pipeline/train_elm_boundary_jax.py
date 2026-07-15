from pathlib import Path
import argparse

import jax
import jax.numpy as jnp
import numpy as np

def generate_network_parameters(m_hidden: int, a_samples: jnp.ndarray, key):
    """
    MATLAB equivalent:
      b=randn(M,Na); b=b./vecnorm(b,2,2);
      pc=2*rand(M,Na)-1;
      c=dot(-b',pc');
      M_ReLU=max(a*b'+c, 0)
    """
    _, na = a_samples.shape
    key_b, key_pc = jax.random.split(key)

    b = jax.random.normal(key_b, shape=(m_hidden, na))
    b = b / jnp.maximum(jnp.linalg.norm(b, axis=1, keepdims=True), 1e-12)

    pc = jax.random.uniform(
        key_pc, shape=(m_hidden, na), minval=-1.0, maxval=1.0
    )
    c = -jnp.sum(b * pc, axis=1)  # (M,)

    m_relu = jnp.maximum(a_samples @ b.T + c[None, :], 0.0)  # (J, M)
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

    # Flatten all outputs into one multi-RHS solve:
    # (L, J, Nbnd) -> (J, L*Nbnd)
    u_flat = jnp.transpose(u_cells, (1, 0, 2)).reshape(n, l_count * nbnd)
    rhs = jnp.concatenate([u_flat, jnp.zeros((1, l_count * nbnd), dtype=u_flat.dtype)], axis=0)

    x = jnp.linalg.solve(a, rhs)  # (J+1, L*Nbnd)
    lam_flat = x[:n, :]
    v_flat = x[n, :]

    lam = lam_flat.reshape(n, l_count, nbnd)  # (J, L, Nbnd)
    # (M, J) x (J, L, Nbnd) -> (M, L, Nbnd)
    w = jnp.tensordot(m_relu.T, lam, axes=(1, 0))
    w_all = jnp.transpose(w, (1, 0, 2))  # (L, M, Nbnd)
    v_all = v_flat.reshape(l_count, nbnd)
    return w_all, v_all


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--use-double-precision", action="store_true")
    args = parser.parse_args()

    use_double_precision = bool(args.use_double_precision)
    jax.config.update("jax_enable_x64", use_double_precision)
    dtype = jnp.float64 if use_double_precision else jnp.float32
    dtype_np = np.float64 if use_double_precision else np.float32
    print(f"Double precision: {'ON (float64)' if use_double_precision else 'OFF (float32)'}")

    matrices_path = Path("Matrices_jax.npz")
    dataset_path = Path("DataSet_jax_boundary.npz")
    if not matrices_path.exists():
        raise FileNotFoundError(
            "Matrices_jax.npz not found. Run calderon_script_jax.py first."
        )
    if not dataset_path.exists():
        raise FileNotFoundError(
            "DataSet_jax_boundary.npz not found. Run create_data_boundary_jax.py first."
        )

    matrices = np.load(matrices_path, allow_pickle=False)
    dataset = np.load(dataset_path, allow_pickle=False)

    na = int(matrices["na"])
    a = jnp.asarray(dataset["a"], dtype=dtype)  # (J, Na)
    u_cells = jnp.asarray(dataset["U_cells"], dtype=dtype)  # (L, J, Nbnd)

    j_count = int(a.shape[0])
    m_hidden = 4 * j_count
    l_count = int(u_cells.shape[0])
    nbnd = int(u_cells.shape[2])

    if a.shape[1] != na:
        raise ValueError(
            f"Dimension mismatch: a has Na={a.shape[1]}, expected {na} from matrices."
        )

    print("Generating random ELM features...")
    key = jax.random.PRNGKey(0)
    b, c, m_relu = generate_network_parameters(m_hidden=m_hidden, a_samples=a, key=key)

    print(f"Training one ELM per Neumann data (L={l_count}, shared batched solve)...")
    w_all_jax, v_all_jax = train_network_all(m_relu, u_cells)
    w_all = np.asarray(w_all_jax, dtype=dtype_np)
    v_all = np.asarray(v_all_jax, dtype=dtype_np)

    out_path = Path("Network_boundary_jax.npz")
    np.savez_compressed(
        out_path,
        W_cells=w_all,  # (L, M, Nbnd)
        v_cell=v_all,  # (L, Nbnd)
        b=np.asarray(b, dtype=dtype_np),  # (M, Na)
        c=np.asarray(c, dtype=dtype_np),  # (M,)
        M=np.asarray(m_hidden),
        Na=np.asarray(na),
        J=np.asarray(j_count),
        L=np.asarray(l_count),
        use_double_precision=np.asarray(use_double_precision),
    )
    print(f"Saved {out_path.resolve()}")

if __name__ == "__main__":
    main()
