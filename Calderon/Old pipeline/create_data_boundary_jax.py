from pathlib import Path
import argparse

import jax
import jax.numpy as jnp
import numpy as np

try:
    from scipy.stats import qmc
except ImportError:  # pragma: no cover
    qmc = None


def generate_points(na: int, j_count: int, dtype_np, seed: int = 0):
    if qmc is not None:
        sampler = qmc.Sobol(d=na, scramble=True, seed=seed)
        pts01 = sampler.random(n=j_count)
    else:
        rng = np.random.default_rng(seed)
        pts01 = rng.random((j_count, na))
    return (2.0 * pts01 - 1.0).astype(dtype_np)


@jax.jit
def solve_system_multi_rhs(a_cells, b_mat, m_vec, a_j):
    # A(a) = A0 + sum_i a_i A_i
    a = a_cells[0] + jnp.tensordot(a_j, a_cells[1:], axes=(0, 0))
    k = a.shape[0]
    l_count = b_mat.shape[1]

    aug = jnp.zeros((k + 1, k + 1), dtype=a.dtype)
    aug = aug.at[:k, :k].set(a)
    aug = aug.at[:k, k].set(m_vec)
    aug = aug.at[k, :k].set(m_vec)

    rhs = jnp.concatenate([b_mat, jnp.zeros((1, l_count), dtype=b_mat.dtype)], axis=0)
    sol = jnp.linalg.solve(aug, rhs)
    return sol[:k, :]  # (K, L)


@jax.jit
def solve_many_samples_boundary(a_cells, b_mat, m_vec, boundary_nodes, a_samples):
    """QPAT-like compiled sample loop using lax.scan."""

    def scan_body(carry, a_j):
        u_all = solve_system_multi_rhs(a_cells, b_mat, m_vec, a_j)  # (K,L)
        u_bnd = u_all[boundary_nodes, :].T  # (L,Nbnd)
        return carry, u_bnd

    _, u_stack = jax.lax.scan(scan_body, None, a_samples)  # (J, L, Nbnd)
    return jnp.transpose(u_stack, (1, 0, 2))  # (L, J, Nbnd)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--j-count", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--use-double-precision", action="store_true")
    args = parser.parse_args()

    use_double_precision = bool(args.use_double_precision)
    jax.config.update("jax_enable_x64", use_double_precision)
    dtype = jnp.float64 if use_double_precision else jnp.float32
    dtype_np = np.float64 if use_double_precision else np.float32
    print(f"Double precision: {'ON (float64)' if use_double_precision else 'OFF (float32)'}")

    data_path = Path("Matrices_jax.npz")
    if not data_path.exists():
        raise FileNotFoundError(
            "Matrices_jax.npz not found. Run calderon_script_jax.py first."
        )

    data = np.load(data_path, allow_pickle=False)
    a_cells = jnp.asarray(data["A_cells"], dtype=dtype)  # (Na+1, K, K)
    b_mat = jnp.asarray(data["b_mat"], dtype=dtype)  # (K, L)
    m_vec = jnp.asarray(data["m_vec"], dtype=dtype)  # (K,)
    boundary_edges = np.asarray(data["boundary_edges"])

    na = int(data["na"])
    j_count = int(args.j_count)

    boundary_nodes = np.unique(boundary_edges.reshape(-1)).astype(np.int32)
    boundary_nodes_jax = jnp.asarray(boundary_nodes)
    l_count = int(b_mat.shape[1])

    a_samples = generate_points(na=na, j_count=j_count, dtype_np=dtype_np, seed=args.seed)
    a_samples_jax = jnp.asarray(a_samples, dtype=dtype)

    print(
        f"Solving {j_count} FEM systems ({l_count} RHS each, boundary only, compiled scan)..."
    )
    u_cells_jax = solve_many_samples_boundary(
        a_cells, b_mat, m_vec, boundary_nodes_jax, a_samples_jax
    )
    # Synchronize once and transfer once.
    u_cells = np.asarray(u_cells_jax, dtype=dtype_np)

    out_path = Path("DataSet_jax_boundary.npz")
    np.savez_compressed(
        out_path,
        a=np.asarray(a_samples, dtype=dtype_np),
        U_cells=u_cells,
        boundary_nodes=boundary_nodes,
        J=np.asarray(j_count),
        use_double_precision=np.asarray(use_double_precision),
    )
    print(f"Saved {out_path.resolve()}")


if __name__ == "__main__":
    main()
