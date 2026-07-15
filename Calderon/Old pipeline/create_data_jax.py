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
    """
    Sobol points in [-1,1]^na, matching MATLAB generatePoints.
    Falls back to uniform sampling if scipy is unavailable.
    """
    if qmc is not None:
        sampler = qmc.Sobol(d=na, scramble=True, seed=seed)
        pts01 = sampler.random(n=j_count)
    else:
        rng = np.random.default_rng(seed)
        pts01 = rng.random((j_count, na))
    return (2.0 * pts01 - 1.0).astype(dtype_np)


def solve_system_single_rhs(a_cells, b_vec, m_vec, a_j):
    # A(a) = A0 + sum_i a_i A_i
    a = a_cells[0] + jnp.tensordot(a_j, a_cells[1:], axes=(0, 0))
    k = a.shape[0]
    aug = jnp.zeros((k + 1, k + 1), dtype=a.dtype)
    aug = aug.at[:k, :k].set(a)
    aug = aug.at[:k, k].set(m_vec)
    aug = aug.at[k, :k].set(m_vec)

    rhs = jnp.concatenate([b_vec, jnp.zeros((1,), dtype=b_vec.dtype)], axis=0)
    sol = jnp.linalg.solve(aug, rhs)
    return sol[:k]


@jax.jit
def solve_many_samples(a_cells, b_vec, m_vec, a_samples):
    """QPAT-like compiled sample loop using lax.scan."""

    def scan_body(carry, a_j):
        u_j = solve_system_single_rhs(a_cells, b_vec, m_vec, a_j)
        return carry, u_j

    _, u_rows = jax.lax.scan(scan_body, None, a_samples)  # (J, K)
    return u_rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--j-count", type=int, default=1000)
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
    b_vec = jnp.asarray(data["b_vec"], dtype=dtype)  # (K,)
    m_vec = jnp.asarray(data["m_vec"], dtype=dtype)  # (K,)
    nodes = np.asarray(data["nodes"])
    elements = np.asarray(data["elements"])
    boundary_edges = np.asarray(data["boundary_edges"])

    na = int(data["na"])
    j_count = int(args.j_count)

    a_samples = generate_points(na=na, j_count=j_count, dtype_np=dtype_np, seed=args.seed)
    a_samples_jax = jnp.asarray(a_samples, dtype=dtype)

    print(f"Solving {j_count} FEM systems (single RHS, compiled scan)...")
    u_jax = solve_many_samples(a_cells, b_vec, m_vec, a_samples_jax)
    # Synchronize once and transfer once.
    u = np.asarray(u_jax, dtype=dtype_np)

    out_path = Path("DataSet_jax_full.npz")
    np.savez_compressed(
        out_path,
        a=np.asarray(a_samples, dtype=dtype_np),
        U=u,
        J=np.asarray(j_count),
        A_cells=np.asarray(a_cells, dtype=dtype_np),
        b_vec=np.asarray(b_vec, dtype=dtype_np),
        m_vec=np.asarray(m_vec, dtype=dtype_np),
        nodes=nodes,
        elements=elements,
        boundary_edges=boundary_edges,
        use_double_precision=np.asarray(use_double_precision),
    )
    print(f"Saved {out_path.resolve()}")


if __name__ == "__main__":
    main()
