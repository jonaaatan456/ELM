from pathlib import Path
from functools import partial
import argparse

import jax
import jax.numpy as jnp
import numpy as np


@jax.jit
def solve_augmented_multi_rhs(a_cells, b_mat, m_vec, a_vec):
    """Solve the Neumann FEM system for all RHS columns."""
    a = a_cells[0] + jnp.tensordot(a_vec, a_cells[1:], axes=(0, 0))
    k = a.shape[0]
    l_count = b_mat.shape[1]

    aug = jnp.zeros((k + 1, k + 1), dtype=a.dtype)
    aug = aug.at[:k, :k].set(a)
    aug = aug.at[:k, k].set(m_vec)
    aug = aug.at[k, :k].set(m_vec)

    rhs = jnp.concatenate([b_mat, jnp.zeros((1, l_count), dtype=b_mat.dtype)], axis=0)
    sol = jnp.linalg.solve(aug, rhs)
    return sol[:k, :]  # (K, L)


@partial(jax.jit, static_argnums=(4,))
def build_boundary_mass_and_obs(nodes, boundary_edges, boundary_nodes, u_true, quad_order):
    """
    Build:
      M_boundary: (Nb, Nb)
      B_obs:      (Nb, L)
    matching MATLAB's MassMatrixBoundary + assemble_boundary_load.
    """
    nb = boundary_nodes.shape[0]
    l_count = u_true.shape[1]
    n_nodes = nodes.shape[0]

    # global -> boundary local index map
    g2b = jnp.full((n_nodes,), -1, dtype=jnp.int32)
    g2b = g2b.at[boundary_nodes].set(jnp.arange(nb, dtype=jnp.int32))

    i = boundary_edges[:, 0]
    j = boundary_edges[:, 1]
    ii = g2b[i]
    jj = g2b[j]

    xi = nodes[i, 0]
    yi = nodes[i, 1]
    xj = nodes[j, 0]
    yj = nodes[j, 1]
    edge_len = jnp.sqrt((xj - xi) ** 2 + (yj - yi) ** 2)

    # Boundary mass matrix (exact for P1 on an edge)
    m_bnd = jnp.zeros((nb, nb), dtype=nodes.dtype)
    diag = edge_len / 3.0
    off = edge_len / 6.0
    m_bnd = m_bnd.at[ii, ii].add(diag)
    m_bnd = m_bnd.at[jj, jj].add(diag)
    m_bnd = m_bnd.at[ii, jj].add(off)
    m_bnd = m_bnd.at[jj, ii].add(off)

    # Quadrature settings (to mirror MATLAB assemble_boundary_load)
    if quad_order == 1:
        q = jnp.array([0.5], dtype=nodes.dtype)
        w = jnp.array([1.0], dtype=nodes.dtype)
    elif quad_order == 2:
        q = jnp.array([0.211324865405187, 0.788675134594813], dtype=nodes.dtype)
        w = jnp.array([0.5, 0.5], dtype=nodes.dtype)
    else:
        q = jnp.array([0.0, 0.5, 1.0], dtype=nodes.dtype)
        w = jnp.array([1.0 / 6.0, 4.0 / 6.0, 1.0 / 6.0], dtype=nodes.dtype)

    # U_true values at edge endpoints for all L data sets
    ui = u_true[i, :]  # (Ne, L)
    uj = u_true[j, :]  # (Ne, L)

    b_obs = jnp.zeros((nb, l_count), dtype=nodes.dtype)
    for m in range(q.shape[0]):
        t = q[m]
        phi_i = 1.0 - t
        phi_j = t
        weight = w[m] * edge_len  # (Ne,)

        # g is piecewise linear interpolation of FEM solution on edge
        gq = (1.0 - t) * ui + t * uj  # (Ne, L)
        contrib_i = (weight * phi_i)[:, None] * gq
        contrib_j = (weight * phi_j)[:, None] * gq

        b_obs = b_obs.at[ii, :].add(contrib_i)
        b_obs = b_obs.at[jj, :].add(contrib_j)

    return m_bnd, b_obs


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
    if not matrices_path.exists():
        raise FileNotFoundError(
            "Matrices_jax.npz not found. Run calderon_script_jax.py first."
        )

    data = np.load(matrices_path, allow_pickle=False)

    nodes = jnp.asarray(data["nodes"], dtype=dtype)
    boundary_edges = jnp.asarray(data["boundary_edges"], dtype=jnp.int32)
    a_cells = jnp.asarray(data["A_cells"], dtype=dtype)  # (Na+1,K,K)
    b_mat = jnp.asarray(data["b_mat"], dtype=dtype)  # (K,L)
    m_vec = jnp.asarray(data["m_vec"], dtype=dtype)  # (K,)
    na = int(data["na"])

    boundary_nodes = jnp.asarray(np.unique(np.asarray(boundary_edges).reshape(-1)), dtype=jnp.int32)

    # MATLAB: a_true = 1.9*rand(1,Na)-1.9/2  -> uniform in [-0.95, 0.95]
    key = jax.random.PRNGKey(0)
    a_true = jax.random.uniform(key, (na,), minval=-0.95, maxval=0.95, dtype=dtype)

    print("Computing true FEM boundary observations...")
    u_true = solve_augmented_multi_rhs(a_cells, b_mat, m_vec, a_true)  # (K,L)

    print("Precomputing boundary mass matrix and observation vectors...")
    quad_order = 3
    m_boundary, b_obs = build_boundary_mass_and_obs(
        nodes, boundary_edges, boundary_nodes, u_true, quad_order
    )

    out_path = Path("PreComputed_jax.npz")
    np.savez_compressed(
        out_path,
        M_boundary=np.asarray(m_boundary, dtype=dtype_np),
        B_obs=np.asarray(b_obs, dtype=dtype_np),
        U_true_boundary=np.asarray(u_true[boundary_nodes, :].T, dtype=dtype_np),
        a_true=np.asarray(a_true, dtype=dtype_np),
        boundary_nodes=np.asarray(boundary_nodes, dtype=np.int32),
        use_double_precision=np.asarray(use_double_precision),
    )
    print(f"Saved {out_path.resolve()}")


if __name__ == "__main__":
    main()
