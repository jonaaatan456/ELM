"""Find assemble_matrices settings that reproduce dataset FEM labels (sample 0)."""
from __future__ import annotations

import sys
from pathlib import Path

import jax.numpy as jnp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from assemble_matrices import (
    assemble_neumann_rhs,
    generate_structured_mesh,
    precompute_compact_stiffness_data,
)


def solve_boundary(
    elements,
    grad_inner,
    coeff0,
    quad_coeff,
    pixel_idx,
    b_mat,
    m_vec,
    boundary_nodes,
    a_j,
) -> np.ndarray:
    a_e = coeff0 + jnp.sum(quad_coeff * a_j[pixel_idx], axis=1)
    num_nodes = m_vec.shape[0]
    a = jnp.zeros((num_nodes, num_nodes), dtype=grad_inner.dtype)
    for i_local in range(3):
        ii = elements[:, i_local]
        for j_local in range(3):
            jj = elements[:, j_local]
            a = a.at[ii, jj].add(a_e * grad_inner[:, i_local, j_local])
    l_count = b_mat.shape[1]
    aug = jnp.zeros((num_nodes + 1, num_nodes + 1), dtype=a.dtype)
    aug = aug.at[:num_nodes, :num_nodes].set(a)
    aug = aug.at[:num_nodes, num_nodes].set(m_vec)
    aug = aug.at[num_nodes, :num_nodes].set(m_vec)
    rhs = jnp.concatenate([b_mat, jnp.zeros((1, l_count), dtype=b_mat.dtype)], axis=0)
    sol = jnp.linalg.solve(aug, rhs)
    return np.asarray(sol[:num_nodes, :][boundary_nodes, :].T, dtype=np.float64)


def main() -> None:
    base = Path(__file__).resolve().parent
    mat = np.load(base / "Matrices.npz", allow_pickle=False)
    ds = np.load(base / "Dataset_grf_crack_boundary.npz", allow_pickle=False)

    p = int(mat["p"])
    nx = int(mat["nx"])
    ny = int(mat["ny"])
    l_count = int(mat["l_count"])
    nodes, elements, boundary_edges = generate_structured_mesh(nx, ny)
    nodes = nodes.astype(jnp.float32)
    elements = jnp.asarray(elements, dtype=jnp.int32)
    boundary_nodes = jnp.asarray(ds["boundary_nodes"], dtype=jnp.int32)
    m_vec = jnp.asarray(mat["m_vec"], dtype=jnp.float32)
    a_fem0 = jnp.asarray(ds["a_fem"][0], dtype=jnp.float32).reshape(-1)
    u_stored = np.asarray(ds["U_cells"][:, 0, :], dtype=np.float64)

    best_rel = float("inf")
    best_cfg: dict | None = None

    for sigma0 in (0.0, 0.05, 1.0, 1.5):
        for quad_order in (1, 2, 3):
            for include_opp in (False, True):
                if include_opp and (l_count < 2 or (l_count - 2) % 2 != 0):
                    continue
                if not include_opp and l_count % 2 != 0:
                    continue
                for boundary_quad_order in (1, 2, 3, 4):
                    grad_inner, _, quad_coeff, pixel_idx = precompute_compact_stiffness_data(
                        nodes, elements, p=p, quad_order=quad_order
                    )
                    coeff0 = jnp.asarray(sigma0, dtype=jnp.float32) * jnp.sum(quad_coeff, axis=1)
                    b_mat = assemble_neumann_rhs(
                        nodes,
                        boundary_edges,
                        l_count,
                        boundary_quad_order,
                        include_opp,
                    )
                    u_hat = solve_boundary(
                        elements,
                        grad_inner,
                        coeff0,
                        quad_coeff,
                        pixel_idx,
                        b_mat,
                        m_vec,
                        boundary_nodes,
                        a_fem0,
                    )
                    rel = float(np.linalg.norm(u_hat - u_stored) / np.linalg.norm(u_stored))
                    if rel < best_rel:
                        best_rel = rel
                        best_cfg = {
                            "sigma0": sigma0,
                            "quad_order": quad_order,
                            "include_opposite": include_opp,
                            "boundary_quad_order": boundary_quad_order,
                        }
                    if rel < 1e-4:
                        print("MATCH:", best_cfg, "rel=", rel)
                        return

    print("Best config:", best_cfg, "rel_err=", best_rel)

    # Also test current Matrices.npz contents directly
    u_cur = solve_boundary(
        elements,
        jnp.asarray(mat["grad_inner"], dtype=jnp.float32),
        jnp.asarray(mat["coeff0"], dtype=jnp.float32),
        jnp.asarray(mat["quad_coeff"], dtype=jnp.float32),
        jnp.asarray(mat["pixel_idx"], dtype=jnp.int32),
        jnp.asarray(mat["b_mat"], dtype=jnp.float32),
        m_vec,
        boundary_nodes,
        a_fem0,
    )
    rel_cur = float(np.linalg.norm(u_cur - u_stored) / np.linalg.norm(u_stored))
    print("Current Matrices.npz rel_err=", rel_cur)


if __name__ == "__main__":
    main()
