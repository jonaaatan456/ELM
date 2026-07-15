import math
from pathlib import Path
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np


def generate_structured_mesh(nx: int, ny: int):
    """Generate a structured triangular mesh on [-1, 1]^2."""
    x = jnp.linspace(-1.0, 1.0, nx + 1)
    y = jnp.linspace(-1.0, 1.0, ny + 1)
    xx, yy = jnp.meshgrid(x, y, indexing="xy")
    nodes = jnp.stack([xx.reshape(-1), yy.reshape(-1)], axis=1)

    def node_id(ix: int, iy: int) -> int:
        return iy * (nx + 1) + ix

    tris = []
    for iy in range(ny):
        for ix in range(nx):
            n00 = node_id(ix, iy)
            n10 = node_id(ix + 1, iy)
            n01 = node_id(ix, iy + 1)
            n11 = node_id(ix + 1, iy + 1)
            tris.append([n00, n10, n11])
            tris.append([n00, n11, n01])
    elements = jnp.array(tris, dtype=jnp.int32)

    edges = []
    for ix in range(nx):
        edges.append([node_id(ix, 0), node_id(ix + 1, 0)])  # bottom
        edges.append([node_id(ix, ny), node_id(ix + 1, ny)])  # top
    for iy in range(ny):
        edges.append([node_id(0, iy), node_id(0, iy + 1)])  # left
        edges.append([node_id(nx, iy), node_id(nx, iy + 1)])  # right
    boundary_edges = jnp.array(edges, dtype=jnp.int32)
    return nodes, elements, boundary_edges


def triangle_quadrature(order: int):
    if order == 1:
        p = jnp.array([[1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0]])
        w = jnp.array([1.0])
    elif order == 2:
        p = jnp.array(
            [
                [0.5, 0.5, 0.0],
                [0.5, 0.0, 0.5],
                [0.0, 0.5, 0.5],
            ]
        )
        w = jnp.array([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0])
    elif order == 3:
        p = jnp.array(
            [
                [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0],
                [0.6, 0.2, 0.2],
                [0.2, 0.6, 0.2],
                [0.2, 0.2, 0.6],
            ]
        )
        w = jnp.array([-27.0 / 48.0, 25.0 / 48.0, 25.0 / 48.0, 25.0 / 48.0])
    else:
        raise ValueError("Unsupported quadrature order")
    return w, p


@jax.jit
def _element_geometry(nodes, elements):
    coords = nodes[elements]  # (Ne,3,2)
    x = coords[:, :, 0]
    y = coords[:, :, 1]

    area = 0.5 * jnp.abs(
        x[:, 0] * (y[:, 1] - y[:, 2])
        + x[:, 1] * (y[:, 2] - y[:, 0])
        + x[:, 2] * (y[:, 0] - y[:, 1])
    )

    grads = jnp.stack(
        [
            jnp.stack([(y[:, 1] - y[:, 2]), (x[:, 2] - x[:, 1])], axis=1),
            jnp.stack([(y[:, 2] - y[:, 0]), (x[:, 0] - x[:, 2])], axis=1),
            jnp.stack([(y[:, 0] - y[:, 1]), (x[:, 1] - x[:, 0])], axis=1),
        ],
        axis=1,
    ) / (2.0 * area[:, None, None])
    grad_inner = jnp.einsum("eik,ejk->eij", grads, grads)
    return coords, area, grad_inner


@partial(jax.jit, static_argnums=(2,))
def sigma_basis_values(xq, yq, n_sub):
    """
    Return basis values [sigma0, sigma1, ..., sigma_Na] at quadrature points.
    xq, yq: (Ne, Q)
    output: (Ne, Q, Na+1)
    """
    ne, nq = xq.shape
    h = 2.0 / n_sub

    col = jnp.floor((xq + 1.0) / h).astype(jnp.int32)
    row = jnp.floor((yq + 1.0) / h).astype(jnp.int32)
    col = jnp.clip(col, 0, n_sub - 1)
    row = jnp.clip(row, 0, n_sub - 1)
    idx = row * n_sub + col  # 0..Na-1

    sigma0 = jnp.ones((ne, nq, 1), dtype=xq.dtype) * 1.5
    one_hot = jax.nn.one_hot(idx, n_sub * n_sub, dtype=xq.dtype)
    return jnp.concatenate([sigma0, one_hot], axis=2)


def precompute_sigma_stiffness(nodes, elements, na: int, quad_order: int = 2):
    num_nodes = int(nodes.shape[0])
    n_sub = int(math.sqrt(na))
    qw, qp = triangle_quadrature(quad_order)

    coords, area, grad_inner = _element_geometry(nodes, elements)
    x = coords[:, :, 0]
    y = coords[:, :, 1]

    xq = jnp.einsum("qc,ec->eq", qp, x)
    yq = jnp.einsum("qc,ec->eq", qp, y)

    sigma_vals = sigma_basis_values(xq, yq, n_sub)  # (Ne,Q,Na+1)
    coeff = jnp.einsum("q,eqk,e->ek", qw, sigma_vals, area)  # (Ne, Na+1)
    local_ke = coeff.transpose(1, 0)[:, :, None, None] * grad_inner[None, :, :, :]
    # local_ke shape: (Na+1, Ne, 3, 3)

    a_cells = []
    for k in range(na + 1):
        a = jnp.zeros((num_nodes, num_nodes), dtype=nodes.dtype)
        for i_local in range(3):
            ii = elements[:, i_local]
            for j_local in range(3):
                jj = elements[:, j_local]
                a = a.at[ii, jj].add(local_ke[k, :, i_local, j_local])
        a_cells.append(a)
    return a_cells


@partial(jax.jit, static_argnums=(2,))
def assemble_neumann_rhs(nodes, boundary_edges, l_count):
    num_nodes = nodes.shape[0]
    i = boundary_edges[:, 0]
    j = boundary_edges[:, 1]

    xi = nodes[i, 0]
    yi = nodes[i, 1]
    xj = nodes[j, 0]
    yj = nodes[j, 1]

    ex = xj - xi
    ey = yj - yi
    edge_len = jnp.sqrt(ex * ex + ey * ey)

    xm = 0.5 * (xi + xj)
    ym = 0.5 * (yi + yj)

    coeffs = jnp.repeat(jnp.arange(1, l_count // 2 + 1), 2)
    odd_mask = (jnp.arange(l_count) % 2) == 0

    pi = jnp.pi
    gi = jnp.where(odd_mask[None, :], jnp.sin(pi * xi[:, None] * coeffs[None, :]), jnp.sin(pi * yi[:, None] * coeffs[None, :]))
    gj = jnp.where(odd_mask[None, :], jnp.sin(pi * xj[:, None] * coeffs[None, :]), jnp.sin(pi * yj[:, None] * coeffs[None, :]))
    gm = jnp.where(odd_mask[None, :], jnp.sin(pi * xm[:, None] * coeffs[None, :]), jnp.sin(pi * ym[:, None] * coeffs[None, :]))

    bi = (edge_len[:, None] / 6.0) * (gi + 2.0 * gm)
    bj = (edge_len[:, None] / 6.0) * (2.0 * gm + gj)

    b = jnp.zeros((num_nodes, l_count), dtype=nodes.dtype)
    b = b.at[i, :].add(bi)
    b = b.at[j, :].add(bj)
    return b


@jax.jit
def compute_mean_vector(nodes, boundary_edges):
    num_nodes = nodes.shape[0]
    i = boundary_edges[:, 0]
    j = boundary_edges[:, 1]
    xi = nodes[i, 0]
    yi = nodes[i, 1]
    xj = nodes[j, 0]
    yj = nodes[j, 1]
    edge_len = jnp.sqrt((xj - xi) ** 2 + (yj - yi) ** 2)

    m = jnp.zeros((num_nodes,), dtype=nodes.dtype)
    m = m.at[i].add(0.5 * edge_len)
    m = m.at[j].add(0.5 * edge_len)
    return m


def main():
    # Match the MATLAB setup
    na = 9
    l_count = 18
    nx = 50
    ny = 50
    quad_order = 2

    print("Generating mesh...")
    nodes, elements, boundary_edges = generate_structured_mesh(nx, ny)

    print("Precomputing stiffness operators...")
    a_cells = precompute_sigma_stiffness(nodes, elements, na=na, quad_order=quad_order)

    print("Assembling Neumann RHS...")
    b_mat = assemble_neumann_rhs(nodes, boundary_edges, l_count=l_count)
    b_vec = b_mat[:, 0]
    m_vec = compute_mean_vector(nodes, boundary_edges)

    out_path = Path("Matrices_jax.npz")
    np.savez_compressed(
        out_path,
        nodes=np.asarray(nodes),
        elements=np.asarray(elements),
        boundary_edges=np.asarray(boundary_edges),
        A_cells=np.asarray(jnp.stack(a_cells, axis=0)),
        b_mat=np.asarray(b_mat),
        b_vec=np.asarray(b_vec),
        m_vec=np.asarray(m_vec),
        na=np.asarray(na),
        l_count=np.asarray(l_count),
        nx=np.asarray(nx),
        ny=np.asarray(ny),
    )
    print(f"Saved {out_path.resolve()}")


if __name__ == "__main__":
    main()
