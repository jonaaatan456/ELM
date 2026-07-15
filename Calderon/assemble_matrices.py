from pathlib import Path
from functools import partial
import argparse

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
def sigma_basis_values(xq, yq, p):
    """
    Return basis values [sigma0, sigma1, ..., sigma_Na] at quadrature points.
    xq, yq: (Ne, Q)
    output: (Ne, Q, Na+1)

    Pixel indexing convention matches disk_autoencoder_jax.py:
      - domain [-1,1]^2 split into P x P cells
      - col = floor((x+1)/h), row = floor((y+1)/h), h=2/P
      - flattened index = row * P + col
    """
    ne, nq = xq.shape
    h = 2.0 / p

    col = jnp.floor((xq + 1.0) / h).astype(jnp.int32)
    row = jnp.floor((yq + 1.0) / h).astype(jnp.int32)
    col = jnp.clip(col, 0, p - 1)
    row = jnp.clip(row, 0, p - 1)
    idx = row * p + col  # 0..Na-1

    sigma0 = jnp.ones((ne, nq, 1), dtype=xq.dtype) * 0.05
    one_hot = jax.nn.one_hot(idx, p * p, dtype=xq.dtype)
    return jnp.concatenate([sigma0, one_hot], axis=2)


def precompute_compact_stiffness_data(nodes, elements, p: int, quad_order: int = 2):
    """
    Precompute compact data to assemble A(a) on demand without storing all A_cells.

    This avoids OOM for large Na=P^2 by storing:
      - grad_inner[e,i,j]
      - coeff0[e]             (sigma0 contribution)
      - quad_coeff[e,q]       (quadrature*area weights)
      - pixel_idx[e,q]        (pixel index for each quadrature point)
    """
    qw, qp = triangle_quadrature(quad_order)

    coords, area, grad_inner = _element_geometry(nodes, elements)
    x = coords[:, :, 0]
    y = coords[:, :, 1]

    xq = jnp.einsum("qc,ec->eq", qp, x)
    yq = jnp.einsum("qc,ec->eq", qp, y)

    ne, nq = xq.shape
    h = 2.0 / p
    col = jnp.floor((xq + 1.0) / h).astype(jnp.int32)
    row = jnp.floor((yq + 1.0) / h).astype(jnp.int32)
    col = jnp.clip(col, 0, p - 1)
    row = jnp.clip(row, 0, p - 1)
    pixel_idx = row * p + col  # (Ne, Q), in [0, Na-1]

    quad_coeff = area[:, None] * qw[None, :]  # (Ne, Q)
    coeff0 = 0.1 * jnp.sum(quad_coeff, axis=1)  # (Ne,)
    return grad_inner, coeff0, quad_coeff, pixel_idx


@partial(jax.jit, static_argnums=(2, 3, 4))
def assemble_neumann_rhs(
    nodes,
    boundary_edges,
    l_count,
    boundary_quad_order,
    include_opposite_side_functions,
):
    """
    Assemble Neumann load vectors for boundary data g_l(s) on dOmega, where
    s is boundary arclength on [-1,1]^2 with total length L=8:
      Optional first 2 functions:
        g_1 = +1 on bottom, -1 on top, 0 on left/right
        g_2 = +1 on right,  -1 on left, 0 on bottom/top
      Remaining functions (or all functions if option disabled):
        g_n^sin(s) = sin(n * 2*pi*s / L)
        g_n^cos(s) = cos(n * 2*pi*s / L)
    """
    if include_opposite_side_functions:
        if l_count < 2:
            raise ValueError("l_count must be >= 2 when including opposite-side functions.")
        if (l_count - 2) % 2 != 0:
            raise ValueError(
                "When include_opposite_side_functions=True, l_count-2 must be even."
            )
    else:
        if l_count % 2 != 0:
            raise ValueError("l_count must be even (half sine modes, half cosine modes).")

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

    def boundary_s(x, y):
        """
        Piecewise arclength parameterization (counterclockwise):
          bottom: s = x + 1                 for y = -1, x in [-1, 1]
          right:  s = 2 + (y + 1)           for x =  1, y in [-1, 1]
          top:    s = 4 + (1 - x)           for y =  1, x in [ 1,-1]
          left:   s = 6 + (1 - y)           for x = -1, y in [ 1,-1]
        """
        on_bottom = jnp.isclose(y, -1.0)
        on_right = jnp.isclose(x, 1.0) & ~on_bottom
        on_top = jnp.isclose(y, 1.0) & ~on_bottom & ~on_right
        # Remaining boundary points are on the left edge.
        return jnp.where(
            on_bottom,
            x + 1.0,
            jnp.where(on_right, 2.0 + (y + 1.0), jnp.where(on_top, 4.0 + (1.0 - x), 6.0 + (1.0 - y))),
        )

    if boundary_quad_order == 1:
        q = jnp.array([0.5], dtype=nodes.dtype)
        w = jnp.array([1.0], dtype=nodes.dtype)
    elif boundary_quad_order == 2:
        q = jnp.array(
            [0.211324865405187, 0.788675134594813], dtype=nodes.dtype
        )
        w = jnp.array([0.5, 0.5], dtype=nodes.dtype)
    elif boundary_quad_order == 3:
        # 3-point Gauss-Legendre on [0,1]
        q = jnp.array(
            [0.1127016653792583, 0.5, 0.8872983346207417], dtype=nodes.dtype
        )
        w = jnp.array(
            [0.2777777777777778, 0.4444444444444444, 0.2777777777777778],
            dtype=nodes.dtype,
        )
    elif boundary_quad_order == 4:
        # 4-point Gauss-Legendre on [0,1]
        q = jnp.array(
            [
                0.06943184420297371,
                0.33000947820757187,
                0.6699905217924281,
                0.9305681557970262,
            ],
            dtype=nodes.dtype,
        )
        w = jnp.array(
            [
                0.17392742256872692,
                0.32607257743127307,
                0.32607257743127307,
                0.17392742256872692,
            ],
            dtype=nodes.dtype,
        )
    else:
        raise ValueError("boundary_quad_order must be one of {1,2,3,4}.")

    # Quadrature points on each boundary edge.
    xq = (1.0 - q[None, :]) * xi[:, None] + q[None, :] * xj[:, None]  # (Nedge,Q)
    yq = (1.0 - q[None, :]) * yi[:, None] + q[None, :] * yj[:, None]  # (Nedge,Q)
    sq = boundary_s(xq, yq)  # (Nedge,Q)

    # Build all Neumann functions as edge-quadrature values g(edge, l, q).
    g_cols = []
    if include_opposite_side_functions:
        # Edge classification by edge endpoints (not by shared corner node values).
        on_bottom = jnp.isclose(yi, -1.0) & jnp.isclose(yj, -1.0)
        on_top = jnp.isclose(yi, 1.0) & jnp.isclose(yj, 1.0)
        on_right = jnp.isclose(xi, 1.0) & jnp.isclose(xj, 1.0)
        on_left = jnp.isclose(xi, -1.0) & jnp.isclose(xj, -1.0)

        g_bt_edge = on_bottom.astype(nodes.dtype) - on_top.astype(nodes.dtype)  # +1/-1/0
        g_rl_edge = on_right.astype(nodes.dtype) - on_left.astype(nodes.dtype)  # +1/-1/0
        g_cols.append(jnp.broadcast_to(g_bt_edge[:, None], xq.shape))
        g_cols.append(jnp.broadcast_to(g_rl_edge[:, None], xq.shape))

    n_trig = l_count - (2 if include_opposite_side_functions else 0)
    n_modes = n_trig // 2
    if n_modes > 0:
        modes = jnp.arange(1, n_modes + 1, dtype=nodes.dtype)
        omega = (2.0 * jnp.pi / 8.0) * modes  # 2*pi*n/L, L=8
        sin_part = jnp.sin(sq[:, :, None] * omega[None, None, :])  # (Nedge,Q,n_modes)
        cos_part = jnp.cos(sq[:, :, None] * omega[None, None, :])  # (Nedge,Q,n_modes)
        for m in range(n_modes):
            g_cols.append(sin_part[:, :, m])
        for m in range(n_modes):
            g_cols.append(cos_part[:, :, m])

    g_all = jnp.stack(g_cols, axis=1)  # (Nedge, L, Q)

    phi_i = 1.0 - q  # (Q,)
    phi_j = q        # (Q,)

    weight = edge_len[:, None, None] * w[None, None, :]  # (Nedge,1,Q)
    bi = jnp.sum(weight * phi_i[None, None, :] * g_all, axis=2)  # (Nedge, L)
    bj = jnp.sum(weight * phi_j[None, None, :] * g_all, axis=2)  # (Nedge, L)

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
    parser = argparse.ArgumentParser()
    parser.add_argument("--p", type=int, default=64, help="Pixel partition size P x P.")
    parser.add_argument("--l-count", type=int, default=10)
    parser.add_argument("--nx", type=int, default=64)
    parser.add_argument("--ny", type=int, default=64)
    parser.add_argument("--quad-order", type=int, default=3)
    parser.add_argument("--use-double-precision", action="store_true")
    parser.add_argument(
        "--boundary-quad-order",
        type=int,
        default=3,
        help="Boundary edge quadrature order for Neumann RHS assembly (1,2,3,4).",
    )
    parser.add_argument(
        "--include-opposite-side-functions",
        action="store_true",
        help=(
            "Include 2 piecewise-constant opposite-side Neumann functions first: "
            "(bottom-top) and (right-left). Remaining l_count-2 are sin/cos modes."
        ),
    )
    parser.add_argument(
        "--store-dense-a-cells",
        action="store_true",
        help="Also store dense A_cells (may OOM for large P).",
    )
    parser.add_argument("--out", type=str, default="Matrices.npz")
    args = parser.parse_args()

    p = int(args.p)
    if p <= 0:
        raise ValueError("p must be positive.")

    use_double_precision = bool(args.use_double_precision)
    jax.config.update("jax_enable_x64", use_double_precision)
    dtype = jnp.float64 if use_double_precision else jnp.float32
    dtype_np = np.float64 if use_double_precision else np.float32
    print(f"Double precision: {'ON (float64)' if use_double_precision else 'OFF (float32)'}")

    na = p * p
    l_count = int(args.l_count)
    nx = int(args.nx)
    ny = int(args.ny)
    quad_order = int(args.quad_order)

    print(f"Generating mesh (nx={nx}, ny={ny}) on [-1,1]^2...")
    nodes, elements, boundary_edges = generate_structured_mesh(nx, ny)
    nodes = nodes.astype(dtype)

    print(f"Precomputing compact stiffness data for pixel basis P={p} (Na={na})...")
    grad_inner, coeff0, quad_coeff, pixel_idx = precompute_compact_stiffness_data(
        nodes, elements, p=p, quad_order=quad_order
    )

    # Dense A_cells scales as O((Na+1)*K^2); for P=64 this is typically too large.
    a_cells_np = None
    if bool(args.store_dense_a_cells):
        print("Building dense A_cells (warning: high memory usage)...")
        num_nodes = int(nodes.shape[0])
        na = p * p
        ne = int(elements.shape[0])
        # Build with a CPU numpy path to reduce GPU memory pressure.
        elems_np = np.asarray(elements)
        grad_np = np.asarray(grad_inner, dtype=dtype_np)
        coeff0_np = np.asarray(coeff0, dtype=dtype_np)
        qcoeff_np = np.asarray(quad_coeff, dtype=dtype_np)
        pidx_np = np.asarray(pixel_idx, dtype=np.int32)
        a_cells_np = np.zeros((na + 1, num_nodes, num_nodes), dtype=dtype_np)
        for e in range(ne):
            ii, jj, kk = elems_np[e]
            idxs = np.array([ii, jj, kk], dtype=np.int32)
            ge = grad_np[e]  # (3,3)
            # k=0 is sigma0 contribution.
            a_cells_np[0][np.ix_(idxs, idxs)] += coeff0_np[e] * ge
            # pixel basis contributions through quadrature point assignment.
            for q in range(qcoeff_np.shape[1]):
                pix = int(pidx_np[e, q]) + 1
                a_cells_np[pix][np.ix_(idxs, idxs)] += qcoeff_np[e, q] * ge

    boundary_quad_order = int(args.boundary_quad_order)
    include_opposite = bool(args.include_opposite_side_functions)
    print(
        "Assembling Neumann RHS "
        f"(L={l_count}, boundary_quad_order={boundary_quad_order}, "
        f"include_opposite_side_functions={include_opposite})..."
    )
    b_mat = assemble_neumann_rhs(
        nodes,
        boundary_edges,
        l_count=l_count,
        boundary_quad_order=boundary_quad_order,
        include_opposite_side_functions=include_opposite,
    )
    b_vec = b_mat[:, 0]
    m_vec = compute_mean_vector(nodes, boundary_edges)

    out_path = Path(args.out)
    np.savez_compressed(
        out_path,
        nodes=np.asarray(nodes, dtype=dtype_np),
        elements=np.asarray(elements),
        boundary_edges=np.asarray(boundary_edges),
        grad_inner=np.asarray(grad_inner, dtype=dtype_np),
        coeff0=np.asarray(coeff0, dtype=dtype_np),
        quad_coeff=np.asarray(quad_coeff, dtype=dtype_np),
        pixel_idx=np.asarray(pixel_idx, dtype=np.int32),
        b_mat=np.asarray(b_mat, dtype=dtype_np),
        b_vec=np.asarray(b_vec, dtype=dtype_np),
        m_vec=np.asarray(m_vec, dtype=dtype_np),
        na=np.asarray(na),
        p=np.asarray(p),
        l_count=np.asarray(l_count),
        nx=np.asarray(nx),
        ny=np.asarray(ny),
        boundary_quad_order=np.asarray(boundary_quad_order),
        include_opposite_side_functions=np.asarray(include_opposite),
        has_dense_a_cells=np.asarray(a_cells_np is not None),
        use_double_precision=np.asarray(use_double_precision),
        A_cells=a_cells_np if a_cells_np is not None else np.empty((0,), dtype=dtype_np),
    )
    print(f"Saved {out_path.resolve()}")


if __name__ == "__main__":
    main()
