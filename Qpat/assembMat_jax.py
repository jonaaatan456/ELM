from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Iterable, Sequence

import jax
import jax.numpy as jnp
from jax.experimental.sparse import BCOO


Array = jax.Array


@dataclass(frozen=True)
class Triangulation:
    """
    Minimal MATLAB-like triangulation container.

    - Points: (N, 2)
    - ConnectivityList: (E, 3)
    """

    Points: Array
    ConnectivityList: Array


def _as_array(x: Any, dtype=None) -> Array:
    return jnp.asarray(x, dtype=dtype)


def _maybe_to_zero_based(indices: Array, n: int) -> Array:
    """
    Accept either 0-based or 1-based indices.

    Rules (to avoid false shifts for already-0-based arrays that simply don't contain 0):
      - if max == n: treat as 1-based (since 0-based max would be n-1)
      - else if min == 0: treat as 0-based
      - else: assume 0-based (Python default)
    """

    indices = _as_array(indices)
    if indices.size == 0:
        return indices.astype(jnp.int32)
    imin = jnp.min(indices)
    imax = jnp.max(indices)
    one_based = imax == n
    return jnp.where(one_based, indices - 1, indices).astype(jnp.int32)


def _triangle_area(coords: Array) -> Array:
    """
    coords: (E, 3, 2)
    returns: (E,)
    """

    x1 = coords[:, 0, 0]
    y1 = coords[:, 0, 1]
    x2 = coords[:, 1, 0]
    y2 = coords[:, 1, 1]
    x3 = coords[:, 2, 0]
    y3 = coords[:, 2, 1]
    return 0.5 * jnp.abs((x2 - x1) * (y3 - y1) - (x3 - x1) * (y2 - y1))


def _element_coords(nodes: Array, elements: Array) -> Array:
    # nodes: (N,2), elements: (E,3)
    return nodes[elements, :]


def _bcoo_from_element_mats(
    elements: Array, local_mats: Array, n_nodes: int
) -> BCOO:
    """
    elements: (E, 3) int
    local_mats: (E, 3, 3)
    returns: BCOO (n_nodes, n_nodes)
    """

    e = elements.shape[0]
    rows = jnp.repeat(elements[:, :, None], 3, axis=2)  # (E,3,3)
    cols = jnp.repeat(elements[:, None, :], 3, axis=1)  # (E,3,3)
    idx = jnp.stack([rows.reshape(-1), cols.reshape(-1)], axis=1).astype(jnp.int32)
    data = local_mats.reshape(-1)
    return BCOO((data, idx), shape=(n_nodes, n_nodes)).sum_duplicates()


def assemble_stiffness_matrix(nodes: Array, elements: Array) -> BCOO:
    """
    JAX translation of MATLAB `assembleStiffnessMatrix`.
    """

    nodes = _as_array(nodes, dtype=jnp.float32)
    n = nodes.shape[0]
    elements = _maybe_to_zero_based(_as_array(elements), n)

    coords = _element_coords(nodes, elements)  # (E,3,2)
    area = _triangle_area(coords)  # (E,)

    x1, y1 = coords[:, 0, 0], coords[:, 0, 1]
    x2, y2 = coords[:, 1, 0], coords[:, 1, 1]
    x3, y3 = coords[:, 2, 0], coords[:, 2, 1]

    b = jnp.stack([y2 - y3, y3 - y1, y1 - y2], axis=1)  # (E,3)
    c = jnp.stack([x3 - x2, x1 - x3, x2 - x1], axis=1)  # (E,3)

    # Ke = (b*b^T + c*c^T) / (4*area)
    bbT = b[:, :, None] * b[:, None, :]
    ccT = c[:, :, None] * c[:, None, :]
    local = (bbT + ccT) / (4.0 * area[:, None, None])

    return _bcoo_from_element_mats(elements, local, n)


def assemble_mass_matrices(
    nodes: Array, elements: Array, mu_list: Sequence[Callable[[Array, Array], Array]]
) -> list[BCOO]:
    """
    JAX translation of MATLAB `assembleMassMatrix` (which returns a cell array).

    - `mu_list[i](x, y)` must support JAX arrays.
    """

    nodes = _as_array(nodes, dtype=jnp.float32)
    n = nodes.shape[0]
    elements = _maybe_to_zero_based(_as_array(elements), n)

    coords = _element_coords(nodes, elements)  # (E,3,2)
    area = _triangle_area(coords)  # (E,)

    bary = jnp.array(
        [
            [1.0 / 6.0, 1.0 / 6.0, 2.0 / 3.0],
            [1.0 / 6.0, 2.0 / 3.0, 1.0 / 6.0],
            [2.0 / 3.0, 1.0 / 6.0, 1.0 / 6.0],
        ],
        dtype=nodes.dtype,
    )  # (3,3)
    w = jnp.array([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0], dtype=nodes.dtype)  # (3,)

    # Precompute quadrature points per element:
    # xq(E,q) = sum_i bary(q,i) * x(E,i)
    x = coords[:, :, 0]  # (E,3)
    y = coords[:, :, 1]  # (E,3)
    xq = x @ bary.T  # (E,3)
    yq = y @ bary.T  # (E,3)

    # Shape functions at quadrature points are just barycentric coords.
    # For each q: phi(q) is (3,), contribution is w[q] * V(xq,yq) * (phi phi^T)
    phi = bary  # (3,3) rows=q, cols=local basis
    phi_phiT = phi[:, :, None] * phi[:, None, :]  # (3,3,3)

    mats: list[BCOO] = []
    for mu in mu_list:
        # V(E,q)
        V = mu(xq, yq)  # expected shape (E,3) (broadcast OK)
        V = jnp.asarray(V, dtype=nodes.dtype)
        if V.ndim == 1:
            # Allow mu to return (E,) -> treat as constant across quadrature points
            V = V[:, None] * jnp.ones((1, 3), dtype=nodes.dtype)

        # local(E,3,3) = area(E) * sum_q w[q] * V(E,q) * (phi_phiT[q])
        weighted = (w[None, :, None, None] * V[:, :, None, None]) * phi_phiT[None, :, :, :]
        local = area[:, None, None] * jnp.sum(weighted, axis=1)

        mats.append(_bcoo_from_element_mats(elements, local, n))

    return mats


def assemble_load_vector(
    nodes: Array, elements: Array, rhs_func: Callable[[Array, Array], Array]
) -> Array:
    """
    JAX translation of MATLAB `assembleLoadVector` (3-point quadrature).
    """

    nodes = _as_array(nodes, dtype=jnp.float32)
    n = nodes.shape[0]
    elements = _maybe_to_zero_based(_as_array(elements), n)

    coords = _element_coords(nodes, elements)  # (E,3,2)
    area = _triangle_area(coords)  # (E,)

    bary = jnp.array(
        [
            [1.0 / 6.0, 1.0 / 6.0, 2.0 / 3.0],
            [1.0 / 6.0, 2.0 / 3.0, 1.0 / 6.0],
            [2.0 / 3.0, 1.0 / 6.0, 1.0 / 6.0],
        ],
        dtype=nodes.dtype,
    )  # (3,3)
    w = jnp.array([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0], dtype=nodes.dtype)  # (3,)

    x = coords[:, :, 0]  # (E,3)
    y = coords[:, :, 1]  # (E,3)
    xq = x @ bary.T  # (E,3)
    yq = y @ bary.T  # (E,3)

    fq = rhs_func(xq, yq)  # (E,3) expected
    fq = jnp.asarray(fq, dtype=nodes.dtype)
    if fq.ndim == 1:
        fq = fq[:, None] * jnp.ones((1, 3), dtype=nodes.dtype)

    # fe(E,local) = area(E) * sum_q w[q] * fq(E,q) * phi(q,local)
    fe = area[:, None] * jnp.sum((w[None, :] * fq)[:, :, None] * bary[None, :, :], axis=1)  # (E,3)

    # Scatter-add into global vector
    f_vec = jnp.zeros((n,), dtype=nodes.dtype)
    f_vec = f_vec.at[elements.reshape(-1)].add(fe.reshape(-1))
    return f_vec


def assembMat(
    mu: Sequence[Callable[[Array, Array], Array]],
    f: Callable[[Array, Array], Array],
    g: Callable[[Array, Array], Array],
    TR: Triangulation | dict[str, Any],
    boundaryNodes: Array,
):
    """
    JAX translation of MATLAB `assembMat.m`.

    Returns: (K, M, M0, f_vec, g_vec)
      - K: stiffness matrix (BCOO) shape (N,N)
      - M0: first mass matrix (BCOO)
      - M: remaining mass matrices (list[BCOO]) (MATLAB does M(1)=[])
      - f_vec: (N,) load vector
      - g_vec: (Nb,) zero vector placeholder (time-dependent case)

    Notes:
      - `TR` may be a `Triangulation` or a dict with keys 'Points' and 'ConnectivityList'.
      - `elements` and `boundaryNodes` may be 0-based or 1-based.
      - For best performance with `jax.jit`, ensure `mu[i]`, `f`, `g` are JAX-friendly
        (operate on arrays and return arrays).
    """

    points = TR.Points if isinstance(TR, Triangulation) else TR["Points"]
    conn = TR.ConnectivityList if isinstance(TR, Triangulation) else TR["ConnectivityList"]

    nodes = _as_array(points, dtype=jnp.float32)[:, :2]
    elements = _as_array(conn)
    n = nodes.shape[0]

    elements = _maybe_to_zero_based(elements, n)
    boundaryNodes = _maybe_to_zero_based(_as_array(boundaryNodes), n)

    M_all = assemble_mass_matrices(nodes, elements, mu)
    M0 = M_all[0]
    M = M_all[1:]

    K = assemble_stiffness_matrix(nodes, elements)

    # Time-dependent pipeline: f_vec and g_vec are assembled per-sample in computeFEMsolution.
    g_vec = jnp.zeros((boundaryNodes.shape[0],), dtype=nodes.dtype)
    f_vec = jnp.zeros((n,), dtype=nodes.dtype)

    return K, M, M0, f_vec, g_vec

