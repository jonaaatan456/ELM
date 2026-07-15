from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Tuple

import jax
import jax.numpy as jnp


Array = jax.Array


def tri_gauss_quad(order: int = 2) -> tuple[Array, Array]:
    """
    Return barycentric quadrature points and weights for the reference triangle.

    Matches MATLAB `tri_gauss_quad` in `testConv_highDim.m` for orders 1..3.
    """

    order = int(order)
    if order == 1:
        bary = jnp.array([[1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0]], dtype=jnp.float32)
        w = jnp.array([1.0], dtype=jnp.float32)
    elif order == 2:
        bary = jnp.array(
            [
                [1.0 / 6.0, 1.0 / 6.0, 2.0 / 3.0],
                [1.0 / 6.0, 2.0 / 3.0, 1.0 / 6.0],
                [2.0 / 3.0, 1.0 / 6.0, 1.0 / 6.0],
            ],
            dtype=jnp.float32,
        )
        w = jnp.array([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0], dtype=jnp.float32)
    elif order == 3:
        bary = jnp.array(
            [
                [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0],
                [0.6, 0.2, 0.2],
                [0.2, 0.6, 0.2],
                [0.2, 0.2, 0.6],
            ],
            dtype=jnp.float32,
        )
        w = jnp.array([-27.0 / 48.0, 25.0 / 48.0, 25.0 / 48.0, 25.0 / 48.0], dtype=jnp.float32)
    else:
        raise ValueError(f"Quadrature order {order} not implemented")

    return bary, w


def _triangle_area(v: Array) -> Array:
    """
    v: (E, 3, 2)
    returns: (E,)
    """

    x1 = v[:, 0, 0]
    y1 = v[:, 0, 1]
    x2 = v[:, 1, 0]
    y2 = v[:, 1, 1]
    x3 = v[:, 2, 0]
    y3 = v[:, 2, 1]
    return 0.5 * jnp.abs((x2 - x1) * (y3 - y1) - (x3 - x1) * (y2 - y1))


def fem_L2_error(
    u_exact_xy: Callable[[Array, Array], Array],
    uh: Array,
    nodes: Array,
    elems: Array,
    quadOrder: int = 2,
) -> Array:
    """
    JAX translation of MATLAB `fem_L2_error` from `testConv_highDim.m`.

    Returns the *squared* L2 error integral (as in MATLAB code), i.e.
      \int (u_exact - u_h)^2 dx

    In MATLAB they later do sqrt(integral).
    """
    nodes = jnp.asarray(nodes, dtype=jnp.float32)
    uh = jnp.asarray(uh, dtype=jnp.float32).reshape((-1,))
    elems = jnp.asarray(elems).astype(jnp.int32)

    n_nodes = nodes.shape[0]
    if uh.shape[0] != n_nodes:
        raise ValueError("uh length must match number of nodes")

    bary, w = tri_gauss_quad(quadOrder)
    bary = bary.astype(nodes.dtype)
    w = w.astype(nodes.dtype)

    v = nodes[elems, :]  # (E,3,2)
    area = _triangle_area(v)  # (E,)

    uh_local = uh[elems]  # (E,3)

    # Physical coords at quadrature points:
    # xq(E,Q) = sum_i bary(Q,i) * x(E,i)
    x = v[:, :, 0]  # (E,3)
    y = v[:, :, 1]  # (E,3)
    xq = x @ bary.T  # (E,Q)
    yq = y @ bary.T  # (E,Q)

    # FEM solution at quadrature points:
    uh_q = uh_local @ bary.T  # (E,Q)

    uq = u_exact_xy(xq, yq)  # (E,Q) expected
    uq = jnp.asarray(uq, dtype=nodes.dtype)

    diff2 = (uq - uh_q) ** 2  # (E,Q)
    # sum over quadrature points, multiply by area
    el_contrib = area * jnp.sum(diff2 * w[None, :], axis=1)  # (E,)
    return jnp.sum(el_contrib)

