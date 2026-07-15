from __future__ import annotations

from typing import Any, Callable

import jax
import jax.numpy as jnp

from assembMat_jax import Triangulation, _as_array, _maybe_to_zero_based
from computeFEMsolution_jax import computeFEMsolution
from generatePoints_jax import generatePoints


Array = jax.Array
computeFEMsolution_jit = jax.jit(computeFEMsolution, static_argnames=("f", "g"))


def genData_network(
    Nt: int,
    TR: Triangulation | dict[str, Any],
    boundaryNodes: Array,
    freeNodes: Array,
    K: Any,
    M: Any,
    M0: Any,
    f_vec: Array,
    g_vec: Array,
    f: Callable[..., Array],
    g: Callable[..., Array],
    nodes: Array | None,
    elements: Array | None,
    N_train: int,
    quasi: bool,
    neg: bool,
    scr: bool,
    data_seed: int = 0,
) -> tuple[Array, Array]:
    """
    JAX translation of MATLAB `genData_network.m`.

    MATLAB signature (time-dependent branch):
      [t_train,U_train] = genData_network(Nt,TR,boundaryNodes,freeNodes,K,M,M0,f_vec,g_vec,f,g,nodes,elements,N_train,quasi,neg,scr)

    Notes:
      - Like the MATLAB code, `nodes` and `elements` inputs are ignored and recomputed from `TR`.
      - Uses local translations `generatePoints_jax.generatePoints` and
        `computeFEMsolution_jax.computeFEMsolution`.
    """

    points = TR.Points if isinstance(TR, Triangulation) else TR["Points"]
    conn = TR.ConnectivityList if isinstance(TR, Triangulation) else TR["ConnectivityList"]

    nodes = _as_array(points, dtype=jnp.float32)[:, :2]
    elements = _as_array(conn)
    n = nodes.shape[0]

    elements = _maybe_to_zero_based(elements, n)
    boundaryNodes = _maybe_to_zero_based(_as_array(boundaryNodes), n)
    freeNodes = _maybe_to_zero_based(_as_array(freeNodes), n)

    t_train = _as_array(generatePoints(int(Nt), int(N_train), bool(quasi), bool(neg), bool(scr), seed=int(data_seed)))

    U_train = computeFEMsolution_jit(
        K,
        M0,
        M,
        _as_array(f_vec),
        _as_array(g_vec),
        f,
        g,
        nodes,
        elements,
        boundaryNodes,
        freeNodes,
        t_train,
    )

    return t_train, U_train

