from __future__ import annotations

from typing import Any, Callable, Sequence

import jax
import jax.numpy as jnp
from jax.experimental.sparse import BCOO

from assembMat_jax import _as_array, _maybe_to_zero_based, assemble_load_vector


Array = jax.Array


def _to_dense(A: Any) -> Array:
    if isinstance(A, BCOO):
        return A.todense()
    return jnp.asarray(A)


def computeFEMsolution(
    K: Any,
    M0: Any,
    M: Sequence[Any],
    f_vec: Array,
    g_vec: Array,
    f: Callable[[Array, Array, Array], Array] | Callable[[Array, Array], Array],
    g: Callable[[Array, Array, Array], Array] | Callable[[Array, Array], Array],
    nodes: Array,
    elements: Array,
    boundaryNodes: Array,
    freeNodes: Array,
    t_vals: Array,
) -> Array:
    """
    JAX translation of MATLAB `computeFEMsolution.m`.

    MATLAB behavior summary:
      For each parameter vector t = t_vals(k,:):
        A = K + M0 + sum_i t[i] * M{i}
        Apply Dirichlet BCs u(boundaryNodes)=g_vec (or time-dependent g(t,...))
        Solve reduced system on `freeNodes`:
          A_free * u_free = (f_vec - A*u_dirichlet)_free
        Store full u as column k of U

    Shapes:
      - nodes: (N,2)
      - elements: (E,3) (0-based or 1-based accepted)
      - boundaryNodes/freeNodes: (Nb,)/(Nf,) (0-based or 1-based accepted)
      - t_vals: (K, Nt)
      - returns U: (N, K)

    Notes:
      - This implementation uses dense solves (`jnp.linalg.solve`) on the reduced system.
        If your meshes are large, we can switch to an iterative solver.
      - Time-dependent case only (as requested): expected call signatures are
        g(t, x_b, y_b) and f(t, x, y), where t has shape (Nt,).
    """

    nodes = _as_array(nodes, dtype=jnp.float32)
    n = nodes.shape[0]

    elements = _maybe_to_zero_based(_as_array(elements), n)
    boundaryNodes = _maybe_to_zero_based(_as_array(boundaryNodes), n)
    freeNodes = _maybe_to_zero_based(_as_array(freeNodes), n)

    t_vals = _as_array(t_vals, dtype=nodes.dtype)
    _ = _as_array(f_vec, dtype=nodes.dtype).reshape((n,))
    _ = _as_array(g_vec, dtype=nodes.dtype).reshape((-1,))

    # Materialize matrices to dense once (matches MATLAB numerics, simplest in JAX).
    A0 = _to_dense(K) + _to_dense(M0)
    M_dense = [_to_dense(Mi) for Mi in M]
    M_stack = jnp.stack(M_dense, axis=0) if len(M_dense) else None

    xb = nodes[boundaryNodes, 0]
    yb = nodes[boundaryNodes, 1]

    def solve_one(t: Array) -> Array:
        # Build A(t)
        if M_stack is None:
            A = A0
        else:
            # A = A0 + sum_i t[i] * M_i
            A = A0 + jnp.tensordot(t[: M_stack.shape[0]], M_stack, axes=(0, 0))

        gv = jnp.asarray(g(t, xb, yb), dtype=nodes.dtype).reshape((-1,))

        def rhs_xy(x: Array, y: Array) -> Array:
            return jnp.asarray(f(t, x, y), dtype=nodes.dtype)

        fv = assemble_load_vector(nodes, elements, rhs_xy)

        u = jnp.zeros((n,), dtype=nodes.dtype)
        u = u.at[boundaryNodes].set(gv)

        f_mod = fv - A @ u

        A_free = A[jnp.ix_(freeNodes, freeNodes)]
        f_free = f_mod[freeNodes]

        u_free = jnp.linalg.solve(A_free, f_free)
        u = u.at[freeNodes].set(u_free)
        return u

    # Solve sequentially over samples to avoid large batched (K,N,N) allocations on GPU.
    # This is still JIT-compatible and usually much more memory-stable than vmap here.
    def scan_body(carry, t):
        u = solve_one(t)
        return carry, u

    _, U_rows = jax.lax.scan(scan_body, None, t_vals)  # (K, N)
    return jnp.transpose(U_rows, (1, 0))

