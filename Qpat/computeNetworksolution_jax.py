from __future__ import annotations

from typing import Tuple

import jax
import jax.numpy as jnp


Array = jax.Array


def computeNetworksolution(b: Array, c: Array, W: Array, v: Array, t_test: Array) -> Array:
    """
    JAX translation of MATLAB `computeNetworksolution.m`.

    Shapes:
      - b: (N_layers, Nt)
      - c: (N_layers,) or (1, N_layers)
      - W: (N_layers, N_out)
      - v: (N_out,) or (1, N_out)
      - t_test: (N_test, Nt)
      - returns U_test: (N_test, N_out)
    """

    b = jnp.asarray(b)
    c = jnp.asarray(c).reshape((-1,))
    W = jnp.asarray(W)
    v = jnp.asarray(v).reshape((-1,))
    t_test = jnp.asarray(t_test)

    # MATLAB: M_ReLU = max(t_test*b' + c, zeros(N_test, N_layers))
    z = t_test @ b.T + c[None, :]
    M_relu = jnp.maximum(z, 0.0)

    # MATLAB: U_test = M_ReLU*W + v
    return M_relu @ W + v[None, :]

