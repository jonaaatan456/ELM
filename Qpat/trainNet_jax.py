from __future__ import annotations

from typing import Tuple

import jax
import jax.numpy as jnp

from computeNetworksolution_jax import computeNetworksolution


Array = jax.Array


def _row_normalize(x: Array, eps: float = 0.0) -> Array:
    denom = jnp.linalg.norm(x, ord=2, axis=1, keepdims=True)
    if eps:
        denom = jnp.maximum(denom, eps)
    return x / denom


def GenerateNetworkParameters(
    Nt: int,
    N_layers: int,
    N_train: int,
    t_train: Array,
    neg: bool,
    dtype: jnp.dtype,
    *,
    key: Array,
) -> tuple[Array, Array, Array]:
    """
    JAX translation of MATLAB `GenerateNetworkParameters` (nested in `trainNet.m`).

    Returns (b, c, M_ReLU).
    """

    t_train = jnp.asarray(t_train, dtype=dtype)

    k_b, k_pc = jax.random.split(key, 2)

    b = jax.random.normal(k_b, shape=(int(N_layers), int(Nt)), dtype=t_train.dtype)
    b = _row_normalize(b)

    if bool(neg):
        pc = 2.0 * jax.random.uniform(k_pc, shape=(int(N_layers), int(Nt)), dtype=t_train.dtype) - 1.0
    else:
        pc = jax.random.uniform(k_pc, shape=(int(N_layers), int(Nt)), dtype=t_train.dtype)

    # MATLAB: c = dot(-b', pc') -> (1, N_layers), columnwise dot => per-layer scalar
    c = -jnp.sum(b * pc, axis=1)  # (N_layers,)

    z = t_train @ b.T + c[None, :]
    M_relu = jnp.maximum(z, 0.0)  # (N_train, N_layers)

    return b, c, M_relu


def SolveSystem(M_ReLU: Array, U_train: Array) -> tuple[Array, Array]:
    """
    JAX translation of MATLAB `SolveSystem` (nested in `trainNet.m`).

    Inputs:
      - M_ReLU: (n, L)
      - U_train: (n, N_out)
    Returns:
      - W: (L, N_out)
      - v: (N_out,)
    """

    M_ReLU = jnp.asarray(M_ReLU)
    U_train = jnp.asarray(U_train)

    n = M_ReLU.shape[0]
    one_n = jnp.ones((n, 1), dtype=M_ReLU.dtype)

    # MATLAB:
    # A = [M*M', one_n; one_n', 0]
    # b = [U_train; zeros(1,N_out)]
    G = M_ReLU @ M_ReLU.T  # (n,n)
    A = jnp.block([[G, one_n], [one_n.T, jnp.zeros((1, 1), dtype=M_ReLU.dtype)]])  # (n+1,n+1)
    b_rhs = jnp.vstack([U_train, jnp.zeros((1, U_train.shape[1]), dtype=U_train.dtype)])  # (n+1,N_out)

    x = jnp.linalg.solve(A, b_rhs)  # (n+1,N_out)
    lam = x[:n, :]  # (n,N_out)
    v = x[n, :]  # (N_out,)

    W = M_ReLU.T @ lam  # (L,N_out)
    return W, v


def trainNet(
    Nt: int,
    N_train: int,
    t_train: Array,
    U_train: Array,
    neg: bool,
    use_double_precision: bool = False,
    *,
    seed: int = 0,
) -> tuple[Array, Array, Array, Array]:
    """
    JAX translation of MATLAB `trainNet.m`.

    MATLAB signature:
      [W,v,b,c] = trainNet(Nt,N_train,t_train,U_train,neg)

    Expected shapes:
      - t_train: (N_train, Nt)
      - U_train: (N_nodes, N_train)  (as produced by `computeFEMsolution`)

    Returns:
      - W: (N_layers, N_out) where N_out == N_nodes
      - v: (N_out,)
      - b: (N_layers, Nt)
      - c: (N_layers,)
    """

    dtype = jnp.float64 if bool(use_double_precision) else jnp.float32
    N_layers = 4 * int(N_train)
    key = jax.random.PRNGKey(seed)

    b, c, M_relu = GenerateNetworkParameters(
        Nt=int(Nt),
        N_layers=N_layers,
        N_train=int(N_train),
        t_train=t_train,
        neg=bool(neg),
        dtype=dtype,
        key=key,
    )

    # MATLAB uses U_train' (N_train x N_nodes)
    U_targets = jnp.asarray(U_train, dtype=dtype).T
    W, v = SolveSystem(M_relu, U_targets)

    # Optional diagnostic (returned for callers to print if desired)
    #pred = computeNetworksolution(b, c, W, v, t_train)
    #err = jnp.mean(jnp.abs(pred - U_targets))
    #jax.debug.print("err: {err}", err=err)

    return W, v, b, c