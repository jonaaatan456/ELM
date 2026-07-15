from __future__ import annotations

from typing import Optional

import jax
import jax.numpy as jnp


Array = jax.Array


def generatePoints(
    Nt: int,
    N_samples: int,
    quasi: bool,
    neg: bool,
    scr: bool,
    *,
    seed: int = 0,
) -> Array:
    """
    JAX/Python translation of MATLAB `generatePoints.m`.

    Behavior:
      - quasi=True  -> Sobol low-discrepancy points in [0,1]^Nt
      - scr=True    -> scrambled Sobol (closest SciPy equivalent to MatousekAffineOwen)
      - quasi=False -> i.i.d. uniform points in [0,1]^Nt
      - neg=True    -> map to [-1,1]^Nt via 2*t-1

    Notes:
      - For quasi=True, this implementation uses SciPy's Sobol generator.
      - For quasi=False, uses JAX PRNG with `seed`.
    """

    Nt = int(Nt)
    N_samples = int(N_samples)
    quasi = bool(quasi)
    neg = bool(neg)
    scr = bool(scr)

    if quasi:
        try:
            from scipy.stats import qmc  # type: ignore
        except Exception as e:  # pragma: no cover
            raise ImportError(
                "quasi=True requires SciPy (scipy.stats.qmc.Sobol). "
                "Install scipy or set quasi=False."
            ) from e

        # SciPy Sobol requires n to be a power of 2 for strict balance properties,
        # but it can generate arbitrary n via `random(n)`.
        engine = qmc.Sobol(d=Nt, scramble=scr, seed=seed if scr else None)
        t_np = engine.random(n=N_samples)  # (N_samples, Nt) in [0,1)
        t = jnp.asarray(t_np, dtype=jnp.float32)
    else:
        key = jax.random.PRNGKey(seed)
        t = jax.random.uniform(key, shape=(N_samples, Nt), dtype=jnp.float32, minval=0.0, maxval=1.0)

    if neg:
        t = 2.0 * t - 1.0
    return t

