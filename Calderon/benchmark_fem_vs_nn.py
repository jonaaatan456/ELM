"""
Compare wall-clock time: full FEM boundary solve vs latent boundary MLP surrogate.

For each sample:
  NN  : z  -> U|∂Ω   (trained Network_boundary_*.npz)
  FEM : a  -> assemble + solve -> U|∂Ω   (Matrices*.npz, compact assembly)

Optional --vae-model-path: also time VAE decode(z)->a and report decode+FEM
(the latent-space inverse path that the NN replaces).

Examples (from Calderon/):

  # Ellipse latent NN vs FEM (Matrices_ellipse has L=6, matching the ellipse NN)
  python benchmark_fem_vs_nn.py \\
      --matrices-path Matrices_ellipse.npz \\
      --network-path Network_boundary_latent_ep10000.npz \\
      --vae-model-path ellipse_ae_model_ep10000.npz

  # GRF+crack latent NN
  python benchmark_fem_vs_nn.py \\
      --matrices-path Matrices.npz \\
      --network-path Network_boundary_grf_crack_latent_ep2000.npz \\
      --vae-model-path grf_crack_vae_model_ep10000.npz
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from autoencoder.autoencoder_shared import (
    apply_hidden_activation,
    hidden_activation_from_npz,
    load_checkpoint,
)
from inverse_reconstruction import (
    solve_system_multi_rhs_compact,
    solve_system_multi_rhs_dense,
)


def _percentile(xs: np.ndarray, q: float) -> float:
    return float(np.percentile(xs, q))


def _summarize(name: str, times_s: np.ndarray) -> None:
    ms = times_s * 1e3
    print(
        f"  {name:22s}  "
        f"mean={ms.mean():8.3f} ms   "
        f"median={_percentile(ms, 50):8.3f} ms   "
        f"p05={_percentile(ms, 5):8.3f} ms   "
        f"p95={_percentile(ms, 95):8.3f} ms   "
        f"first={ms[0]:8.3f} ms"
    )


def _warmup_fn(name: str, fn, arg, n_warm: int) -> None:
    """Compile + run ``fn`` ``n_warm`` times; always block so device work finishes."""
    print(f"  warmup {name} ({n_warm})...")
    for _ in range(n_warm):
        jax.block_until_ready(fn(arg))


def _time_fn(fn, arg, n_rep: int) -> np.ndarray:
    """Wall-clock times for ``n_rep`` calls; each call ends with block_until_ready.

    Pipelines are timed in separate loops (not interleaved) so a large FEM kernel
    does not sit between NN timings. Compile must already have been warmed.
    """
    times = np.empty(n_rep, dtype=np.float64)
    # Ensure the device is idle and ``arg`` is resident before the first sample.
    jax.block_until_ready(arg)
    for i in range(n_rep):
        t0 = time.perf_counter()
        out = fn(arg)
        jax.block_until_ready(out)
        times[i] = time.perf_counter() - t0
    return times


def load_boundary_nn(path: Path, dtype):
    net = np.load(path, allow_pickle=False)
    params = {
        "w1": jnp.asarray(net["w1"], dtype=dtype),
        "b1": jnp.asarray(net["b1"], dtype=dtype),
        "w2": jnp.asarray(net["w2"], dtype=dtype),
        "b2": jnp.asarray(net["b2"], dtype=dtype),
    }
    nz = int(net["Nz"])
    l_count = int(net["L"])
    nbnd = int(net["Nbnd"])
    out_dim = int(net["out_dim"]) if "out_dim" in net.files else l_count * nbnd
    if out_dim != l_count * nbnd:
        raise ValueError(f"NN out_dim={out_dim} != L*Nbnd={l_count * nbnd}")
    act = hidden_activation_from_npz(net)
    model_type = str(net["model_type"]) if "model_type" in net.files else "(unspecified)"
    return params, nz, l_count, nbnd, act, model_type


def load_fem_matrices(path: Path, dtype):
    data = np.load(path, allow_pickle=False)
    nodes = jnp.asarray(data["nodes"], dtype=dtype)
    elements = jnp.asarray(data["elements"], dtype=jnp.int32)
    boundary_edges = jnp.asarray(data["boundary_edges"], dtype=jnp.int32)
    grad_inner = jnp.asarray(data["grad_inner"], dtype=dtype)
    coeff0 = jnp.asarray(data["coeff0"], dtype=dtype)
    quad_coeff = jnp.asarray(data["quad_coeff"], dtype=dtype)
    pixel_idx = jnp.asarray(data["pixel_idx"], dtype=jnp.int32)
    b_mat = jnp.asarray(data["b_mat"], dtype=dtype)
    m_vec = jnp.asarray(data["m_vec"], dtype=dtype)
    p = int(data["p"])
    na = int(data["na"])
    l_count = int(data["l_count"])
    has_dense = bool(np.asarray(data["has_dense_a_cells"]).item()) if "has_dense_a_cells" in data.files else False
    a_cells = None
    if has_dense and "A_cells" in data.files and np.asarray(data["A_cells"]).ndim == 3:
        a_cells = jnp.asarray(data["A_cells"], dtype=dtype)
    boundary_nodes = np.unique(np.asarray(boundary_edges).reshape(-1)).astype(np.int32)
    boundary_nodes_jax = jnp.asarray(boundary_nodes, dtype=jnp.int32)
    return {
        "nodes": nodes,
        "elements": elements,
        "boundary_edges": boundary_edges,
        "grad_inner": grad_inner,
        "coeff0": coeff0,
        "quad_coeff": quad_coeff,
        "pixel_idx": pixel_idx,
        "b_mat": b_mat,
        "m_vec": m_vec,
        "a_cells": a_cells,
        "boundary_nodes": boundary_nodes_jax,
        "p": p,
        "na": na,
        "l_count": l_count,
        "nbnd": int(boundary_nodes_jax.shape[0]),
        "dense": a_cells is not None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark FEM boundary solve vs neural surrogate (MLP)."
    )
    parser.add_argument("--matrices-path", type=str, default="Matrices.npz")
    parser.add_argument(
        "--network-path",
        type=str,
        default="Network_boundary_grf_crack_latent_ep2000_best.npz",
        help="Boundary MLP from train_network_boundary*.py",
    )
    parser.add_argument(
        "--vae-model-path",
        type=str,
        default="grf_crack_vae_model_ep10000_simpler_cracks_8_best.npz",
        help="Optional VAE/AE checkpoint. If set, FEM uses decode(z) and decode time is reported.",
    )
    parser.add_argument("--n-warmup", type=int, default=10, help="JIT warmup iterations (not timed).")
    parser.add_argument("--n-repeats", type=int, default=100, help="Timed single-sample repeats.")
    parser.add_argument(
        "--batch-size",
        type=int,
        default=0,
        help="If >0, also time a batched NN forward of this size (vmap).",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--use-double-precision", action="store_true")
    args = parser.parse_args()

    use_f64 = bool(args.use_double_precision)
    jax.config.update("jax_enable_x64", use_f64)
    dtype = jnp.float64 if use_f64 else jnp.float32

    matrices_path = Path(args.matrices_path)
    network_path = Path(args.network_path)
    if not matrices_path.exists():
        raise FileNotFoundError(matrices_path)
    if not network_path.exists():
        raise FileNotFoundError(network_path)

    print(f"JAX devices: {jax.devices()}")
    print(f"Precision: {'float64' if use_f64 else 'float32'}")
    print(f"Matrices: {matrices_path.resolve()}")
    print(f"Network:  {network_path.resolve()}")

    fem = load_fem_matrices(matrices_path, dtype)
    nn_params, nz, l_nn, nbnd_nn, hidden_act, model_type = load_boundary_nn(
        network_path, dtype
    )

    print(
        f"FEM: p={fem['p']}  Na={fem['na']}  L={fem['l_count']}  "
        f"Nbnd={fem['nbnd']}  nodes={int(fem['nodes'].shape[0])}  "
        f"assembly={'dense' if fem['dense'] else 'compact'}"
    )
    print(
        f"NN:  model_type={model_type!r}  Nz={nz}  L={l_nn}  Nbnd={nbnd_nn}  "
        f"hidden={hidden_act!r}  M={int(nn_params['w1'].shape[1])}"
    )
    if l_nn != fem["l_count"] or nbnd_nn != fem["nbnd"]:
        print(
            "Note: NN (L,Nbnd) differs from FEM matrices; timings are still valid "
            "for each method separately, but outputs are not comparable."
        )

    model_obj = None
    vae_path = str(args.vae_model_path).strip()
    if vae_path:
        vae_file = Path(vae_path)
        if not vae_file.exists():
            raise FileNotFoundError(vae_file)
        print(f"VAE:     {vae_file.resolve()}")
        ckpt = load_checkpoint(str(vae_file))
        model_obj = ckpt["model_obj"]
        if int(model_obj.latent_dim) != nz:
            raise ValueError(
                f"VAE latent_dim={model_obj.latent_dim} != NN Nz={nz}"
            )
        if int(model_obj.p) != fem["p"]:
            raise ValueError(f"VAE p={model_obj.p} != matrices p={fem['p']}")

    key = jax.random.PRNGKey(int(args.seed))
    key_z, key_a = jax.random.split(key)
    z = jax.random.normal(key_z, (nz,), dtype=dtype)
    if model_obj is not None:
        a = jnp.asarray(model_obj.decode(z[None, :])[0], dtype=dtype)
    else:
        # Random conductivity in (0,1] — only used when no VAE is provided.
        a = 0.05 + 0.95 * jax.random.uniform(key_a, (fem["na"],), dtype=dtype)
        print("No VAE: FEM uses a random conductivity field (not decode(z)).")

    # --- compiled kernels ---
    @jax.jit
    def nn_u_bnd(z_in):
        h1 = apply_hidden_activation(
            z_in @ nn_params["w1"] + nn_params["b1"], hidden_act
        )
        flat = h1 @ nn_params["w2"] + nn_params["b2"]
        return flat.reshape((l_nn, nbnd_nn))

    if fem["dense"]:

        @jax.jit
        def fem_u_bnd(a_j):
            u_all = solve_system_multi_rhs_dense(
                fem["a_cells"], fem["b_mat"], fem["m_vec"], a_j
            )
            return u_all[fem["boundary_nodes"], :].T

    else:

        @jax.jit
        def fem_u_bnd(a_j):
            u_all = solve_system_multi_rhs_compact(
                fem["elements"],
                fem["grad_inner"],
                fem["coeff0"],
                fem["quad_coeff"],
                fem["pixel_idx"],
                fem["b_mat"],
                fem["m_vec"],
                a_j,
            )
            return u_all[fem["boundary_nodes"], :].T

    decode_fn = None
    if model_obj is not None:

        @jax.jit
        def decode_fn(z_in):
            return model_obj.decode(z_in[None, :])[0]

        @jax.jit
        def decode_then_fem(z_in):
            return fem_u_bnd(decode_fn(z_in))

    n_warm = max(0, int(args.n_warmup))
    n_rep = max(1, int(args.n_repeats))

    # Each @jax.jit function has its own compiled executable. Warm them
    # separately (with block_until_ready) so the timed loops never include XLA compile.
    print("\nWarmup (per pipeline, compile excluded from timings)...")
    _warmup_fn("NN", nn_u_bnd, z, n_warm)
    _warmup_fn("FEM", fem_u_bnd, a, n_warm)
    if decode_fn is not None:
        _warmup_fn("VAE decode", decode_fn, z, n_warm)
        # Fused decode+FEM is a distinct JIT from calling fem_u_bnd alone.
        _warmup_fn("decode+FEM", decode_then_fem, z, n_warm)

    print(f"\nTiming single-sample ({n_rep} repeats, separate loops)...")
    t_nn = _time_fn(nn_u_bnd, z, n_rep)
    t_fem = _time_fn(fem_u_bnd, a, n_rep)
    t_dec = _time_fn(decode_fn, z, n_rep) if decode_fn is not None else None
    t_dec_fem = (
        _time_fn(decode_then_fem, z, n_rep) if decode_fn is not None else None
    )

    print("\nResults (single sample, wall clock including device sync):")
    _summarize("NN  z -> U_bnd", t_nn)
    _summarize("FEM a -> U_bnd", t_fem)
    speedup = float(t_fem.mean() / max(t_nn.mean(), 1e-15))
    print(f"  Speedup FEM/NN (mean): {speedup:.1f}x")
    if t_nn[0] > 2.0 * np.median(t_nn) or t_fem[0] > 2.0 * np.median(t_fem):
        print(
            "  Warning: first timed sample looks like an outlier "
            "(possible missed compile). Increase --n-warmup."
        )

    if t_dec is not None:
        _summarize("VAE decode(z)", t_dec)
        _summarize("decode + FEM", t_dec_fem)
        speedup_lat = float(t_dec_fem.mean() / max(t_nn.mean(), 1e-15))
        print(f"  Speedup (decode+FEM)/NN (mean): {speedup_lat:.1f}x")

    # Optional batched NN throughput
    batch = int(args.batch_size)
    if batch > 0:
        z_batch = jax.random.normal(
            jax.random.PRNGKey(int(args.seed) + 1), (batch, nz), dtype=dtype
        )
        nn_batch = jax.jit(jax.vmap(nn_u_bnd))
        _warmup_fn(f"NN batch/{batch}", nn_batch, z_batch, n_warm)
        t_batch = _time_fn(nn_batch, z_batch, n_rep)

        print(f"\nBatched NN (batch={batch}):")
        _summarize(f"NN batch/{batch}", t_batch)
        per = t_batch.mean() / batch * 1e3
        print(f"  Effective per-sample: {per:.4f} ms")

    # Tiny sanity: shapes
    print("\nOutput shapes:")
    print(f"  NN:  {tuple(np.asarray(nn_u_bnd(z)).shape)}  (L, Nbnd)")
    print(f"  FEM: {tuple(np.asarray(fem_u_bnd(a)).shape)}  (L, Nbnd)")


if __name__ == "__main__":
    main()
