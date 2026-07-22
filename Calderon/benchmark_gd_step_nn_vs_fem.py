"""
Benchmark one fixed-step gradient-descent update on the latent Calderon loss.

Compares the same objective / update used in
``inverse_reconstruction_grf_cracks_fem_latent.py`` with ``--optimizer gd`` and
``--step-rule fixed`` (no Armijo / line search):

  z <- z - eta * grad_z L(z)

where L is the boundary misfit in latent space:

  NN  : L(z) = 1/2 ||U_nn(z) - U_obs||_{M_bnd}^2
  FEM : L(z) = 1/2 ||U_fem(decode(z)) - U_obs||_{M_bnd}^2

Timed quantity (per pipeline): one jitted GD step
  (forward loss through VJP for the gradient + the axpy update).
Compile / observation setup are outside the timed region.

Example:

  python benchmark_gd_step_nn_vs_fem.py \\
      --matrices-path Matrices.npz \\
      --network-path Network_boundary_grf_crack_latent_ep2000.npz \\
      --vae-model-path grf_crack_vae_model_ep10000_simpler_cracks_8_best.npz
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from autoencoder.autoencoder_shared import load_checkpoint
from inverse_reconstruction_grf_cracks_fem_latent import (
    boundary_loss_from_fem_solution,
    boundary_loss_latent_nn,
    build_boundary_mass_matrix,
    load_latent_boundary_nn,
    soft_scale_above_threshold,
    solve_system_multi_rhs_compact,
    solve_system_multi_rhs_dense,
)


def _percentile(xs: np.ndarray, q: float) -> float:
    return float(np.percentile(xs, q))


def _summarize(name: str, times_s: np.ndarray) -> None:
    ms = times_s * 1e3
    print(
        f"  {name:28s}  "
        f"mean={ms.mean():8.3f} ms   "
        f"median={_percentile(ms, 50):8.3f} ms   "
        f"p05={_percentile(ms, 5):8.3f} ms   "
        f"p95={_percentile(ms, 95):8.3f} ms   "
        f"first={ms[0]:8.3f} ms"
    )


def _warmup_fn(name: str, fn, arg, n_warm: int) -> None:
    print(f"  warmup {name} ({n_warm})...")
    for _ in range(n_warm):
        jax.block_until_ready(fn(arg))


def _time_fn(fn, arg, n_rep: int) -> np.ndarray:
    """Time ``fn(arg)`` repeatedly from a fixed ``arg`` (does not chain updates)."""
    times = np.empty(n_rep, dtype=np.float64)
    jax.block_until_ready(arg)
    for i in range(n_rep):
        t0 = time.perf_counter()
        out = fn(arg)
        jax.block_until_ready(out)
        times[i] = time.perf_counter() - t0
    return times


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
    has_dense = (
        bool(np.asarray(data["has_dense_a_cells"]).item())
        if "has_dense_a_cells" in data.files
        else False
    )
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
        description=(
            "Benchmark fixed-step GD (no line search) on NN vs FEM latent boundary loss."
        )
    )
    parser.add_argument("--matrices-path", type=str, default="Matrices.npz")
    parser.add_argument(
        "--network-path",
        type=str,
        default="Network_boundary_grf_crack_latent_ep2000.npz",
    )
    parser.add_argument(
        "--vae-model-path",
        type=str,
        default="grf_crack_vae_model_ep10000_simpler_cracks_8_best.npz",
    )
    parser.add_argument(
        "--eta",
        type=float,
        default=5e-2,
        help="Fixed GD step size (same role as --eta with --step-rule fixed).",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--n-warmup", type=int, default=5)
    parser.add_argument("--n-repeats", type=int, default=50)
    parser.add_argument("--use-double-precision", action="store_true")
    parser.add_argument(
        "--post-scale",
        action="store_true",
        help="Apply soft post-scale on decode (same as inverse script --post-scale).",
    )
    parser.add_argument("--post-scale-threshold", type=float, default=0.9)
    parser.add_argument("--post-scale-factor", type=float, default=10.0)
    parser.add_argument("--post-scale-sharpness", type=float, default=50.0)
    parser.add_argument(
        "--also-time-grad-only",
        action="store_true",
        help="Also report time for grad L(z) alone (no axpy update).",
    )
    args = parser.parse_args()

    use_f64 = bool(args.use_double_precision)
    jax.config.update("jax_enable_x64", use_f64)
    dtype = jnp.float64 if use_f64 else jnp.float32
    eta = float(args.eta)

    matrices_path = Path(args.matrices_path)
    network_path = Path(args.network_path)
    vae_path = Path(args.vae_model_path)
    for path in (matrices_path, network_path, vae_path):
        if not path.exists():
            raise FileNotFoundError(path)

    print(f"JAX devices: {jax.devices()}")
    print(f"Precision: {'float64' if use_f64 else 'float32'}")
    print(f"eta (fixed step): {eta:g}")
    print(f"Matrices: {matrices_path.resolve()}")
    print(f"Network:  {network_path.resolve()}")
    print(f"VAE:      {vae_path.resolve()}")

    fem = load_fem_matrices(matrices_path, dtype)
    ckpt = load_checkpoint(str(vae_path))
    model_obj = ckpt["model_obj"]
    model_cfg = ckpt.get("model_config") or {}
    model_param_dtype = jax.tree_util.tree_leaves(model_obj.params)[0].dtype
    nz = int(model_obj.latent_dim)
    if int(model_obj.p) != fem["p"]:
        raise ValueError(f"VAE p={model_obj.p} != matrices p={fem['p']}")

    nn_params, nz_nn, l_nn, nbnd_nn, hidden_act = load_latent_boundary_nn(
        network_path, dtype, nz_vae=nz
    )
    if l_nn != fem["l_count"] or nbnd_nn != fem["nbnd"]:
        raise ValueError(
            f"NN (L,Nbnd)=({l_nn},{nbnd_nn}) != FEM ({fem['l_count']},{fem['nbnd']}). "
            "Use matching Matrices.npz / network."
        )

    print(
        f"FEM: p={fem['p']}  Na={fem['na']}  L={fem['l_count']}  "
        f"Nbnd={fem['nbnd']}  nodes={int(fem['nodes'].shape[0])}  "
        f"assembly={'dense' if fem['dense'] else 'compact'}"
    )
    print(
        f"NN:  Nz={nz_nn}  L={l_nn}  Nbnd={nbnd_nn}  "
        f"hidden={hidden_act!r}  M={int(nn_params['w1'].shape[1])}"
    )

    data_min = float(model_cfg.get("data_min", 0.0))
    data_max = float(model_cfg.get("data_max", 1.0))
    inv_scale = max(data_max - data_min, 1e-8)
    use_post_scale = bool(args.post_scale)
    ps_threshold = float(args.post_scale_threshold)
    ps_factor = float(args.post_scale_factor)
    ps_sharpness = float(args.post_scale_sharpness)
    if use_post_scale:
        print(
            f"Post-scale ON: threshold={ps_threshold:g}, "
            f"factor={ps_factor:g}, sharpness={ps_sharpness:g}"
        )
    else:
        print("Post-scale OFF")

    def decode_raw(z):
        z_model = jnp.asarray(z, dtype=model_param_dtype)[None, :]
        a_norm = jnp.asarray(model_obj.decode(z_model)[0], dtype=dtype)
        return data_min + inv_scale * a_norm

    def decode_to_physical(z):
        a_phys = decode_raw(z)
        if use_post_scale:
            a_phys = soft_scale_above_threshold(
                a_phys,
                threshold=ps_threshold,
                scale=ps_factor,
                sharpness=ps_sharpness,
            )
        return a_phys

    def fem_solve(a_j):
        if fem["dense"]:
            return solve_system_multi_rhs_dense(
                fem["a_cells"], fem["b_mat"], fem["m_vec"], a_j
            )
        return solve_system_multi_rhs_compact(
            fem["elements"],
            fem["grad_inner"],
            fem["coeff0"],
            fem["quad_coeff"],
            fem["pixel_idx"],
            fem["b_mat"],
            fem["m_vec"],
            a_j,
        )

    # --- build observations once (not timed) ---
    key = jax.random.PRNGKey(int(args.seed))
    key_true, key_init = jax.random.split(key)
    z_true = jax.random.normal(key_true, (nz,), dtype=dtype)
    a_true = jnp.asarray(decode_to_physical(z_true), dtype=dtype)
    u_true_all = fem_solve(a_true)
    m_boundary = build_boundary_mass_matrix(
        fem["nodes"], fem["boundary_edges"], fem["boundary_nodes"]
    )
    u_obs = u_true_all[fem["boundary_nodes"], :].T  # (L, Nbnd)
    z0 = jax.random.normal(key_init, (nz,), dtype=dtype)
    jax.block_until_ready(u_obs)
    jax.block_until_ready(z0)
    print(
        f"Built U_obs from decode(z_true); ||z0||={float(jnp.linalg.norm(z0)):.4f}"
    )

    # --- losses (match inverse_reconstruction_grf_cracks_fem_latent.py) ---
    def nn_loss(z):
        return boundary_loss_latent_nn(
            z, nn_params, m_boundary, u_obs, hidden_act
        )

    def fem_loss(z):
        a_dec = decode_to_physical(z)
        u_all = fem_solve(a_dec)
        return boundary_loss_from_fem_solution(
            u_all, fem["boundary_nodes"], m_boundary, u_obs
        )

    # Fixed-step GD only: z <- z - eta * grad L(z)  (no line search, no loss re-eval)
    @jax.jit
    def gd_step_nn(z):
        g = jax.grad(nn_loss)(z)
        return z - eta * g

    @jax.jit
    def gd_step_fem(z):
        g = jax.grad(fem_loss)(z)
        return z - eta * g

    grad_nn = jax.jit(jax.grad(nn_loss)) if args.also_time_grad_only else None
    grad_fem = jax.jit(jax.grad(fem_loss)) if args.also_time_grad_only else None

    n_warm = max(0, int(args.n_warmup))
    n_rep = max(1, int(args.n_repeats))

    print("\nWarmup (per pipeline, compile excluded from timings)...")
    _warmup_fn("NN GD step", gd_step_nn, z0, n_warm)
    _warmup_fn("FEM GD step", gd_step_fem, z0, n_warm)
    if grad_nn is not None:
        _warmup_fn("NN grad only", grad_nn, z0, n_warm)
        _warmup_fn("FEM grad only", grad_fem, z0, n_warm)

    # Sanity: one step each, print losses (not timed)
    z_nn1 = gd_step_nn(z0)
    z_fem1 = gd_step_fem(z0)
    jax.block_until_ready(z_nn1)
    jax.block_until_ready(z_fem1)
    print(
        f"\nSanity (not timed): L_nn(z0)={float(nn_loss(z0)):.6e}  "
        f"L_fem(z0)={float(fem_loss(z0)):.6e}"
    )
    print(
        f"  after 1 fixed GD step from same z0: "
        f"L_nn={float(nn_loss(z_nn1)):.6e}  L_fem={float(fem_loss(z_fem1)):.6e}"
    )

    print(f"\nTiming fixed GD step from z0 ({n_rep} repeats, separate loops)...")
    print("  Timed: z_next = z0 - eta * grad L(z0)  [no line search]")
    t_nn = _time_fn(gd_step_nn, z0, n_rep)
    t_fem = _time_fn(gd_step_fem, z0, n_rep)

    print("\nResults (wall clock including device sync):")
    _summarize("NN  GD step", t_nn)
    _summarize("FEM GD step", t_fem)
    print(f"  Speedup FEM/NN (mean): {float(t_fem.mean() / max(t_nn.mean(), 1e-15)):.1f}x")
    if t_nn[0] > 2.0 * np.median(t_nn) or t_fem[0] > 2.0 * np.median(t_fem):
        print(
            "  Warning: first timed sample looks like an outlier "
            "(possible missed compile). Increase --n-warmup."
        )

    if grad_nn is not None:
        t_gn = _time_fn(grad_nn, z0, n_rep)
        t_gf = _time_fn(grad_fem, z0, n_rep)
        print("\nGrad-only (no axpy):")
        _summarize("NN  grad L(z)", t_gn)
        _summarize("FEM grad L(z)", t_gf)


if __name__ == "__main__":
    main()
