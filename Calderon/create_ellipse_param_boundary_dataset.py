"""
Build a supervised dataset for ellipse-parameter → boundary FEM surrogates.

For each sample j:
  1. Sample ellipse parameters theta_j = (cx, cy, a, b, theta) in [-1, 1]^2.
  2. Render piecewise-constant conductivity a(theta_j) on the P x P pixel grid.
  3. Solve the Calderon FEM problem and store boundary values U|_{dOmega}.

Saved arrays (compatible with train_network_boundary.py-style trainers):
  - ellipse_params : (J, 5)   inputs for a future NN (true parameter latent, no VAE)
  - U_cells        : (L, J, Nbnd) boundary FEM targets
  - a              : (J, Na)   optional conductivity images (for inspection / legacy)

Requires Matrices.npz from assemble_matrices.py.
"""
from __future__ import annotations

from pathlib import Path
import argparse

import jax
import jax.numpy as jnp
import numpy as np

from autoencoder.train_autoencoder import (
    make_pixel_centers,
    sample_ellipse_params,
    ellipse_images_from_params,
)
from create_data_boundary import solve_boundary_batched

PARAM_NAMES = ("cx", "cy", "a", "b", "theta")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Sample ellipse parameters, build conductivity images, solve FEM on the boundary, "
            "and save (ellipse_params, U_cells) for parameter-space surrogate training."
        )
    )
    parser.add_argument("--j-count", type=int, default=5000, help="Number of ellipse samples J.")
    parser.add_argument("--seed", type=int, default=4235)
    parser.add_argument("--use-double-precision", action="store_true")
    parser.add_argument("--matrices-path", type=str, default="Matrices_ellipse.npz")
    parser.add_argument("--out", type=str, default="Dataset_ellipse_param_boundary.npz")
    parser.add_argument("--ellipse-a-min", type=float, default=0.12)
    parser.add_argument("--ellipse-a-max", type=float, default=0.45)
    parser.add_argument("--ellipse-b-min", type=float, default=0.12)
    parser.add_argument("--ellipse-b-max", type=float, default=0.45)
    parser.add_argument(
        "--fem-chunk-size",
        type=int,
        default=256,
        help="FEM batch size along J (limits peak GPU memory during lax.scan).",
    )
    parser.add_argument(
        "--no-save-images",
        action="store_true",
        help="Omit conductivity images 'a' from the output npz (smaller file).",
    )
    args = parser.parse_args()

    use_double_precision = bool(args.use_double_precision)
    jax.config.update("jax_enable_x64", use_double_precision)
    dtype = jnp.float64 if use_double_precision else jnp.float32
    dtype_np = np.float64 if use_double_precision else np.float32
    print(
        f"Double precision: {'ON (float64)' if use_double_precision else 'OFF (float32)'}"
    )

    matrices_path = Path(args.matrices_path)
    if not matrices_path.exists():
        raise FileNotFoundError(
            f"{matrices_path} not found. Run assemble_matrices.py first."
        )

    print(f"Loading FEM matrices: {matrices_path.resolve()}")
    data = np.load(matrices_path, allow_pickle=False)
    b_mat = jnp.asarray(data["b_mat"], dtype=dtype)
    m_vec = jnp.asarray(data["m_vec"], dtype=dtype)
    boundary_edges = np.asarray(data["boundary_edges"])
    elements = jnp.asarray(data["elements"], dtype=jnp.int32)
    na = int(data["na"])
    has_dense = bool(np.asarray(data["has_dense_a_cells"])) if "has_dense_a_cells" in data else False
    use_compact = all(k in data for k in ["grad_inner", "coeff0", "quad_coeff", "pixel_idx"])
    if not has_dense and not use_compact:
        raise ValueError("Matrices file has neither dense A_cells nor compact stiffness data.")

    if has_dense:
        a_cells = jnp.asarray(data["A_cells"], dtype=dtype)
        grad_inner = coeff0 = quad_coeff = pixel_idx = None
    else:
        a_cells = None
        grad_inner = jnp.asarray(data["grad_inner"], dtype=dtype)
        coeff0 = jnp.asarray(data["coeff0"], dtype=dtype)
        quad_coeff = jnp.asarray(data["quad_coeff"], dtype=dtype)
        pixel_idx = jnp.asarray(data["pixel_idx"], dtype=jnp.int32)

    p = int(data["p"]) if "p" in data else int(round(np.sqrt(na)))
    if p * p != na:
        raise ValueError(f"Inconsistent matrix dimensions: na={na} is not P^2.")

    j_count = int(args.j_count)
    l_count = int(b_mat.shape[1])
    boundary_nodes = np.unique(boundary_edges.reshape(-1)).astype(np.int32)
    boundary_nodes_jax = jnp.asarray(boundary_nodes)
    nbnd = int(boundary_nodes.shape[0])

    a_range = (float(args.ellipse_a_min), float(args.ellipse_a_max))
    b_range = (float(args.ellipse_b_min), float(args.ellipse_b_max))

    print(
        f"Sampling J={j_count} ellipses on P={p} grid | "
        f"a in [{a_range[0]:.3g}, {a_range[1]:.3g}], b in [{b_range[0]:.3g}, {b_range[1]:.3g}]"
    )
    key = jax.random.PRNGKey(int(args.seed))
    grid_centers = make_pixel_centers(p).astype(dtype)
    ellipse_params = sample_ellipse_params(
        n_samples=j_count,
        a_range=a_range,
        b_range=b_range,
        key=key,
    ).astype(dtype)
    a_images = ellipse_images_from_params(grid_centers, ellipse_params).astype(dtype)
    if int(a_images.shape[1]) != na:
        raise ValueError(f"Image dimension mismatch: got {a_images.shape[1]}, expected na={na}.")

    print(
        f"Solving FEM (L={l_count} RHS, Nbnd={nbnd}, chunk={int(args.fem_chunk_size)})..."
    )
    u_cells = solve_boundary_batched(
        a_samples=a_images,
        chunk_size=int(args.fem_chunk_size),
        dense=has_dense,
        a_cells=a_cells,
        b_mat=b_mat,
        m_vec=m_vec,
        boundary_nodes_jax=boundary_nodes_jax,
        elements=elements,
        grad_inner=grad_inner,
        coeff0=coeff0,
        quad_coeff=quad_coeff,
        pixel_idx=pixel_idx,
    )
    u_cells_np = np.asarray(u_cells, dtype=dtype_np)

    out_path = Path(args.out)
    payload = {
        "ellipse_params": np.asarray(ellipse_params, dtype=dtype_np),
        "U_cells": u_cells_np,
        "boundary_nodes": boundary_nodes,
        "param_names": np.asarray(PARAM_NAMES),
        "input_type": np.asarray("ellipse_params"),
        "ellipse_a_range": np.asarray(a_range, dtype=dtype_np),
        "ellipse_b_range": np.asarray(b_range, dtype=dtype_np),
        "J": np.int32(j_count),
        "Na": np.int32(na),
        "P": np.int32(p),
        "L": np.int32(l_count),
        "Nbnd": np.int32(nbnd),
        "param_dim": np.int32(5),
        "seed": np.int32(args.seed),
        "use_double_precision": np.asarray(use_double_precision),
        "matrices_path": np.asarray(str(matrices_path.resolve())),
    }
    if not bool(args.no_save_images):
        payload["a"] = np.asarray(a_images, dtype=dtype_np)

    np.savez_compressed(out_path, **payload)
    print(f"Saved {out_path.resolve()}")
    print(
        f"  ellipse_params {payload['ellipse_params'].shape} | "
        f"U_cells {u_cells_np.shape} (L, J, Nbnd)"
    )
    if "a" in payload:
        print(f"  conductivity a {payload['a'].shape}")


if __name__ == "__main__":
    main()
