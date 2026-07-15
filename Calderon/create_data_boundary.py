"""
Build supervised data for ellipse VAE latent → boundary FEM surrogate training.

Generation modes (--generation-mode):

  1  Sample ellipses → FEM on true images → encode images to z.
     Pairs (z, U) with U from exact ellipse conductivities.

  2  Sample ellipses → encode to z → decode(z) → FEM on decoded images.
     Pairs (z, U) with U from VAE-reconstructed conductivities (coeff0 added in assembly).

  3  Sample z ~ N(0, σ²I) → decode(z) → FEM on decoded images.
     No ellipse sampling; pairs (z, U) cover latent space directly.

Requires Matrices.npz from assemble_matrices.py. Modes 1–3 require a trained ellipse VAE.
"""
from __future__ import annotations

from pathlib import Path
import argparse

import jax
import jax.numpy as jnp
import numpy as np

from autoencoder.autoencoder_shared import load_checkpoint
from autoencoder.train_autoencoder import (
    make_pixel_centers,
    sample_ellipse_params,
    ellipse_images_from_params,
)


@jax.jit
def solve_system_multi_rhs(a_cells, b_mat, m_vec, a_j):
    # A(a) = A0 + sum_i a_i A_i
    a = a_cells[0] + jnp.tensordot(a_j, a_cells[1:], axes=(0, 0))
    k = a.shape[0]
    l_count = b_mat.shape[1]

    aug = jnp.zeros((k + 1, k + 1), dtype=a.dtype)
    aug = aug.at[:k, :k].set(a)
    aug = aug.at[:k, k].set(m_vec)
    aug = aug.at[k, :k].set(m_vec)

    rhs = jnp.concatenate([b_mat, jnp.zeros((1, l_count), dtype=b_mat.dtype)], axis=0)
    sol = jnp.linalg.solve(aug, rhs)
    return sol[:k, :]  # (K, L)


@jax.jit
def assemble_system_from_compact(
    elements, grad_inner, coeff0, quad_coeff, pixel_idx, a_j, m_vec
):
    """
    Assemble dense stiffness matrix A(a) from compact per-element representation.
    """
    a_e = coeff0 + jnp.sum(quad_coeff * a_j[pixel_idx], axis=1)  # (Ne,)
    num_nodes = m_vec.shape[0]
    a = jnp.zeros((num_nodes, num_nodes), dtype=grad_inner.dtype)
    for i_local in range(3):
        ii = elements[:, i_local]
        for j_local in range(3):
            jj = elements[:, j_local]
            a = a.at[ii, jj].add(a_e * grad_inner[:, i_local, j_local])
    return a


@jax.jit
def solve_system_multi_rhs_compact(
    elements, grad_inner, coeff0, quad_coeff, pixel_idx, b_mat, m_vec, a_j
):
    a = assemble_system_from_compact(
        elements, grad_inner, coeff0, quad_coeff, pixel_idx, a_j, m_vec
    )
    num_nodes = m_vec.shape[0]
    l_count = b_mat.shape[1]
    aug = jnp.zeros((num_nodes + 1, num_nodes + 1), dtype=a.dtype)
    aug = aug.at[:num_nodes, :num_nodes].set(a)
    aug = aug.at[:num_nodes, num_nodes].set(m_vec)
    aug = aug.at[num_nodes, :num_nodes].set(m_vec)
    rhs = jnp.concatenate([b_mat, jnp.zeros((1, l_count), dtype=b_mat.dtype)], axis=0)
    sol = jnp.linalg.solve(aug, rhs)
    return sol[:num_nodes, :]


@jax.jit
def solve_many_samples_boundary(a_cells, b_mat, m_vec, boundary_nodes, a_samples):
    """Compiled sample loop using lax.scan, returning boundary-only FEM outputs."""

    def scan_body(carry, a_j):
        u_all = solve_system_multi_rhs(a_cells, b_mat, m_vec, a_j)  # (K,L)
        u_bnd = u_all[boundary_nodes, :].T  # (L,Nbnd)
        return carry, u_bnd

    _, u_stack = jax.lax.scan(scan_body, None, a_samples)  # (J, L, Nbnd)
    return jnp.transpose(u_stack, (1, 0, 2))  # (L, J, Nbnd)


@jax.jit
def solve_many_samples_boundary_compact(
    elements,
    grad_inner,
    coeff0,
    quad_coeff,
    pixel_idx,
    b_mat,
    m_vec,
    boundary_nodes,
    a_samples,
):
    def scan_body(carry, a_j):
        u_all = solve_system_multi_rhs_compact(
            elements, grad_inner, coeff0, quad_coeff, pixel_idx, b_mat, m_vec, a_j
        )
        u_bnd = u_all[boundary_nodes, :].T
        return carry, u_bnd

    _, u_stack = jax.lax.scan(scan_body, None, a_samples)
    return jnp.transpose(u_stack, (1, 0, 2))


def solve_boundary_batched(
    *,
    a_samples: jnp.ndarray,
    chunk_size: int,
    dense: bool,
    a_cells,
    b_mat,
    m_vec,
    boundary_nodes_jax,
    elements,
    grad_inner,
    coeff0,
    quad_coeff,
    pixel_idx,
    progress: bool = False,
) -> jnp.ndarray:
    """Run FEM for conductivity samples in chunks; return U_cells (L, J, Nbnd)."""
    j_total = int(a_samples.shape[0])
    chunk_size = max(1, int(chunk_size))
    u_parts = []
    for s in range(0, j_total, chunk_size):
        e = min(s + chunk_size, j_total)
        chunk = a_samples[s:e]
        if dense:
            u_chunk = solve_many_samples_boundary(
                a_cells, b_mat, m_vec, boundary_nodes_jax, chunk
            )
        else:
            u_chunk = solve_many_samples_boundary_compact(
                elements,
                grad_inner,
                coeff0,
                quad_coeff,
                pixel_idx,
                b_mat,
                m_vec,
                boundary_nodes_jax,
                chunk,
            )
        u_parts.append(u_chunk)
        if progress:
            print(f"  FEM boundary data: {e}/{j_total} samples completed", flush=True)
    return jnp.concatenate(u_parts, axis=1)


def vae_phys_scales(model_config: dict | None) -> tuple[float, float]:
    """Physical [data_min, data_max] for VAE encode/decode (ellipse default: [0, 1])."""
    mc = dict(model_config or {})
    data_min = float(mc.get("data_min", 0.0))
    data_max = float(mc.get("data_max", 1.0))
    if data_max <= data_min:
        data_max = data_min + 1.0
    return data_min, data_max


def encode_physical_to_latent(
    model_obj,
    a_phys: np.ndarray,
    *,
    data_min: float,
    data_max: float,
    batch_size: int,
    progress: bool = False,
) -> np.ndarray:
    model_param_dtype = jax.tree_util.tree_leaves(model_obj.params)[0].dtype
    inv_scale = max(float(data_max) - float(data_min), 1e-8)
    n = int(a_phys.shape[0])
    batch_size = max(1, int(batch_size))
    z_parts: list[np.ndarray] = []
    for s in range(0, n, batch_size):
        e = min(s + batch_size, n)
        a_norm = ((a_phys[s:e] - data_min) / inv_scale).astype(np.float32)
        xb = jnp.asarray(a_norm, dtype=model_param_dtype)
        z_parts.append(np.asarray(model_obj.encode(xb), dtype=np.float32))
        if progress:
            print(f"  VAE encode: {e}/{n} samples completed", flush=True)
    return np.concatenate(z_parts, axis=0)


def decode_latent_to_physical(
    model_obj,
    z_latent: np.ndarray,
    *,
    data_min: float,
    data_max: float,
    batch_size: int,
    progress: bool = False,
) -> np.ndarray:
    model_param_dtype = jax.tree_util.tree_leaves(model_obj.params)[0].dtype
    inv_scale = max(float(data_max) - float(data_min), 1e-8)
    n = int(z_latent.shape[0])
    batch_size = max(1, int(batch_size))
    a_parts: list[np.ndarray] = []
    for s in range(0, n, batch_size):
        e = min(s + batch_size, n)
        zb = jnp.asarray(z_latent[s:e], dtype=model_param_dtype)
        a_norm = model_obj.decode(zb)
        a_phys = float(data_min) + inv_scale * np.asarray(a_norm, dtype=np.float32)
        a_parts.append(a_phys.astype(np.float32))
        if progress:
            print(f"  VAE decode: {e}/{n} samples completed", flush=True)
    return np.concatenate(a_parts, axis=0)


def sample_latent_prior(
    j_count: int,
    nz: int,
    *,
    seed: int,
    std: float,
) -> np.ndarray:
    rng = np.random.default_rng(int(seed))
    return (rng.standard_normal((j_count, nz)).astype(np.float32) * float(std))


def load_vae(vae_path: Path, *, p_expected: int):
    ckpt = load_checkpoint(vae_path)
    model_obj = ckpt["model_obj"]
    nz = int(ckpt["latent_dim"])
    p_vae = int(model_obj.p) if int(model_obj.p) > 0 else int(ckpt["p"] or 0)
    if p_vae != int(p_expected):
        raise ValueError(
            f"VAE grid mismatch: model p={p_vae} but matrices/dataset P={p_expected}."
        )
    data_min, data_max = vae_phys_scales(ckpt.get("model_config"))
    return model_obj, nz, data_min, data_max


def main():
    parser = argparse.ArgumentParser(
        description="Generate ellipse / VAE-latent → boundary FEM training data."
    )
    parser.add_argument("--j-count", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=2351)
    parser.add_argument("--use-double-precision", action="store_true")
    parser.add_argument("--matrices-path", type=str, default="Matrices_ellipse.npz") #######CHANGE
    parser.add_argument("--out", type=str, default="Dataset_boundary.npz")
    parser.add_argument("--ellipse-a-min", type=float, default=0.12)
    parser.add_argument("--ellipse-a-max", type=float, default=0.45)
    parser.add_argument("--ellipse-b-min", type=float, default=0.12)
    parser.add_argument("--ellipse-b-max", type=float, default=0.45)
    parser.add_argument(
        "--generation-mode",
        type=int,
        choices=[1, 2, 3],
        default=2,
        help=(
            "1: ellipse→FEM→encode; "
            "2: ellipse→encode→decode→FEM; "
            "3: sample z→decode→FEM."
        ),
    )
    parser.add_argument(
        "--vae-model-path",
        type=str,
        default="ellipse_ae_model_ep10000.npz",
        help="Trained ellipse VAE checkpoint (required for all generation modes).",
    )
    parser.add_argument("--encode-batch-size", type=int, default=512)
    parser.add_argument(
        "--fem-chunk-size",
        type=int,
        default=256,
        help="FEM samples per JAX scan chunk (0 = all J at once).",
    )
    parser.add_argument(
        "--latent-prior-std",
        type=float,
        default=1.0,
        help="Standard deviation for z ~ N(0, σ²I) in mode 3.",
    )
    parser.add_argument(
        "--latent-prior-seed",
        type=int,
        default=None,
        help="RNG seed for mode-3 latent sampling (default: --seed + 1).",
    )
    parser.add_argument(
        "--progress",
        action="store_true",
        help="Print progress during VAE encode/decode and FEM chunks.",
    )
    args = parser.parse_args()

    generation_mode = int(args.generation_mode)
    use_double_precision = bool(args.use_double_precision)
    jax.config.update("jax_enable_x64", use_double_precision)
    dtype = jnp.float64 if use_double_precision else jnp.float32
    dtype_np = np.float64 if use_double_precision else np.float32
    print(
        f"Double precision: {'ON (float64)' if use_double_precision else 'OFF (float32)'}"
    )
    print(f"Generation mode: {generation_mode}")

    matrices_path = Path(args.matrices_path)
    if not matrices_path.exists():
        raise FileNotFoundError(
            f"{matrices_path} not found. Run assemble_matrices.py first."
        )

    vae_path = Path(args.vae_model_path)
    if not vae_path.exists():
        raise FileNotFoundError(f"VAE checkpoint not found: {vae_path}")

    print(f"Loading Calderon matrices from: {matrices_path.resolve()}")
    data = np.load(matrices_path, allow_pickle=False)
    b_mat = jnp.asarray(data["b_mat"], dtype=dtype)  # (K, L)
    m_vec = jnp.asarray(data["m_vec"], dtype=dtype)  # (K,)
    boundary_edges = np.asarray(data["boundary_edges"])
    elements = jnp.asarray(data["elements"], dtype=jnp.int32)
    na = int(data["na"])
    has_dense = bool(np.asarray(data["has_dense_a_cells"])) if "has_dense_a_cells" in data else False
    use_compact = all(k in data for k in ["grad_inner", "coeff0", "quad_coeff", "pixel_idx"])

    if not has_dense and not use_compact:
        raise ValueError(
            "Matrices file has neither dense A_cells nor compact stiffness data."
        )

    if has_dense:
        a_cells = jnp.asarray(data["A_cells"], dtype=dtype)  # (Na+1, K, K)
        grad_inner = coeff0 = quad_coeff = pixel_idx = None
    else:
        a_cells = None
        grad_inner = jnp.asarray(data["grad_inner"], dtype=dtype)
        coeff0 = jnp.asarray(data["coeff0"], dtype=dtype)
        quad_coeff = jnp.asarray(data["quad_coeff"], dtype=dtype)
        pixel_idx = jnp.asarray(data["pixel_idx"], dtype=jnp.int32)

    p = int(data["p"]) if "p" in data else int(round(np.sqrt(na)))
    if p * p != na:
        raise ValueError(f"Inconsistent matrix dimensions: na={na} is not a square P^2.")

    j_count = int(args.j_count)
    l_count = int(b_mat.shape[1])
    boundary_nodes = np.unique(boundary_edges.reshape(-1)).astype(np.int32)
    boundary_nodes_jax = jnp.asarray(boundary_nodes)
    nbnd = int(boundary_nodes.shape[0])
    fem_chunk = int(args.fem_chunk_size) if int(args.fem_chunk_size) > 0 else j_count
    encode_batch = max(1, int(args.encode_batch_size))
    show_progress = bool(args.progress)

    print(f"Loading VAE: {vae_path.resolve()}")
    model_obj, nz, data_min, data_max = load_vae(vae_path, p_expected=p)
    print(f"VAE latent_dim={nz}, data range [{data_min:.4g}, {data_max:.4g}]")

    key = jax.random.PRNGKey(args.seed)
    grid_centers = make_pixel_centers(p).astype(dtype)

    ellipse_params: np.ndarray | None = None
    a_true_np: np.ndarray | None = None
    z_latent_np: np.ndarray | None = None
    a_decoded_np: np.ndarray | None = None
    a_for_fem_np: np.ndarray | None = None

    if generation_mode in (1, 2):
        print(f"Generating J={j_count} ellipse images on P={p} grid...")
        ellipse_params = np.asarray(
            sample_ellipse_params(
                n_samples=j_count,
                a_range=(args.ellipse_a_min, args.ellipse_a_max),
                b_range=(args.ellipse_b_min, args.ellipse_b_max),
                key=key,
            ),
            dtype=dtype_np,
        )
        x_images = ellipse_images_from_params(grid_centers, jnp.asarray(ellipse_params)).astype(dtype)
        if int(x_images.shape[1]) != na:
            raise ValueError(
                f"Image dimension mismatch: got {x_images.shape[1]}, expected na={na}."
            )
        a_true_np = np.asarray(x_images, dtype=np.float32)

    if generation_mode == 1:
        print("Mode 1: FEM on true ellipse images, then VAE encode.")
        a_for_fem_np = a_true_np.astype(dtype_np, copy=False)
        print(
            f"Solving {j_count} FEM systems ({l_count} RHS each, coeff0 in assembly)..."
        )
        u_cells = solve_boundary_batched(
            a_samples=jnp.asarray(a_for_fem_np, dtype=dtype),
            chunk_size=fem_chunk,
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
            progress=show_progress,
        )
        u_cells_np = np.asarray(u_cells, dtype=dtype_np)
        print(f"VAE encode: J={j_count}, Nz={nz}, batch={encode_batch}")
        z_latent_np = encode_physical_to_latent(
            model_obj,
            a_true_np,
            data_min=data_min,
            data_max=data_max,
            batch_size=encode_batch,
            progress=show_progress,
        )
        fem_source = "true_ellipse"

    elif generation_mode == 2:
        print("Mode 2: encode ellipses → decode(z) → FEM on decoded images.")
        print(f"VAE encode: J={j_count}, Nz={nz}, batch={encode_batch}")
        z_latent_np = encode_physical_to_latent(
            model_obj,
            a_true_np,
            data_min=data_min,
            data_max=data_max,
            batch_size=encode_batch,
            progress=show_progress,
        )
        print(f"VAE decode(z): J={j_count}, batch={encode_batch}")
        a_decoded_np = decode_latent_to_physical(
            model_obj,
            z_latent_np,
            data_min=data_min,
            data_max=data_max,
            batch_size=encode_batch,
            progress=show_progress,
        )
        a_for_fem_np = a_decoded_np.astype(dtype_np, copy=False)
        print(
            f"Solving {j_count} FEM systems on decoded conductivities "
            f"({l_count} RHS each, coeff0 in assembly)..."
        )
        u_cells = solve_boundary_batched(
            a_samples=jnp.asarray(a_for_fem_np, dtype=dtype),
            chunk_size=fem_chunk,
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
            progress=show_progress,
        )
        u_cells_np = np.asarray(u_cells, dtype=dtype_np)
        fem_source = "decoded"

    elif generation_mode == 3:
        prior_seed = int(args.latent_prior_seed) if args.latent_prior_seed is not None else int(args.seed) + 1
        print(
            f"Mode 3: sample z ~ N(0, {float(args.latent_prior_std):.4g}² I), "
            f"decode, FEM (seed={prior_seed})."
        )
        z_latent_np = sample_latent_prior(
            j_count,
            nz,
            seed=prior_seed,
            std=float(args.latent_prior_std),
        )
        print(f"VAE decode(z): J={j_count}, batch={encode_batch}")
        a_decoded_np = decode_latent_to_physical(
            model_obj,
            z_latent_np,
            data_min=data_min,
            data_max=data_max,
            batch_size=encode_batch,
            progress=show_progress,
        )
        a_for_fem_np = a_decoded_np.astype(dtype_np, copy=False)
        print(
            f"Solving {j_count} FEM systems on decoded conductivities "
            f"({l_count} RHS each, coeff0 in assembly)..."
        )
        u_cells = solve_boundary_batched(
            a_samples=jnp.asarray(a_for_fem_np, dtype=dtype),
            chunk_size=fem_chunk,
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
            progress=show_progress,
        )
        u_cells_np = np.asarray(u_cells, dtype=dtype_np)
        fem_source = "latent_prior_decoded"

    else:
        raise ValueError(f"Unsupported generation_mode={generation_mode}")

    out_path = Path(args.out)
    payload: dict = {
        "z_latent": z_latent_np,
        "U_cells": u_cells_np,
        "boundary_nodes": boundary_nodes,
        "input_type": np.asarray("vae_latent"),
        "dataset_type": np.asarray("ellipse"),
        "generation_mode": np.int32(generation_mode),
        "fem_conductivity_source": np.asarray(fem_source),
        "J": np.asarray(j_count),
        "Na": np.asarray(na),
        "P": np.asarray(p),
        "L": np.asarray(l_count),
        "Nbnd": np.asarray(nbnd),
        "Nz": np.asarray(nz),
        "use_double_precision": np.asarray(use_double_precision),
        "matrices_path": np.asarray(str(matrices_path.resolve())),
        "vae_model_path": np.asarray(str(vae_path.resolve())),
        "data_min": np.float32(data_min),
        "data_max": np.float32(data_max),
        "latent_prior_std": np.float32(args.latent_prior_std),
    }

    if a_true_np is not None:
        payload["a"] = a_true_np
    if ellipse_params is not None:
        payload["ellipse_params"] = ellipse_params
    if a_decoded_np is not None:
        payload["a_decoded"] = a_decoded_np
    if a_for_fem_np is not None:
        payload["a_fem"] = np.asarray(a_for_fem_np, dtype=dtype_np)

    np.savez_compressed(out_path, **payload)
    print(f"Saved {out_path.resolve()}")
    print(f"  z_latent {z_latent_np.shape} (J, Nz)")
    print(f"  U_cells {u_cells_np.shape} (L, J, Nbnd) — FEM source: {fem_source}")
    if a_true_np is not None:
        print(f"  a {a_true_np.shape} (true ellipse images)")
    if a_decoded_np is not None:
        print(f"  a_decoded {a_decoded_np.shape}")
    if a_for_fem_np is not None:
        print(f"  a_fem {np.asarray(a_for_fem_np).shape} (passed to FEM assembly)")


if __name__ == "__main__":
    main()
