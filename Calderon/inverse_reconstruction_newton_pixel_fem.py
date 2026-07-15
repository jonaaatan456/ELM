"""
FEM surrogate inverse reconstruction in pixel space only.

Optimizers (select via --optimizer):
  - newton: Newton–CG (Hessian–vector products + jax.scipy.sparse.linalg.cg) with
    Armijo line search on the pixel vector a.
  - lbfgs: jaxopt.LBFGS directly on the pixel vector a.

This is a reduced copy of inverse_reconstruction.py: no ELM/NN latent surrogate,
no latent z optimization path—only direct optimization of pixel coefficients a.

Optional ``--pixel-init-from`` loads a previous run's pixel vector (e.g.
``run1_pixel_final.npz`` from inverse_reconstruction.py) as the starting conductivity a0
instead of the VAE decode of z0.
"""
from pathlib import Path
import argparse
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from scipy.io import savemat
from jax.scipy.sparse.linalg import cg

try:
    from jaxopt import LBFGS
except ImportError:  # pragma: no cover
    LBFGS = None

from autoencoder.train_autoencoder import (
    make_pixel_centers,
    sample_ellipse_params,
    ellipse_images_from_params,
)
from autoencoder.autoencoder_shared import load_checkpoint

try:
    import matplotlib.pyplot as plt
except ImportError:  # pragma: no cover
    plt = None


@jax.jit
def assemble_system_from_compact(
    elements, grad_inner, coeff0, quad_coeff, pixel_idx, a_j, m_vec
):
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
def solve_system_multi_rhs_dense(a_cells, b_mat, m_vec, a_j):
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
def build_boundary_mass_matrix(nodes, boundary_edges, boundary_nodes):
    nb = boundary_nodes.shape[0]
    n_nodes = nodes.shape[0]
    g2b = jnp.full((n_nodes,), -1, dtype=jnp.int32)
    g2b = g2b.at[boundary_nodes].set(jnp.arange(nb, dtype=jnp.int32))

    i = boundary_edges[:, 0]
    j = boundary_edges[:, 1]
    ii = g2b[i]
    jj = g2b[j]
    xi = nodes[i, 0]
    yi = nodes[i, 1]
    xj = nodes[j, 0]
    yj = nodes[j, 1]
    edge_len = jnp.sqrt((xj - xi) ** 2 + (yj - yi) ** 2)

    m_bnd = jnp.zeros((nb, nb), dtype=nodes.dtype)
    diag = edge_len / 3.0
    off = edge_len / 6.0
    m_bnd = m_bnd.at[ii, ii].add(diag)
    m_bnd = m_bnd.at[jj, jj].add(diag)
    m_bnd = m_bnd.at[ii, jj].add(off)
    m_bnd = m_bnd.at[jj, ii].add(off)
    return m_bnd


@jax.jit
def boundary_loss_from_fem_solution(u_all, boundary_nodes, m_boundary, u_obs):
    u_bnd = u_all[boundary_nodes, :].T  # (L, Nbnd)
    diff = u_bnd - u_obs
    mdiff_t = m_boundary @ diff.T
    return 0.5 * jnp.sum(diff.T * mdiff_t)


@partial(jax.jit, static_argnums=(1,))
def pixel_jump_l1(a_vec, p, eps):
    a_img = a_vec.reshape((p, p))
    h = 2.0 / p
    diff_x = a_img[:, 1:] - a_img[:, :-1]
    diff_y = a_img[1:, :] - a_img[:-1, :]
    jump_x = jnp.sqrt(diff_x * diff_x + eps * eps) - eps
    jump_y = jnp.sqrt(diff_y * diff_y + eps * eps) - eps
    return h * (jnp.sum(jump_x) + jnp.sum(jump_y))


@partial(jax.jit, static_argnums=(1,))
def pixel_jump_l2(a_vec, p):
    a_img = a_vec.reshape((p, p))
    h = 2.0 / p
    diff_x = a_img[:, 1:] - a_img[:, :-1]
    diff_y = a_img[1:, :] - a_img[:-1, :]
    return h * (jnp.sum(diff_x * diff_x) + jnp.sum(diff_y * diff_y))


def mean_l2_image_loss(x_hat, x_true):
    diff = jnp.asarray(x_hat) - jnp.asarray(x_true)
    return jnp.mean(diff * diff)


def _clip_np(x):
    x = np.asarray(x, dtype=np.float32)
    return np.clip(x, 0.0, 1.0)


def maybe_init_plot(enabled, a_true_np, pred0_np, p):
    if not enabled:
        return None, None, None
    plt.ion()
    fig, axes = plt.subplots(1, 2, figsize=(8, 4), constrained_layout=True)
    a_true_disp = _clip_np(a_true_np)
    pred0_disp = _clip_np(pred0_np)
    vmin = float(min(np.min(a_true_disp), np.min(pred0_disp)))
    vmax = float(max(np.max(a_true_disp), np.max(pred0_disp)))
    if vmax <= vmin:
        vmax = vmin + 1e-6
    axes[0].imshow(a_true_disp.reshape(p, p), cmap="gray", vmin=vmin, vmax=vmax)
    axes[0].set_title("Target")
    axes[0].axis("off")
    pred_im = axes[1].imshow(
        np.asarray(pred0_disp, dtype=np.float32).reshape(p, p),
        cmap="gray",
        vmin=vmin,
        vmax=vmax,
    )
    axes[1].set_title("Predicted")
    axes[1].axis("off")
    fig.canvas.draw()
    fig.canvas.flush_events()
    return fig, axes, pred_im


def maybe_update_plot(fig, pred_im, decoded_np, p, it, loss_val=None, img_l2_val=None):
    if fig is None or pred_im is None:
        return
    pred_im.set_data(_clip_np(decoded_np).reshape(p, p))
    if loss_val is not None and img_l2_val is not None:
        pred_im.axes.set_title(
            f"Predicted (iter={it})\nloss={loss_val:.3e}, img_l2={img_l2_val:.3e}"
        )
    else:
        pred_im.axes.set_title(f"Predicted (iter={it})")
    fig.canvas.draw()
    fig.canvas.flush_events()
    plt.pause(0.001)


def main():
    parser = argparse.ArgumentParser(
        description="FEM + pixel-space inverse reconstruction (Newton–CG or jaxopt LBFGS)."
    )
    parser.add_argument("--use-double-precision", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--target-seed", type=int, default=None)
    parser.add_argument("--init-seed", type=int, default=None)
    parser.add_argument("--n-iter", type=int, default=120)

    parser.add_argument(
        "--optimizer",
        type=str,
        choices=["newton", "lbfgs"],
        default="lbfgs",
        help="newton: Newton–CG + Armijo on a. lbfgs: jaxopt.LBFGS on a.",
    )
    parser.add_argument(
        "--lbfgs-history-size",
        type=int,
        default=20,
        help="LBFGS memory size (jaxopt LBFGS history_size).",
    )
    parser.add_argument(
        "--lbfgs-tol",
        type=float,
        default=1e-6,
        help="Stopping tolerance on gradient norm (jaxopt LBFGS state.error).",
    )
    parser.add_argument(
        "--lbfgs-linesearch",
        type=str,
        choices=["backtracking", "zoom", "hager-zhang"],
        default="zoom",
        help="Line search used by jaxopt.LBFGS.",
    )
    parser.add_argument(
        "--lbfgs-maxls",
        type=int,
        default=30,
        help="Max line-search inner iterations per LBFGS step (jaxopt maxls).",
    )

    parser.add_argument(
        "--ls-alpha0",
        type=float,
        default=1.0,
        help="Initial trial step size for Armijo along Newton direction (often 1.0).",
    )
    parser.add_argument("--ls-rho", type=float, default=0.5)
    parser.add_argument("--ls-c1", type=float, default=1e-4)
    parser.add_argument("--ls-max-steps", type=int, default=20)
    parser.add_argument("--ls-alpha-min", type=float, default=1e-12)

    parser.add_argument(
        "--cg-tol",
        type=float,
        default=1e-6,
        help="Relative tolerance for CG solve of H p = -g (JAX cg: residual norm).",
    )
    parser.add_argument("--cg-atol", type=float, default=0.0)
    parser.add_argument(
        "--cg-maxiter",
        type=int,
        default=50,
        help="Max CG iterations (default: JAX default ~10*dim).",
    )
    parser.add_argument(
        "--hessian-damping",
        type=float,
        default=0.0,
        help="Levenberg-style damping: solve (H + mu I) p = -g with mu >= 0.",
    )

    parser.add_argument("--n-log", type=int, default=10)
    parser.add_argument("--matrices-path", type=str, default="Matrices.npz")
    parser.add_argument(
        "--pixel-jump-reg-weight",
        type=float,
        default=0.0,
        help="lambda for data_loss + lambda * R(a).",
    )
    parser.add_argument(
        "--pixel-jump-reg-type",
        type=str,
        choices=["l1", "l2"],
        default="l1",
    )
    parser.add_argument("--pixel-jump-reg-eps", type=float, default=1e-6)

    parser.add_argument("--vae-model-path", type=str, required=True)
    parser.add_argument("--out", type=str, default="reconstruction_iterations_newton.npz")
    parser.add_argument("--ellipse-a-min", type=float, default=0.12)
    parser.add_argument("--ellipse-a-max", type=float, default=0.45)
    parser.add_argument("--ellipse-b-min", type=float, default=0.12)
    parser.add_argument("--ellipse-b-max", type=float, default=0.45)
    parser.add_argument("--z-init-std", type=float, default=0.0)
    parser.add_argument(
        "--pixel-init-from",
        type=str,
        default=None,
        help=(
            "Optional path to an .npz with a previous pixel conductivity to use as a0. "
            "Tries keys in order: pixel_final (e.g. run1_pixel_final.npz), non-empty a_final, "
            "pred_img_hist (last row). Must match na (and p if stored in the file)."
        ),
    )
    parser.add_argument("--plot", action="store_true")
    parser.add_argument("--n-plot", type=int, default=10)
    parser.add_argument("--mat-out", type=str, default="reconstruction_iterations_newton.mat")
    args = parser.parse_args()
    optimizer = str(args.optimizer)
    method_tag = f"{optimizer}_pixel_fem"
    if optimizer == "lbfgs" and LBFGS is None:
        raise ImportError(
            "jaxopt is required for --optimizer lbfgs. Install with: pip install jaxopt"
        )
    out_path = Path(args.out)
    mat_out_path = Path(args.mat_out)

    use_double_precision = bool(args.use_double_precision)
    jax.config.update("jax_enable_x64", use_double_precision)
    dtype = jnp.float64 if use_double_precision else jnp.float32
    dtype_np = np.float64 if use_double_precision else np.float32
    print(f"Double precision: {'ON (float64)' if use_double_precision else 'OFF (float32)'}")

    matrices_path = Path(args.matrices_path)
    vae_model_path = Path(args.vae_model_path)
    pixel_jump_reg_weight = float(args.pixel_jump_reg_weight)
    pixel_jump_reg_type = str(args.pixel_jump_reg_type)
    pixel_jump_reg_eps = float(args.pixel_jump_reg_eps)
    hessian_damping = float(args.hessian_damping)
    if hessian_damping < 0.0:
        raise ValueError("--hessian-damping must be non-negative.")

    for pth in (matrices_path, vae_model_path):
        if not pth.exists():
            raise FileNotFoundError(f"Missing required file: {pth}")

    mat = np.load(matrices_path, allow_pickle=False)
    ckpt = load_checkpoint(vae_model_path)
    model_obj = ckpt["model_obj"]
    model_param_dtype = jax.tree_util.tree_leaves(model_obj.params)[0].dtype
    nz_vae = int(model_obj.latent_dim)

    nodes = jnp.asarray(mat["nodes"], dtype=dtype)
    boundary_edges = jnp.asarray(mat["boundary_edges"], dtype=jnp.int32)
    elements = jnp.asarray(mat["elements"], dtype=jnp.int32)
    b_mat = jnp.asarray(mat["b_mat"], dtype=dtype)
    m_vec = jnp.asarray(mat["m_vec"], dtype=dtype)
    na = int(mat["na"])
    p = int(mat["p"]) if "p" in mat else int(round(np.sqrt(na)))

    pixel_init_from = args.pixel_init_from
    pixel_init_loaded = None
    if pixel_init_from:
        pin_path = Path(pixel_init_from)
        if not pin_path.exists():
            raise FileNotFoundError(f"--pixel-init-from not found: {pin_path}")
        init_np = np.load(pin_path, allow_pickle=False)
        if "pixel_final" in init_np.files:
            pix = np.asarray(init_np["pixel_final"], dtype=dtype_np).reshape(-1)
        elif "a_final" in init_np.files and np.asarray(init_np["a_final"]).size > 0:
            pix = np.asarray(init_np["a_final"], dtype=dtype_np).reshape(-1)
        elif "pred_img_hist" in init_np.files:
            pix = np.asarray(init_np["pred_img_hist"][-1], dtype=dtype_np).reshape(-1)
        else:
            raise ValueError(
                f"{pin_path} must contain 'pixel_final', non-empty 'a_final', or 'pred_img_hist'."
            )
        if pix.shape[0] != na:
            raise ValueError(
                f"--pixel-init-from length {pix.shape[0]} does not match na={na} from matrices."
            )
        if "p" in init_np.files and int(np.asarray(init_np["p"]).reshape(())) != p:
            raise ValueError(
                f"--pixel-init-from grid p={int(init_np['p'])} does not match matrices p={p}."
            )
        pixel_init_loaded = pix

    has_dense = bool(np.asarray(mat["has_dense_a_cells"])) if "has_dense_a_cells" in mat else False
    use_compact = all(k in mat for k in ["grad_inner", "coeff0", "quad_coeff", "pixel_idx"])
    if not has_dense and not use_compact:
        raise ValueError("Matrices file has neither dense A_cells nor compact stiffness data.")
    if has_dense:
        a_cells = jnp.asarray(mat["A_cells"], dtype=dtype)
    else:
        a_cells = None
        grad_inner = jnp.asarray(mat["grad_inner"], dtype=dtype)
        coeff0 = jnp.asarray(mat["coeff0"], dtype=dtype)
        quad_coeff = jnp.asarray(mat["quad_coeff"], dtype=dtype)
        pixel_idx = jnp.asarray(mat["pixel_idx"], dtype=jnp.int32)

    l_count_sur = int(b_mat.shape[1])

    if int(model_obj.p) != p:
        raise ValueError(
            f"VAE grid mismatch: model p={int(model_obj.p)} but matrices p={p}."
        )
    base_seed = int(args.seed)
    target_seed = base_seed if args.target_seed is None else int(args.target_seed)
    init_seed = (base_seed + 1) if args.init_seed is None else int(args.init_seed)
    key_tgt = jax.random.PRNGKey(target_seed)
    key_init = jax.random.PRNGKey(init_seed)

    print("Generating target ellipse image...")
    grid_centers = make_pixel_centers(p).astype(dtype)
    ellipse_params = sample_ellipse_params(
        n_samples=1,
        a_range=(args.ellipse_a_min, args.ellipse_a_max),
        b_range=(args.ellipse_b_min, args.ellipse_b_max),
        key=key_tgt,
    ).astype(dtype)
    a_true = ellipse_images_from_params(grid_centers, ellipse_params)[0].astype(dtype)
    z0 = args.z_init_std * jax.random.normal(key_init, (nz_vae,), dtype=dtype)
    if pixel_init_loaded is not None:
        a0 = 0*jnp.asarray(pixel_init_loaded, dtype=dtype)
        print(f"Starting conductivity a0 loaded from {Path(pixel_init_from).resolve()}")
    else:
        a0 = 0*jnp.asarray(
            model_obj.decode(jnp.asarray(z0, dtype=model_param_dtype)[None, :])[0], ##CHANGEEEE
            dtype=dtype,
        )
    print(f"Seeds | target_seed={target_seed} | init_seed={init_seed}")
    z0_np = np.asarray(z0, dtype=dtype_np)
    print(
        f"z0 fingerprint | dim={z0_np.shape[0]} | norm={np.linalg.norm(z0_np):.6e} | "
        f"first3={z0_np[:3] if z0_np.shape[0] >= 3 else z0_np}"
    )

    init_npz_path = out_path.with_name("Initial_data_newton_pixel_fem.npz")
    init_mat_path = mat_out_path.with_name("Initial_data_newton_pixel_fem.mat")
    np.savez_compressed(
        init_npz_path,
        target_img=np.asarray(a_true, dtype=dtype_np).reshape((p, p)),
        z0=np.asarray(z0, dtype=dtype_np),
        target_seed=np.asarray(target_seed, dtype=np.int32),
        init_seed=np.asarray(init_seed, dtype=np.int32),
        p=np.asarray(p, dtype=np.int32),
        vae_model_path=np.asarray(str(vae_model_path)),
        method=np.asarray(method_tag),
        optimizer=np.asarray(optimizer),
        pixel_init_from=np.asarray("" if not pixel_init_from else str(pixel_init_from)),
    )
    savemat(
        init_mat_path,
        {
            "target_img": np.asarray(a_true, dtype=dtype_np).reshape((p, p)),
            "z0": np.asarray(z0, dtype=dtype_np),
            "target_seed": np.asarray(target_seed, dtype=np.int32),
            "init_seed": np.asarray(init_seed, dtype=np.int32),
            "p": np.asarray(p, dtype=np.int32),
            "pixel_init_from": np.asarray(
                ["" if not pixel_init_from else str(pixel_init_from)], dtype=object
            ),
            "optimizer": np.asarray([optimizer], dtype=object),
            "method": np.asarray([method_tag], dtype=object),
        },
    )
    print(f"Saved {init_npz_path.resolve()}")
    print(f"Saved {init_mat_path.resolve()}")

    print("Computing true FEM boundary observations for target...")
    if a_cells is not None:
        u_true_all = solve_system_multi_rhs_dense(a_cells, b_mat, m_vec, a_true)
    else:
        u_true_all = solve_system_multi_rhs_compact(
            elements, grad_inner, coeff0, quad_coeff, pixel_idx, b_mat, m_vec, a_true
        )
    boundary_nodes = np.unique(np.asarray(boundary_edges).reshape(-1)).astype(np.int32)
    boundary_nodes_jax = jnp.asarray(boundary_nodes, dtype=jnp.int32)
    nbnd_sur = int(boundary_nodes_jax.shape[0])
    u_obs = u_true_all[boundary_nodes_jax, :].T
    m_boundary = build_boundary_mass_matrix(nodes, boundary_edges, boundary_nodes_jax)
    if int(u_obs.shape[0]) != l_count_sur or int(u_obs.shape[1]) != nbnd_sur:
        raise ValueError(
            f"FEM observation shape (L={l_count_sur}, Nbnd={nbnd_sur}) does not match "
            f"u_obs (L={u_obs.shape[0]}, Nbnd={u_obs.shape[1]})."
        )

    def scalar_loss(a_vec):
        a_vec = jnp.clip(jnp.asarray(a_vec, dtype=dtype), 0.0, 1.0)
        if a_cells is not None:
            u_all = solve_system_multi_rhs_dense(a_cells, b_mat, m_vec, a_vec)
        else:
            u_all = solve_system_multi_rhs_compact(
                elements, grad_inner, coeff0, quad_coeff, pixel_idx, b_mat, m_vec, a_vec
            )
        data_loss = boundary_loss_from_fem_solution(
            u_all, boundary_nodes_jax, m_boundary, u_obs
        )
        if pixel_jump_reg_weight > 0.0:
            if pixel_jump_reg_type == "l2":
                reg = pixel_jump_l2(a_vec, p)
            else:
                reg = pixel_jump_l1(a_vec, p, pixel_jump_reg_eps)
            return data_loss + pixel_jump_reg_weight * reg
        return data_loss

    loss_fn = scalar_loss
    grad_fn = jax.grad(scalar_loss)

    n_iter = int(args.n_iter)
    if optimizer == "newton":
        ls_alpha0 = float(args.ls_alpha0)
        ls_rho = float(args.ls_rho)
        ls_c1 = float(args.ls_c1)
        ls_max_steps = max(1, int(args.ls_max_steps))
        ls_alpha_min = float(args.ls_alpha_min)
        if not (0.0 < ls_rho < 1.0):
            raise ValueError("--ls-rho must be in (0,1).")
        if not (0.0 < ls_c1 < 1.0):
            raise ValueError("--ls-c1 must be in (0,1).")
        if ls_alpha0 <= 0.0 or ls_alpha_min <= 0.0:
            raise ValueError("--ls-alpha0 and --ls-alpha-min must be positive.")
        cg_tol = float(args.cg_tol)
        cg_atol = float(args.cg_atol)
        cg_maxiter = args.cg_maxiter
    else:
        ls_alpha0 = ls_rho = ls_c1 = ls_alpha_min = 0.0
        ls_max_steps = 1
        cg_tol = cg_atol = 0.0
        cg_maxiter = None

    lbfgs_history_size = max(1, int(args.lbfgs_history_size))
    lbfgs_tol = float(args.lbfgs_tol)
    lbfgs_linesearch = str(args.lbfgs_linesearch)
    lbfgs_maxls = max(1, int(args.lbfgs_maxls))

    n_log = max(1, int(args.n_log))
    n_plot = max(1, int(args.n_plot))
    do_plot = bool(args.plot)
    if do_plot and plt is None:
        print("matplotlib is not installed; disabling live plotting.")
        do_plot = False

    z_curr = a0
    loss_hist = np.zeros((n_iter + 1,), dtype=dtype_np)
    img_l2_hist = np.zeros((n_iter + 1,), dtype=dtype_np)
    grad_norm_hist = np.zeros((n_iter + 1,), dtype=dtype_np)
    z_hist = np.zeros((n_iter + 1, na), dtype=dtype_np)
    pred_img_hist = np.zeros((n_iter + 1, na), dtype=dtype_np)
    step_hist = np.zeros((n_iter + 1,), dtype=dtype_np)
    z_norm_hist = np.zeros((n_iter + 1,), dtype=dtype_np)
    reg_hist = np.zeros((n_iter + 1,), dtype=dtype_np)
    newton_dir_norm_hist = np.zeros((n_iter + 1,), dtype=dtype_np)
    cg_dot_hist = np.zeros((n_iter + 1,), dtype=dtype_np)

    loss0 = loss_fn(z_curr)
    grad0 = grad_fn(z_curr)
    decoded0 = np.asarray(jnp.clip(z_curr, 0.0, 1.0), dtype=dtype_np)
    img_l20 = mean_l2_image_loss(jnp.asarray(decoded0, dtype=dtype), a_true)

    loss_hist[0] = np.asarray(loss0, dtype=dtype_np)
    img_l2_hist[0] = np.asarray(img_l20, dtype=dtype_np)
    grad_norm_hist[0] = np.asarray(jnp.linalg.norm(grad0), dtype=dtype_np)
    z_hist[0] = np.asarray(jnp.clip(z_curr, 0.0, 1.0), dtype=dtype_np)
    pred_img_hist[0] = np.asarray(decoded0, dtype=dtype_np).reshape(-1)
    step_hist[0] = np.asarray(0.0, dtype=dtype_np)
    z_norm_hist[0] = np.asarray(jnp.linalg.norm(z_curr), dtype=dtype_np)
    reg0 = 0.0
    if pixel_jump_reg_weight > 0.0:
        if pixel_jump_reg_type == "l2":
            reg0 = float(pixel_jump_l2(jnp.asarray(z_curr, dtype=dtype), p))
        else:
            reg0 = float(pixel_jump_l1(jnp.asarray(z_curr, dtype=dtype), p, pixel_jump_reg_eps))
        reg_hist[0] = np.asarray(reg0, dtype=dtype_np)

    if optimizer == "newton":
        print(
            "Starting Newton–CG in pixel space with Armijo line search: "
            f"n_iter={n_iter}, ls_alpha0={ls_alpha0}, rho={ls_rho}, c1={ls_c1}, "
            f"cg_tol={cg_tol}, hessian_damping={hessian_damping}"
        )
    else:
        print(
            "Starting jaxopt.LBFGS in pixel space on a: "
            f"n_iter={n_iter}, history_size={lbfgs_history_size}, tol={lbfgs_tol}, "
            f"linesearch={lbfgs_linesearch}, maxls={lbfgs_maxls}"
        )
    print(f"Pixel jump reg weight = {pixel_jump_reg_weight:.3e} | type = {pixel_jump_reg_type}")
    print(f"Initial loss = {float(loss0):.6e}")
    print(f"Initial regularization = {reg0:.6e}")
    print(f"Initial img_l2 = {float(img_l20):.6e}")
    print(
        f"iter {0:5d}/{n_iter} | loss={float(loss0):.6e} | "
        f"img_l2={float(img_l20):.6e} | ||grad||={float(jnp.linalg.norm(grad0)):.6e} | "
        f"||a||={float(jnp.linalg.norm(z_curr)):.6e}"
    )

    fig, _, pred_im = maybe_init_plot(
        enabled=do_plot,
        a_true_np=np.asarray(a_true, dtype=np.float32),
        pred0_np=decoded0,
        p=p,
    )
    maybe_update_plot(fig, pred_im, decoded0, p, it=0, loss_val=float(loss0), img_l2_val=float(img_l20))

    np.savez_compressed(
        init_npz_path,
        target_img=np.asarray(a_true, dtype=dtype_np).reshape((p, p)),
        start_img=np.asarray(decoded0, dtype=dtype_np).reshape((p, p)),
        z0=np.asarray(z0, dtype=dtype_np),
        a0=np.asarray(a0, dtype=dtype_np),
        target_seed=np.asarray(target_seed, dtype=np.int32),
        init_seed=np.asarray(init_seed, dtype=np.int32),
        p=np.asarray(p, dtype=np.int32),
        vae_model_path=np.asarray(str(vae_model_path)),
        method=np.asarray(method_tag),
        optimizer=np.asarray(optimizer),
        pixel_init_from=np.asarray("" if not pixel_init_from else str(pixel_init_from)),
    )
    savemat(
        init_mat_path,
        {
            "target_img": np.asarray(a_true, dtype=dtype_np).reshape((p, p)),
            "start_img": np.asarray(decoded0, dtype=dtype_np).reshape((p, p)),
            "z0": np.asarray(z0, dtype=dtype_np),
            "a0": np.asarray(a0, dtype=dtype_np).reshape((p, p)),
            "target_seed": np.asarray(target_seed, dtype=np.int32),
            "init_seed": np.asarray(init_seed, dtype=np.int32),
            "p": np.asarray(p, dtype=np.int32),
            "pixel_init_from": np.asarray(
                ["" if not pixel_init_from else str(pixel_init_from)], dtype=object
            ),
            "optimizer": np.asarray([optimizer], dtype=object),
            "method": np.asarray([method_tag], dtype=object),
        },
    )
    print(f"Saved {init_npz_path.resolve()}")
    print(f"Saved {init_mat_path.resolve()}")

    if optimizer == "lbfgs":
        loss_for_lbfgs = scalar_loss
        lbfgs_init = jnp.asarray(a0, dtype=dtype)
        lbfgs_solver = LBFGS(
            fun=loss_for_lbfgs,
            maxiter=max(n_iter, 500),
            tol=lbfgs_tol,
            stepsize=0.0,
            linesearch=lbfgs_linesearch,
            maxls=lbfgs_maxls,
            history_size=lbfgs_history_size,
            jit=False,
            implicit_diff=False,
        )
        lbfgs_state = lbfgs_solver.init_state(lbfgs_init)
        lbfgs_params = lbfgs_init
    else:
        lbfgs_solver = None
        lbfgs_state = None
        lbfgs_params = None

    for k in range(1, n_iter + 1):
        if optimizer == "newton":
            loss_prev = loss_fn(z_curr)
            g = grad_fn(z_curr)

            def hvp(v):
                _, hv = jax.jvp(grad_fn, (z_curr,), (v,))
                if hessian_damping > 0.0:
                    return hv + hessian_damping * v
                return hv

            rhs = -g
            cg_kwargs = dict(tol=cg_tol, atol=cg_atol)
            if cg_maxiter is not None:
                cg_kwargs["maxiter"] = int(cg_maxiter)
            p_newton, _ = cg(hvp, rhs, **cg_kwargs)

            gp = jnp.vdot(g, p_newton)
            if float(gp) >= 0.0:
                p_newton = -g
                gp = jnp.vdot(g, p_newton)

            alpha = ls_alpha0
            z_next = z_curr
            loss_k = loss_prev
            accepted = False
            for _ in range(ls_max_steps):
                z_trial = z_curr + alpha * p_newton
                loss_trial = loss_fn(z_trial)
                armijo_rhs = loss_prev + ls_c1 * alpha * gp
                if float(loss_trial) <= float(armijo_rhs):
                    z_next = z_trial
                    loss_k = loss_trial
                    accepted = True
                    break
                alpha *= ls_rho
                if alpha < ls_alpha_min:
                    break
            if not accepted:
                alpha = ls_alpha_min
                z_next = z_curr + alpha * p_newton
                loss_k = loss_fn(z_next)

            step_k = alpha
            z_curr = z_next
            decoded_k = np.asarray(jnp.clip(z_curr, 0.0, 1.0), dtype=dtype_np)
            img_l2_k = mean_l2_image_loss(jnp.asarray(decoded_k, dtype=dtype), a_true)
            grad_norm_k = jnp.linalg.norm(g)
            newton_dir_norm_hist[k] = np.asarray(jnp.linalg.norm(p_newton), dtype=dtype_np)
            cg_dot_hist[k] = np.asarray(float(jnp.real(jnp.vdot(g, p_newton))), dtype=dtype_np)
        else:
            opt = lbfgs_solver.update(lbfgs_params, lbfgs_state)
            lbfgs_params, lbfgs_state = opt.params, opt.state
            z_curr = lbfgs_params
            loss_k = float(lbfgs_state.value)
            decoded_k = np.asarray(jnp.clip(z_curr, 0.0, 1.0), dtype=dtype_np)
            img_l2_k = mean_l2_image_loss(jnp.asarray(decoded_k, dtype=dtype), a_true)
            grad_norm_k = jnp.linalg.norm(grad_fn(z_curr))
            step_k = float(lbfgs_state.stepsize)
            newton_dir_norm_hist[k] = np.asarray(0.0, dtype=dtype_np)
            cg_dot_hist[k] = np.asarray(0.0, dtype=dtype_np)

        loss_hist[k] = np.asarray(loss_k, dtype=dtype_np)
        img_l2_hist[k] = np.asarray(img_l2_k, dtype=dtype_np)
        grad_norm_hist[k] = np.asarray(grad_norm_k, dtype=dtype_np)
        z_hist[k] = np.asarray(jnp.clip(z_curr, 0.0, 1.0), dtype=dtype_np)
        pred_img_hist[k] = decoded_k.reshape(-1)
        step_hist[k] = np.asarray(step_k, dtype=dtype_np)
        z_norm_hist[k] = np.asarray(jnp.linalg.norm(z_curr), dtype=dtype_np)

        if pixel_jump_reg_weight > 0.0:
            if pixel_jump_reg_type == "l2":
                reg_hist[k] = np.asarray(
                    pixel_jump_l2(jnp.asarray(z_curr, dtype=dtype), p),
                    dtype=dtype_np,
                )
            else:
                reg_hist[k] = np.asarray(
                    pixel_jump_l1(jnp.asarray(z_curr, dtype=dtype), p, pixel_jump_reg_eps),
                    dtype=dtype_np,
                )

        if k % n_log == 0 or k == 1 or k == n_iter:
            if optimizer == "newton":
                print(
                    f"iter {k:5d}/{n_iter} | loss={float(loss_k):.6e} | "
                    f"img_l2={float(img_l2_k):.6e} | ||grad||={float(grad_norm_k):.6e} | "
                    f"step={float(step_k):.3e} | ||a||={float(jnp.linalg.norm(z_curr)):.6e} | "
                    f"||p||={float(newton_dir_norm_hist[k]):.6e} | g·p={float(cg_dot_hist[k]):.6e} | "
                    f"reg={float(reg_hist[k]):.6e}"
                )
            else:
                print(
                    f"iter {k:5d}/{n_iter} | loss={float(loss_k):.6e} | "
                    f"img_l2={float(img_l2_k):.6e} | ||grad_a||={float(grad_norm_k):.6e} | "
                    f"ls_step={float(step_k):.3e} | ||a||={float(jnp.linalg.norm(z_curr)):.6e} | "
                    f"||grad_lbfgs||={float(lbfgs_state.error):.6e} | reg={float(reg_hist[k]):.6e}"
                )

        if do_plot and (k % n_plot == 0 or k == n_iter):
            maybe_update_plot(
                fig,
                pred_im,
                np.asarray(decoded_k, dtype=np.float32),
                p,
                it=k,
                loss_val=float(loss_k),
                img_l2_val=float(img_l2_k),
            )

        if optimizer == "lbfgs":
            _lbfgs_tol_metric = float(lbfgs_state.error)
        else:
            _lbfgs_tol_metric = None
        if optimizer == "lbfgs" and _lbfgs_tol_metric < lbfgs_tol and k < n_iter:
            for j in range(k + 1, n_iter + 1):
                loss_hist[j] = loss_hist[k]
                img_l2_hist[j] = img_l2_hist[k]
                grad_norm_hist[j] = grad_norm_hist[k]
                z_hist[j] = z_hist[k]
                pred_img_hist[j] = pred_img_hist[k]
                step_hist[j] = np.asarray(0.0, dtype=dtype_np)
                z_norm_hist[j] = z_norm_hist[k]
                reg_hist[j] = reg_hist[k]
                newton_dir_norm_hist[j] = newton_dir_norm_hist[k]
                cg_dot_hist[j] = cg_dot_hist[k]
            break

    np.savez_compressed(
        out_path,
        z0=np.asarray(z0, dtype=dtype_np),
        a0=np.asarray(a0, dtype=dtype_np),
        z_final=np.empty((0,), dtype=dtype_np),
        a_final=np.asarray(jnp.clip(z_curr, 0.0, 1.0), dtype=dtype_np),
        z_hist=z_hist,
        loss_hist=loss_hist,
        img_l2_hist=img_l2_hist,
        grad_norm_hist=grad_norm_hist,
        a_true=np.asarray(a_true, dtype=dtype_np),
        ellipse_params=np.asarray(ellipse_params[0], dtype=dtype_np),
        U_true_boundary=np.asarray(u_obs, dtype=dtype_np),
        boundary_nodes=np.asarray(boundary_nodes, dtype=np.int32),
        n_iter=np.asarray(n_iter),
        n_log=np.asarray(n_log),
        use_double_precision=np.asarray(use_double_precision),
        vae_model_path=np.asarray(str(vae_model_path)),
        method=np.asarray(method_tag),
        optimizer=np.asarray(optimizer),
        pred_img_hist=pred_img_hist,
        step_hist=step_hist,
        z_norm_hist=z_norm_hist,
        reg_hist=reg_hist,
        newton_dir_norm_hist=newton_dir_norm_hist,
        cg_dot_hist=cg_dot_hist,
        hessian_damping=np.asarray(hessian_damping, dtype=dtype_np),
        cg_tol=np.asarray(cg_tol, dtype=dtype_np),
        lbfgs_history_size=np.asarray(lbfgs_history_size, dtype=np.int32),
        lbfgs_tol=np.asarray(lbfgs_tol, dtype=dtype_np),
        lbfgs_linesearch=np.asarray(lbfgs_linesearch),
        lbfgs_maxls=np.asarray(lbfgs_maxls, dtype=np.int32),
        pixel_init_from=np.asarray("" if not pixel_init_from else str(pixel_init_from)),
        target_img=np.asarray(a_true, dtype=dtype_np).reshape((p, p)),
        start_img=np.asarray(decoded0, dtype=dtype_np).reshape((p, p)),
    )
    print(f"Saved {out_path.resolve()}")
    savemat(
        mat_out_path,
        {
            "loss_hist": loss_hist,
            "img_l2_hist": img_l2_hist,
            "grad_norm_hist": grad_norm_hist,
            "z_hist": z_hist,
            "a_hist": z_hist,
            "pred_img_hist": pred_img_hist,
            "step_hist": step_hist,
            "z_norm_hist": z_norm_hist,
            "reg_hist": reg_hist,
            "newton_dir_norm_hist": newton_dir_norm_hist,
            "cg_dot_hist": cg_dot_hist,
            "target_img": np.asarray(a_true, dtype=dtype_np).reshape((p, p)),
            "start_img": np.asarray(decoded0, dtype=dtype_np).reshape((p, p)),
            "pred_img_final": pred_img_hist[-1].reshape((p, p)),
            "ellipse_params": np.asarray(ellipse_params[0], dtype=dtype_np),
            "n_iter": np.asarray(n_iter, dtype=np.int32),
            "p": np.asarray(p, dtype=np.int32),
            "iter_idx": np.arange(n_iter + 1, dtype=np.int32),
            "method": np.asarray([method_tag], dtype=object),
            "optimizer": np.asarray([optimizer], dtype=object),
        },
    )
    print(f"Saved {mat_out_path.resolve()}")
    if do_plot and fig is not None:
        plt.ioff()
        plt.show()


if __name__ == "__main__":
    main()
