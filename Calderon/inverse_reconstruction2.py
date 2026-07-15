from pathlib import Path
import argparse
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from scipy.io import savemat

from autoencoder.train_autoencoder import (
    make_pixel_centers,
    sample_ellipse_params,
    ellipse_images_from_params,
)
from autoencoder.autoencoder_shared import (
    apply_hidden_activation,
    hidden_activation_from_npz,
    load_checkpoint,
)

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
def predict_boundary_u_latent(z, b, c, w_cells, v_cell):
    h = b @ z + c  # (M,)
    phi = jnp.maximum(h, 0.0)  # (M,)
    return jnp.einsum("lmn,m->ln", w_cells, phi) + v_cell  # (L, Nbnd)


@jax.jit
def boundary_misfit_from_u_bnd(u_bnd, m_boundary, u_obs):
    diff = u_bnd - u_obs  # (L, Nbnd)
    mdiff_t = m_boundary @ diff.T  # (Nbnd, L)
    return 0.5 * jnp.sum(diff.T * mdiff_t)


@jax.jit
def boundary_loss_latent(z, b, c, w_cells, v_cell, m_boundary, u_obs):
    u_hat = predict_boundary_u_latent(z, b, c, w_cells, v_cell)
    return boundary_misfit_from_u_bnd(u_hat, m_boundary, u_obs)


@partial(jax.jit, static_argnums=(2,))
def predict_boundary_u_latent_nn_flat(z, nn_params, hidden_activation: str = "relu"):
    h1 = apply_hidden_activation(
        z @ nn_params["w1"] + nn_params["b1"], hidden_activation
    )
    out = h1 @ nn_params["w2"] + nn_params["b2"]  # (L*Nbnd,)
    return out


@partial(jax.jit, static_argnums=(4,))
def boundary_loss_latent_nn(z, nn_params, m_boundary, u_obs, hidden_activation: str = "relu"):
    nbnd = u_obs.shape[1]
    u_hat_flat = predict_boundary_u_latent_nn_flat(z, nn_params, hidden_activation)
    u_hat = u_hat_flat.reshape((-1, nbnd))  # (L, Nbnd)
    return boundary_misfit_from_u_bnd(u_hat, m_boundary, u_obs)


@jax.jit
def boundary_loss_from_fem_solution(u_all, boundary_nodes, m_boundary, u_obs):
    u_bnd = u_all[boundary_nodes, :].T  # (L, Nbnd)
    return boundary_misfit_from_u_bnd(u_bnd, m_boundary, u_obs)


@partial(jax.jit, static_argnums=(1,))
def pixel_jump_l1(a_vec, p, eps):
    """
    Smoothed TV-style jump seminorm on a P x P pixel grid:
      R(a) = h * (sum |a[i,j+1]-a[i,j]| + sum |a[i+1,j]-a[i,j]|), h=2/P.
    Each term corresponds to one interior pixel edge and is weighted by edge length h.
    We use Charbonnier smoothing:
      |x| ≈ sqrt(x^2 + eps^2) - eps
    for stable gradients near zero jumps.
    """
    a_img = a_vec.reshape((p, p))
    h = 2.0 / p
    diff_x = a_img[:, 1:] - a_img[:, :-1]
    diff_y = a_img[1:, :] - a_img[:-1, :]
    jump_x = jnp.sqrt(diff_x * diff_x + eps * eps) - eps
    jump_y = jnp.sqrt(diff_y * diff_y + eps * eps) - eps
    return h * (jnp.sum(jump_x) + jnp.sum(jump_y))


@partial(jax.jit, static_argnums=(1,))
def pixel_jump_l2(a_vec, p):
    """
    L2 jump penalty on a P x P pixel grid:
      R(a) = h * (sum (a[i,j+1]-a[i,j])^2 + sum (a[i+1,j]-a[i,j])^2), h=2/P.
    """
    a_img = a_vec.reshape((p, p))
    h = 2.0 / p
    diff_x = a_img[:, 1:] - a_img[:, :-1]
    diff_y = a_img[1:, :] - a_img[:-1, :]
    return h * (jnp.sum(diff_x * diff_x) + jnp.sum(diff_y * diff_y))


def mean_l2_image_loss(x_hat, x_true):
    diff = jnp.asarray(x_hat) - jnp.asarray(x_true)
    return jnp.mean(diff * diff)


def project_np(x, mode):
    x = np.asarray(x, dtype=np.float32)
    if mode == "clip01":
        return np.clip(x, 0.0, 1.0)
    if mode == "nonnegative":
        return np.maximum(x, 0.0)
    return x


def project_jax(x, mode):
    x = jnp.asarray(x)
    if mode == "clip01":
        return jnp.clip(x, 0.0, 1.0)
    if mode == "nonnegative":
        return jnp.maximum(x, 0.0)
    return x


def load_initial_data_from_npz(
    path: Path,
    *,
    p: int,
    na: int,
    nz_vae: int,
    optimize_in_pixel: bool,
    dtype,
    dtype_np,
    model_obj,
    model_param_dtype,
    default_target_seed: int,
    default_init_seed: int,
):
    """
    Load target conductivity image and initial guess from an npz (e.g. Initial_data.npz).

    Expected keys:
      - target_img: (p, p) or flattened (na,)
      - z0: (nz_vae,) when optimizing in latent space (required there)
      - a0 or start_img: (na,) or (p, p) when surrogate_type=fem and fem_opt_space=pixel
      - optional: ellipse_params length 5, target_seed, init_seed
    """
    data = np.load(path, allow_pickle=False)
    if "target_img" not in data.files:
        raise ValueError(f"{path} must contain 'target_img'.")
    tgt = np.asarray(data["target_img"], dtype=dtype_np).reshape(-1)
    if tgt.size != na:
        raise ValueError(
            f"Loaded target_img has {tgt.size} pixels but matrices expect na={na}."
        )
    if "p" in data.files and int(np.asarray(data["p"]).reshape(())) != p:
        raise ValueError(
            f"Loaded p={int(data['p'])} does not match matrices / model p={p}."
        )
    a_true = jnp.asarray(tgt, dtype=dtype)

    target_seed = default_target_seed
    init_seed = default_init_seed
    if "target_seed" in data.files:
        target_seed = int(np.asarray(data["target_seed"]).reshape(()))
    if "init_seed" in data.files:
        init_seed = int(np.asarray(data["init_seed"]).reshape(()))

    if optimize_in_pixel:
        if "a0" in data.files and np.asarray(data["a0"]).size > 0:
            pix = np.asarray(data["a0"], dtype=dtype_np).reshape(-1)
        elif "start_img" in data.files:
            pix = np.asarray(data["start_img"], dtype=dtype_np).reshape(-1)
        else:
            raise ValueError(
                f"{path}: FEM+pixel mode requires 'a0' or 'start_img' for initial conductivity."
            )
        if pix.size != na:
            raise ValueError(f"Loaded initial pixel vector has length {pix.size}, expected na={na}.")
        a0 = jnp.asarray(pix, dtype=dtype)
        if "z0" in data.files and np.asarray(data["z0"]).size == nz_vae:
            z0 = jnp.asarray(data["z0"], dtype=dtype_np).astype(dtype)
        else:
            z0 = jnp.zeros((nz_vae,), dtype=dtype)
    else:
        if "z0" not in data.files or np.asarray(data["z0"]).size != nz_vae:
            raise ValueError(
                f"{path}: latent optimization requires 'z0' with length {nz_vae}."
            )
        z0 = jnp.asarray(data["z0"], dtype=dtype_np).astype(dtype)
        if "a0" in data.files and np.asarray(data["a0"]).size > 0:
            a0 = jnp.asarray(np.asarray(data["a0"], dtype=dtype_np).reshape(-1), dtype=dtype)
        else:
            z_model = jnp.asarray(z0, dtype=model_param_dtype)[None, :]
            a0 = jnp.asarray(model_obj.decode(z_model)[0], dtype=dtype)

    if "ellipse_params" in data.files:
        ep = np.asarray(data["ellipse_params"], dtype=dtype_np).reshape(-1)
        if ep.size != 5:
            raise ValueError(f"ellipse_params must have length 5, got {ep.size}.")
        ellipse_params = jnp.asarray(ep[None, :], dtype=dtype)
    else:
        ellipse_params = jnp.full((1, 5), jnp.nan, dtype=dtype)

    return a_true, z0, a0, ellipse_params, target_seed, init_seed


def maybe_init_plot(enabled, a_true_np, pred0_np, p, projection_mode):
    if not enabled:
        return None, None, None
    plt.ion()
    fig, axes = plt.subplots(1, 2, figsize=(8, 4), constrained_layout=True)
    a_true_disp = project_np(a_true_np, projection_mode)
    pred0_disp = project_np(pred0_np, projection_mode)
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


def maybe_update_plot(fig, pred_im, decoded_np, p, it, projection_mode, loss_val=None, img_l2_val=None):
    if fig is None or pred_im is None:
        return
    decoded_img = project_np(decoded_np, projection_mode).reshape(p, p)
    
    pred_im.set_data(decoded_img)
    # Rescale color limits every iteration using both target and prediction.
    ax_target = fig.axes[0]
    if ax_target.images:
        target_img = np.asarray(ax_target.images[0].get_array())
        vmin = float(min(np.min(target_img), np.min(decoded_img)))
        vmax = float(max(np.max(target_img), np.max(decoded_img)))
        if vmax <= vmin:
            vmax = vmin + 1e-6
        ax_target.images[0].set_clim(vmin, vmax)
        pred_im.set_clim(vmin, vmax)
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
    parser = argparse.ArgumentParser()
    parser.add_argument("--use-double-precision", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--target-seed", type=int, default=None, help="Seed for target ellipse generation (defaults to --seed).")
    parser.add_argument("--init-seed", type=int, default=None, help="Seed for initial latent guess z0 (defaults to --seed + 1).")
    parser.add_argument("--n-iter", type=int, default=10000)

    parser.add_argument("--eta", type=float, default=1e-3)
    parser.add_argument("--step-rule", type=str, choices=["fixed", "armijo"], default="armijo", help="Step-size rule: fixed step (eta) or Armijo backtracking line search.")
    parser.add_argument("--ls-alpha0", type=float, default=1e-1, help="Initial trial step size for Armijo line search.")
    parser.add_argument("--ls-rho", type=float, default=0.5, help="Backtracking shrink factor (0,1) for Armijo line search.")
    parser.add_argument("--ls-c1", type=float, default=1e-4, help="Armijo sufficient decrease parameter (0,1).")
    parser.add_argument("--ls-max-steps", type=int, default=10, help="Maximum backtracking trials per iteration.")
    parser.add_argument("--ls-alpha-min", type=float, default=1e-6, help="Minimum step size before stopping backtracking.") ##1e-8

    parser.add_argument("--n-log", type=int, default=100)
    parser.add_argument("--matrices-path", type=str, default="Matrices.npz")
    parser.add_argument("--latent-network-path", type=str, default="Network_boundary_latent_final.npz")
    parser.add_argument("--latent-elm-path", type=str, default="ELM_boundary_latent_final.npz")
    
    parser.add_argument("--surrogate-type", type=str, choices=["elm", "nn", "fem"], default="elm", help="Use latent ELM surrogate ('elm'), trained latent NN ('nn'), or no surrogate ('fem').")
    parser.add_argument("--fem-opt-space", type=str, choices=["latent", "pixel"], default="latent", help="When surrogate-type=fem: optimize in latent z or directly in pixel space a.")
    parser.add_argument("--pixel-jump-reg-weight", type=float, default=0.1, help=("Weight lambda for pixel-jump regularization in FEM+pixel mode. " "Effective loss: data_loss + lambda * R(a)." ),)
    parser.add_argument( "--pixel-jump-reg-type", type=str, choices=["l1", "l2"], default="l1", help="Pixel jump regularization type in FEM+pixel mode.",)
    parser.add_argument("--pixel-jump-reg-eps", type=float, default=1e-6, help="Smoothing epsilon for pixel-jump regularization (Charbonnier).")

    parser.add_argument("--pixel-projection", type=str, choices=["clip01", "none", "nonnegative"], default="clip01", help="Projection used for FEM+pixel optimization and plotting: clip01, none, or nonnegative.",)
    parser.add_argument("--vae-model-path", type=str, required=True)
    parser.add_argument("--load-initial-data", type=str, default=None, help=( "If set, path to an npz with target_img and initial guess instead of sampling from seeds. ""Latent modes need z0 (and optional a0); FEM+pixel needs a0 or start_img. ""See load_initial_data_from_npz docstring for keys."),)
    parser.add_argument("--out", type=str, default="reconstruction_iterations.npz")
    parser.add_argument("--pixel-final-out", type=str, default=None, help=("Path for a small npz with final pixel coefficients (na,) after optimization. ""Default: next to --out as <stem>_pixel_final.npz. Use an empty string to skip this sidecar." ),)
    
    parser.add_argument("--ellipse-a-min", type=float, default=0.12)
    parser.add_argument("--ellipse-a-max", type=float, default=0.45)
    parser.add_argument("--ellipse-b-min", type=float, default=0.12)
    parser.add_argument("--ellipse-b-max", type=float, default=0.45)
    
    parser.add_argument("--z-init-std", type=float, default=0.0)
    parser.add_argument("--plot", action="store_true")
    parser.add_argument("--n-plot", type=int, default=100)
    parser.add_argument("--mat-out", type=str, default="reconstruction_iterations.mat")
    args = parser.parse_args()
    out_path = Path(args.out)
    mat_out_path = Path(args.mat_out)

    use_double_precision = bool(args.use_double_precision)
    jax.config.update("jax_enable_x64", use_double_precision)
    dtype = jnp.float64 if use_double_precision else jnp.float32
    dtype_np = np.float64 if use_double_precision else np.float32
    print(f"Double precision: {'ON (float64)' if use_double_precision else 'OFF (float32)'}")

    matrices_path = Path(args.matrices_path)
    latent_network_path = Path(args.latent_network_path)
    latent_elm_path = Path(args.latent_elm_path)
    vae_model_path = Path(args.vae_model_path)
    surrogate_type = str(args.surrogate_type)
    fem_opt_space = str(args.fem_opt_space)
    pixel_jump_reg_weight = float(args.pixel_jump_reg_weight)
    pixel_jump_reg_type = str(args.pixel_jump_reg_type)
    pixel_jump_reg_eps = float(args.pixel_jump_reg_eps)
    pixel_projection = str(args.pixel_projection)
    surrogate_path = (
        latent_elm_path if surrogate_type == "elm" else (latent_network_path if surrogate_type == "nn" else None)
    )
    needed_paths = [matrices_path, vae_model_path]
    if surrogate_path is not None:
        needed_paths.append(surrogate_path)
    for pth in needed_paths:
        if not pth.exists():
            raise FileNotFoundError(f"Missing required file: {pth}")

    mat = np.load(matrices_path, allow_pickle=False)
    net = np.load(surrogate_path, allow_pickle=False) if surrogate_path is not None else None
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

    if surrogate_type == "elm":
        b = jnp.asarray(net["b"], dtype=dtype)  # (M, Nz)
        c = jnp.asarray(net["c"], dtype=dtype)  # (M,)
        print(b.shape)
        w_cells = jnp.asarray(net["W_cells"], dtype=dtype)  # (L, M, Nbnd)
        v_cell = jnp.asarray(net["v_cell"], dtype=dtype)  # (L, Nbnd)
        nz = int(net["Nz"])
        l_count_sur = int(w_cells.shape[0])
        nbnd_sur = int(w_cells.shape[2])
    elif surrogate_type == "nn":
        nn_params = {
            "w1": jnp.asarray(net["w1"], dtype=dtype),
            "b1": jnp.asarray(net["b1"], dtype=dtype),
            "w2": jnp.asarray(net["w2"], dtype=dtype),
            "b2": jnp.asarray(net["b2"], dtype=dtype),
        }
        nn_hidden_activation = hidden_activation_from_npz(net)
        nz = int(net["Nz"])
        l_count_sur = int(net["L"])
        nbnd_sur = int(net["Nbnd"])
        print(f"Boundary NN hidden_activation={nn_hidden_activation!r}")
    else:  # surrogate_type == "fem"
        nz = nz_vae
        l_count_sur = int(b_mat.shape[1])
        # Nbnd will be set after boundary_nodes are built.
        nbnd_sur = None

    if int(model_obj.p) != p:
        raise ValueError(
            f"VAE grid mismatch: model p={int(model_obj.p)} but matrices p={p}."
        )
    if nz != nz_vae:
        raise ValueError(
            f"Latent dimension mismatch: surrogate Nz={nz} but VAE latent_dim={nz_vae}. "
            "Use matching VAE/surrogate models so initialization is consistent."
        )
    if surrogate_type == "elm" and b.shape[1] != nz:
        raise ValueError("Latent ELM network b matrix has inconsistent Nz.")

    optimize_in_pixel = (surrogate_type == "fem" and fem_opt_space == "pixel")

    base_seed = int(args.seed)
    target_seed = base_seed if args.target_seed is None else int(args.target_seed)
    init_seed = (base_seed + 1) if args.init_seed is None else int(args.init_seed)
    key_tgt = jax.random.PRNGKey(target_seed)
    key_init = jax.random.PRNGKey(init_seed)

    load_initial_data = args.load_initial_data
    if load_initial_data:
        load_path = Path(load_initial_data)
        a_true, z0, a0, ellipse_params, target_seed, init_seed = load_initial_data_from_npz(
            load_path,
            p=p,
            na=na,
            nz_vae=nz_vae,
            optimize_in_pixel=optimize_in_pixel,
            dtype=dtype,
            dtype_np=dtype_np,
            model_obj=model_obj,
            model_param_dtype=model_param_dtype,
            default_target_seed=target_seed,
            default_init_seed=init_seed,
        )
        key_tgt = jax.random.PRNGKey(target_seed)
        key_init = jax.random.PRNGKey(init_seed)
        print(f"Loaded target + initial guess from {load_path.resolve()}")
    else:
        print("Generating target ellipse image...")
        grid_centers = make_pixel_centers(p).astype(dtype)
        ellipse_params = sample_ellipse_params(
            n_samples=1,
            a_range=(args.ellipse_a_min, args.ellipse_a_max),
            b_range=(args.ellipse_b_min, args.ellipse_b_max),
            key=key_tgt,
        ).astype(dtype)
        a_true = ellipse_images_from_params(grid_centers, ellipse_params)[0].astype(dtype)  # (Na,)
        # z0 depends only on seed + VAE latent dimension (independent of surrogate type).
        z0 = args.z_init_std * jax.random.normal(key_init, (nz_vae,), dtype=dtype)
        a0 = 0.0+0.0 * jnp.asarray(
            model_obj.decode(jnp.asarray(z0, dtype=model_param_dtype)[None, :])[0],
            dtype=dtype,
        )
    print(f"Seeds | target_seed={target_seed} | init_seed={init_seed}")
    z0_np = np.asarray(z0, dtype=dtype_np)
    print(
        f"z0 fingerprint | dim={z0_np.shape[0]} | norm={np.linalg.norm(z0_np):.6e} | "
        f"first3={z0_np[:3] if z0_np.shape[0] >= 3 else z0_np}"
    )

    # Save target image + starting latent vector immediately.
    init_npz_path = out_path.with_name("Initial_data.npz")
    init_mat_path = mat_out_path.with_name("Initial_data.mat")
    np.savez_compressed(
        init_npz_path,
        target_img=np.asarray(a_true, dtype=dtype_np).reshape((p, p)),
        z0=np.asarray(z0, dtype=dtype_np),
        target_seed=np.asarray(target_seed, dtype=np.int32),
        init_seed=np.asarray(init_seed, dtype=np.int32),
        p=np.asarray(p, dtype=np.int32),
        vae_model_path=np.asarray(str(vae_model_path)),
        surrogate_type=np.asarray(surrogate_type),
        fem_opt_space=np.asarray(fem_opt_space),
        surrogate_path=np.asarray(str(surrogate_path)),
        loaded_from=np.asarray("" if not load_initial_data else str(load_initial_data)),
    )
    savemat(
        init_mat_path,
        {
            "target_img": np.asarray(a_true, dtype=dtype_np).reshape((p, p)),
            "z0": np.asarray(z0, dtype=dtype_np),
            "target_seed": np.asarray(target_seed, dtype=np.int32),
            "init_seed": np.asarray(init_seed, dtype=np.int32),
            "p": np.asarray(p, dtype=np.int32),
            "surrogate_type": np.asarray([surrogate_type], dtype=object),
            "fem_opt_space": np.asarray([fem_opt_space], dtype=object),
            "loaded_from": np.asarray(
                ["" if not load_initial_data else str(load_initial_data)], dtype=object
            ),
        },
    )
    print(f"Saved {init_npz_path.resolve()}")
    print(f"Saved {init_mat_path.resolve()}")

    print("Computing true FEM boundary observations for target...")
    if a_cells is not None:
        u_true_all = solve_system_multi_rhs_dense(a_cells, b_mat, m_vec, a_true)  # (K,L)
    else:
        u_true_all = solve_system_multi_rhs_compact(
            elements, grad_inner, coeff0, quad_coeff, pixel_idx, b_mat, m_vec, a_true
        )
    boundary_nodes = np.unique(np.asarray(boundary_edges).reshape(-1)).astype(np.int32)
    boundary_nodes_jax = jnp.asarray(boundary_nodes, dtype=jnp.int32)
    if surrogate_type == "fem":
        nbnd_sur = int(boundary_nodes_jax.shape[0])
    u_obs = u_true_all[boundary_nodes_jax, :].T  # (L, Nbnd)
    m_boundary = build_boundary_mass_matrix(nodes, boundary_edges, boundary_nodes_jax)
    if int(u_obs.shape[0]) != l_count_sur or int(u_obs.shape[1]) != nbnd_sur:
        raise ValueError(
            f"Surrogate output shape (L={l_count_sur}, Nbnd={nbnd_sur}) does not match "
            f"observation shape (L={u_obs.shape[0]}, Nbnd={u_obs.shape[1]})."
        )

    if surrogate_type == "elm":
        scalar_loss = lambda z: boundary_loss_latent(
            z, b, c, w_cells, v_cell, m_boundary, u_obs
        )
    elif surrogate_type == "nn":
        scalar_loss = lambda z: boundary_loss_latent_nn(
            z, nn_params, m_boundary, u_obs, nn_hidden_activation
        )
    else:
        if fem_opt_space == "latent":
            # No surrogate: decode z -> a, solve full FEM, evaluate boundary loss.
            def scalar_loss(z):
                z_model = jnp.asarray(z, dtype=model_param_dtype)[None, :]
                a_dec = model_obj.decode(z_model)[0]
                a_dec = jnp.asarray(a_dec, dtype=dtype)
                if a_cells is not None:
                    u_all = solve_system_multi_rhs_dense(a_cells, b_mat, m_vec, a_dec)
                else:
                    u_all = solve_system_multi_rhs_compact(
                        elements, grad_inner, coeff0, quad_coeff, pixel_idx, b_mat, m_vec, a_dec
                    )
                return boundary_loss_from_fem_solution(u_all, boundary_nodes_jax, m_boundary, u_obs)
        else:
            # Optimize directly in pixel space a (decoder not used during iterations).

            def _fem_pixel_loss_on_a(a_vec):
                a_vec = jnp.asarray(a_vec, dtype=dtype)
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

            def scalar_loss(a_vec):
                return _fem_pixel_loss_on_a(jnp.asarray(a_vec, dtype=dtype))

    if surrogate_type == "fem":
        # Keep non-jitted to avoid retracing issues through Python model wrapper.
        loss_fn = scalar_loss
        grad_fn = jax.grad(scalar_loss)
    else:
        loss_fn = jax.jit(scalar_loss)
        grad_fn = jax.jit(jax.grad(scalar_loss))

    n_iter = int(args.n_iter)
    eta = dtype_np(args.eta)
    step_rule = str(args.step_rule)
    ls_alpha0 = float(args.ls_alpha0)
    ls_rho = float(args.ls_rho)
    ls_c1 = float(args.ls_c1)
    ls_max_steps = max(1, int(args.ls_max_steps))
    ls_alpha_min = float(args.ls_alpha_min)
    if step_rule == "armijo":
        if not (0.0 < ls_rho < 1.0):
            raise ValueError("--ls-rho must be in (0,1).")
        if not (0.0 < ls_c1 < 1.0):
            raise ValueError("--ls-c1 must be in (0,1).")
        if ls_alpha0 <= 0.0 or ls_alpha_min <= 0.0:
            raise ValueError("--ls-alpha0 and --ls-alpha-min must be positive.")
    n_log = max(1, int(args.n_log))
    n_plot = max(1, int(args.n_plot))
    do_plot = bool(args.plot)
    if do_plot and plt is None:
        print("matplotlib is not installed; disabling live plotting.")
        do_plot = False
    use_projected_steps = optimize_in_pixel and (pixel_projection in ("clip01", "nonnegative"))

    z_curr = a0 if optimize_in_pixel else z0
    loss_hist = np.zeros((n_iter + 1,), dtype=dtype_np)
    img_l2_hist = np.zeros((n_iter + 1,), dtype=dtype_np)
    grad_norm_hist = np.zeros((n_iter + 1,), dtype=dtype_np)
    z_hist = np.zeros((n_iter + 1, (na if optimize_in_pixel else nz)), dtype=dtype_np)
    pred_img_hist = np.zeros((n_iter + 1, na), dtype=dtype_np)
    step_hist = np.zeros((n_iter + 1,), dtype=dtype_np)
    z_norm_hist = np.zeros((n_iter + 1,), dtype=dtype_np)
    reg_hist = np.zeros((n_iter + 1,), dtype=dtype_np)

    def decode_for_img_l2(z_vec):
        z_model = jnp.asarray(z_vec, dtype=model_param_dtype)[None, :]
        x_hat = model_obj.decode(z_model)[0]
        x_hat = jnp.asarray(x_hat, dtype=dtype)
        return mean_l2_image_loss(x_hat, a_true)

    loss0 = loss_fn(z_curr)
    grad0 = grad_fn(z_curr)
    if optimize_in_pixel:
        a0_curr = project_jax(z_curr, pixel_projection)
        decoded0 = np.asarray(a0_curr, dtype=np.float32)
        img_l20 = mean_l2_image_loss(jnp.asarray(decoded0, dtype=dtype), a_true)
    else:
        img_l20 = decode_for_img_l2(z_curr)
        decoded0 = np.asarray(
            model_obj.decode(jnp.asarray(z_curr, dtype=model_param_dtype)[None, :])[0],
            dtype=np.float32,
        )
    loss_hist[0] = np.asarray(loss0, dtype=dtype_np)
    img_l2_hist[0] = np.asarray(img_l20, dtype=dtype_np)
    grad_norm_hist[0] = np.asarray(jnp.linalg.norm(grad0), dtype=dtype_np)
    z_hist[0] = np.asarray(
        project_jax(z_curr, pixel_projection) if optimize_in_pixel else z_curr,
        dtype=dtype_np,
    )
    pred_img_hist[0] = np.asarray(decoded0, dtype=dtype_np).reshape(-1)
    step_hist[0] = np.asarray(0.0, dtype=dtype_np)
    z_norm_hist[0] = np.asarray(jnp.linalg.norm(z_curr), dtype=dtype_np)
    reg0 = 0.0
    if optimize_in_pixel and pixel_jump_reg_weight > 0.0:
        a_reg0 = project_jax(z_curr, pixel_projection)
        if pixel_jump_reg_type == "l2":
            reg0 = float(pixel_jump_l2(jnp.asarray(a_reg0, dtype=dtype), p))
        else:
            reg0 = float(pixel_jump_l1(jnp.asarray(a_reg0, dtype=dtype), p, pixel_jump_reg_eps))
        reg_hist[0] = np.asarray(reg0, dtype=dtype_np)

    if step_rule == "fixed":
        print(f"Starting latent GD: n_iter={n_iter}, eta={float(eta)}")
    else:
        print(
            "Starting latent GD with Armijo line search: "
            f"n_iter={n_iter}, alpha0={ls_alpha0}, rho={ls_rho}, c1={ls_c1}, "
            f"max_steps={ls_max_steps}, alpha_min={ls_alpha_min}"
        )
    print(f"Surrogate type = {surrogate_type}")
    if optimize_in_pixel:
        print(f"Pixel jump regularization weight = {pixel_jump_reg_weight:.3e}")
        print(f"Pixel jump regularization type = {pixel_jump_reg_type}")
        print(f"Pixel jump regularization eps = {pixel_jump_reg_eps:.3e}")
        print(f"Pixel projection mode = {pixel_projection}")
    print(f"Initial loss = {float(loss0):.6e}")
    print(f"Initial regularization = {reg0:.6e}")
    print(f"Initial img_l2 = {float(img_l20):.6e}")
    _n0 = float(jnp.linalg.norm(z_curr))
    print(
        f"iter {0:5d}/{n_iter} | loss={float(loss0):.6e} | "
        f"img_l2={float(img_l20):.6e} | ||grad||={float(jnp.linalg.norm(grad0)):.6e} | "
        f"||opt||={_n0:.6e} | "
        f"pred_min={float(np.min(decoded0)):.6e} | pred_max={float(np.max(decoded0)):.6e}"
    )

    fig, _, pred_im = maybe_init_plot(
        enabled=do_plot,
        a_true_np=np.asarray(a_true, dtype=np.float32),
        pred0_np=decoded0,
        p=p,
        projection_mode=pixel_projection,
    )
    maybe_update_plot(
        fig, pred_im, decoded0, p, it=0, projection_mode=pixel_projection, loss_val=float(loss0), img_l2_val=float(img_l20)
    )

    # Save target/start snapshot before optimization iterations begin.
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
        surrogate_type=np.asarray(surrogate_type),
        fem_opt_space=np.asarray(fem_opt_space),
        surrogate_path=np.asarray(str(surrogate_path)),
        loaded_from=np.asarray("" if not load_initial_data else str(load_initial_data)),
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
            "surrogate_type": np.asarray([surrogate_type], dtype=object),
            "fem_opt_space": np.asarray([fem_opt_space], dtype=object),
            "loaded_from": np.asarray(
                ["" if not load_initial_data else str(load_initial_data)], dtype=object
            ),
        },
    )
    print(f"Saved {init_npz_path.resolve()}")
    print(f"Saved {init_mat_path.resolve()}")

    for k in range(1, n_iter + 1):
        loss_prev = loss_fn(z_curr)
        g = grad_fn(z_curr)
        g_sq = float(jnp.vdot(g, g))

        if step_rule == "fixed":
            step_k = float(eta)
            z_next = z_curr - step_k * g
            if use_projected_steps:
                z_next = project_jax(z_next, pixel_projection)
            loss_k = loss_fn(z_next)
        else:
            alpha = ls_alpha0
            rhs_coeff = ls_c1 * g_sq  # with p=-g => grad^T p = -||g||^2
            z_next = z_curr
            loss_k = loss_prev
            accepted = False
            for _ in range(ls_max_steps):
                z_trial = z_curr - alpha * g
                if use_projected_steps:
                    z_trial = project_jax(z_trial, pixel_projection)
                loss_trial = loss_fn(z_trial)
                if float(loss_trial) <= float(loss_prev) - alpha * rhs_coeff:
                    z_next = z_trial
                    loss_k = loss_trial
                    accepted = True
                    break
                alpha *= ls_rho
                if alpha < ls_alpha_min:
                    break
            if accepted:
                step_k = alpha
            else:
                step_k = 1e-4
                z_next = z_curr - step_k * g
                if use_projected_steps:
                    z_next = project_jax(z_next, pixel_projection)
                loss_k = loss_fn(z_next)
        z_curr = z_next
        if optimize_in_pixel:
            a_k = project_jax(z_curr, pixel_projection)
            decoded_k = np.asarray(a_k, dtype=dtype_np)
            img_l2_k = mean_l2_image_loss(jnp.asarray(decoded_k, dtype=dtype), a_true)
        else:
            z_model_k = jnp.asarray(z_curr, dtype=model_param_dtype)[None, :]
            decoded_k = np.asarray(model_obj.decode(z_model_k)[0], dtype=dtype_np)
            img_l2_k = mean_l2_image_loss(jnp.asarray(decoded_k, dtype=dtype), a_true)
        grad_norm_k = jnp.linalg.norm(g)

        loss_hist[k] = np.asarray(loss_k, dtype=dtype_np)
        img_l2_hist[k] = np.asarray(img_l2_k, dtype=dtype_np)
        grad_norm_hist[k] = np.asarray(grad_norm_k, dtype=dtype_np)
        z_hist[k] = np.asarray(
            project_jax(z_curr, pixel_projection) if optimize_in_pixel else z_curr,
            dtype=dtype_np,
        )
        pred_img_hist[k] = decoded_k.reshape(-1)
        step_hist[k] = np.asarray(step_k, dtype=dtype_np)
        z_norm_hist[k] = np.asarray(jnp.linalg.norm(z_curr), dtype=dtype_np)
        if optimize_in_pixel and pixel_jump_reg_weight > 0.0:
            a_reg = project_jax(z_curr, pixel_projection)
            if pixel_jump_reg_type == "l2":
                reg_hist[k] = np.asarray(
                    pixel_jump_l2(jnp.asarray(a_reg, dtype=dtype), p),
                    dtype=dtype_np,
                )
            else:
                reg_hist[k] = np.asarray(
                    pixel_jump_l1(jnp.asarray(a_reg, dtype=dtype), p, pixel_jump_reg_eps),
                    dtype=dtype_np,
                )

        if k % n_log == 0 or k == 1 or k == n_iter:
            _nk = float(jnp.linalg.norm(z_curr))
            print(
                f"iter {k:5d}/{n_iter} | loss={float(loss_k):.6e} | "
                f"img_l2={float(img_l2_k):.6e} | ||grad||={float(grad_norm_k):.6e} | "
                f"step={float(step_k):.3e} | ||opt||={_nk:.6e} | "
                f"pred_min={float(np.min(decoded_k)):.2e} | pred_max={float(np.max(decoded_k)):.2e}"
                + f" | reg={float(reg_hist[k]):.6e}"
            )

        # Keep iter=0 visible as true initial frame; do not auto-refresh at k=1.
        if do_plot and (k % n_plot == 0 or k == n_iter):
            maybe_update_plot(
                fig,
                pred_im,
                np.asarray(decoded_k, dtype=np.float32),
                p,
                it=k,
                projection_mode=pixel_projection,
                loss_val=float(loss_k),
                img_l2_val=float(img_l2_k),
            )

    if optimize_in_pixel:
        pixel_final_np = np.asarray(project_jax(z_curr, pixel_projection), dtype=dtype_np).reshape(-1)
    else:
        z_model_f = jnp.asarray(z_curr, dtype=model_param_dtype)[None, :]
        pixel_final_np = np.asarray(
            model_obj.decode(z_model_f)[0], dtype=dtype_np
        ).reshape(-1)

    pixel_final_out_arg = args.pixel_final_out
    if pixel_final_out_arg == "":
        pixel_final_sidecar_path = None
    elif pixel_final_out_arg is not None:
        pixel_final_sidecar_path = Path(pixel_final_out_arg)
    else:
        pixel_final_sidecar_path = out_path.with_name(out_path.stem + "_pixel_final.npz")
    if pixel_final_sidecar_path is not None:
        np.savez_compressed(
            pixel_final_sidecar_path,
            pixel_final=pixel_final_np,
            p=np.asarray(p, dtype=np.int32),
            na=np.asarray(na, dtype=np.int32),
            surrogate_type=np.asarray(surrogate_type),
            fem_opt_space=np.asarray(fem_opt_space),
            source_out=np.asarray(str(out_path)),
        )
        print(f"Saved final pixels to {pixel_final_sidecar_path.resolve()}")

    if optimize_in_pixel:
        z_final_out = np.asarray(z_curr, dtype=dtype_np)
        a_final_out = np.asarray(project_jax(z_curr, pixel_projection), dtype=dtype_np)
    else:
        z_final_out = np.asarray(z_curr, dtype=dtype_np)
        a_final_out = np.empty((0,), dtype=dtype_np)

    np.savez_compressed(
        out_path,
        z0=np.asarray(z0, dtype=dtype_np),
        a0=np.asarray(a0, dtype=dtype_np),
        z_final=z_final_out,
        a_final=a_final_out,
        pixel_final=pixel_final_np,
        z_hist=z_hist,
        loss_hist=loss_hist,
        img_l2_hist=img_l2_hist,
        grad_norm_hist=grad_norm_hist,
        a_true=np.asarray(a_true, dtype=dtype_np),
        ellipse_params=np.asarray(ellipse_params[0], dtype=dtype_np),
        U_true_boundary=np.asarray(u_obs, dtype=dtype_np),
        boundary_nodes=np.asarray(boundary_nodes, dtype=np.int32),
        n_iter=np.asarray(n_iter),
        eta=np.asarray(eta, dtype=dtype_np),
        n_log=np.asarray(n_log),
        use_double_precision=np.asarray(use_double_precision),
        vae_model_path=np.asarray(str(vae_model_path)),
        surrogate_type=np.asarray(surrogate_type),
        fem_opt_space=np.asarray(fem_opt_space),
        surrogate_path=np.asarray(str(surrogate_path)),
        pred_img_hist=pred_img_hist,
        step_hist=step_hist,
        z_norm_hist=z_norm_hist,
        reg_hist=reg_hist,
        target_img=np.asarray(a_true, dtype=dtype_np).reshape((p, p)),
        start_img=np.asarray(decoded0, dtype=dtype_np).reshape((p, p)),
        loaded_from=np.asarray("" if not load_initial_data else str(load_initial_data)),
    )
    print(f"Saved {out_path.resolve()}")
    savemat(
        mat_out_path,
        {
            "loss_hist": loss_hist,
            "img_l2_hist": img_l2_hist,
            "grad_norm_hist": grad_norm_hist,
            "z_hist": z_hist,
            "a_hist": (z_hist if optimize_in_pixel else np.empty((0,), dtype=dtype_np)),
            "pred_img_hist": pred_img_hist,  # (n_iter+1, Na)
            "step_hist": step_hist,
            "z_norm_hist": z_norm_hist,
            "reg_hist": reg_hist,
            "target_img": np.asarray(a_true, dtype=dtype_np).reshape((p, p)),
            "start_img": np.asarray(decoded0, dtype=dtype_np).reshape((p, p)),
            "pred_img_final": pred_img_hist[-1].reshape((p, p)),
            "pixel_final": pixel_final_np,
            "ellipse_params": np.asarray(ellipse_params[0], dtype=dtype_np),
            "n_iter": np.asarray(n_iter, dtype=np.int32),
            "p": np.asarray(p, dtype=np.int32),
            "eta": np.asarray(eta, dtype=dtype_np),
            "iter_idx": np.arange(n_iter + 1, dtype=np.int32),
            "surrogate_type": np.asarray([surrogate_type], dtype=object),
            "fem_opt_space": np.asarray([fem_opt_space], dtype=object),
        },
    )
    print(f"Saved {mat_out_path.resolve()}")
    if do_plot and fig is not None:
        fig_steps, ax_steps = plt.subplots(1, 1, figsize=(6, 4), constrained_layout=True)
        iter_idx = np.arange(1, n_iter + 1, dtype=np.int32)
        ax_steps.plot(iter_idx, np.asarray(step_hist[1:], dtype=np.float64), linewidth=1.5)
        ax_steps.set_title("Accepted Step Sizes")
        ax_steps.set_xlabel("Iteration")
        ax_steps.set_ylabel("Step size")
        ax_steps.grid(True, alpha=0.3)
        plt.ioff()
        plt.show()


if __name__ == "__main__":
    main()
