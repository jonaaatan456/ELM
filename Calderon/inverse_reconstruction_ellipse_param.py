"""
Inverse Calderon reconstruction for ellipse targets.

Optimization space (--opt-space):
  - ellipse : theta in R^5 (analytical ellipse parameters)
  - latent  : z in R^{Nz} (VAE latent; decode(z) for images / FEM)
  - pixel   : conductivity a in R^{P^2} (FEM surrogate only; optional L1 / jump reg)

Target: binary ellipse conductivity on the pixel grid.
Observations: true FEM boundary values U|_{dOmega} for L Neumann RHS.

Surrogate modes:
  - nn  : boundary MLP (ellipse-param or latent network, matching --opt-space)
  - fem : full FEM each iteration (theta->image, decode(z), or direct pixel a)
"""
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
from inverse_reconstruction import (
    solve_system_multi_rhs_dense,
    solve_system_multi_rhs_compact,
    build_boundary_mass_matrix,
    boundary_misfit_from_u_bnd,
    boundary_loss_from_fem_solution,
    boundary_loss_latent_nn,
    l2_image_loss,
    l2_image_norm,
    maybe_init_plot,
    maybe_update_plot,
)
from inverse_reconstruction2 import (
    pixel_jump_l1,
    pixel_jump_l2,
    project_jax,
    project_np,
)


PARAM_NAMES = ("cx", "cy", "a", "b", "theta")


@partial(jax.jit, static_argnums=(2,))
def predict_boundary_u_theta_nn_flat(theta, nn_params, hidden_activation: str = "relu"):
    h1 = apply_hidden_activation(
        theta @ nn_params["w1"] + nn_params["b1"], hidden_activation
    )
    return h1 @ nn_params["w2"] + nn_params["b2"]


@partial(jax.jit, static_argnums=(4,))
def boundary_loss_theta_nn(theta, nn_params, m_boundary, u_obs, hidden_activation: str = "relu"):
    nbnd = u_obs.shape[1]
    u_hat_flat = predict_boundary_u_theta_nn_flat(theta, nn_params, hidden_activation)
    u_hat = u_hat_flat.reshape((-1, nbnd))
    return boundary_misfit_from_u_bnd(u_hat, m_boundary, u_obs)


def load_ellipse_nn(path: Path, dtype):
    net = np.load(path, allow_pickle=False)
    model_type = str(net["model_type"]) if "model_type" in net.files else ""
    if model_type and model_type != "ellipse_param_nn_mlp":
        print(f"Warning: expected model_type=ellipse_param_nn_mlp, got {model_type!r}")
    param_dim = int(net["param_dim"]) if "param_dim" in net.files else int(net["Nz"])
    nn_params = {
        "w1": jnp.asarray(net["w1"], dtype=dtype),
        "b1": jnp.asarray(net["b1"], dtype=dtype),
        "w2": jnp.asarray(net["w2"], dtype=dtype),
        "b2": jnp.asarray(net["b2"], dtype=dtype),
    }
    if int(nn_params["w1"].shape[0]) != param_dim:
        raise ValueError(
            f"Network input dim {nn_params['w1'].shape[0]} != param_dim={param_dim}."
        )
    l_count = int(net["L"])
    nbnd = int(net["Nbnd"])
    normalize_input = bool(np.asarray(net["normalize_input"])) if "normalize_input" in net.files else False
    norm = None
    if normalize_input:
        if "param_mean" not in net.files or "param_std" not in net.files:
            raise KeyError("Checkpoint has normalize_input=True but missing param_mean/param_std.")
        norm = {
            "mean": jnp.asarray(net["param_mean"], dtype=dtype),
            "std": jnp.asarray(net["param_std"], dtype=dtype),
        }
    hidden_activation = hidden_activation_from_npz(net)
    print(f"Ellipse boundary NN hidden_activation={hidden_activation!r}")
    return nn_params, param_dim, l_count, nbnd, normalize_input, norm, hidden_activation


def load_latent_nn(path: Path, dtype):
    net = np.load(path, allow_pickle=False)
    nn_params = {
        "w1": jnp.asarray(net["w1"], dtype=dtype),
        "b1": jnp.asarray(net["b1"], dtype=dtype),
        "w2": jnp.asarray(net["w2"], dtype=dtype),
        "b2": jnp.asarray(net["b2"], dtype=dtype),
    }
    hidden_activation = hidden_activation_from_npz(net)
    nz = int(net["Nz"])
    l_count = int(net["L"])
    nbnd = int(net["Nbnd"])
    if int(nn_params["w1"].shape[0]) != nz:
        raise ValueError(f"Latent NN input dim {nn_params['w1'].shape[0]} != Nz={nz}.")
    print(f"Boundary NN hidden_activation={hidden_activation!r}")
    return nn_params, nz, l_count, nbnd, hidden_activation


def preprocess_theta(theta, norm):
    if norm is None:
        return theta
    return (theta - norm["mean"]) / norm["std"]


def project_ellipse_params(
    theta,
    *,
    a_min,
    a_max,
    b_min,
    b_max,
    cx_min=-1.0,
    cx_max=1.0,
    cy_min=-1.0,
    cy_max=1.0,
):
    """Keep parameters in the sampling box used for dataset generation."""
    cx = jnp.clip(theta[0], cx_min, cx_max)
    cy = jnp.clip(theta[1], cy_min, cy_max)
    a = jnp.clip(theta[2], a_min, a_max)
    b = jnp.clip(theta[3], b_min, b_max)
    th = jnp.clip(theta[4], -jnp.pi, jnp.pi)
    return jnp.stack([cx, cy, a, b, th])


def image_from_theta(grid_centers, theta):
    return ellipse_images_from_params(grid_centers, theta[None, :])[0]


def _flat_image_from_npz(data, key: str, na: int, dtype_np) -> np.ndarray:
    if key not in data.files:
        raise KeyError(f"Missing {key!r} in initial-guess file.")
    arr = np.asarray(data[key], dtype=dtype_np).reshape(-1)
    if arr.size != na:
        raise ValueError(f"{key} has {arr.size} pixels, expected na={na}.")
    return arr


def load_fixed_initial_data(
    path: Path,
    *,
    p: int,
    na: int,
    nz_vae: int | None,
    optimize_ellipse: bool,
    optimize_latent: bool,
    optimize_pixel: bool,
    dtype,
    dtype_np,
    model_obj,
    model_param_dtype,
    pixel_projection: str,
    proj_kwargs: dict,
    grid_centers,
):
    """Load shared target + initial guess from e.g. initial_data_fixed.npz.

    Expected keys (from Initial_data_ellipse.npz after a param-space run):
      - target_img, start_img (or a0), theta_true, theta0
      - optional: z0 (used for latent if present; else encode start_img with VAE)
    """
    if not path.exists():
        raise FileNotFoundError(f"Initial-guess file not found: {path}")

    data = np.load(path, allow_pickle=False)
    if "target_img" not in data.files:
        raise KeyError(f"{path} must contain 'target_img'.")

    if "p" in data.files and int(np.asarray(data["p"]).reshape(())) != p:
        raise ValueError(
            f"Loaded p={int(np.asarray(data['p']).reshape(()))} does not match matrices p={p}."
        )

    a_true = jnp.asarray(_flat_image_from_npz(data, "target_img", na, dtype_np), dtype=dtype)

    if "theta_true" in data.files:
        ellipse_params_true = jnp.asarray(
            np.asarray(data["theta_true"], dtype=dtype_np).reshape(-1)[:5], dtype=dtype
        )
    else:
        ellipse_params_true = jnp.full((5,), jnp.nan, dtype=dtype)

    if "a0" in data.files and np.asarray(data["a0"]).size >= na:
        start_flat = _flat_image_from_npz(data, "a0", na, dtype_np)
    elif "start_img" in data.files:
        start_flat = _flat_image_from_npz(data, "start_img", na, dtype_np)
    else:
        raise KeyError(f"{path} must contain 'start_img' or 'a0' for the initial conductivity.")

    target_seed = int(np.asarray(data["target_seed"]).reshape(())) if "target_seed" in data.files else -1
    init_seed = int(np.asarray(data["init_seed"]).reshape(())) if "init_seed" in data.files else -1

    z0 = None
    if "z0" in data.files and np.asarray(data["z0"]).size > 0:
        z_np = np.asarray(data["z0"], dtype=dtype_np).reshape(-1)
        if optimize_latent:
            if nz_vae is None:
                raise ValueError("Loaded z0 but VAE latent_dim is unknown.")
            if z_np.size != nz_vae:
                raise ValueError(f"Loaded z0 length {z_np.size} != VAE latent_dim {nz_vae}.")
            z0 = jnp.asarray(z_np, dtype=dtype)

    if optimize_pixel:
        a0 = jnp.asarray(start_flat, dtype=dtype)
        x0 = project_jax(a0, pixel_projection)
        a0 = x0
        if "theta0" in data.files:
            theta0 = jnp.asarray(np.asarray(data["theta0"], dtype=dtype_np).reshape(-1)[:5], dtype=dtype)
        else:
            theta0 = jnp.full((5,), jnp.nan, dtype=dtype)
    elif optimize_latent:
        if model_obj is None or model_param_dtype is None:
            raise ValueError("--opt-space=latent with --load-initial-guess requires --vae-model-path.")
        if z0 is None:
            z0 = jnp.asarray(
                model_obj.encode(
                    jnp.asarray(start_flat, dtype=model_param_dtype)[None, :]
                )[0],
                dtype=dtype,
            )
            print("Loaded start_img; encoded to z0 with VAE (no z0 in file).")
        x0 = z0
        a0 = jnp.asarray(
            model_obj.decode(jnp.asarray(z0, dtype=model_param_dtype)[None, :])[0],
            dtype=dtype,
        )
        if "theta0" in data.files:
            theta0 = jnp.asarray(np.asarray(data["theta0"], dtype=dtype_np).reshape(-1)[:5], dtype=dtype)
        else:
            theta0 = jnp.full((5,), jnp.nan, dtype=dtype)
    else:
        if "theta0" not in data.files:
            raise KeyError(
                f"{path}: ellipse-param init requires 'theta0' (save from a prior param-space run)."
            )
        theta0 = jnp.asarray(np.asarray(data["theta0"], dtype=dtype_np).reshape(-1)[:5], dtype=dtype)
        theta0 = project_ellipse_params(theta0, **proj_kwargs)
        x0 = theta0
        a0 = image_from_theta(grid_centers, theta0).astype(dtype)

    return a_true, ellipse_params_true, theta0, z0, a0, x0, target_seed, init_seed


@jax.jit
def pixel_l1_coeff(a_vec):
    """Pure L1 penalty: sum_i |a_i| on the pixel conductivity vector."""
    return jnp.sum(jnp.abs(a_vec))


def pixel_regularization(
    a_vec,
    p: int,
    *,
    pixel_l1_reg_weight: float,
    pixel_jump_reg_weight: float,
    pixel_jump_reg_type: str,
    pixel_jump_reg_eps: float,
):
    reg = jnp.array(0.0, dtype=a_vec.dtype)
    if pixel_l1_reg_weight > 0.0:
        reg = reg + pixel_l1_reg_weight * pixel_l1_coeff(a_vec)
    if pixel_jump_reg_weight > 0.0:
        if pixel_jump_reg_type == "l2":
            reg = reg + pixel_jump_reg_weight * pixel_jump_l2(a_vec, p)
        else:
            reg = reg + pixel_jump_reg_weight * pixel_jump_l1(a_vec, p, pixel_jump_reg_eps)
    return reg


def eval_pixel_reg_numpy(
    a_vec,
    p: int,
    *,
    pixel_l1_reg_weight: float,
    pixel_jump_reg_weight: float,
    pixel_jump_reg_type: str,
    pixel_jump_reg_eps: float,
    dtype,
) -> float:
    if pixel_l1_reg_weight <= 0.0 and pixel_jump_reg_weight <= 0.0:
        return 0.0
    return float(
        pixel_regularization(
            jnp.asarray(a_vec, dtype=dtype),
            p,
            pixel_l1_reg_weight=pixel_l1_reg_weight,
            pixel_jump_reg_weight=pixel_jump_reg_weight,
            pixel_jump_reg_type=pixel_jump_reg_type,
            pixel_jump_reg_eps=pixel_jump_reg_eps,
        )
    )


def _ellipse_reconstruction_tag(opt_space: str) -> str:
    """Filename tag distinguishing analytical ellipse params from latent/pixel modes."""
    return {
        "ellipse": "ellipse_param",
        "latent": "ellipse_latent",
        "pixel": "ellipse_pixel",
    }[opt_space]


def reconstruction_ellipse_mat_path(
    target_seed: int, opt_space: str, surrogate_type: str, override: str = ""
) -> Path:
    """Default MATLAB history: reconstruction_tgt<seed>_ellipse_param_<surrogate>.mat"""
    if str(override or "").strip():
        return Path(override)
    tag = _ellipse_reconstruction_tag(opt_space)
    return Path(f"reconstruction_tgt{int(target_seed)}_{tag}_{surrogate_type}.mat")


def reconstruction_ellipse_npz_path(
    target_seed: int, opt_space: str, surrogate_type: str, override: str = ""
) -> Path:
    if str(override or "").strip():
        return Path(override)
    tag = _ellipse_reconstruction_tag(opt_space)
    return Path(f"reconstruction_tgt{int(target_seed)}_{tag}_{surrogate_type}.npz")


def initial_data_ellipse_mat_path(target_seed: int, opt_space: str) -> Path:
    tag = _ellipse_reconstruction_tag(opt_space)
    return Path(f"initial_data_tgt{int(target_seed)}_{tag}.mat")


def initial_data_ellipse_npz_path(target_seed: int, opt_space: str) -> Path:
    tag = _ellipse_reconstruction_tag(opt_space)
    return Path(f"initial_data_tgt{int(target_seed)}_{tag}.npz")


def main():
    parser = argparse.ArgumentParser(
        description="Inverse reconstruction for ellipse targets (ellipse params or VAE latent)."
    )
    parser.add_argument(
        "--opt-space",
        type=str,
        choices=["ellipse", "latent", "pixel"],
        default="ellipse",
        help="Optimize in ellipse params, VAE latent z, or pixel conductivity a.",
    )
    parser.add_argument(
        "--vae-model-path",
        type=str,
        #default="autoencoder/vae_disk_final.npz",
        default="ellipse_ae_model_ep10000.npz",
        help="Required when --opt-space=latent (or for --encode-true-init).",
    )
    parser.add_argument(
        "--latent-network-path",
        type=str,
        default="Network_boundary_latent_ep10000.npz",
        help="Latent boundary MLP when --opt-space=latent and --surrogate-type=nn.",
    )
    parser.add_argument("--ellipse-network-path", 
    type=str, 
    default="Network_boundary_ellipse_param_ep10000.npz", 
    help="Checkpoint from train_network_boundary_ellipse.py (surrogate-type=nn).",)
    
    parser.add_argument(
        "--z-init-std",
        type=float,
        default=1.0,
        help="Latent init: z0 ~ N(0, std) unless --encode-true-init.",
    )
    parser.add_argument(
        "--encode-true-init",
        action="store_true",
        help="Latent init: z0 = encode(target ellipse image).",
    )
    parser.add_argument(
        "--pixel-projection",
        type=str,
        choices=["clip01", "none", "nonnegative"],
        default="clip01",
        help="Projection after each step in --opt-space=pixel (FEM only).",
    )
    parser.add_argument(
        "--pixel-init",
        type=str,
        choices=["zeros", "uniform", "decode_z", "ellipse"],
        default="uniform",
        help="Initial pixel field for --opt-space=pixel.",
    )
    parser.add_argument(
        "--pixel-init-value",
        type=float,
        default=0.0,
        help="Constant value for --pixel-init=uniform.",
    )
    parser.add_argument(
        "--pixel-l1-reg-weight",
        type=float,
        default=0.0,
        help="Weight for pure L1: lambda * sum_i |a_i| in pixel mode.",
    )
    parser.add_argument(
        "--pixel-jump-reg-weight",
        type=float,
        default=0.1,
        help="Weight for pixel-jump (TV-style) regularization in pixel mode.",
    )
    parser.add_argument(
        "--pixel-jump-reg-type",
        type=str,
        choices=["l1", "l2"],
        default="l1",
        help="Pixel jump penalty: Charbonnier-smoothed L1 or squared L2 jumps.",
    )
    parser.add_argument(
        "--pixel-jump-reg-eps",
        type=float,
        default=1e-6,
        help="Charbonnier epsilon for pixel-jump L1.",
    )
    parser.add_argument("--use-double-precision", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--target-seed",
        type=int,
        default=None,
        help="Seed for target ellipse (defaults to --seed).",
    )
    parser.add_argument(
        "--init-seed",
        type=int,
        default=None,
        help="Seed for initial theta0 (defaults to --seed + 1).",
    )
    parser.add_argument(
        "--load-initial-guess",
        action="store_true",
        help=(
            "Load target_img and initial guess from --initial-guess-path "
            "(e.g. initial_data_fixed.npz) instead of sampling new ellipses."
        ),
    )
    parser.add_argument(
        "--initial-guess-path",
        type=str,
        default="initial_data_fixed.npz",
        help="NPZ with target_img, start_img, theta0 (and optional z0) for fair comparisons.",
    )
    parser.add_argument("--n-iter", type=int, default=150)
    parser.add_argument("--eta", type=float, default=1e-3)
    parser.add_argument(
        "--step-rule",
        type=str,
        choices=["fixed", "armijo"],
        default="armijo",
    )
    parser.add_argument("--ls-alpha0", type=float, default=1e-1)
    parser.add_argument("--ls-rho", type=float, default=0.5)
    parser.add_argument("--ls-c1", type=float, default=1e-4)
    parser.add_argument("--ls-max-steps", type=int, default=10)
    parser.add_argument("--ls-alpha-min", type=float, default=1e-8)
    parser.add_argument("--n-log", type=int, default=10)
    parser.add_argument("--matrices-path", type=str, default="Matrices_ellipse.npz")
   
    parser.add_argument(
        "--surrogate-type",
        type=str,
        choices=["nn", "fem"],
        default="nn",
        help="Use ellipse-param MLP ('nn') or full FEM each step ('fem').",
    )
    parser.add_argument(
        "--out",
        type=str,
        default="",
        help=(
            "NPZ history export. Default: reconstruction_tgt<target_seed>_<opt_space_tag>_<surrogate>.npz "
            "(e.g. reconstruction_tgt54068_ellipse_param_nn.npz)."
        ),
    )
    parser.add_argument(
        "--mat-out",
        type=str,
        default="",
        help=(
            "MATLAB history export for visualize_latent_optimization.m. "
            "Default: reconstruction_tgt<target_seed>_ellipse_param_<surrogate>.mat "
            "(distinct from reconstruction_tgt<seed>_nn.mat used by inverse_reconstruction.py latent runs)."
        ),
    )
    parser.add_argument("--ellipse-a-min", type=float, default=0.12)
    parser.add_argument("--ellipse-a-max", type=float, default=0.45)
    parser.add_argument("--ellipse-b-min", type=float, default=0.12)
    parser.add_argument("--ellipse-b-max", type=float, default=0.45)
    parser.add_argument(
        "--theta-init-noise-std",
        type=float,
        default=0.0,
        help="If > 0, initialize as target theta + N(0, std) per component (then project).",
    )
    parser.add_argument("--plot", action="store_true")
    parser.add_argument("--n-plot", type=int, default=10)
    args = parser.parse_args()

    surrogate_type = str(args.surrogate_type)
    opt_space = str(args.opt_space)
    optimize_latent = opt_space == "latent"
    optimize_pixel = opt_space == "pixel"
    optimize_ellipse = opt_space == "ellipse"
    pixel_projection = str(args.pixel_projection)
    pixel_init = str(args.pixel_init)
    pixel_init_value = float(args.pixel_init_value)
    pixel_l1_reg_weight = float(args.pixel_l1_reg_weight)
    pixel_jump_reg_weight = float(args.pixel_jump_reg_weight)
    pixel_jump_reg_type = str(args.pixel_jump_reg_type)
    pixel_jump_reg_eps = float(args.pixel_jump_reg_eps)

    if optimize_pixel and surrogate_type != "fem":
        raise ValueError("--opt-space=pixel requires --surrogate-type=fem.")
    if optimize_pixel and pixel_init == "decode_z" and args.vae_model_path is None:
        raise ValueError("--pixel-init=decode_z requires --vae-model-path.")

    use_double_precision = bool(args.use_double_precision)
    jax.config.update("jax_enable_x64", use_double_precision)
    dtype = jnp.float64 if use_double_precision else jnp.float32
    dtype_np = np.float64 if use_double_precision else np.float32
    print(f"Double precision: {'ON (float64)' if use_double_precision else 'OFF (float32)'}")

    matrices_path = Path(args.matrices_path)
    ellipse_network_path = Path(args.ellipse_network_path)
    latent_network_path = Path(args.latent_network_path)
    vae_model_path = Path(args.vae_model_path) if args.vae_model_path else None

    load_initial_guess = bool(args.load_initial_guess)
    initial_guess_path = Path(args.initial_guess_path)

    if optimize_latent and vae_model_path is None:
        raise ValueError("--opt-space=latent requires --vae-model-path.")
    if bool(args.encode_true_init) and vae_model_path is None:
        raise ValueError("--encode-true-init requires --vae-model-path.")
    if load_initial_guess and optimize_latent and vae_model_path is None:
        raise ValueError("--load-initial-guess with --opt-space=latent requires --vae-model-path.")
    if load_initial_guess and bool(args.encode_true_init):
        print("Note: --encode-true-init ignored when --load-initial-guess is set.")
    if load_initial_guess and float(args.theta_init_noise_std) > 0.0:
        print("Note: --theta-init-noise-std ignored when --load-initial-guess is set.")
    if load_initial_guess and optimize_pixel:
        print("Note: --pixel-init ignored when --load-initial-guess is set (uses start_img from file).")

    needed = [matrices_path]
    if surrogate_type == "nn":
        needed.append(latent_network_path if optimize_latent else ellipse_network_path)
    if vae_model_path is not None:
        needed.append(vae_model_path)
    for pth in needed:
        if not pth.exists():
            raise FileNotFoundError(f"Missing required file: {pth}")

    model_obj = None
    model_param_dtype = None
    nz_vae = None
    if vae_model_path is not None:
        ckpt = load_checkpoint(vae_model_path)
        model_obj = ckpt["model_obj"]
        model_param_dtype = jax.tree_util.tree_leaves(model_obj.params)[0].dtype
        nz_vae = int(model_obj.latent_dim)

    mat = np.load(matrices_path, allow_pickle=False)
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
        grad_inner = coeff0 = quad_coeff = pixel_idx = None
    else:
        a_cells = None
        grad_inner = jnp.asarray(mat["grad_inner"], dtype=dtype)
        coeff0 = jnp.asarray(mat["coeff0"], dtype=dtype)
        quad_coeff = jnp.asarray(mat["quad_coeff"], dtype=dtype)
        pixel_idx = jnp.asarray(mat["pixel_idx"], dtype=jnp.int32)

    nn_params = norm = None
    nn_hidden_activation = "relu"
    normalize_input = False
    opt_dim = 5
    if surrogate_type == "nn":
        if optimize_latent:
            nn_params, nz_net, l_count_sur, nbnd_sur, nn_hidden_activation = load_latent_nn(
                latent_network_path, dtype
            )
            opt_dim = nz_net
            if nz_vae is not None and nz_net != nz_vae:
                raise ValueError(
                    f"Latent NN Nz={nz_net} does not match VAE latent_dim={nz_vae}."
                )
        else:
            nn_params, param_dim, l_count_sur, nbnd_sur, normalize_input, norm, nn_hidden_activation = (
                load_ellipse_nn(ellipse_network_path, dtype)
            )
            if param_dim != 5:
                raise ValueError(f"Expected param_dim=5, got {param_dim}.")
            opt_dim = param_dim
    else:
        l_count_sur = int(b_mat.shape[1])
        nbnd_sur = None
        if optimize_latent:
            if nz_vae is None:
                raise ValueError("--opt-space=latent with --surrogate-type=fem requires --vae-model-path.")
            opt_dim = nz_vae
        elif optimize_pixel:
            opt_dim = na

    if model_obj is not None and int(model_obj.p) != p:
        raise ValueError(f"VAE grid mismatch: model p={int(model_obj.p)} but matrices p={p}.")
    if optimize_latent and nz_vae is not None and opt_dim != nz_vae:
        raise ValueError(f"Optimization dim {opt_dim} != VAE latent_dim {nz_vae}.")
    if optimize_pixel and opt_dim != na:
        raise ValueError(f"Pixel optimization dim {opt_dim} != na={na}.")

    a_range = (float(args.ellipse_a_min), float(args.ellipse_a_max))
    b_range = (float(args.ellipse_b_min), float(args.ellipse_b_max))
    proj_kwargs = dict(
        a_min=a_range[0],
        a_max=a_range[1],
        b_min=b_range[0],
        b_max=b_range[1],
    )

    base_seed = int(args.seed)
    target_seed = base_seed if args.target_seed is None else int(args.target_seed)
    init_seed = (base_seed + 1) if args.init_seed is None else int(args.init_seed)
    grid_centers = make_pixel_centers(p).astype(dtype)

    theta0 = None
    z0 = None
    if load_initial_guess:
        print(f"Loading target and initial guess from {initial_guess_path.resolve()}...")
        a_true, ellipse_params_true, theta0, z0, a0, x0, target_seed_loaded, init_seed_loaded = (
            load_fixed_initial_data(
                initial_guess_path,
                p=p,
                na=na,
                nz_vae=nz_vae,
                optimize_ellipse=optimize_ellipse,
                optimize_latent=optimize_latent,
                optimize_pixel=optimize_pixel,
                dtype=dtype,
                dtype_np=dtype_np,
                model_obj=model_obj,
                model_param_dtype=model_param_dtype,
                pixel_projection=pixel_projection,
                proj_kwargs=proj_kwargs,
                grid_centers=grid_centers,
            )
        )
        if target_seed_loaded >= 0:
            target_seed = target_seed_loaded
        if init_seed_loaded >= 0:
            init_seed = init_seed_loaded
    else:
        key_tgt = jax.random.PRNGKey(target_seed)
        key_init = jax.random.PRNGKey(init_seed)

        print("Generating target ellipse...")
        ellipse_params_true = sample_ellipse_params(
            n_samples=1,
            a_range=a_range,
            b_range=b_range,
            key=key_tgt,
        ).astype(dtype)[0]
        a_true = image_from_theta(grid_centers, ellipse_params_true).astype(dtype)

    if not load_initial_guess and optimize_pixel:
        theta0 = jnp.full((5,), jnp.nan, dtype=dtype)
        if pixel_init == "decode_z":
            assert model_obj is not None and model_param_dtype is not None
            z0 = float(args.z_init_std) * jax.random.normal(key_init, (nz_vae,), dtype=dtype)
            a0 = jnp.asarray(
                model_obj.decode(jnp.asarray(z0, dtype=model_param_dtype)[None, :])[0],
                dtype=dtype,
            )
        elif pixel_init == "uniform":
            a0 = jnp.full((na,), pixel_init_value, dtype=dtype)
        elif pixel_init == "ellipse":
            if float(args.theta_init_noise_std) > 0.0:
                key_noise, _ = jax.random.split(key_init)
                theta0 = ellipse_params_true + float(args.theta_init_noise_std) * jax.random.normal(
                    key_noise, (5,), dtype=dtype
                )
            else:
                theta0 = sample_ellipse_params(
                    n_samples=1,
                    a_range=a_range,
                    b_range=b_range,
                    key=key_init,
                ).astype(dtype)[0]
            theta0 = project_ellipse_params(theta0, **proj_kwargs)
            a0 = image_from_theta(grid_centers, theta0).astype(dtype)
        else:
            a0 = jnp.zeros((na,), dtype=dtype)
        x0 = project_jax(a0, pixel_projection)
        a0 = x0
    elif not load_initial_guess and optimize_latent:
        assert model_obj is not None and model_param_dtype is not None
        if bool(args.encode_true_init):
            z0 = jnp.asarray(
                model_obj.encode(jnp.asarray(a_true, dtype=model_param_dtype)[None, :])[0],
                dtype=dtype,
            )
        else:
            z0 = float(args.z_init_std) * jax.random.normal(key_init, (nz_vae,), dtype=dtype)
        x0 = z0
        a0 = jnp.asarray(
            model_obj.decode(jnp.asarray(z0, dtype=model_param_dtype)[None, :])[0],
            dtype=dtype,
        )
        theta0 = jnp.full((5,), jnp.nan, dtype=dtype)
    elif not load_initial_guess:
        if float(args.theta_init_noise_std) > 0.0:
            key_noise, _ = jax.random.split(key_init)
            theta0 = ellipse_params_true + float(args.theta_init_noise_std) * jax.random.normal(
                key_noise, (5,), dtype=dtype
            )
        else:
            theta0 = sample_ellipse_params(
                n_samples=1,
                a_range=a_range,
                b_range=b_range,
                key=key_init,
            ).astype(dtype)[0]
        theta0 = project_ellipse_params(theta0, **proj_kwargs)
        x0 = theta0
        a0 = image_from_theta(grid_centers, theta0).astype(dtype)

    out_path = reconstruction_ellipse_npz_path(
        target_seed, opt_space, surrogate_type, args.out
    )
    mat_out_path = reconstruction_ellipse_mat_path(
        target_seed, opt_space, surrogate_type, args.mat_out
    )
    init_npz_path = initial_data_ellipse_npz_path(target_seed, opt_space)
    init_mat_path = initial_data_ellipse_mat_path(target_seed, opt_space)
    print(f"MATLAB history file: {mat_out_path.resolve()}")

    print(f"Seeds | target_seed={target_seed} | init_seed={init_seed}")
    if load_initial_guess:
        print(f"  (from {initial_guess_path.name})")
    print(f"opt_space = {opt_space}")
    print(f"theta_true = {np.asarray(ellipse_params_true, dtype=dtype_np)}")
    if optimize_latent:
        print(f"z0 = {np.asarray(z0, dtype=dtype_np)}")
    elif optimize_pixel:
        print(f"pixel_init = {pixel_init} | projection = {pixel_projection}")
        if z0 is not None:
            print(f"z0 (for decode init) = {np.asarray(z0, dtype=dtype_np)}")
    else:
        print(f"theta0 = {np.asarray(theta0, dtype=dtype_np)}")

    np.savez_compressed(
        init_npz_path,
        target_img=np.asarray(a_true, dtype=dtype_np).reshape((p, p)),
        start_img=np.asarray(a0, dtype=dtype_np).reshape((p, p)),
        theta_true=np.asarray(ellipse_params_true, dtype=dtype_np),
        theta0=np.asarray(theta0, dtype=dtype_np),
        target_seed=np.asarray(target_seed, dtype=np.int64),
        init_seed=np.asarray(init_seed, dtype=np.int64),
        p=np.asarray(p, dtype=np.int32),
        surrogate_type=np.asarray(surrogate_type),
        opt_space=np.asarray(opt_space),
        load_initial_guess=np.asarray(load_initial_guess),
        initial_guess_path=np.asarray(str(initial_guess_path.resolve())),
        ellipse_network_path=np.asarray(str(ellipse_network_path)),
        latent_network_path=np.asarray(str(latent_network_path)),
        vae_model_path=np.asarray(str(vae_model_path) if vae_model_path else ""),
        z0=np.asarray(z0, dtype=dtype_np) if z0 is not None else np.empty((0,), dtype=dtype_np),
        a0=np.asarray(a0, dtype=dtype_np).reshape((p, p)),
        pixel_projection=np.asarray(pixel_projection),
        pixel_init=np.asarray(pixel_init),
    )
    savemat(
        init_mat_path,
        {
            "target_img": np.asarray(a_true, dtype=dtype_np).reshape((p, p)),
            "start_img": np.asarray(a0, dtype=dtype_np).reshape((p, p)),
            "theta_true": np.asarray(ellipse_params_true, dtype=dtype_np),
            "theta0": np.asarray(theta0, dtype=dtype_np),
            "target_seed": np.asarray(target_seed, dtype=np.int64),
            "init_seed": np.asarray(init_seed, dtype=np.int64),
            "p": np.asarray(p, dtype=np.int32),
            "surrogate_type": np.asarray([surrogate_type], dtype=object),
            "opt_space": np.asarray([opt_space], dtype=object),
            "z0": np.asarray(z0, dtype=dtype_np) if z0 is not None else np.empty((0,), dtype=dtype_np),
            "a0": np.asarray(a0, dtype=dtype_np).reshape((p, p)),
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
    if surrogate_type == "fem":
        nbnd_sur = int(boundary_nodes_jax.shape[0])
    u_obs = u_true_all[boundary_nodes_jax, :].T
    m_boundary = build_boundary_mass_matrix(nodes, boundary_edges, boundary_nodes_jax)
    if int(u_obs.shape[0]) != l_count_sur or int(u_obs.shape[1]) != nbnd_sur:
        raise ValueError(
            f"Surrogate output shape (L={l_count_sur}, Nbnd={nbnd_sur}) does not match "
            f"observation shape (L={u_obs.shape[0]}, Nbnd={u_obs.shape[1]})."
        )

    def solve_fem_from_conductivity(a_img):
        a_img = jnp.asarray(a_img, dtype=dtype)
        if a_cells is not None:
            u_all = solve_system_multi_rhs_dense(a_cells, b_mat, m_vec, a_img)
        else:
            u_all = solve_system_multi_rhs_compact(
                elements, grad_inner, coeff0, quad_coeff, pixel_idx, b_mat, m_vec, a_img
            )
        return boundary_loss_from_fem_solution(u_all, boundary_nodes_jax, m_boundary, u_obs)

    if optimize_pixel:

        def scalar_loss(a_vec):
            a_proj = project_jax(jnp.asarray(a_vec, dtype=dtype), pixel_projection)
            data_loss = solve_fem_from_conductivity(a_proj)
            reg = pixel_regularization(
                a_proj,
                p,
                pixel_l1_reg_weight=pixel_l1_reg_weight,
                pixel_jump_reg_weight=pixel_jump_reg_weight,
                pixel_jump_reg_type=pixel_jump_reg_type,
                pixel_jump_reg_eps=pixel_jump_reg_eps,
            )
            return data_loss + reg

    elif optimize_latent:
        if surrogate_type == "nn":

            def scalar_loss(z):
                return boundary_loss_latent_nn(
                    z, nn_params, m_boundary, u_obs, nn_hidden_activation
                )

        else:

            def scalar_loss(z):
                z_model = jnp.asarray(z, dtype=model_param_dtype)[None, :]
                a_dec = model_obj.decode(z_model)[0]
                return solve_fem_from_conductivity(a_dec)

    elif surrogate_type == "nn":

        def scalar_loss(theta):
            th = preprocess_theta(theta, norm) if normalize_input else theta
            return boundary_loss_theta_nn(
                th, nn_params, m_boundary, u_obs, nn_hidden_activation
            )

    else:

        def scalar_loss(theta):
            a_img = image_from_theta(grid_centers, theta).astype(dtype)
            return solve_fem_from_conductivity(a_img)

    use_jit_loss = not (
        (optimize_latent and surrogate_type == "fem") or optimize_pixel
    )
    if use_jit_loss:
        loss_fn = jax.jit(scalar_loss)
        grad_fn = jax.jit(jax.grad(scalar_loss))
    else:
        loss_fn = scalar_loss
        grad_fn = jax.grad(scalar_loss)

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
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        plt = None
    if do_plot and plt is None:
        print("matplotlib is not installed; disabling live plotting.")
        do_plot = False

    x_curr = x0
    loss_hist = np.zeros((n_iter + 1,), dtype=dtype_np)
    img_l2_hist = np.zeros((n_iter + 1,), dtype=dtype_np)
    img_l2_rel_hist = np.zeros((n_iter + 1,), dtype=dtype_np)
    target_l2_norm = float(l2_image_norm(a_true, p))
    target_l2_denom = max(target_l2_norm, 1e-30)
    log_fem_loss = surrogate_type == "nn"
    fem_loss_hist = np.zeros((n_iter + 1,), dtype=dtype_np) if log_fem_loss else None
    grad_norm_hist = np.zeros((n_iter + 1,), dtype=dtype_np)
    x_hist = np.zeros((n_iter + 1, opt_dim), dtype=dtype_np)
    pred_img_hist = np.zeros((n_iter + 1, na), dtype=dtype_np)
    step_hist = np.zeros((n_iter + 1,), dtype=dtype_np)
    x_norm_hist = np.zeros((n_iter + 1,), dtype=dtype_np)
    reg_hist = np.zeros((n_iter + 1,), dtype=dtype_np)
    theta_hist = (
        x_hist if optimize_ellipse else np.full((n_iter + 1, 5), np.nan, dtype=dtype_np)
    )
    z_hist = x_hist if optimize_latent else np.empty((n_iter + 1, 0), dtype=dtype_np)

    def image_from_x(x):
        if optimize_pixel:
            return project_jax(jnp.asarray(x, dtype=dtype), pixel_projection)
        if optimize_latent:
            z_model = jnp.asarray(x, dtype=model_param_dtype)[None, :]
            return jnp.asarray(model_obj.decode(z_model)[0], dtype=dtype)
        return image_from_theta(grid_centers, x).astype(dtype)

    def img_l2_from_x(x):
        return l2_image_loss(image_from_x(x), a_true, p)

    def fem_loss_from_x(x):
        return solve_fem_from_conductivity(image_from_x(x))

    def project_x(x):
        if optimize_pixel:
            return project_jax(jnp.asarray(x, dtype=dtype), pixel_projection)
        if optimize_latent:
            return x
        return project_ellipse_params(x, **proj_kwargs)

    def reg_from_x(x):
        if not optimize_pixel:
            return 0.0
        a_proj = project_jax(jnp.asarray(x, dtype=dtype), pixel_projection)
        return eval_pixel_reg_numpy(
            a_proj,
            p,
            pixel_l1_reg_weight=pixel_l1_reg_weight,
            pixel_jump_reg_weight=pixel_jump_reg_weight,
            pixel_jump_reg_type=pixel_jump_reg_type,
            pixel_jump_reg_eps=pixel_jump_reg_eps,
            dtype=dtype,
        )

    loss0 = loss_fn(x_curr)
    grad0 = grad_fn(x_curr)
    pred0 = image_from_x(x_curr)
    img_l20 = img_l2_from_x(x_curr)
    reg0 = reg_from_x(x_curr)

    loss_hist[0] = np.asarray(loss0, dtype=dtype_np)
    img_l2_hist[0] = np.asarray(img_l20, dtype=dtype_np)
    img_l2_rel_hist[0] = np.asarray(float(img_l20) / target_l2_denom, dtype=dtype_np)
    grad_norm_hist[0] = np.asarray(jnp.linalg.norm(grad0), dtype=dtype_np)
    x_hist[0] = np.asarray(x_curr, dtype=dtype_np)
    if optimize_latent:
        z_hist[0] = x_hist[0]
    elif optimize_ellipse:
        theta_hist[0] = x_hist[0]
    pred_img_hist[0] = np.asarray(pred0, dtype=dtype_np).reshape(-1)
    step_hist[0] = 0.0
    x_norm_hist[0] = np.asarray(jnp.linalg.norm(x_curr), dtype=dtype_np)
    reg_hist[0] = np.asarray(reg0, dtype=dtype_np)
    fem_loss0 = None
    if log_fem_loss:
        fem_loss0 = float(fem_loss_from_x(x_curr).block_until_ready())
        fem_loss_hist[0] = np.asarray(fem_loss0, dtype=dtype_np)

    if optimize_pixel:
        space_label = "pixel a"
    elif optimize_latent:
        space_label = "latent z"
    else:
        space_label = "ellipse theta"
    if step_rule == "fixed":
        print(f"Starting {space_label} GD: n_iter={n_iter}, eta={float(eta)}")
    else:
        print(
            f"Starting {space_label} GD with Armijo: "
            f"n_iter={n_iter}, alpha0={ls_alpha0}, rho={ls_rho}, c1={ls_c1}"
        )
    print(f"opt_space = {opt_space} | surrogate_type = {surrogate_type}")
    if log_fem_loss:
        print(
            "Logging fem_loss each iter (image from opt vars -> FEM boundary misfit); "
            "loss_hist is NN surrogate loss."
        )
    if optimize_latent:
        print(f"VAE = {vae_model_path.resolve()}")
        if surrogate_type == "nn":
            print(f"Latent NN = {latent_network_path.resolve()}")
    elif surrogate_type == "nn":
        print(f"Ellipse NN = {ellipse_network_path.resolve()}")
        print(f"Input normalization = {normalize_input}")
    if optimize_pixel:
        print(f"Pixel projection = {pixel_projection}")
        print(f"Pixel L1 reg weight = {pixel_l1_reg_weight:.3e}")
        print(f"Pixel jump reg weight = {pixel_jump_reg_weight:.3e} ({pixel_jump_reg_type})")
        print(f"Pixel jump reg eps = {pixel_jump_reg_eps:.3e}")
    print(f"Initial total loss = {float(loss0):.6e}")
    if log_fem_loss:
        print(f"Initial fem_loss = {fem_loss0:.6e}")
    print(f"Initial regularization = {reg0:.6e}")
    print(f"Initial img_l2 = {float(img_l20):.6e}")
    print(
        f"Initial img_l2_rel = {float(img_l2_rel_hist[0]):.6e} "
        f"(||target||_L2 = {target_l2_norm:.6e})"
    )
    iter0_msg = (
        f"iter {0:5d}/{n_iter} | loss={float(loss0):.6e} | "
        f"reg={reg0:.6e} | img_l2={float(img_l20):.6e} | "
        f"img_l2_rel={float(img_l2_rel_hist[0]):.6e} | "
        f"||grad||={float(jnp.linalg.norm(grad0)):.6e}"
    )
    if log_fem_loss:
        iter0_msg += f" | fem_loss={fem_loss0:.6e}"
    print(iter0_msg)

    pred0_plot = np.asarray(project_np(pred0, pixel_projection) if optimize_pixel else pred0, dtype=np.float32)
    fig, _, pred_im = maybe_init_plot(
        enabled=do_plot,
        a_true_np=np.asarray(a_true, dtype=np.float32),
        pred0_np=pred0_plot,
        p=p,
    )
    maybe_update_plot(
        fig, pred_im, pred0_plot, p, it=0,
        loss_val=float(loss0), img_l2_val=float(img_l20),
    )

    def _save_reconstruction_outputs(last_k: int, *, interrupted: bool = False) -> None:
        """Write .mat and .npz for iterations 0 .. last_k (inclusive)."""
        n_hist = int(last_k) + 1
        if n_hist < 1:
            return
        tag = " (partial, interrupted)" if interrupted else ""
        pred_final = pred_img_hist[last_k].reshape((p, p))
        iter_idx = np.arange(n_hist, dtype=np.int64)
        seed_dtype = np.int64

        mat_payload = {
            "loss_hist": loss_hist[:n_hist],
            "img_l2_hist": img_l2_hist[:n_hist],
            "img_l2_rel_hist": img_l2_rel_hist[:n_hist],
            "target_l2_norm": np.asarray(target_l2_norm, dtype=dtype_np),
            "grad_norm_hist": grad_norm_hist[:n_hist],
            "x_hist": x_hist[:n_hist],
            "z_hist": z_hist[:n_hist],
            "theta_hist": theta_hist[:n_hist],
            "pred_img_hist": pred_img_hist[:n_hist],
            "step_hist": step_hist[:n_hist],
            "x_norm_hist": x_norm_hist[:n_hist],
            "theta_norm_hist": x_norm_hist[:n_hist],
            "reg_hist": reg_hist[:n_hist],
            "a_hist": (x_hist[:n_hist] if optimize_pixel else np.empty((0,), dtype=dtype_np)),
            "a_final": (
                np.asarray(project_jax(x_curr, pixel_projection), dtype=dtype_np)
                if optimize_pixel
                else np.empty((0,), dtype=dtype_np)
            ),
            "target_img": np.asarray(a_true, dtype=dtype_np).reshape((p, p)),
            "start_img": np.asarray(pred0, dtype=dtype_np).reshape((p, p)),
            "pred_img_final": pred_final,
            "theta_true": np.asarray(ellipse_params_true, dtype=dtype_np),
            "theta_final": (
                np.asarray(x_curr, dtype=dtype_np)
                if optimize_ellipse
                else np.full((5,), np.nan, dtype=dtype_np)
            ),
            "theta0": np.asarray(theta0, dtype=dtype_np),
            "z_final": np.asarray(x_curr, dtype=dtype_np) if optimize_latent else np.empty((0,), dtype=dtype_np),
            "z0": np.asarray(z0, dtype=dtype_np) if z0 is not None else np.empty((0,), dtype=dtype_np),
            "p": np.asarray(p, dtype=np.int64),
            "n_iter": np.asarray(n_iter, dtype=np.int64),
            "n_iter_completed": np.asarray(last_k, dtype=np.int64),
            "interrupted": np.asarray(interrupted),
            "iter_idx": iter_idx,
            "surrogate_type": np.asarray([surrogate_type], dtype=object),
            "opt_space": np.asarray([opt_space], dtype=object),
            "target_seed": np.asarray(target_seed, dtype=seed_dtype),
            "init_seed": np.asarray(init_seed, dtype=seed_dtype),
            "img_l2_pixel_area": np.asarray((2.0 / float(p)) ** 2, dtype=dtype_np),
        }
        if log_fem_loss:
            mat_payload["fem_loss_hist"] = fem_loss_hist[:n_hist]
        try:
            savemat(mat_out_path, mat_payload)
            print(f"Saved {mat_out_path.resolve()}{tag}")
        except Exception as exc:
            print(f"ERROR: failed to save {mat_out_path}: {exc}")

        try:
            out_payload = dict(
                theta0=np.asarray(theta0, dtype=dtype_np),
                theta_final=(
                    np.asarray(x_curr, dtype=dtype_np)
                    if optimize_ellipse
                    else np.full((5,), np.nan, dtype=dtype_np)
                ),
                a_final=(
                    np.asarray(project_jax(x_curr, pixel_projection), dtype=dtype_np)
                    if optimize_pixel
                    else np.empty((0,), dtype=dtype_np)
                ),
                a_hist=(x_hist[:n_hist] if optimize_pixel else np.empty((0,), dtype=dtype_np)),
                theta_true=np.asarray(ellipse_params_true, dtype=dtype_np),
                theta_hist=theta_hist[:n_hist],
                z0=np.asarray(z0, dtype=dtype_np) if z0 is not None else np.empty((0,), dtype=dtype_np),
                z_final=np.asarray(x_curr, dtype=dtype_np) if optimize_latent else np.empty((0,), dtype=dtype_np),
                z_hist=z_hist[:n_hist],
                x_hist=x_hist[:n_hist],
                loss_hist=loss_hist[:n_hist],
                img_l2_hist=img_l2_hist[:n_hist],
                img_l2_rel_hist=img_l2_rel_hist[:n_hist],
                target_l2_norm=np.asarray(target_l2_norm, dtype=dtype_np),
                grad_norm_hist=grad_norm_hist[:n_hist],
                a_true=np.asarray(a_true, dtype=dtype_np),
                U_true_boundary=np.asarray(u_obs, dtype=dtype_np),
                boundary_nodes=np.asarray(boundary_nodes, dtype=np.int32),
                param_names=np.asarray(PARAM_NAMES),
                pred_img_hist=pred_img_hist[:n_hist],
                step_hist=step_hist[:n_hist],
                x_norm_hist=x_norm_hist[:n_hist],
                theta_norm_hist=x_norm_hist[:n_hist],
                reg_hist=reg_hist[:n_hist],
                pixel_projection=np.asarray(pixel_projection),
                pixel_l1_reg_weight=np.asarray(pixel_l1_reg_weight, dtype=dtype_np),
                pixel_jump_reg_weight=np.asarray(pixel_jump_reg_weight, dtype=dtype_np),
                pixel_jump_reg_type=np.asarray(pixel_jump_reg_type),
                target_img=np.asarray(a_true, dtype=dtype_np).reshape((p, p)),
                start_img=np.asarray(pred0, dtype=dtype_np).reshape((p, p)),
                pred_img_final=pred_final,
                p=np.asarray(p, dtype=np.int64),
                n_iter=np.asarray(n_iter, dtype=np.int64),
                n_iter_completed=np.asarray(last_k, dtype=np.int64),
                interrupted=np.asarray(interrupted),
                eta=np.asarray(eta, dtype=dtype_np),
                use_double_precision=np.asarray(use_double_precision),
                surrogate_type=np.asarray(surrogate_type),
                opt_space=np.asarray(opt_space),
                ellipse_network_path=np.asarray(str(ellipse_network_path)),
                latent_network_path=np.asarray(str(latent_network_path)),
                vae_model_path=np.asarray(str(vae_model_path) if vae_model_path else ""),
                normalize_input=np.asarray(normalize_input),
                target_seed=np.asarray(target_seed, dtype=seed_dtype),
                init_seed=np.asarray(init_seed, dtype=seed_dtype),
            )
            if log_fem_loss:
                out_payload["fem_loss_hist"] = fem_loss_hist[:n_hist]
            np.savez_compressed(out_path, **out_payload)
            print(f"Saved {out_path.resolve()}{tag}")
        except Exception as exc:
            print(f"ERROR: failed to save {out_path}: {exc}")

    last_completed_iter = 0
    interrupted_run = False
    try:
        for k in range(1, n_iter + 1):
            loss_prev = loss_fn(x_curr)
            g = grad_fn(x_curr)
            g_sq = float(jnp.vdot(g, g))

            if step_rule == "fixed":
                step_k = float(eta)
                x_next = project_x(x_curr - step_k * g)
                loss_k = loss_fn(x_next)
            else:
                alpha = ls_alpha0
                rhs_coeff = ls_c1 * g_sq
                x_next = x_curr
                loss_k = loss_prev
                accepted = False
                for _ in range(ls_max_steps):
                    x_trial = project_x(x_curr - alpha * g)
                    loss_trial = loss_fn(x_trial)
                    if float(loss_trial) <= float(loss_prev) - alpha * rhs_coeff:
                        x_next = x_trial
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
                    x_next = project_x(x_curr - step_k * g)
                    loss_k = loss_fn(x_next)

            x_curr = x_next
            pred_k = image_from_x(x_curr)
            img_l2_k = img_l2_from_x(x_curr)
            img_l2_rel_k = float(img_l2_k) / target_l2_denom
            grad_norm_k = jnp.linalg.norm(g)

            loss_hist[k] = np.asarray(loss_k, dtype=dtype_np)
            img_l2_hist[k] = np.asarray(img_l2_k, dtype=dtype_np)
            img_l2_rel_hist[k] = np.asarray(img_l2_rel_k, dtype=dtype_np)
            grad_norm_hist[k] = np.asarray(grad_norm_k, dtype=dtype_np)
            x_hist[k] = np.asarray(x_curr, dtype=dtype_np)
            if optimize_latent:
                z_hist[k] = x_hist[k]
            elif optimize_ellipse:
                theta_hist[k] = x_hist[k]
            pred_k_plot = np.asarray(
                project_np(pred_k, pixel_projection) if optimize_pixel else pred_k,
                dtype=np.float32,
            )
            pred_img_hist[k] = pred_k_plot.reshape(-1)
            step_hist[k] = np.asarray(step_k, dtype=dtype_np)
            x_norm_hist[k] = np.asarray(jnp.linalg.norm(x_curr), dtype=dtype_np)
            reg_k = reg_from_x(x_curr)
            reg_hist[k] = np.asarray(reg_k, dtype=dtype_np)
            fem_loss_k = None
            if log_fem_loss:
                fem_loss_k = float(fem_loss_from_x(x_curr).block_until_ready())
                fem_loss_hist[k] = np.asarray(fem_loss_k, dtype=dtype_np)

            if k % n_log == 0 or k == 1 or k == n_iter:
                iter_msg = (
                    f"iter {k:5d}/{n_iter} | loss={float(loss_k):.6e} | "
                    f"reg={reg_k:.6e} | img_l2={float(img_l2_k):.6e} | "
                    f"img_l2_rel={img_l2_rel_k:.6e} | "
                    f"||grad||={float(grad_norm_k):.6e} | step={float(step_k):.3e}"
                )
                if log_fem_loss:
                    iter_msg += f" | fem_loss={fem_loss_k:.6e}"
                print(iter_msg)

            if do_plot and (k % n_plot == 0 or k == n_iter):
                maybe_update_plot(
                    fig, pred_im, pred_k_plot, p, it=k,
                    loss_val=float(loss_k), img_l2_val=float(img_l2_k),
                )

            last_completed_iter = k

    except KeyboardInterrupt:
        interrupted_run = True
        print(
            f"\nOptimization interrupted by user after iter {last_completed_iter}/{n_iter}. "
            "Saving partial histories..."
        )
    finally:
        _save_reconstruction_outputs(last_completed_iter, interrupted=interrupted_run)

    if do_plot and fig is not None:
        plt.ioff()
        plt.show()


if __name__ == "__main__":
    main()
