from pathlib import Path
import argparse
import time
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from scipy.io import savemat
from jax.scipy.sparse.linalg import cg

from autoencoder.autoencoder_shared import (
    apply_hidden_activation,
    hidden_activation_from_npz,
    load_checkpoint,
)
from autoencoder.train_autoencoder import binary_cross_entropy
from autoencoder.train_autoencoder_grf_cracks import (
    generate_grf_sample,
    generate_kl_grf_sample,
    build_covariance_kl_basis,
    generate_kl_eig_grf_sample,
    generate_crack_mask,
    generate_crack_mask_polyline_variable,
    generate_crack_mask_realistic,
    generate_crack_mask_segments,
    combine_background_and_cracks,
    maybe_sync_target_dataset_from_vae,
)

try:
    import matplotlib.pyplot as plt
except ImportError:  # pragma: no cover
    plt = None

try:
    from jaxopt import LBFGS
except ImportError:  # pragma: no cover
    LBFGS = None

from inverse_reconstruction import (
    l2_image_loss,
    l2_image_norm,
    reconstruction_mat_path,
)


def reconstruction_npz_path(
    target_seed: int, surrogate_type: str, override: str = ""
) -> Path:
    if str(override or "").strip():
        return Path(override)
    return Path(f"reconstruction_tgt{int(target_seed)}_{surrogate_type}.npz")


@jax.jit
def assemble_system_from_compact(
    elements, grad_inner, coeff0, quad_coeff, pixel_idx, a_j, m_vec
):
    a_e = coeff0 + jnp.sum(quad_coeff * a_j[pixel_idx], axis=1)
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
    return sol[:k, :]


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
def boundary_misfit_from_u_bnd(u_bnd, m_boundary, u_obs):
    diff = u_bnd - u_obs
    mdiff_t = m_boundary @ diff.T
    return 0.5 * jnp.sum(diff.T * mdiff_t)


@jax.jit
def boundary_loss_from_fem_solution(u_all, boundary_nodes, m_boundary, u_obs):
    u_bnd = u_all[boundary_nodes, :].T
    return boundary_misfit_from_u_bnd(u_bnd, m_boundary, u_obs)


@partial(jax.jit, static_argnums=(2,))
def predict_boundary_u_latent_nn_flat(z, nn_params, hidden_activation: str = "relu"):
    h1 = apply_hidden_activation(
        z @ nn_params["w1"] + nn_params["b1"], hidden_activation
    )
    return h1 @ nn_params["w2"] + nn_params["b2"]


@partial(jax.jit, static_argnums=(4,))
def boundary_loss_latent_nn(z, nn_params, m_boundary, u_obs, hidden_activation: str = "relu"):
    nbnd = u_obs.shape[1]
    u_hat_flat = predict_boundary_u_latent_nn_flat(z, nn_params, hidden_activation)
    u_hat = u_hat_flat.reshape((-1, nbnd))
    return boundary_misfit_from_u_bnd(u_hat, m_boundary, u_obs)


def load_latent_boundary_nn(path: Path, dtype, *, nz_vae: int) -> tuple[dict, int, int, int, str]:
    """Load MLP from train_network_boundary_grf_cracks.py (or legacy ellipse latent NN)."""
    net = np.load(path, allow_pickle=False)
    model_type = str(net["model_type"]) if "model_type" in net.files else ""
    if model_type and model_type not in ("grf_crack_latent_nn_mlp", "latent_nn_mlp"):
        print(f"Warning: unexpected boundary NN model_type={model_type!r}")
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
        raise ValueError(f"Network input dim {nn_params['w1'].shape[0]} != Nz={nz}.")
    if nz != int(nz_vae):
        raise ValueError(
            f"Latent NN Nz={nz} does not match VAE latent_dim={nz_vae}. "
            "Train the surrogate on the same VAE checkpoint used here."
        )
    print(f"Boundary NN hidden_activation={hidden_activation!r}")
    return nn_params, nz, l_count, nbnd, hidden_activation


def soft_scale_above_threshold(x, threshold=0.8, scale=10.0, sharpness=50.0):
    """Smoothly scale values above threshold by `scale`, keep values below unchanged."""
    blend = jax.nn.sigmoid(sharpness * (x - threshold))
    return x * (1.0 - blend) + (x * scale) * blend


def pixel_jump_l1(a_vec, p, eps):
    """Smoothed TV-style jump seminorm (Charbonnier) on a PxP pixel grid."""
    a_img = a_vec.reshape((p, p))
    h = 2.0 / p
    dx = a_img[:, 1:] - a_img[:, :-1]
    dy = a_img[1:, :] - a_img[:-1, :]
    return h * (jnp.sum(jnp.sqrt(dx * dx + eps * eps) - eps)
                + jnp.sum(jnp.sqrt(dy * dy + eps * eps) - eps))


def pixel_jump_l2(a_vec, p):
    """L2 jump penalty on a PxP pixel grid."""
    a_img = a_vec.reshape((p, p))
    h = 2.0 / p
    dx = a_img[:, 1:] - a_img[:, :-1]
    dy = a_img[1:, :] - a_img[:-1, :]
    return h * (jnp.sum(dx * dx) + jnp.sum(dy * dy))


def project_jax(x, mode):
    if mode == "clip01":
        return jnp.clip(x, 0.0, 1.0)
    if mode == "nonnegative":
        return jnp.maximum(x, 0.0)
    return x


def mean_l2_image_loss(x_hat, x_true):
    diff = jnp.asarray(x_hat) - jnp.asarray(x_true)
    return jnp.mean(diff * diff)


def mean_l2_image_loss_masked(x_hat, x_true, mask):
    """Mean squared error on pixels where ``mask > 0`` (e.g. true crack support)."""
    diff = jnp.asarray(x_hat).reshape(-1) - jnp.asarray(x_true).reshape(-1)
    m = (jnp.asarray(mask).reshape(-1) > 0).astype(diff.dtype)
    n = jnp.maximum(jnp.sum(m), 1.0)
    return jnp.sum((diff * diff) * m) / n


def maybe_init_plot(enabled, a_true_np, pred0_np, p):
    if not enabled:
        return None
    plt.ion()
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), constrained_layout=True)

    a_true_2d = np.asarray(a_true_np, dtype=np.float32).reshape(p, p)
    pred0_2d = np.asarray(pred0_np, dtype=np.float32).reshape(p, p)
    diff0_2d = np.abs(a_true_2d - pred0_2d)

    vmin0 = float(min(np.min(a_true_2d), np.min(pred0_2d)))
    vmax0 = float(max(np.max(a_true_2d), np.max(pred0_2d)))
    if vmax0 <= vmin0:
        vmax0 = vmin0 + 1e-6
    true_im = axes[0].imshow(a_true_2d, cmap="viridis", vmin=vmin0, vmax=vmax0)
    axes[0].set_title("Target (raw)")
    axes[0].axis("off")
    pred_im = axes[1].imshow(pred0_2d, cmap="viridis", vmin=vmin0, vmax=vmax0)
    axes[1].set_title("Predicted (raw)")
    axes[1].axis("off")
    dmax0 = float(np.max(diff0_2d))
    if dmax0 <= 0.0:
        dmax0 = 1e-6
    diff_im = axes[2].imshow(diff0_2d, cmap="magma", vmin=0.0, vmax=dmax0)
    axes[2].set_title("|Target − Predicted| (raw)")
    axes[2].axis("off")
    fig.colorbar(pred_im, ax=axes[:2].ravel().tolist(), shrink=0.85, label="Conductivity (raw)")
    fig.colorbar(diff_im, ax=[axes[2]], shrink=0.85, label="|difference|")

    fig.canvas.draw()
    fig.canvas.flush_events()
    return {"fig": fig, "true_im": true_im, "pred_im": pred_im, "diff_im": diff_im}


def maybe_update_plot(plot_state, a_true_np, decoded_np, p, it,
                      loss_val=None, img_l2_val=None):
    if plot_state is None:
        return
    fig = plot_state["fig"]
    true_im = plot_state["true_im"]
    pred_im = plot_state["pred_im"]
    diff_im = plot_state["diff_im"]

    a_true_2d = np.asarray(a_true_np, dtype=np.float32).reshape(p, p)
    pred_2d = np.asarray(decoded_np, dtype=np.float32).reshape(p, p)
    diff_2d = np.abs(a_true_2d - pred_2d)

    vmin = float(min(np.min(a_true_2d), np.min(pred_2d)))
    vmax = float(max(np.max(a_true_2d), np.max(pred_2d)))
    if vmax <= vmin:
        vmax = vmin + 1e-6
    true_im.set_clim(vmin=vmin, vmax=vmax)
    pred_im.set_data(pred_2d)
    pred_im.set_clim(vmin=vmin, vmax=vmax)
    dmax = float(np.max(diff_2d))
    if dmax <= 0.0:
        dmax = 1e-6
    diff_im.set_data(diff_2d)
    diff_im.set_clim(vmin=0.0, vmax=dmax)
    diff_im.axes.set_title(f"|Target − Predicted| (raw, iter={it})")
    if loss_val is not None and img_l2_val is not None:
        pred_im.axes.set_title(
            f"Predicted (raw, iter={it})\nloss={loss_val:.3e}, img_l2={img_l2_val:.3e}"
        )
    else:
        pred_im.axes.set_title(f"Predicted (raw, iter={it})")

    fig.canvas.draw()
    fig.canvas.flush_events()
    plt.pause(0.001)


def maybe_init_plot_multi(
    enabled,
    a_true_np,
    pred0_batch: np.ndarray,
    p: int,
    *,
    restart_labels: list[str] | None = None,
):
    """One row per restart: target | predicted | |target - predicted| (raw)."""
    if not enabled:
        return None
    pred0_batch = np.asarray(pred0_batch, dtype=np.float32)
    n_restart = int(pred0_batch.shape[0])
    if pred0_batch.shape != (n_restart, p * p):
        pred0_batch = pred0_batch.reshape(n_restart, p * p)
    a_true_2d = np.asarray(a_true_np, dtype=np.float32).reshape(p, p)

    plt.ion()
    fig, axes = plt.subplots(n_restart, 3, figsize=(14, 3.2 * n_restart), constrained_layout=True)
    if n_restart == 1:
        axes = axes[None, :]

    vmin0 = float(np.min(a_true_2d))
    vmax0 = float(np.max(a_true_2d))
    pred_vmax = float(np.max(pred0_batch))
    vmax_shared = max(vmax0, pred_vmax)
    if vmax_shared <= vmin0:
        vmax_shared = vmin0 + 1e-6

    true_ims: list = []
    pred_ims: list = []
    diff_ims: list = []
    for r in range(n_restart):
        pred_r = pred0_batch[r].reshape(p, p)
        diff_r = np.abs(a_true_2d - pred_r)
        label = restart_labels[r] if restart_labels else f"init {r}"
        true_im = axes[r, 0].imshow(
            a_true_2d, cmap="viridis", vmin=vmin0, vmax=vmax_shared
        )
        axes[r, 0].set_title(f"Target (raw)" if r == 0 else "")
        axes[r, 0].set_ylabel(label, rotation=0, labelpad=32, va="center")
        axes[r, 0].axis("off")
        pred_im = axes[r, 1].imshow(pred_r, cmap="viridis", vmin=vmin0, vmax=vmax_shared)
        axes[r, 1].set_title("Predicted (raw)" if r == 0 else "")
        axes[r, 1].axis("off")
        dmax = float(np.max(diff_r))
        if dmax <= 0.0:
            dmax = 1e-6
        diff_im = axes[r, 2].imshow(diff_r, cmap="magma", vmin=0.0, vmax=dmax)
        axes[r, 2].set_title("|Target − Predicted|" if r == 0 else "")
        axes[r, 2].axis("off")
        true_ims.append(true_im)
        pred_ims.append(pred_im)
        diff_ims.append(diff_im)

    fig.colorbar(pred_ims[0], ax=axes[:, :2].ravel().tolist(), shrink=0.6, label="Conductivity (raw)")
    fig.colorbar(diff_ims[0], ax=axes[:, 2].ravel().tolist(), shrink=0.6, label="|difference|")
    fig.canvas.draw()
    fig.canvas.flush_events()
    return {
        "fig": fig,
        "axes": axes,
        "true_ims": true_ims,
        "pred_ims": pred_ims,
        "diff_ims": diff_ims,
        "vmin_shared": vmin0,
        "vmax_shared": vmax_shared,
    }


def maybe_update_plot_multi(
    plot_state,
    a_true_np,
    pred_batch: np.ndarray,
    p: int,
    it: int,
    *,
    loss_vals: np.ndarray | None = None,
    img_l2_vals: np.ndarray | None = None,
    restart_labels: list[str] | None = None,
):
    if plot_state is None:
        return
    pred_batch = np.asarray(pred_batch, dtype=np.float32)
    n_restart = int(pred_batch.shape[0])
    if pred_batch.ndim == 1:
        pred_batch = pred_batch.reshape(1, -1)
    if pred_batch.shape[0] != n_restart:
        pred_batch = pred_batch.reshape(n_restart, p * p)

    a_true_2d = np.asarray(a_true_np, dtype=np.float32).reshape(p, p)
    vmin = plot_state["vmin_shared"]
    vmax = plot_state["vmax_shared"]

    for r in range(n_restart):
        pred_r = pred_batch[r].reshape(p, p)
        diff_r = np.abs(a_true_2d - pred_r)
        plot_state["true_ims"][r].set_clim(vmin=vmin, vmax=vmax)
        plot_state["pred_ims"][r].set_data(pred_r)
        plot_state["pred_ims"][r].set_clim(vmin=vmin, vmax=vmax)
        dmax = float(np.max(diff_r))
        if dmax <= 0.0:
            dmax = 1e-6
        plot_state["diff_ims"][r].set_data(diff_r)
        plot_state["diff_ims"][r].set_clim(vmin=0.0, vmax=dmax)
        label = restart_labels[r] if restart_labels else f"init {r}"
        if loss_vals is not None and img_l2_vals is not None:
            plot_state["pred_ims"][r].axes.set_title(
                f"{label} | iter={it} | loss={float(loss_vals[r]):.3e} | img_l2={float(img_l2_vals[r]):.3e}"
            )
        else:
            plot_state["pred_ims"][r].axes.set_title(f"{label} | iter={it}")

    plot_state["fig"].canvas.draw()
    plot_state["fig"].canvas.flush_events()
    plt.pause(0.001)


def _gd_armijo_step_single(
    x,
    g,
    loss_fn,
    *,
    loss_prev: float,
    step_rule: str,
    eta: float,
    ls_alpha0: float,
    ls_rho: float,
    ls_c1: float,
    ls_max_steps: int,
    ls_alpha_min: float,
    use_pgd: bool,
    pixel_projection: str,
    project_jax_fn,
):
    g_sq = float(jnp.vdot(g, g))
    if step_rule == "fixed":
        step_k = float(eta)
        x_next = x - step_k * g
        if use_pgd:
            x_next = project_jax_fn(x_next, pixel_projection)
        loss_k = loss_fn(x_next)
        return x_next, float(loss_k), step_k

    alpha = ls_alpha0
    rhs_coeff = ls_c1 * g_sq
    x_next = x
    loss_k = loss_prev
    accepted = False
    for _ in range(ls_max_steps):
        x_trial = x - alpha * g
        if use_pgd:
            x_trial = project_jax_fn(x_trial, pixel_projection)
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
        x_next = x - step_k * g
        if use_pgd:
            x_next = project_jax_fn(x_next, pixel_projection)
        loss_k = loss_fn(x_next)
    return x_next, float(loss_k), float(step_k)


WARMSTART_VERSION = 1


def _npz_scalar_str(zf, key: str, default: str = "") -> str:
    if key not in zf.files:
        return default
    val = np.asarray(zf[key]).reshape(())
    if isinstance(val, bytes):
        return val.decode("utf-8", errors="replace")
    return str(val)


def load_warmstart_resume(
    path: Path,
    *,
    p_expected: int,
    opt_space_expected: str,
    nz_expected: int | None = None,
) -> np.lib.npyio.NpzFile:
    """Load a warm-start file written by this script (see ``save_warmstart_resume``)."""
    if not path.is_file():
        raise FileNotFoundError(f"Resume file not found: {path.resolve()}")
    zf = np.load(path, allow_pickle=False)
    p_file = int(np.asarray(zf["p"]).reshape(()))
    if p_file != int(p_expected):
        raise ValueError(
            f"Resume grid p={p_file} does not match run p={p_expected} ({path.resolve()})."
        )
    opt_file = _npz_scalar_str(zf, "opt_space", "latent")
    if opt_file != str(opt_space_expected):
        print(
            f"Warning: resume opt_space={opt_file!r} differs from current "
            f"{opt_space_expected!r}; using fields appropriate for the current mode."
        )
    if nz_expected is not None and "z_latent" in zf.files:
        nz_file = int(np.asarray(zf["latent_dim"]).reshape(())) if "latent_dim" in zf.files else int(
            np.asarray(zf["z_latent"]).reshape(-1).shape[0]
        )
        if nz_file != int(nz_expected):
            raise ValueError(
                f"Resume latent_dim={nz_file} does not match VAE latent_dim={nz_expected}."
            )
    return zf


def _resume_z_vector(zf: np.lib.npyio.NpzFile) -> np.ndarray:
    for key in ("z_latent", "z_final", "z", "x_final"):
        if key not in zf.files:
            continue
        z = np.asarray(zf[key], dtype=np.float64).reshape(-1)
        opt_file = _npz_scalar_str(zf, "opt_space", "latent")
        if key == "x_final" and opt_file == "pixel":
            continue
        return z
    raise KeyError(
        "Resume file has no latent vector (expected z_latent, z_final, z, or x_final for latent runs)."
    )


def _resume_conductivity_raw(zf: np.lib.npyio.NpzFile, p: int) -> np.ndarray:
    for key in ("conductivity_raw", "a_phys_raw", "pred_img_final"):
        if key not in zf.files:
            continue
        a = np.asarray(zf[key], dtype=np.float64).reshape(p, p)
        return a.reshape(-1)
    opt_file = _npz_scalar_str(zf, "opt_space", "latent")
    if opt_file == "pixel" and "x_final" in zf.files:
        return np.asarray(zf["x_final"], dtype=np.float64).reshape(-1)
    raise KeyError(
        "Resume file has no conductivity (expected conductivity_raw, a_phys_raw, "
        "pred_img_final, or x_final for pixel runs)."
    )


def encode_z_from_physical(
    a_phys_raw: np.ndarray,
    model_obj,
    data_min: float,
    data_max: float,
    model_param_dtype,
) -> np.ndarray:
    inv_scale = max(float(data_max) - float(data_min), 1e-8)
    a_norm = ((np.asarray(a_phys_raw, dtype=np.float32).reshape(-1) - data_min) / inv_scale)[
        None, :
    ]
    z = model_obj.encode(jnp.asarray(a_norm, dtype=model_param_dtype))[0]
    return np.asarray(z, dtype=np.float32).reshape(-1)


def save_warmstart_resume(
    path: Path,
    *,
    x_opt: np.ndarray,
    z_latent: np.ndarray,
    conductivity_raw: np.ndarray,
    conductivity_fem: np.ndarray | None,
    p: int,
    nz: int,
    opt_space: str,
    n_iter_completed: int,
    n_iter_requested: int,
    loss_final: float,
    interrupted: bool,
    vae_model_path: Path,
    target_seed: int,
    init_seed: int,
    loss_objective: str,
    optimizer: str,
    use_post_scale: bool,
    post_scale_threshold: float,
    post_scale_factor: float,
    post_scale_sharpness: float,
    use_double_precision: bool,
) -> None:
    """Small checkpoint for restarting optimization on the next run."""
    a_raw = np.asarray(conductivity_raw, dtype=np.float32).reshape(p, p)
    payload = {
        "warmstart_version": np.int32(WARMSTART_VERSION),
        "p": np.int64(p),
        "latent_dim": np.int64(nz),
        "opt_space": np.asarray(opt_space),
        "x_final": np.asarray(x_opt, dtype=np.float32).reshape(-1),
        "z_latent": np.asarray(z_latent, dtype=np.float32).reshape(-1),
        "conductivity_raw": a_raw,
        "pred_img_final": a_raw,
        "n_iter_completed": np.int64(n_iter_completed),
        "n_iter_requested": np.int64(n_iter_requested),
        "interrupted": np.asarray(bool(interrupted)),
        "loss_final": np.float32(loss_final),
        "vae_model_path": np.asarray(str(vae_model_path)),
        "target_seed": np.int64(target_seed),
        "init_seed": np.int64(init_seed),
        "loss_objective": np.asarray(loss_objective),
        "optimizer": np.asarray(optimizer),
        "use_post_scale": np.asarray(bool(use_post_scale)),
        "post_scale_threshold": np.float32(post_scale_threshold),
        "post_scale_factor": np.float32(post_scale_factor),
        "post_scale_sharpness": np.float32(post_scale_sharpness),
        "use_double_precision": np.asarray(bool(use_double_precision)),
    }
    if conductivity_fem is not None:
        payload["conductivity_fem"] = np.asarray(conductivity_fem, dtype=np.float32).reshape(p, p)
    np.savez_compressed(path, **payload)


def _resolve_fixed_background(
    args,
    *,
    p: int,
    dtype_np,
    model_cfg: dict,
) -> tuple[np.ndarray | None, str]:
    """Load shared training background when configured; else None."""
    fixed_bg_explicit = (args.fixed_background_npz or "").strip()
    fixed_bg_from_ckpt = ""
    if not fixed_bg_explicit and bool(model_cfg.get("use_fixed_background")):
        fixed_bg_from_ckpt = str(model_cfg.get("fixed_background_path", "")).strip()
    if fixed_bg_from_ckpt and not fixed_bg_explicit:
        print(f"Auto-using fixed_background_path from VAE checkpoint: {fixed_bg_from_ckpt}")
    fixed_bg_path = fixed_bg_explicit or fixed_bg_from_ckpt
    if bool(model_cfg.get("use_fixed_background")) and not fixed_bg_path:
        print(
            "Note: VAE checkpoint reports use_fixed_background, but no npz path is available. "
            "Sampling a new background (same as no fixed file). Set --fixed-background-npz to the "
            "training *_fixed_background.npz to reuse the exact field."
        )
    if not fixed_bg_path:
        return None, ""
    bg_path = Path(fixed_bg_path)
    if not bg_path.is_file():
        from autoencoder.train_autoencoder_grf_cracks import (
            load_training_shared_background,
            dataset_config_from_model_config,
        )
        from types import SimpleNamespace

        dc = dataset_config_from_model_config(model_cfg)
        if bool(dc.get("use_fixed_background", model_cfg.get("use_fixed_background"))):
            gac = dc.get("grf_abs_clip", getattr(args, "grf_abs_clip", None))
            if gac is None or (isinstance(gac, float) and np.isnan(gac)):
                grf_abs_clip = None
            else:
                grf_abs_clip = max(0.0, float(gac))
            fbs = dc.get("fixed_background_seed", model_cfg.get("fixed_background_seed"))
            gen_args = SimpleNamespace(
                p=int(p),
                seed=int(dc.get("dataset_seed", getattr(args, "seed", 0))),
                background_model=str(
                    dc.get("background_model", getattr(args, "background_model", "kl_eig"))
                ),
                corr_len_px=float(dc.get("corr_len_px", getattr(args, "corr_len_px", 2.0))),
                sigma=float(dc.get("sigma", getattr(args, "sigma", 0.1))),
                kl_rank=int(dc.get("kl_rank", getattr(args, "kl_rank", 10))),
                grf_abs_clip=grf_abs_clip,
                base_conductivity=float(
                    dc.get("base_conductivity", getattr(args, "base_conductivity", 0.0))
                ),
                fixed_background_seed=int(fbs) if fbs is not None else None,
                fixed_background=False,
                fixed_background_npz="",
            )
            vae_hint = Path(getattr(args, "vae_model_path", "") or "")
            bg, _path, desc = load_training_shared_background(
                gen_args,
                model_path=vae_hint if str(vae_hint) else Path("."),
                model_cfg=model_cfg,
                dataset_config=dc,
                cli_npz=fixed_bg_explicit,
            )
            print(f"Preview shared background: {desc}")
            return np.asarray(bg, dtype=dtype_np).reshape(p, p), _path
        raise FileNotFoundError(
            f"Fixed background npz not found: {bg_path.resolve()}\n"
            "Pass --fixed-background-npz or train with --fixed-background."
        )
    z_bg = np.load(bg_path, allow_pickle=False)
    bg = np.asarray(z_bg["background"], dtype=dtype_np).reshape(p, p)
    if bg.shape != (p, p):
        raise ValueError(f"Loaded background has shape {bg.shape}, expected ({p}, {p}).")
    if "p" in z_bg.files and int(z_bg["p"]) != p:
        raise ValueError(f"Fixed background file has p={int(z_bg['p'])} but VAE uses p={p}.")
    print(f"Using fixed training background from: {bg_path.resolve()}")
    return bg, str(bg_path.resolve())


def generate_grf_crack_target_field(
    target_seed: int,
    args,
    *,
    p: int,
    dtype_np,
    kl_evals=None,
    kl_evecs=None,
    fixed_bg: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """One target conductivity field (physical units) and crack mask, same as optimization targets."""
    rng_target = np.random.default_rng(int(target_seed))
    abs_clip = None if args.grf_abs_clip is None else max(0.0, float(args.grf_abs_clip))
    offset = float(args.base_conductivity) + (0.0 if abs_clip is None else abs_clip)
    background_model = str(args.background_model)

    if fixed_bg is not None:
        bg = fixed_bg
    elif background_model == "kl_grf":
        bg = generate_kl_grf_sample(
            p=p,
            corr_len_px=float(args.corr_len_px),
            sigma=float(args.sigma),
            kl_rank=int(args.kl_rank),
            abs_clip=abs_clip,
            rng=rng_target,
            conductivity_offset=offset,
        )
    elif background_model == "kl_eig":
        bg = generate_kl_eig_grf_sample(
            p=p,
            sigma=float(args.sigma),
            abs_clip=abs_clip,
            rng=rng_target,
            kl_evals=kl_evals,
            kl_evecs=kl_evecs,
            conductivity_offset=offset,
        )
    else:
        bg = generate_grf_sample(
            p=p,
            corr_len_px=float(args.corr_len_px),
            sigma=float(args.sigma),
            abs_clip=abs_clip,
            rng=rng_target,
            conductivity_offset=offset,
        )

    crack_model = str(args.crack_model)
    if crack_model == "realistic":
        crack = generate_crack_mask_realistic(
            p=p,
            n_cracks=int(args.n_cracks),
            crack_width_px=float(args.crack_width_px),
            segment_len_px=float(args.crack_segment_len_px),
            n_steps_range=(int(args.crack_steps_min), int(args.crack_steps_max)),
            rng=rng_target,
            branch_prob=float(args.crack_branch_prob),
        )
    elif crack_model == "segments":
        crack = generate_crack_mask_segments(
            p=p,
            n_cracks=int(args.n_cracks),
            crack_width_px=float(args.crack_width_px),
            n_vertices_range=(int(args.crack_n_vertices_min), int(args.crack_n_vertices_max)),
            rng=rng_target,
            segment_len_range=(float(args.crack_seg_len_min), float(args.crack_seg_len_max)),
        )
    elif crack_model == "polyline_variable":
        crack = generate_crack_mask_polyline_variable(
            p=p,
            n_cracks=int(args.n_cracks),
            crack_width_px=float(args.crack_width_px),
            segment_len_range=(float(args.crack_seg_len_min), float(args.crack_seg_len_max)),
            n_steps_range=(int(args.crack_steps_min), int(args.crack_steps_max)),
            rng=rng_target,
            angle_std=float(args.crack_polyline_angle_std),
        )
    else:
        crack = generate_crack_mask(
            p=p,
            n_cracks=int(args.n_cracks),
            crack_width_px=float(args.crack_width_px),
            segment_len_px=float(args.crack_segment_len_px),
            n_steps_range=(int(args.crack_steps_min), int(args.crack_steps_max)),
            rng=rng_target,
            angle_std=float(args.crack_polyline_angle_std),
        )

    field = combine_background_and_cracks(
        background=bg,
        crack_mask=crack,
        crack_strength=float(args.crack_strength),
        crack_mode=str(args.crack_mode),
    ).astype(dtype_np).reshape(p, p)
    return field, np.asarray(crack, dtype=dtype_np).reshape(p, p)


def run_target_seed_preview(args) -> None:
    """Show a labeled grid of candidate targets; no FEM / optimization."""
    if plt is None:
        raise RuntimeError("--preview-targets requires matplotlib.")

    vae_model_path = Path(args.vae_model_path)
    if not vae_model_path.exists():
        raise FileNotFoundError(f"Missing required file: {vae_model_path}")

    use_double_precision = bool(args.use_double_precision)
    dtype_np = np.float64 if use_double_precision else np.float32

    ckpt = load_checkpoint(vae_model_path)
    model_cfg = dict(ckpt.get("model_config", {}))
    p = int(ckpt["model_obj"].p)
    maybe_sync_target_dataset_from_vae(args, model_cfg)

    background_model = str(args.background_model)
    print(f"Target preview: background={background_model}, crack={args.crack_model}")

    kl_evals = None
    kl_evecs = None
    if background_model == "kl_eig":
        print(f"Building KL covariance eigendecomposition (p={p}, kl_rank={int(args.kl_rank)})...")
        kl_evals, kl_evecs = build_covariance_kl_basis(
            p=p,
            corr_len_px=float(args.corr_len_px),
            kl_rank=int(args.kl_rank),
        )

    fixed_bg, _fixed_bg_path = _resolve_fixed_background(
        args, p=p, dtype_np=dtype_np, model_cfg=model_cfg
    )

    n_preview = max(1, int(args.preview_count))
    grid_cols = max(1, int(args.preview_grid_cols))
    seed_start = int(args.seed) if args.target_seed is None else int(args.target_seed)
    target_seeds = [seed_start + i for i in range(n_preview)]

    images: list[np.ndarray] = []
    for ts in target_seeds:
        field, _crack = generate_grf_crack_target_field(
            ts,
            args,
            p=p,
            dtype_np=dtype_np,
            kl_evals=kl_evals,
            kl_evecs=kl_evecs,
            fixed_bg=fixed_bg,
        )
        images.append(field)

    grid_rows = int(np.ceil(n_preview / grid_cols))
    fig, axes = plt.subplots(
        grid_rows,
        grid_cols,
        figsize=(2.2 * grid_cols, 2.2 * grid_rows),
        constrained_layout=True,
    )
    axes = np.atleast_1d(axes).reshape(grid_rows, grid_cols)
    vmin = float(min(float(np.min(img)) for img in images))
    vmax = float(max(float(np.max(img)) for img in images))
    if vmax <= vmin:
        vmax = vmin + 1e-6

    for idx in range(grid_rows * grid_cols):
        ax = axes[idx // grid_cols, idx % grid_cols]
        if idx < n_preview:
            ax.imshow(images[idx], cmap="viridis", vmin=vmin, vmax=vmax)
            ax.set_title(f"target-seed={target_seeds[idx]}", fontsize=9)
        ax.axis("off")

    fig.suptitle(
        f"GRF+crack target preview ({n_preview} seeds from {seed_start})",
        fontsize=12,
    )
    print(
        "Preview seeds shown. Re-run without --preview-targets and pass "
        f"--target-seed <seed> to optimize a chosen target."
    )
    plt.show()


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Inverse reconstruction for GRF+crack VAE targets: FEM boundary misfit and/or image losses, "
            "optimizing in latent z or pixel x. Use --surrogate-type nn for a trained z->U boundary MLP "
            "(train_network_boundary_grf_cracks.py). Optimizers: gd, newton, lbfgs."
        )
    )
    parser.add_argument("--use-double-precision", action="store_true")
    parser.add_argument("--seed", type=int, default=325345)
    parser.add_argument("--target-seed", type=int, default=528071)
    parser.add_argument("--init-seed", type=int, default=1505)
    parser.add_argument("--n-iter", type=int, default=2000)
    parser.add_argument("--eta", type=float, default=5e-2) ###OBSS
    


    parser.add_argument("--optimizer", type=str, choices=["gd", "newton", "lbfgs"], default="newton", help=( "gd: gradient descent with --step-rule (fixed or Armijo). "
            "newton: Newton–CG + Armijo (pixel box projection: f(proj(x)) + projected line search)."
            "lbfgs: jaxopt LBFGS (pixel box projection: f(proj(x)) + projected iterates)."),)
    parser.add_argument("--latent-network-path", type=str,
    default="Network_boundary_grf_crack_latent_ep2000_best.npz",)
    parser.add_argument("--surrogate-type", type=str,
        choices=["nn", "fem"],
        default="fem",)
    parser.add_argument("--opt-space", type=str, choices=["latent", "pixel"], default="latent",)
    parser.add_argument("--z-init", type=str,
        choices=["random", "encode", "encode_true"],
        default="random",
        help=("'random': sample z0 from N(0, z-init-std). 'encode': generate a new random image and encode it. ""'encode_true': encode the actual target conductivity field as z0. "
            "With --opt-space pixel and default --pixel-init decode_z, z0 is decoded to the initial pixel field."),)
    parser.add_argument("--z-init-std", type=float, default=1.0)
    parser.add_argument(
        "--n-init-guesses",
        type=int,
        default=1,
        help=(
            "NN surrogate only: number of parallel latent initializations (max 5). "
            "Each runs the same optimization; outputs and interrupt-save use the "
            "lowest final surrogate loss."
        ),
    )

    parser.add_argument(
        "--lbfgs-history-size",
        type=int,
        default=20,
        help="LBFGS memory (jaxopt history_size); only for --optimizer lbfgs.",
    )
    parser.add_argument(
        "--lbfgs-tol",
        type=float,
        default=1e-6,
        help="Stop when jaxopt LBFGS state.error (grad norm metric) falls below this.",
    )
    parser.add_argument(
        "--lbfgs-linesearch",
        type=str,
        choices=["backtracking", "zoom", "hager-zhang"],
        default="zoom",
        help="Line search for jaxopt.LBFGS.",
    )
    parser.add_argument(
        "--lbfgs-maxls",
        type=int,
        default=20,
        help="Max line-search inner steps per LBFGS update (jaxopt maxls).",
    )
    parser.add_argument("--step-rule", type=str, choices=["fixed", "armijo"], default="armijo")
    parser.add_argument(
        "--ls-alpha0",
        type=float,
        default=2e-1,
        help="Initial Armijo step (Newton / gd+armijo). Newton often works better with 1.0.",
    )
    parser.add_argument("--ls-rho", type=float, default=0.5)
    parser.add_argument("--ls-c1", type=float, default=1e-4)
    parser.add_argument("--ls-max-steps", type=int, default=20)
    parser.add_argument("--ls-alpha-min", type=float, default=1e-12)
    parser.add_argument(
        "--cg-tol",
        type=float,
        default=1e-6,
        help="Relative tolerance for CG solve of H p = -g (--optimizer newton).",
    )
    parser.add_argument("--cg-atol", type=float, default=0.0)
    parser.add_argument(
        "--cg-maxiter",
        type=int,
        default=50,
        help="Max CG iterations for Newton step (None uses JAX default).",
    )
    parser.add_argument(
        "--hessian-damping",
        type=float,
        default=0.0,
        help="Levenberg-style damping: solve (H + mu I) p = -g with mu >= 0 (--optimizer newton).",
    )
    parser.add_argument("--n-log", type=int, default=10)
    parser.add_argument("--n-plot", type=int, default=10)
    parser.add_argument("--plot", action="store_true")
    parser.add_argument(
        "--preview-targets",
        action="store_true",
        help=(
            "Skip optimization. Show a grid of candidate target images (default 5x5) "
            "with target-seed titles; pick a seed and re-run without this flag."
        ),
    )
    parser.add_argument(
        "--preview-count",
        type=int,
        default=25,
        help="Number of targets in --preview-targets grid (default 25).",
    )
    parser.add_argument(
        "--preview-grid-cols",
        type=int,
        default=5,
        help="Columns in --preview-targets grid (default 5).",
    )

    parser.add_argument("--matrices-path", type=str, default="Matrices.npz")
    parser.add_argument(
        "--loss-objective",
        type=str,
        choices=["fem", "image_bce", "image_l2"],
        default="fem",
        help=(
            "fem: boundary FEM misfit. image_bce: BCE on min-max normalized post-scaled fields (no FEM). "
            "image_l2: mean squared error on post-scaled conductivities vs target (no FEM)."
        ),
    )
    parser.add_argument("--vae-model-path", type=str, required=True)
    parser.add_argument("--z-init-encode-seed", type=int, default=None, help="Separate seed for the image generated for encode init (defaults to init-seed).")
    parser.add_argument("--pixel-projection", type=str, choices=["clip01", "none", "nonnegative"], default="clip01", help="Projection for pixel-space optimization: clip01, nonnegative, or none.")
    parser.add_argument(
        "--pixel-init",
        type=str,
        choices=["uniform", "decode_z", "encode"],
        default="uniform",
        help=(
            "Initial pixel field x0. 'decode_z': decode z0 from --z-init (VAE). "
            "'uniform': constant base_conductivity. 'encode': random GRF+crack field (bypasses z0)."
        ),
    )
    parser.add_argument("--pixel-jump-reg-weight", type=float, default=0.10, help="Weight for pixel-jump regularization in pixel mode.")
    parser.add_argument("--pixel-jump-reg-type", type=str, choices=["l1", "l2"], default="l1")
    parser.add_argument("--pixel-jump-reg-eps", type=float, default=1e-6)

    parser.add_argument(
        "--background-model",
        type=str,
        choices=["none", "fft_grf", "kl_grf", "kl_eig"],
        default="kl_eig",
        help="Overridden by VAE dataset_config when syncing (see --no-sync-target-from-vae).",
    )
    parser.add_argument(
        "--no-sync-target-from-vae",
        action="store_true",
        help=(
            "Do not copy GRF/crack dataset flags from the VAE checkpoint model_config['dataset_config']. "
            "By default, target generation matches the VAE training distribution."
        ),
    )
    parser.add_argument(
        "--fixed-background-npz",
        type=str,
        default="grf_crack_vae_fixed_background.npz",
        help=(
            "Path to *_fixed_background.npz from training. If empty, uses fixed_background_path from the "
            "VAE checkpoint when syncing. Set explicitly to override the checkpoint path."
        ),
    )##Changed
    parser.add_argument("--kl-rank", type=int, default=10)
    parser.add_argument("--corr-len-px", type=float, default=2.0)
    parser.add_argument("--sigma", type=float, default=0.1)
    parser.add_argument("--grf-abs-clip", type=float, default=0.1)
    parser.add_argument("--base-conductivity", type=float, default=0.0)
    parser.add_argument("--crack-strength", type=float, default=1.0)
    parser.add_argument(
        "--crack-mode",
        type=str,
        choices=["subtractive", "replace_low", "replace_high"],
        default="replace_high",
    )
    parser.add_argument(
        "--crack-model",
        type=str,
        choices=["polyline", "polyline_variable", "realistic", "segments"],
        default="polyline",
    )
    parser.add_argument("--n-cracks", type=int, default=1)
    parser.add_argument("--crack-width-px", type=float, default=3.0)
    parser.add_argument("--crack-segment-len-px", type=float, default=30)
    parser.add_argument("--crack-steps-min", type=int, default=10)
    parser.add_argument("--crack-steps-max", type=int, default=30)
    parser.add_argument("--crack-n-vertices-min", type=int, default=3)
    parser.add_argument("--crack-n-vertices-max", type=int, default=6)
    parser.add_argument("--crack-seg-len-min", type=float, default=8.0)
    parser.add_argument("--crack-seg-len-max", type=float, default=25.0)
    parser.add_argument("--crack-branch-prob", type=float, default=0.06)
    parser.add_argument(
        "--crack-polyline-angle-std",
        type=float,
        default=0.25,
        help="Polyline per-step heading noise (0 = straight). Synced from VAE dataset_config by default.",
    )

    parser.add_argument(
        "--post-scale",
        action="store_true",
        help=(
            "Apply soft scaling to decoder output for optimization and post-scaled FEM targets. "
            "With --loss-objective fem, also logs fem_loss_raw_hist (raw conductivity FEM misfit)."
        ),
    )
    parser.add_argument("--post-scale-threshold", type=float, default=0.9, help="Normalized threshold above which values are scaled up.")
    parser.add_argument("--post-scale-factor", type=float, default=10.0, help="Multiplicative scale for values above the threshold.")
    parser.add_argument("--post-scale-sharpness", type=float, default=50.0, help="Sharpness of the soft threshold transition.")

    parser.add_argument(
        "--out",
        type=str,
        default="",
        help=(
            "NPZ history export. Default: reconstruction_tgt<target_seed>_<surrogate_type>.npz "
            "(see plot_inverse_reconstruction_pipeline.m)."
        ),
    )
    parser.add_argument(
        "--mat-out",
        type=str,
        default="",
        help=(
            "MATLAB history export. Default: reconstruction_tgt<target_seed>_<surrogate_type>.mat "
            "(see plot_inverse_reconstruction_pipeline.m)."
        ),
    )
    parser.add_argument(
        "--resume-npz",
        type=str,
        default="",
        help=(
            "Warm-start from a previous run's resume file (see --resume-out). "
            "Loads z and/or conductivity and skips --z-init / --pixel-init for the matching space."
        ),
    )
    parser.add_argument(
        "--resume-out",
        type=str,
        default="",
        help=(
            "Path for the compact warm-start checkpoint (z + conductivity). "
            "Written on normal completion and on Ctrl+C. Default: <out-stem>_resume.npz."
        ),
    )
    parser.add_argument(
        "--no-save",
        action="store_true",
        help=(
            "Do not write .mat / .npz / resume outputs "
            "(useful for timing runs without overwriting existing reconstructions)."
        ),
    )
    args = parser.parse_args()

    if bool(args.preview_targets):
        run_target_seed_preview(args)
        return

    use_double_precision = bool(args.use_double_precision)
    jax.config.update("jax_enable_x64", use_double_precision)
    dtype = jnp.float64 if use_double_precision else jnp.float32
    dtype_np = np.float64 if use_double_precision else np.float32
    no_save = bool(args.no_save)
    if no_save:
        print("Saving disabled (--no-save): no reconstruction files will be written.")

    resume_in_path = Path(args.resume_npz) if str(args.resume_npz or "").strip() else None
    matrices_path = Path(args.matrices_path)
    vae_model_path = Path(args.vae_model_path)
    latent_network_path = Path(args.latent_network_path)
    loss_objective = str(args.loss_objective)
    surrogate_type = str(args.surrogate_type)
    optimize_in_pixel = str(args.opt_space) == "pixel"
    opt_space_name = "pixel" if optimize_in_pixel else "latent"

    n_init_guesses = max(1, min(5, int(args.n_init_guesses)))
    if surrogate_type == "nn":
        if optimize_in_pixel:
            raise ValueError(
                "--surrogate-type nn requires --opt-space latent (NN maps z -> boundary U)."
            )
        if loss_objective != "fem":
            raise ValueError("--surrogate-type nn requires --loss-objective fem.")
        if n_init_guesses > 1 and str(args.optimizer) != "gd":
            raise ValueError("--n-init-guesses > 1 requires --optimizer gd (NN multi-restart).")
        if not latent_network_path.is_file():
            raise FileNotFoundError(
                f"Latent boundary NN not found: {latent_network_path.resolve()}\n"
                "Train with train_network_boundary_grf_cracks.py first."
            )

    if loss_objective not in ("image_bce", "image_l2") and not matrices_path.exists():
        raise FileNotFoundError(f"Missing required file: {matrices_path}")
    if not vae_model_path.exists():
        raise FileNotFoundError(f"Missing required file: {vae_model_path}")

    if loss_objective in ("image_bce", "image_l2"):
        mat = None
        ckpt = load_checkpoint(vae_model_path)
        model_obj = ckpt["model_obj"]
        model_param_dtype = jax.tree_util.tree_leaves(model_obj.params)[0].dtype
        model_cfg = dict(ckpt.get("model_config", {}))
        nz = int(model_obj.latent_dim)
        p = int(model_obj.p)
        na = p * p
        nodes = boundary_edges = b_mat = m_vec = elements = None
        a_cells = grad_inner = coeff0 = quad_coeff = pixel_idx = None
        has_dense = use_compact = False
        u_obs = m_boundary = boundary_nodes_jax = None
        print(f"Loss objective: {loss_objective} (no FEM). Grid p={p} from VAE checkpoint.")
    else:
        mat = np.load(matrices_path, allow_pickle=False)
        ckpt = load_checkpoint(vae_model_path)
        model_obj = ckpt["model_obj"]
        model_param_dtype = jax.tree_util.tree_leaves(model_obj.params)[0].dtype
        model_cfg = dict(ckpt.get("model_config", {}))
        nz = int(model_obj.latent_dim)

        nodes = jnp.asarray(mat["nodes"], dtype=dtype)
        boundary_edges = jnp.asarray(mat["boundary_edges"], dtype=jnp.int32)
        elements = jnp.asarray(mat["elements"], dtype=jnp.int32)
        b_mat = jnp.asarray(mat["b_mat"], dtype=dtype)
        m_vec = jnp.asarray(mat["m_vec"], dtype=dtype)
        na = int(mat["na"])
        p = int(mat["p"]) if "p" in mat else int(round(np.sqrt(na)))
        if int(model_obj.p) != p:
            raise ValueError(f"VAE grid mismatch: model p={int(model_obj.p)} but matrices p={p}.")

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

    maybe_sync_target_dataset_from_vae(args, model_cfg)

    base_seed = int(args.seed)
    target_seed = base_seed if args.target_seed is None else int(args.target_seed)
    init_seed = (base_seed + 1) if args.init_seed is None else int(args.init_seed)
    out_path = reconstruction_npz_path(target_seed, surrogate_type, args.out)
    mat_out_path = reconstruction_mat_path(target_seed, surrogate_type, args.mat_out)
    resume_out_path = (
        Path(args.resume_out)
        if str(args.resume_out or "").strip()
        else out_path.with_name(f"{out_path.stem}_resume.npz")
    )
    print(f"MATLAB history file: {mat_out_path.resolve()}")
    key_init = jax.random.PRNGKey(init_seed)

    abs_clip = None if args.grf_abs_clip is None else max(0.0, float(args.grf_abs_clip))
    offset = float(args.base_conductivity) + (0.0 if abs_clip is None else abs_clip)
    background_model = str(args.background_model)
    print(f"Target generation: background={background_model}, crack={args.crack_model}")

    kl_evals = None
    kl_evecs = None
    if background_model == "kl_eig":
        print(f"Building KL covariance eigendecomposition (p={p}, kl_rank={int(args.kl_rank)})...")
        kl_evals, kl_evecs = build_covariance_kl_basis(
            p=p,
            corr_len_px=float(args.corr_len_px),
            kl_rank=int(args.kl_rank),
        )

    fixed_bg, fixed_bg_path_used = _resolve_fixed_background(
        args, p=p, dtype_np=dtype_np, model_cfg=model_cfg
    )
    a_true_2d, crack = generate_grf_crack_target_field(
        target_seed,
        args,
        p=p,
        dtype_np=dtype_np,
        kl_evals=kl_evals,
        kl_evecs=kl_evecs,
        fixed_bg=fixed_bg,
    )
    a_true_np = a_true_2d.reshape(-1)
    crack_mask_np = (np.asarray(crack, dtype=np.float32).reshape(-1) > 0.0)
    crack_mask_jax = jnp.asarray(crack_mask_np, dtype=dtype)
    n_crack_pixels = int(np.sum(crack_mask_np))
    a_true = jnp.asarray(a_true_np, dtype=dtype)

    data_min = float(model_cfg.get("data_min", float(np.min(a_true_np))))
    data_max = float(model_cfg.get("data_max", float(np.max(a_true_np))))
    
    inv_scale = max(data_max - data_min, 1e-8)

    use_post_scale = bool(args.post_scale)
    ps_threshold = float(args.post_scale_threshold)
    ps_factor = float(args.post_scale_factor)
    ps_sharpness = float(args.post_scale_sharpness)
    if use_post_scale:
        print(
            f"Post-scaling enabled: threshold={ps_threshold:.3g}, "
            f"factor={ps_factor:.3g}, sharpness={ps_sharpness:.3g}"
        )

    def decode_raw(z):
        """Decode z to physical conductivity WITHOUT post-scaling (for plotting/image loss)."""
        z_model = jnp.asarray(z, dtype=model_param_dtype)[None, :]
        a_norm = jnp.asarray(model_obj.decode(z_model)[0], dtype=dtype)
        return data_min + inv_scale * a_norm

    def decode_to_physical(z):
        """Decode z to conductivity used in FEM (with optional post-scaling)."""
        a_phys = decode_raw(z)
        if use_post_scale:
            a_phys = soft_scale_above_threshold(
                a_phys, threshold=ps_threshold, scale=ps_factor, sharpness=ps_sharpness
            )
        return a_phys

    nn_multi = (
        surrogate_type == "nn"
        and not optimize_in_pixel
        and loss_objective == "fem"
        and n_init_guesses > 1
    )
    if nn_multi and resume_in_path is not None:
        raise ValueError("--n-init-guesses > 1 is incompatible with --resume-npz.")
    if nn_multi and str(args.z_init) == "encode_true":
        raise ValueError(
            "--n-init-guesses > 1 is incompatible with --z-init encode_true "
            "(use random or encode with distinct init seeds)."
        )

    def _make_z0_for_init_seed(subseed: int) -> jnp.ndarray:
        if str(args.z_init) == "random":
            key_r = jax.random.PRNGKey(int(subseed))
            return float(args.z_init_std) * jax.random.normal(key_r, (nz,), dtype=dtype)
        if str(args.z_init) != "encode":
            raise RuntimeError(f"Unexpected z_init mode: {args.z_init}")
        rng_enc = np.random.default_rng(int(subseed))
        if background_model == "kl_grf":
            bg_init = generate_kl_grf_sample(
                p=p, corr_len_px=float(args.corr_len_px), sigma=float(args.sigma),
                kl_rank=int(args.kl_rank), abs_clip=abs_clip, rng=rng_enc,
                conductivity_offset=offset,
            )
        elif background_model == "kl_eig":
            bg_init = generate_kl_eig_grf_sample(
                p=p, sigma=float(args.sigma), abs_clip=abs_clip, rng=rng_enc,
                kl_evals=kl_evals, kl_evecs=kl_evecs, conductivity_offset=offset,
            )
        else:
            bg_init = generate_grf_sample(
                p=p, corr_len_px=float(args.corr_len_px), sigma=float(args.sigma),
                abs_clip=abs_clip, rng=rng_enc, conductivity_offset=offset,
            )
        crack_model_init = str(args.crack_model)
        if crack_model_init == "realistic":
            crack_init = generate_crack_mask_realistic(
                p=p, n_cracks=int(args.n_cracks), crack_width_px=float(args.crack_width_px),
                segment_len_px=float(args.crack_segment_len_px),
                n_steps_range=(int(args.crack_steps_min), int(args.crack_steps_max)),
                rng=rng_enc, branch_prob=float(args.crack_branch_prob),
            )
        elif crack_model_init == "segments":
            crack_init = generate_crack_mask_segments(
                p=p, n_cracks=int(args.n_cracks), crack_width_px=float(args.crack_width_px),
                n_vertices_range=(int(args.crack_n_vertices_min), int(args.crack_n_vertices_max)),
                rng=rng_enc,
                segment_len_range=(float(args.crack_seg_len_min), float(args.crack_seg_len_max)),
            )
        elif crack_model_init == "polyline_variable":
            crack_init = generate_crack_mask_polyline_variable(
                p=p, n_cracks=int(args.n_cracks), crack_width_px=float(args.crack_width_px),
                segment_len_range=(float(args.crack_seg_len_min), float(args.crack_seg_len_max)),
                n_steps_range=(int(args.crack_steps_min), int(args.crack_steps_max)),
                rng=rng_enc,
                angle_std=float(args.crack_polyline_angle_std),
            )
        else:
            crack_init = generate_crack_mask(
                p=p, n_cracks=int(args.n_cracks), crack_width_px=float(args.crack_width_px),
                segment_len_px=float(args.crack_segment_len_px),
                n_steps_range=(int(args.crack_steps_min), int(args.crack_steps_max)),
                rng=rng_enc,
                angle_std=float(args.crack_polyline_angle_std),
            )
        a_init_phys = combine_background_and_cracks(
            background=bg_init, crack_mask=crack_init,
            crack_strength=float(args.crack_strength), crack_mode=str(args.crack_mode),
        ).astype(dtype_np).reshape(-1)
        a_init_norm = jnp.asarray((a_init_phys - data_min) / inv_scale, dtype=model_param_dtype)[
            None, :
        ]
        return jnp.asarray(model_obj.encode(a_init_norm)[0], dtype=dtype)

    init_seeds: list[int] = []
    restart_labels: list[str] = []
    z0_batch: jnp.ndarray | None = None

    resume_zf = None
    resume_conductivity_raw: np.ndarray | None = None
    if resume_in_path is not None:
        resume_zf = load_warmstart_resume(
            resume_in_path,
            p_expected=p,
            opt_space_expected=opt_space_name,
            nz_expected=nz,
        )
        print(f"Warm-start from {resume_in_path.resolve()}")
        ts_resume = int(np.asarray(resume_zf["target_seed"]).reshape(())) if "target_seed" in resume_zf.files else None
        if ts_resume is not None and ts_resume != target_seed:
            print(
                f"Warning: resume target_seed={ts_resume} differs from this run target_seed={target_seed}."
            )

    if resume_zf is not None:
        try:
            z0 = jnp.asarray(_resume_z_vector(resume_zf), dtype=dtype)
            print(f"Resume latent z0: ||z0||={float(jnp.linalg.norm(z0)):.4f}")
        except KeyError:
            resume_conductivity_raw = _resume_conductivity_raw(resume_zf, p)
            z0 = jnp.asarray(
                encode_z_from_physical(
                    resume_conductivity_raw,
                    model_obj,
                    data_min,
                    data_max,
                    model_param_dtype,
                ),
                dtype=dtype,
            )
            print(
                "Resume: encoded z0 from conductivity (no latent vector in file), "
                f"||z0||={float(jnp.linalg.norm(z0)):.4f}"
            )
        else:
            try:
                resume_conductivity_raw = _resume_conductivity_raw(resume_zf, p)
                print(
                    "Resume conductivity_raw loaded "
                    f"(min={float(np.min(resume_conductivity_raw)):.4g}, "
                    f"max={float(np.max(resume_conductivity_raw)):.4g})."
                )
            except KeyError:
                resume_conductivity_raw = None
    elif nn_multi:
        init_seeds = [int(init_seed) + r for r in range(n_init_guesses)]
        restart_labels = [f"init {r} (seed={init_seeds[r]})" for r in range(n_init_guesses)]
        print(
            f"NN multi-restart: {n_init_guesses} initial latents "
            f"(z-init={args.z_init}, seeds={init_seeds})",
            flush=True,
        )
        z0_rows = [_make_z0_for_init_seed(s) for s in init_seeds]
        z0_batch = jnp.stack(z0_rows, axis=0)
        z0 = z0_rows[0]
        for r, zr in enumerate(z0_rows):
            print(f"  restart {r}: ||z0||={float(jnp.linalg.norm(zr)):.4f}", flush=True)
    elif str(args.z_init) == "encode":
        enc_seed = int(args.z_init_encode_seed) if args.z_init_encode_seed is not None else init_seed
        rng_enc = np.random.default_rng(enc_seed)
        print(f"Generating init image to encode (seed={enc_seed})...")
        if background_model == "kl_grf":
            bg_init = generate_kl_grf_sample(
                p=p, corr_len_px=float(args.corr_len_px), sigma=float(args.sigma),
                kl_rank=int(args.kl_rank), abs_clip=abs_clip, rng=rng_enc,
                conductivity_offset=offset,
            )
        elif background_model == "kl_eig":
            bg_init = generate_kl_eig_grf_sample(
                p=p, sigma=float(args.sigma), abs_clip=abs_clip, rng=rng_enc,
                kl_evals=kl_evals, kl_evecs=kl_evecs, conductivity_offset=offset,
            )
        else:
            bg_init = generate_grf_sample(
                p=p, corr_len_px=float(args.corr_len_px), sigma=float(args.sigma),
                abs_clip=abs_clip, rng=rng_enc, conductivity_offset=offset,
            )
        crack_model_init = str(args.crack_model)
        if crack_model_init == "realistic":
            crack_init = generate_crack_mask_realistic(
                p=p, n_cracks=int(args.n_cracks), crack_width_px=float(args.crack_width_px),
                segment_len_px=float(args.crack_segment_len_px),
                n_steps_range=(int(args.crack_steps_min), int(args.crack_steps_max)),
                rng=rng_enc, branch_prob=float(args.crack_branch_prob),
            )
        elif crack_model_init == "segments":
            crack_init = generate_crack_mask_segments(
                p=p, n_cracks=int(args.n_cracks), crack_width_px=float(args.crack_width_px),
                n_vertices_range=(int(args.crack_n_vertices_min), int(args.crack_n_vertices_max)),
                rng=rng_enc,
                segment_len_range=(float(args.crack_seg_len_min), float(args.crack_seg_len_max)),
            )
        elif crack_model_init == "polyline_variable":
            crack_init = generate_crack_mask_polyline_variable(
                p=p, n_cracks=int(args.n_cracks), crack_width_px=float(args.crack_width_px),
                segment_len_range=(float(args.crack_seg_len_min), float(args.crack_seg_len_max)),
                n_steps_range=(int(args.crack_steps_min), int(args.crack_steps_max)),
                rng=rng_enc,
                angle_std=float(args.crack_polyline_angle_std),
            )
        else:
            crack_init = generate_crack_mask(
                p=p, n_cracks=int(args.n_cracks), crack_width_px=float(args.crack_width_px),
                segment_len_px=float(args.crack_segment_len_px),
                n_steps_range=(int(args.crack_steps_min), int(args.crack_steps_max)),
                rng=rng_enc,
                angle_std=float(args.crack_polyline_angle_std),
            )
        a_init_phys = combine_background_and_cracks(
            background=bg_init, crack_mask=crack_init,
            crack_strength=float(args.crack_strength), crack_mode=str(args.crack_mode),
        ).astype(dtype_np).reshape(-1)
        a_init_norm = jnp.asarray((a_init_phys - data_min) / inv_scale, dtype=model_param_dtype)[None, :]
        z0 = jnp.asarray(model_obj.encode(a_init_norm)[0], dtype=dtype)
        print(f"Encoded init image -> ||z0||={float(jnp.linalg.norm(z0)):.4f}")
    elif str(args.z_init) == "encode_true":
        print("Encoding true target field as z0...")
        a_true_norm = jnp.asarray(
            (jnp.asarray(a_true_np, dtype=dtype_np) - data_min) / inv_scale,
            dtype=model_param_dtype,
        )[None, :]
        z0 = jnp.asarray(model_obj.encode(a_true_norm)[0], dtype=dtype)
        print(f"Encoded true target -> ||z0||={float(jnp.linalg.norm(z0)):.4f}")
    else:
        z0 = float(args.z_init_std) * jax.random.normal(key_init, (nz,), dtype=dtype)
    a0 = decode_raw(z0)

    if use_post_scale:
        a_true_fem = soft_scale_above_threshold(
            a_true, threshold=ps_threshold, scale=ps_factor, sharpness=ps_sharpness
        )
    else:
        a_true_fem = a_true

    if loss_objective == "fem":
        if a_cells is not None:
            u_true_all = solve_system_multi_rhs_dense(a_cells, b_mat, m_vec, a_true_fem)
        else:
            u_true_all = solve_system_multi_rhs_compact(
                elements, grad_inner, coeff0, quad_coeff, pixel_idx, b_mat, m_vec, a_true_fem
            )
        boundary_nodes = np.unique(np.asarray(boundary_edges).reshape(-1)).astype(np.int32)
        boundary_nodes_jax = jnp.asarray(boundary_nodes, dtype=jnp.int32)
        u_obs = u_true_all[boundary_nodes_jax, :].T
        m_boundary = build_boundary_mass_matrix(nodes, boundary_edges, boundary_nodes_jax)
    else:
        u_obs = None
        m_boundary = None
        boundary_nodes_jax = None

    u_obs_raw = None
    log_fem_loss_raw = bool(use_post_scale and loss_objective == "fem" and u_obs is not None)
    if log_fem_loss_raw:
        print("Computing raw-target FEM boundary observations (for fem_loss_raw_hist)...")
        if a_cells is not None:
            u_true_raw_all = solve_system_multi_rhs_dense(a_cells, b_mat, m_vec, a_true)
        else:
            u_true_raw_all = solve_system_multi_rhs_compact(
                elements, grad_inner, coeff0, quad_coeff, pixel_idx, b_mat, m_vec, a_true
            )
        u_obs_raw = u_true_raw_all[boundary_nodes_jax, :].T

    nn_params = None
    nn_hidden_activation = "relu"
    if surrogate_type == "nn":
        nn_params, nz_net, l_count_sur, nbnd_sur, nn_hidden_activation = load_latent_boundary_nn(
            latent_network_path, dtype, nz_vae=nz
        )
        if int(u_obs.shape[0]) != l_count_sur or int(u_obs.shape[1]) != nbnd_sur:
            raise ValueError(
                f"NN output shape (L={l_count_sur}, Nbnd={nbnd_sur}) does not match "
                f"observations (L={int(u_obs.shape[0])}, Nbnd={int(u_obs.shape[1])}). "
                "Use the same Matrices.npz / dataset as in boundary-network training."
            )

    log_fem_loss = (
        surrogate_type == "nn"
        and loss_objective == "fem"
        and not optimize_in_pixel
        and u_obs is not None
    )
    fem_loss_fn = None
    fem_loss_batch_fn = None
    if log_fem_loss:

        def fem_boundary_loss_latent(z):
            a_dec = decode_to_physical(z)
            if a_cells is not None:
                u_all = solve_system_multi_rhs_dense(a_cells, b_mat, m_vec, a_dec)
            else:
                u_all = solve_system_multi_rhs_compact(
                    elements,
                    grad_inner,
                    coeff0,
                    quad_coeff,
                    pixel_idx,
                    b_mat,
                    m_vec,
                    a_dec,
                )
            return boundary_loss_from_fem_solution(
                u_all, boundary_nodes_jax, m_boundary, u_obs
            )

        fem_loss_fn = jax.jit(fem_boundary_loss_latent)
        if nn_multi:
            fem_loss_batch_fn = jax.jit(jax.vmap(fem_boundary_loss_latent))

    fem_loss_raw_fn = None
    fem_loss_raw_batch_fn = None
    if log_fem_loss_raw:

        def _fem_boundary_loss_raw_from_conductivity(a_raw):
            a_vec = jnp.asarray(a_raw, dtype=dtype).reshape(-1)
            if a_cells is not None:
                u_all = solve_system_multi_rhs_dense(a_cells, b_mat, m_vec, a_vec)
            else:
                u_all = solve_system_multi_rhs_compact(
                    elements,
                    grad_inner,
                    coeff0,
                    quad_coeff,
                    pixel_idx,
                    b_mat,
                    m_vec,
                    a_vec,
                )
            return boundary_loss_from_fem_solution(
                u_all, boundary_nodes_jax, m_boundary, u_obs_raw
            )

        if optimize_in_pixel:
            fem_loss_raw_fn = jax.jit(_fem_boundary_loss_raw_from_conductivity)
        else:

            def fem_boundary_loss_raw_latent(z):
                return _fem_boundary_loss_raw_from_conductivity(decode_raw(z))

            fem_loss_raw_fn = jax.jit(fem_boundary_loss_raw_latent)
            if nn_multi:
                fem_loss_raw_batch_fn = jax.jit(jax.vmap(fem_boundary_loss_raw_latent))

    t_scaled = jnp.asarray(a_true_fem, dtype=dtype).reshape(-1)
    bce_v_lo = jnp.min(t_scaled)
    bce_v_hi = jnp.max(t_scaled)
    bce_inv_span = jnp.asarray(1.0, dtype=dtype) / jnp.maximum(
        bce_v_hi - bce_v_lo, jnp.asarray(1e-6, dtype=dtype)
    )
    a_true_bce = (t_scaled - bce_v_lo) * bce_inv_span

    pixel_projection = str(args.pixel_projection)
    pixel_jump_reg_weight = float(args.pixel_jump_reg_weight)
    pixel_jump_reg_type = str(args.pixel_jump_reg_type)
    pixel_jump_reg_eps = float(args.pixel_jump_reg_eps)

    def _apply_post_scale(a_vec):
        if use_post_scale:
            return soft_scale_above_threshold(
                a_vec, threshold=ps_threshold, scale=ps_factor, sharpness=ps_sharpness
            )
        return a_vec

    def _pixel_init_random_conductivity_field():
        enc_seed_px = int(args.z_init_encode_seed) if args.z_init_encode_seed is not None else init_seed
        rng_px = np.random.default_rng(enc_seed_px)
        print(f"Generating pixel init image (seed={enc_seed_px})...")
        if background_model == "kl_eig":
            bg_px = generate_kl_eig_grf_sample(
                p=p, sigma=float(args.sigma), abs_clip=abs_clip, rng=rng_px,
                kl_evals=kl_evals, kl_evecs=kl_evecs, conductivity_offset=offset,
            )
        elif background_model == "kl_grf":
            bg_px = generate_kl_grf_sample(
                p=p, corr_len_px=float(args.corr_len_px), sigma=float(args.sigma),
                kl_rank=int(args.kl_rank), abs_clip=abs_clip, rng=rng_px,
                conductivity_offset=offset,
            )
        else:
            bg_px = generate_grf_sample(
                p=p, corr_len_px=float(args.corr_len_px), sigma=float(args.sigma),
                abs_clip=abs_clip, rng=rng_px, conductivity_offset=offset,
            )
        cm_px = str(args.crack_model)
        if cm_px == "realistic":
            cr_px = generate_crack_mask_realistic(
                p=p, n_cracks=int(args.n_cracks), crack_width_px=float(args.crack_width_px),
                segment_len_px=float(args.crack_segment_len_px),
                n_steps_range=(int(args.crack_steps_min), int(args.crack_steps_max)),
                rng=rng_px, branch_prob=float(args.crack_branch_prob),
            )
        elif cm_px == "segments":
            cr_px = generate_crack_mask_segments(
                p=p, n_cracks=int(args.n_cracks), crack_width_px=float(args.crack_width_px),
                n_vertices_range=(int(args.crack_n_vertices_min), int(args.crack_n_vertices_max)),
                rng=rng_px,
                segment_len_range=(float(args.crack_seg_len_min), float(args.crack_seg_len_max)),
            )
        elif cm_px == "polyline_variable":
            cr_px = generate_crack_mask_polyline_variable(
                p=p, n_cracks=int(args.n_cracks), crack_width_px=float(args.crack_width_px),
                segment_len_range=(float(args.crack_seg_len_min), float(args.crack_seg_len_max)),
                n_steps_range=(int(args.crack_steps_min), int(args.crack_steps_max)),
                rng=rng_px,
                angle_std=float(args.crack_polyline_angle_std),
            )
        else:
            cr_px = generate_crack_mask(
                p=p, n_cracks=int(args.n_cracks), crack_width_px=float(args.crack_width_px),
                segment_len_px=float(args.crack_segment_len_px),
                n_steps_range=(int(args.crack_steps_min), int(args.crack_steps_max)),
                rng=rng_px,
                angle_std=float(args.crack_polyline_angle_std),
            )
        a0_px = combine_background_and_cracks(
            background=bg_px, crack_mask=cr_px,
            crack_strength=float(args.crack_strength), crack_mode=str(args.crack_mode),
        ).astype(dtype_np).reshape(-1)
        return jnp.asarray(a0_px, dtype=dtype)

    def _initial_pixel_conductivity():
        if resume_conductivity_raw is not None:
            x0 = jnp.asarray(resume_conductivity_raw, dtype=dtype).reshape(-1)
            if pixel_projection in ("clip01", "nonnegative"):
                x0 = project_jax(x0, pixel_projection)
            print(
                "Resume pixel init from conductivity_raw: "
                f"||x0||={float(jnp.linalg.norm(x0)):.4f}"
            )
            return x0
        pi = str(args.pixel_init)
        if pi == "uniform":
            return jnp.full((na,), float(offset), dtype=dtype)
        if pi == "decode_z":
            x0 = jnp.asarray(decode_raw(z0), dtype=dtype).reshape(-1)
            print(
                "Pixel init decode_z: "
                f"||z0||={float(jnp.linalg.norm(z0)):.4f}, ||decode(z0)||={float(jnp.linalg.norm(x0)):.4f}"
            )
            return x0
        return _pixel_init_random_conductivity_field()

    if loss_objective == "fem":
        if optimize_in_pixel:
            def pixel_loss(a_vec):
                a_fem = _apply_post_scale(a_vec)
                if a_cells is not None:
                    u_all = solve_system_multi_rhs_dense(a_cells, b_mat, m_vec, a_fem)
                else:
                    u_all = solve_system_multi_rhs_compact(
                        elements, grad_inner, coeff0, quad_coeff, pixel_idx, b_mat, m_vec, a_fem
                    )
                data_loss = boundary_loss_from_fem_solution(u_all, boundary_nodes_jax, m_boundary, u_obs)
                if pixel_jump_reg_weight > 0.0:
                    if pixel_jump_reg_type == "l2":
                        reg = pixel_jump_l2(a_vec, p)
                    else:
                        reg = pixel_jump_l1(a_vec, p, pixel_jump_reg_eps)
                    return data_loss + pixel_jump_reg_weight * reg
                return data_loss

            loss_fn = pixel_loss
            grad_fn = jax.grad(pixel_loss)

            x_curr = _initial_pixel_conductivity()
            use_pgd = pixel_projection in ("clip01", "nonnegative")
            print(f"Pixel-space optimization | projection={pixel_projection} | PGD={use_pgd}")
            if pixel_jump_reg_weight > 0.0:
                print(f"  reg_weight={pixel_jump_reg_weight:.3e}, type={pixel_jump_reg_type}")
        else:
            if surrogate_type == "nn":

                def scalar_loss(z):
                    return boundary_loss_latent_nn(
                        z, nn_params, m_boundary, u_obs, nn_hidden_activation
                    )

                loss_fn = jax.jit(scalar_loss)
                grad_fn = jax.jit(jax.grad(scalar_loss))
                x_curr = z0
                use_pgd = False
                print(
                    "Latent-space optimization | surrogate=NN (boundary MLP, no FEM per iter)"
                )
            else:

                def latent_loss(z):
                    a_dec = decode_to_physical(z)
                    if a_cells is not None:
                        u_all = solve_system_multi_rhs_dense(a_cells, b_mat, m_vec, a_dec)
                    else:
                        u_all = solve_system_multi_rhs_compact(
                            elements,
                            grad_inner,
                            coeff0,
                            quad_coeff,
                            pixel_idx,
                            b_mat,
                            m_vec,
                            a_dec,
                        )
                    return boundary_loss_from_fem_solution(
                        u_all, boundary_nodes_jax, m_boundary, u_obs
                    )

                loss_fn = latent_loss
                grad_fn = jax.grad(latent_loss)
                x_curr = z0
                use_pgd = False
                print("Latent-space optimization (full FEM data misfit)")
    elif loss_objective in ("image_bce", "image_l2"):
        if optimize_in_pixel:
            def pixel_image_loss(a_vec):
                pred_s = _apply_post_scale(a_vec)
                if loss_objective == "image_bce":
                    pred_n = (pred_s - bce_v_lo) * bce_inv_span
                    core = binary_cross_entropy(pred_n, a_true_bce)
                else:
                    core = jnp.mean((pred_s - a_true_fem) ** 2)
                if pixel_jump_reg_weight > 0.0:
                    if pixel_jump_reg_type == "l2":
                        reg = pixel_jump_l2(a_vec, p)
                    else:
                        reg = pixel_jump_l1(a_vec, p, pixel_jump_reg_eps)
                    return core + pixel_jump_reg_weight * reg
                return core

            loss_fn = pixel_image_loss
            grad_fn = jax.grad(pixel_image_loss)

            x_curr = _initial_pixel_conductivity()
            use_pgd = pixel_projection in ("clip01", "nonnegative")
            print(
                f"Pixel-space | {loss_objective} on post-scaled field | projection={pixel_projection}"
            )
            if pixel_jump_reg_weight > 0.0:
                print(f"  reg_weight={pixel_jump_reg_weight:.3e}, type={pixel_jump_reg_type}")
        else:
            def latent_image_loss(z):
                pred_s = decode_to_physical(z)
                if loss_objective == "image_bce":
                    pred_n = (pred_s - bce_v_lo) * bce_inv_span
                    return binary_cross_entropy(pred_n, a_true_bce)
                return jnp.mean((pred_s - a_true_fem) ** 2)

            loss_fn = latent_image_loss
            grad_fn = jax.grad(latent_image_loss)
            x_curr = z0
            use_pgd = False
            print(f"Latent-space | {loss_objective} on post-scaled field, no FEM")

    else:
        raise ValueError(f"Unknown loss_objective: {loss_objective}")

    optimizer = str(args.optimizer)
    if optimizer == "lbfgs" and LBFGS is None:
        raise ImportError(
            "jaxopt is required for --optimizer lbfgs. Install with: pip install jaxopt"
        )
    opt_loss_fn = loss_fn
    if use_pgd and optimizer in ("lbfgs", "newton"):

        def opt_loss_fn(x):
            return loss_fn(project_jax(x, pixel_projection))

    opt_grad_fn = jax.grad(opt_loss_fn)

    def _aux_image_mse_normalized(x):
        """MSE in [0,1] min-max normalized post-scaled space (logging for image_bce only)."""
        if optimize_in_pixel:
            pred_s = _apply_post_scale(x)
        else:
            pred_s = decode_to_physical(x)
        pred_n = (pred_s - bce_v_lo) * bce_inv_span
        return jnp.mean((pred_n - a_true_bce) ** 2)

    n_iter = int(args.n_iter)
    eta = dtype_np(args.eta)
    step_rule = str(args.step_rule)
    ls_alpha0 = float(args.ls_alpha0)
    ls_rho = float(args.ls_rho)
    ls_c1 = float(args.ls_c1)
    ls_max_steps = max(1, int(args.ls_max_steps))
    ls_alpha_min = float(args.ls_alpha_min)
    lbfgs_history_size = max(1, int(args.lbfgs_history_size))
    lbfgs_tol = float(args.lbfgs_tol)
    lbfgs_linesearch = str(args.lbfgs_linesearch)
    lbfgs_maxls = max(1, int(args.lbfgs_maxls))
    cg_tol = float(args.cg_tol)
    cg_atol = float(args.cg_atol)
    cg_maxiter = int(args.cg_maxiter)
    hessian_damping = float(args.hessian_damping)
    n_log = max(1, int(args.n_log))
    n_plot = max(1, int(args.n_plot))
    do_plot = bool(args.plot)
    if do_plot and plt is None:
        print("matplotlib is not installed; disabling live plotting.")
        do_plot = False

    def _get_display_image(x):
        """Get the raw (un-post-scaled) image for plotting and image L2."""
        if optimize_in_pixel:
            return np.asarray(x, dtype=dtype_np)
        return np.asarray(decode_raw(x), dtype=dtype_np)

    def _img_l2_on_crack(pred_flat: np.ndarray, *, post_scaled: bool = False) -> float:
        """MSE vs true conductivity, averaged only over true crack-mask pixels."""
        if post_scaled:
            pred_j = jnp.asarray(pred_flat, dtype=dtype).reshape(-1)
            if optimize_in_pixel:
                pred_j = _apply_post_scale(pred_j)
            else:
                pred_j = decode_to_physical(pred_j)
            true_j = a_true_fem.reshape(-1)
        else:
            pred_j = jnp.asarray(pred_flat, dtype=dtype).reshape(-1)
            true_j = a_true.reshape(-1)
        return float(mean_l2_image_loss_masked(pred_j, true_j, crack_mask_jax))

    def _coefficient_l2_image(img_flat) -> float:
        return float(
            l2_image_loss(
                jnp.asarray(img_flat, dtype=dtype).reshape(-1), a_true, p
            )
        )

    def _coefficient_l2_from_x(x) -> float:
        return _coefficient_l2_image(_get_display_image(x))

    ndim = na if optimize_in_pixel else nz
    loss_hist = np.zeros((n_iter + 1,), dtype=dtype_np)
    img_l2_hist = np.zeros((n_iter + 1,), dtype=dtype_np)
    img_l2_rel_hist = np.zeros((n_iter + 1,), dtype=dtype_np)
    target_l2_norm = float(l2_image_norm(a_true, p))
    target_l2_denom = max(target_l2_norm, 1e-30)
    img_l2_crack_hist = np.zeros((n_iter + 1,), dtype=dtype_np)
    fem_loss_hist = np.zeros((n_iter + 1,), dtype=dtype_np) if log_fem_loss else None
    fem_loss_raw_hist = np.zeros((n_iter + 1,), dtype=dtype_np) if log_fem_loss_raw else None
    grad_norm_hist = np.zeros((n_iter + 1,), dtype=dtype_np)
    z_hist = np.zeros((n_iter + 1, ndim), dtype=dtype_np)
    pred_img_hist = np.zeros((n_iter + 1, na), dtype=dtype_np)
    step_hist = np.zeros((n_iter + 1,), dtype=dtype_np)
    z_norm_hist = np.zeros((n_iter + 1,), dtype=dtype_np)
    newton_dir_norm_hist = np.zeros((n_iter + 1,), dtype=dtype_np)
    cg_dot_hist = np.zeros((n_iter + 1,), dtype=dtype_np)

    loss0 = loss_fn(x_curr)
    grad0 = grad_fn(x_curr)
    decoded0 = _get_display_image(x_curr)
    if loss_objective == "image_bce":
        img_l20 = float(_aux_image_mse_normalized(x_curr))
        img_metric_label = "norm_mse"
    elif loss_objective == "image_l2":
        img_l20 = float(loss0)
        img_metric_label = "l2_post"
    else:
        img_l20 = _coefficient_l2_from_x(x_curr)
        img_metric_label = "img_l2"
    img_l2_crack0 = _img_l2_on_crack(
        decoded0, post_scaled=(loss_objective == "image_l2")
    )
    loss_hist[0] = np.asarray(loss0, dtype=dtype_np)
    img_l2_hist[0] = np.asarray(img_l20, dtype=dtype_np)
    img_l2_rel_hist[0] = np.asarray(float(img_l20) / target_l2_denom, dtype=dtype_np)
    img_l2_crack_hist[0] = np.asarray(img_l2_crack0, dtype=dtype_np)
    fem_loss0 = None
    if log_fem_loss:
        fem_loss0 = float(fem_loss_fn(x_curr).block_until_ready())
        fem_loss_hist[0] = np.asarray(fem_loss0, dtype=dtype_np)
    fem_loss_raw0 = None
    if log_fem_loss_raw:
        fem_loss_raw0 = float(fem_loss_raw_fn(x_curr).block_until_ready())
        fem_loss_raw_hist[0] = np.asarray(fem_loss_raw0, dtype=dtype_np)
    grad_norm_hist[0] = np.asarray(jnp.linalg.norm(grad0), dtype=dtype_np)
    z_hist[0] = np.asarray(x_curr, dtype=dtype_np)
    pred_img_hist[0] = decoded0.reshape(-1)
    step_hist[0] = np.asarray(0.0, dtype=dtype_np)
    z_norm_hist[0] = np.asarray(jnp.linalg.norm(x_curr), dtype=dtype_np)

    print(f"Seeds | target_seed={target_seed} | init_seed={init_seed}")
    print(f"Surrogate type = {surrogate_type} | opt_space = {opt_space_name}")
    if log_fem_loss:
        print(
            "Logging fem_loss each iter (decode(z) -> FEM boundary misfit); "
            "loss_hist is NN surrogate loss."
        )
    if log_fem_loss_raw:
        print(
            "Logging fem_loss_raw each iter (raw conductivity -> FEM vs raw-target boundary data); "
            "loss_hist uses post-scaled conductivity."
        )
    if surrogate_type == "nn":
        print(f"Latent boundary NN = {latent_network_path.resolve()}")
    elif optimize_in_pixel:
        print("Forward model = full FEM on pixel conductivity")
    else:
        print("Forward model = full FEM on decode(z)")
    if optimizer == "gd":
        print(
            f"Optimizer: gradient descent | step_rule={step_rule} | eta={float(eta):.3e}"
            + (
                f" | Armijo alpha0={ls_alpha0}, rho={ls_rho}, c1={ls_c1}, max_steps={ls_max_steps}"
                if step_rule == "armijo"
                else ""
            )
        )
    elif optimizer == "newton":
        pgd_note = (
            f" | projected Newton (loss on proj(x), projection={pixel_projection})"
            if use_pgd
            else ""
        )
        print(
            f"Optimizer: Newton–CG + Armijo | cg_tol={cg_tol}, cg_atol={cg_atol}, "
            f"cg_maxiter={cg_maxiter}, hessian_damping={hessian_damping}, "
            f"ls_alpha0={ls_alpha0}, rho={ls_rho}, c1={ls_c1}{pgd_note}"
        )
    else:
        pgd_note = (
            f" | projected LBFGS (loss on proj(x), projection={pixel_projection})"
            if use_pgd
            else ""
        )
        print(
            f"Optimizer: jaxopt LBFGS | history_size={lbfgs_history_size}, tol={lbfgs_tol}, "
            f"linesearch={lbfgs_linesearch}, maxls={lbfgs_maxls}{pgd_note}"
        )
    print(
        f"Crack-mask monitoring: {n_crack_pixels}/{na} pixels "
        f"({100.0 * n_crack_pixels / max(na, 1):.2f}% of grid)",
        flush=True,
    )
    print(
        f"iter {0:5d}/{n_iter} | loss={float(loss0):.6e} | {img_metric_label}={float(img_l20):.6e} | "
        f"img_l2_rel={float(img_l2_rel_hist[0]):.6e} | "
        f"img_l2_crack={float(img_l2_crack0):.6e} | "
        f"||grad||={float(jnp.linalg.norm(grad0)):.6e} | ||x||={float(jnp.linalg.norm(x_curr)):.6e}"
        + (f" | fem_loss={fem_loss0:.6e}" if log_fem_loss else "")
        + (f" | fem_loss_raw={fem_loss_raw0:.6e}" if log_fem_loss_raw else "")
    )

    a_true_f32 = np.asarray(a_true, dtype=np.float32)
    decoded0_f32 = np.asarray(decoded0, dtype=np.float32)

    plot_state = maybe_init_plot(
        enabled=do_plot,
        a_true_np=a_true_f32,
        pred0_np=decoded0_f32,
        p=p,
    )
    maybe_update_plot(
        plot_state,
        a_true_f32,
        decoded0_f32,
        p,
        it=0,
        loss_val=float(loss0),
        img_l2_val=float(img_l20),
    )

    lbfgs_solver = None
    lbfgs_state = None
    lbfgs_params = None
    if optimizer == "lbfgs":
        lbfgs_init = jnp.asarray(x_curr, dtype=dtype)
        lbfgs_solver = LBFGS(
            fun=opt_loss_fn,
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

    def _conductivity_from_x(x) -> tuple[np.ndarray, np.ndarray | None]:
        if optimize_in_pixel:
            a_raw = np.asarray(x, dtype=dtype_np).reshape(-1)
            a_fem = np.asarray(_apply_post_scale(x), dtype=dtype_np).reshape(-1) if use_post_scale else None
        else:
            a_raw = np.asarray(decode_raw(x), dtype=dtype_np).reshape(-1)
            a_fem = (
                np.asarray(decode_to_physical(x), dtype=dtype_np).reshape(-1)
                if use_post_scale
                else None
            )
        return a_raw, a_fem

    def _save_reconstruction_outputs(last_k: int, *, interrupted: bool = False) -> None:
        """Write .mat and .npz for iterations 0 .. last_k (inclusive)."""
        if no_save:
            print("Skipped reconstruction save (--no-save).")
            return
        n_hist = int(last_k) + 1
        if n_hist < 1:
            return
        tag = " (partial, interrupted)" if interrupted else ""
        pred_final = pred_img_hist[last_k].reshape((p, p))
        loss_final = float(loss_hist[last_k])
        a_raw_final, a_fem_final = _conductivity_from_x(x_curr)
        z_latent_final = (
            np.asarray(x_curr, dtype=dtype_np).reshape(-1)
            if not optimize_in_pixel
            else encode_z_from_physical(
                a_raw_final, model_obj, data_min, data_max, model_param_dtype
            )
        )
        iter_idx = np.arange(n_hist, dtype=np.int64)
        seed_dtype = np.int64

        mat_payload = {
            "loss_hist": loss_hist[:n_hist],
            "img_l2_hist": img_l2_hist[:n_hist],
            "img_l2_rel_hist": img_l2_rel_hist[:n_hist],
            "target_l2_norm": np.asarray(target_l2_norm, dtype=dtype_np),
            "img_l2_crack_hist": img_l2_crack_hist[:n_hist],
            "grad_norm_hist": grad_norm_hist[:n_hist],
            "x_hist": z_hist[:n_hist],
            "z_hist": z_hist[:n_hist],
            "pred_img_hist": pred_img_hist[:n_hist],
            "step_hist": step_hist[:n_hist],
            "x_norm_hist": z_norm_hist[:n_hist],
            "z_norm_hist": z_norm_hist[:n_hist],
            "newton_dir_norm_hist": newton_dir_norm_hist[:n_hist],
            "cg_dot_hist": cg_dot_hist[:n_hist],
            "target_img": np.asarray(a_true, dtype=dtype_np).reshape((p, p)),
            "crack_mask": crack_mask_np.reshape((p, p)),
            "n_crack_pixels": np.asarray(n_crack_pixels, dtype=np.int64),
            "start_img": np.asarray(decoded0, dtype=dtype_np).reshape((p, p)),
            "pred_img_final": pred_final,
            "p": np.asarray(p, dtype=np.int64),
            "n_iter": np.asarray(n_iter, dtype=np.int64),
            "n_iter_completed": np.asarray(last_k, dtype=np.int64),
            "interrupted": np.asarray(interrupted),
            "iter_idx": iter_idx,
            "loss_objective": np.asarray(loss_objective),
            "surrogate_type": np.asarray([surrogate_type], dtype=object),
            "fem_opt_space": np.asarray([opt_space_name], dtype=object),
            "optimizer": np.asarray(optimizer),
            "target_seed": np.asarray(target_seed, dtype=seed_dtype),
            "init_seed": np.asarray(init_seed, dtype=seed_dtype),
            "img_l2_pixel_area": np.asarray((2.0 / float(p)) ** 2, dtype=dtype_np),
        }
        if log_fem_loss:
            mat_payload["fem_loss_hist"] = fem_loss_hist[:n_hist]
        if log_fem_loss_raw:
            mat_payload["fem_loss_raw_hist"] = fem_loss_raw_hist[:n_hist]
        try:
            savemat(mat_out_path, mat_payload)
            print(f"Saved {mat_out_path.resolve()}{tag}")
        except Exception as exc:
            print(f"ERROR: failed to save {mat_out_path}: {exc}")

        try:
            out_payload = dict(
                x0=np.asarray(z_hist[0], dtype=dtype_np),
                x_final=np.asarray(x_curr, dtype=dtype_np),
                z_latent=np.asarray(z_latent_final, dtype=dtype_np),
                conductivity_raw=np.asarray(a_raw_final, dtype=dtype_np).reshape(p, p),
                resume_out=np.asarray(str(resume_out_path)),
                x_hist=z_hist[:n_hist],
                z_hist=z_hist[:n_hist],
                loss_hist=loss_hist[:n_hist],
                img_l2_hist=img_l2_hist[:n_hist],
                img_l2_rel_hist=img_l2_rel_hist[:n_hist],
                target_l2_norm=np.asarray(target_l2_norm, dtype=dtype_np),
                img_l2_crack_hist=img_l2_crack_hist[:n_hist],
                grad_norm_hist=grad_norm_hist[:n_hist],
                a_true=np.asarray(a_true, dtype=dtype_np),
                pred_img_hist=pred_img_hist[:n_hist],
                step_hist=step_hist[:n_hist],
                x_norm_hist=z_norm_hist[:n_hist],
                z_norm_hist=z_norm_hist[:n_hist],
                target_img=np.asarray(a_true, dtype=dtype_np).reshape((p, p)),
                crack_mask=crack_mask_np.reshape((p, p)),
                n_crack_pixels=np.asarray(n_crack_pixels, dtype=np.int64),
                start_img=np.asarray(decoded0, dtype=dtype_np).reshape((p, p)),
                pred_img_final=pred_final,
                p=np.asarray(p, dtype=np.int64),
                n_iter=np.asarray(n_iter, dtype=np.int64),
                n_iter_completed=np.asarray(last_k, dtype=np.int64),
                interrupted=np.asarray(interrupted),
                eta=np.asarray(eta, dtype=dtype_np),
                use_double_precision=np.asarray(use_double_precision),
                vae_model_path=np.asarray(str(vae_model_path)),
                data_min=np.asarray(data_min, dtype=dtype_np),
                data_max=np.asarray(data_max, dtype=dtype_np),
                target_seed=np.asarray(target_seed, dtype=seed_dtype),
                init_seed=np.asarray(init_seed, dtype=seed_dtype),
                material_type=np.asarray("grf_crack"),
                opt_space=np.asarray("pixel" if optimize_in_pixel else "latent"),
                optimizer=np.asarray(optimizer),
                lbfgs_history_size=np.asarray(lbfgs_history_size, dtype=np.int64),
                lbfgs_tol=np.asarray(lbfgs_tol, dtype=dtype_np),
                lbfgs_linesearch=np.asarray(lbfgs_linesearch),
                lbfgs_maxls=np.asarray(lbfgs_maxls, dtype=np.int64),
                cg_tol=np.asarray(cg_tol, dtype=dtype_np),
                cg_atol=np.asarray(cg_atol, dtype=dtype_np),
                cg_maxiter=np.asarray(cg_maxiter, dtype=np.int64),
                hessian_damping=np.asarray(hessian_damping, dtype=dtype_np),
                newton_dir_norm_hist=newton_dir_norm_hist[:n_hist],
                cg_dot_hist=cg_dot_hist[:n_hist],
                fixed_background_npz=np.asarray(fixed_bg_path_used or ""),
                loss_objective=np.asarray(loss_objective),
                surrogate_type=np.asarray(surrogate_type),
                fem_opt_space=np.asarray(opt_space_name),
                latent_network_path=np.asarray(str(latent_network_path)),
            )
            if log_fem_loss:
                out_payload["fem_loss_hist"] = fem_loss_hist[:n_hist]
            if log_fem_loss_raw:
                out_payload["fem_loss_raw_hist"] = fem_loss_raw_hist[:n_hist]
            np.savez_compressed(out_path, **out_payload)
            print(f"Saved {out_path.resolve()}{tag}")
        except Exception as exc:
            print(f"ERROR: failed to save {out_path}: {exc}")

        try:
            save_warmstart_resume(
                resume_out_path,
                x_opt=np.asarray(x_curr, dtype=dtype_np).reshape(-1),
                z_latent=z_latent_final,
                conductivity_raw=a_raw_final,
                conductivity_fem=a_fem_final.reshape(p, p) if a_fem_final is not None else None,
                p=p,
                nz=nz,
                opt_space=opt_space_name,
                n_iter_completed=last_k,
                n_iter_requested=n_iter,
                loss_final=loss_final,
                interrupted=interrupted,
                vae_model_path=vae_model_path,
                target_seed=target_seed,
                init_seed=init_seed,
                loss_objective=loss_objective,
                optimizer=optimizer,
                use_post_scale=use_post_scale,
                post_scale_threshold=ps_threshold,
                post_scale_factor=ps_factor,
                post_scale_sharpness=ps_sharpness,
                use_double_precision=use_double_precision,
            )
            print(f"Saved warm-start resume: {resume_out_path.resolve()}{tag}")
        except Exception as exc:
            print(f"ERROR: failed to save warm-start {resume_out_path}: {exc}")

    if nn_multi:
        assert z0_batch is not None
        n_restart = int(n_init_guesses)
        img_metric_label = "img_l2"

        loss_fn_b = jax.jit(jax.vmap(scalar_loss))
        grad_fn_b = jax.jit(jax.vmap(jax.grad(scalar_loss), in_axes=0))
        decode_raw_batch = jax.jit(jax.vmap(decode_raw))

        loss_hist_all = np.zeros((n_restart, n_iter + 1), dtype=dtype_np)
        img_l2_hist_all = np.zeros((n_restart, n_iter + 1), dtype=dtype_np)
        img_l2_rel_hist_all = np.zeros((n_restart, n_iter + 1), dtype=dtype_np)
        img_l2_crack_hist_all = np.zeros((n_restart, n_iter + 1), dtype=dtype_np)
        fem_loss_hist_all = (
            np.zeros((n_restart, n_iter + 1), dtype=dtype_np) if log_fem_loss else None
        )
        fem_loss_raw_hist_all = (
            np.zeros((n_restart, n_iter + 1), dtype=dtype_np) if log_fem_loss_raw else None
        )
        grad_norm_hist_all = np.zeros((n_restart, n_iter + 1), dtype=dtype_np)
        z_hist_all = np.zeros((n_restart, n_iter + 1, nz), dtype=dtype_np)
        pred_img_hist_all = np.zeros((n_restart, n_iter + 1, na), dtype=dtype_np)
        step_hist_all = np.zeros((n_restart, n_iter + 1), dtype=dtype_np)
        z_norm_hist_all = np.zeros((n_restart, n_iter + 1), dtype=dtype_np)

        x_curr_b = z0_batch
        loss0_b = np.asarray(loss_fn_b(x_curr_b), dtype=dtype_np)
        grad0_b = np.asarray(grad_fn_b(x_curr_b), dtype=dtype_np)
        pred0_b = np.asarray(decode_raw_batch(x_curr_b), dtype=np.float32)

        for r in range(n_restart):
            loss_hist_all[r, 0] = loss0_b[r]
            grad_norm_hist_all[r, 0] = np.linalg.norm(grad0_b[r])
            z_hist_all[r, 0] = np.asarray(x_curr_b[r], dtype=dtype_np)
            pred_img_hist_all[r, 0] = pred0_b[r].reshape(-1)
            z_norm_hist_all[r, 0] = np.linalg.norm(x_curr_b[r])
            img_l2_hist_all[r, 0] = _coefficient_l2_image(pred0_b[r])
            img_l2_rel_hist_all[r, 0] = float(img_l2_hist_all[r, 0]) / target_l2_denom
            img_l2_crack_hist_all[r, 0] = _img_l2_on_crack(pred0_b[r].reshape(-1))
        if log_fem_loss:
            fem_loss0_b = np.asarray(fem_loss_batch_fn(x_curr_b), dtype=dtype_np)
            for r in range(n_restart):
                fem_loss_hist_all[r, 0] = fem_loss0_b[r]
        if log_fem_loss_raw:
            fem_loss_raw0_b = np.asarray(fem_loss_raw_batch_fn(x_curr_b), dtype=dtype_np)
            for r in range(n_restart):
                fem_loss_raw_hist_all[r, 0] = fem_loss_raw0_b[r]

        print(f"Seeds | target_seed={target_seed} | init_seed={init_seed}")
        print(f"Surrogate type = nn | opt_space = latent | n_init_guesses={n_restart}")
        print(
            "Logging fem_loss each iter (decode(z) -> FEM boundary misfit); "
            "loss_hist is NN surrogate loss."
        )
        if log_fem_loss_raw:
            print(
                "Logging fem_loss_raw each iter (raw conductivity -> FEM vs raw-target boundary data)."
            )
        print(f"Latent boundary NN = {latent_network_path.resolve()}")
        print(
            f"Optimizer: gradient descent | step_rule={step_rule} | eta={float(eta):.3e}"
            + (
                f" | Armijo alpha0={ls_alpha0}, rho={ls_rho}, c1={ls_c1}, max_steps={ls_max_steps}"
                if step_rule == "armijo"
                else ""
            )
        )
        print(
            f"Crack-mask monitoring: {n_crack_pixels}/{na} pixels "
            f"({100.0 * n_crack_pixels / max(na, 1):.2f}% of grid)",
            flush=True,
        )
        for r in range(n_restart):
            print(
                f"iter {0:5d}/{n_iter} | [{r}] loss={loss_hist_all[r, 0]:.6e} | "
                f"{img_metric_label}={img_l2_hist_all[r, 0]:.6e} | "
                f"img_l2_rel={img_l2_rel_hist_all[r, 0]:.6e} | "
                f"img_l2_crack={img_l2_crack_hist_all[r, 0]:.6e} | "
                f"||grad||={grad_norm_hist_all[r, 0]:.6e} | ||x||={z_norm_hist_all[r, 0]:.6e}"
                + (
                    f" | fem_loss={fem_loss_hist_all[r, 0]:.6e}"
                    if log_fem_loss
                    else ""
                )
                + (
                    f" | fem_loss_raw={fem_loss_raw_hist_all[r, 0]:.6e}"
                    if log_fem_loss_raw
                    else ""
                ),
                flush=True,
            )

        a_true_f32 = np.asarray(a_true, dtype=np.float32)
        plot_state_multi = maybe_init_plot_multi(
            do_plot,
            a_true_f32,
            pred0_b,
            p,
            restart_labels=restart_labels,
        )

        last_completed_iter_m = 0
        interrupted_run_m = False
        recon_elapsed_s = 0.0
        t_recon0 = time.perf_counter()
        try:
            for k in range(1, n_iter + 1):
                g_b = grad_fn_b(x_curr_b)
                x_next_rows = []
                loss_k_rows = np.zeros(n_restart, dtype=dtype_np)
                step_k_rows = np.zeros(n_restart, dtype=dtype_np)
                for r in range(n_restart):
                    loss_prev_r = float(loss_hist_all[r, k - 1])
                    x_next_r, loss_k_r, step_k_r = _gd_armijo_step_single(
                        x_curr_b[r],
                        g_b[r],
                        lambda z, _r=r: scalar_loss(z),
                        loss_prev=loss_prev_r,
                        step_rule=step_rule,
                        eta=eta,
                        ls_alpha0=ls_alpha0,
                        ls_rho=ls_rho,
                        ls_c1=ls_c1,
                        ls_max_steps=ls_max_steps,
                        ls_alpha_min=ls_alpha_min,
                        use_pgd=False,
                        pixel_projection=pixel_projection,
                        project_jax_fn=project_jax,
                    )
                    x_next_rows.append(x_next_r)
                    loss_k_rows[r] = loss_k_r
                    step_k_rows[r] = step_k_r
                x_curr_b = jnp.stack(x_next_rows, axis=0)
                grad_norm_k_b = np.asarray(jnp.linalg.norm(g_b, axis=1), dtype=dtype_np)
                pred_k_b = np.asarray(decode_raw_batch(x_curr_b), dtype=np.float32)
                fem_loss_k_b = None
                if log_fem_loss:
                    fem_loss_k_b = np.asarray(fem_loss_batch_fn(x_curr_b), dtype=dtype_np)
                fem_loss_raw_k_b = None
                if log_fem_loss_raw:
                    fem_loss_raw_k_b = np.asarray(fem_loss_raw_batch_fn(x_curr_b), dtype=dtype_np)

                for r in range(n_restart):
                    loss_hist_all[r, k] = loss_k_rows[r]
                    grad_norm_hist_all[r, k] = grad_norm_k_b[r]
                    z_hist_all[r, k] = np.asarray(x_curr_b[r], dtype=dtype_np)
                    pred_img_hist_all[r, k] = pred_k_b[r].reshape(-1)
                    step_hist_all[r, k] = step_k_rows[r]
                    z_norm_hist_all[r, k] = float(jnp.linalg.norm(x_curr_b[r]))
                    img_l2_hist_all[r, k] = _coefficient_l2_image(pred_k_b[r])
                    img_l2_rel_hist_all[r, k] = float(img_l2_hist_all[r, k]) / target_l2_denom
                    img_l2_crack_hist_all[r, k] = _img_l2_on_crack(pred_k_b[r].reshape(-1))
                    if log_fem_loss:
                        fem_loss_hist_all[r, k] = fem_loss_k_b[r]
                    if log_fem_loss_raw:
                        fem_loss_raw_hist_all[r, k] = fem_loss_raw_k_b[r]

                last_completed_iter_m = k
                if k % n_log == 0 or k == 1 or k == n_iter:
                    for r in range(n_restart):
                        print(
                            f"iter {k:5d}/{n_iter} | [{r}] loss={loss_k_rows[r]:.6e} | "
                            f"{img_metric_label}={img_l2_hist_all[r, k]:.6e} | "
                            f"img_l2_crack={img_l2_crack_hist_all[r, k]:.6e} | "
                            f"||grad||={grad_norm_k_b[r]:.6e} | step={step_k_rows[r]:.3e} | "
                            f"||x||={z_norm_hist_all[r, k]:.6e}",
                            flush=True,
                        )
                if do_plot and (k % n_plot == 0 or k == n_iter):
                    maybe_update_plot_multi(
                        plot_state_multi,
                        a_true_f32,
                        pred_k_b,
                        p,
                        it=k,
                        loss_vals=loss_k_rows,
                        img_l2_vals=img_l2_hist_all[:, k],
                        restart_labels=restart_labels,
                    )
        except KeyboardInterrupt:
            interrupted_run_m = True
            print(
                f"\nMulti-restart optimization interrupted after iter "
                f"{last_completed_iter_m}/{n_iter}.",
                flush=True,
            )
        finally:
            recon_elapsed_s += time.perf_counter() - t_recon0
            print(
                f"Total reconstruction time (opt iterations only, excl. load/save): "
                f"{recon_elapsed_s:.3f} s ({recon_elapsed_s / 60.0:.3f} min)",
                flush=True,
            )

        losses_at_k = loss_hist_all[:, last_completed_iter_m]
        best_r = int(np.argmin(losses_at_k))
        print(
            f"Selected restart {best_r} with lowest surrogate loss "
            f"{float(losses_at_k[best_r]):.6e}"
            + (f" (init seed {init_seeds[best_r]})" if init_seeds else ""),
            flush=True,
        )
        if interrupted_run_m and not no_save:
            print(
                "Interrupted run: saving only the best restart (others discarded).",
                flush=True,
            )

        x_curr = x_curr_b[best_r]
        loss_hist = loss_hist_all[best_r]
        img_l2_hist = img_l2_hist_all[best_r]
        img_l2_rel_hist = img_l2_rel_hist_all[best_r]
        img_l2_crack_hist = img_l2_crack_hist_all[best_r]
        if log_fem_loss:
            fem_loss_hist = fem_loss_hist_all[best_r]
        if log_fem_loss_raw:
            fem_loss_raw_hist = fem_loss_raw_hist_all[best_r]
        grad_norm_hist = grad_norm_hist_all[best_r]
        z_hist = z_hist_all[best_r]
        pred_img_hist = pred_img_hist_all[best_r]
        step_hist = step_hist_all[best_r]
        z_norm_hist = z_norm_hist_all[best_r]
        newton_dir_norm_hist = np.zeros((n_iter + 1,), dtype=dtype_np)
        cg_dot_hist = np.zeros((n_iter + 1,), dtype=dtype_np)
        decoded0 = pred0_b[best_r].reshape(-1)

        _save_reconstruction_outputs(last_completed_iter_m, interrupted=interrupted_run_m)
        if (not no_save) and (not interrupted_run_m):
            multi_summary_path = out_path.with_name(f"{out_path.stem}_multi_summary.npz")
            try:
                np.savez_compressed(
                    multi_summary_path,
                    n_init_guesses=np.asarray(n_restart, dtype=np.int64),
                    best_init_index=np.asarray(best_r, dtype=np.int64),
                    init_seeds=np.asarray(init_seeds, dtype=np.int64),
                    loss_hist_all=loss_hist_all[:, : last_completed_iter_m + 1],
                    img_l2_hist_all=img_l2_hist_all[:, : last_completed_iter_m + 1],
                    img_l2_crack_hist_all=img_l2_crack_hist_all[:, : last_completed_iter_m + 1],
                    pred_img_hist_all=pred_img_hist_all[:, : last_completed_iter_m + 1],
                )
                print(f"Saved multi-restart summaries: {multi_summary_path.resolve()}")
            except Exception as exc:
                print(f"NOTE: could not save multi-restart summary npz: {exc}")

        if do_plot and plot_state_multi is not None:
            plt.ioff()
            plt.show()
        return

    last_completed_iter = 0
    interrupted_run = False
    recon_elapsed_s = 0.0
    t_recon0 = time.perf_counter()
    try:
        for k in range(1, n_iter + 1):
            if optimizer == "gd":
                loss_prev = loss_fn(x_curr)
                g = grad_fn(x_curr)
                g_sq = float(jnp.vdot(g, g))

                if step_rule == "fixed":
                    step_k = float(eta)
                    x_next = x_curr - step_k * g
                    if use_pgd:
                        x_next = project_jax(x_next, pixel_projection)
                    loss_k = loss_fn(x_next)
                else:
                    alpha = ls_alpha0
                    rhs_coeff = ls_c1 * g_sq
                    x_next = x_curr
                    loss_k = loss_prev
                    accepted = False
                    for _ in range(ls_max_steps):
                        x_trial = x_curr - alpha * g
                        if use_pgd:
                            x_trial = project_jax(x_trial, pixel_projection)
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
                        x_next = x_curr - step_k * g
                        if use_pgd:
                            x_next = project_jax(x_next, pixel_projection)
                        loss_k = loss_fn(x_next)

                x_curr = x_next
                grad_norm_k = jnp.linalg.norm(g)
                newton_dir_norm_hist[k] = np.asarray(0.0, dtype=dtype_np)
                cg_dot_hist[k] = np.asarray(0.0, dtype=dtype_np)
            elif optimizer == "newton":
                loss_prev = loss_fn(x_curr)
                g = opt_grad_fn(x_curr)

                def hvp(v):
                    _, hv = jax.jvp(opt_grad_fn, (x_curr,), (v,))
                    if hessian_damping > 0.0:
                        return hv + hessian_damping * v
                    return hv

                cg_kwargs = dict(tol=cg_tol, atol=cg_atol, maxiter=cg_maxiter)
                p_newton, _ = cg(hvp, -g, **cg_kwargs)

                gp = jnp.vdot(g, p_newton)
                if float(gp) >= 0.0:
                    p_newton = -g
                    gp = jnp.vdot(g, p_newton)

                alpha = ls_alpha0
                x_next = x_curr
                loss_k = loss_prev
                accepted = False
                for _ in range(ls_max_steps):
                    x_trial = x_curr + alpha * p_newton
                    if use_pgd:
                        x_trial = project_jax(x_trial, pixel_projection)
                    loss_trial = loss_fn(x_trial)
                    armijo_rhs = loss_prev + ls_c1 * alpha * gp
                    if float(loss_trial) <= float(armijo_rhs):
                        x_next = x_trial
                        loss_k = loss_trial
                        accepted = True
                        break
                    alpha *= ls_rho
                    if alpha < ls_alpha_min:
                        break
                if not accepted:
                    alpha = ls_alpha_min
                    x_next = x_curr + alpha * p_newton
                    if use_pgd:
                        x_next = project_jax(x_next, pixel_projection)
                    loss_k = loss_fn(x_next)

                step_k = alpha
                x_curr = x_next
                grad_norm_k = jnp.linalg.norm(g)
                newton_dir_norm_hist[k] = np.asarray(jnp.linalg.norm(p_newton), dtype=dtype_np)
                cg_dot_hist[k] = np.asarray(float(jnp.real(jnp.vdot(g, p_newton))), dtype=dtype_np)
            elif optimizer == "lbfgs":
                opt = lbfgs_solver.update(lbfgs_params, lbfgs_state)
                lbfgs_params = opt.params
                if use_pgd:
                    lbfgs_params = project_jax(lbfgs_params, pixel_projection)
                lbfgs_state = opt.state
                x_curr = lbfgs_params
                loss_k = float(loss_fn(x_curr))
                step_k = float(lbfgs_state.stepsize)
                grad_norm_k = jnp.linalg.norm(opt_grad_fn(x_curr))
                newton_dir_norm_hist[k] = np.asarray(0.0, dtype=dtype_np)
                cg_dot_hist[k] = np.asarray(0.0, dtype=dtype_np)
            else:
                raise ValueError(f"Unknown optimizer: {optimizer}")

            decoded_k = _get_display_image(x_curr)
            if loss_objective == "image_bce":
                img_l2_k = float(_aux_image_mse_normalized(x_curr))
            elif loss_objective == "image_l2":
                img_l2_k = float(loss_k)
            else:
                img_l2_k = _coefficient_l2_from_x(x_curr)
            img_l2_rel_k = float(img_l2_k) / target_l2_denom
            img_l2_crack_k = _img_l2_on_crack(
                decoded_k, post_scaled=(loss_objective == "image_l2")
            )
            fem_loss_k = None
            if log_fem_loss:
                fem_loss_k = float(fem_loss_fn(x_curr).block_until_ready())
            fem_loss_raw_k = None
            if log_fem_loss_raw:
                fem_loss_raw_k = float(fem_loss_raw_fn(x_curr).block_until_ready())

            loss_hist[k] = np.asarray(loss_k, dtype=dtype_np)
            img_l2_hist[k] = np.asarray(img_l2_k, dtype=dtype_np)
            img_l2_rel_hist[k] = np.asarray(img_l2_rel_k, dtype=dtype_np)
            img_l2_crack_hist[k] = np.asarray(img_l2_crack_k, dtype=dtype_np)
            if log_fem_loss:
                fem_loss_hist[k] = np.asarray(fem_loss_k, dtype=dtype_np)
            if log_fem_loss_raw:
                fem_loss_raw_hist[k] = np.asarray(fem_loss_raw_k, dtype=dtype_np)
            grad_norm_hist[k] = np.asarray(grad_norm_k, dtype=dtype_np)
            z_hist[k] = np.asarray(x_curr, dtype=dtype_np)
            pred_img_hist[k] = decoded_k.reshape(-1)
            step_hist[k] = np.asarray(step_k, dtype=dtype_np)
            z_norm_hist[k] = np.asarray(jnp.linalg.norm(x_curr), dtype=dtype_np)
            last_completed_iter = k

            if k % n_log == 0 or k == 1 or k == n_iter:
                fem_note = ""
                if log_fem_loss:
                    fem_note += f" | fem_loss={fem_loss_k:.6e}"
                if log_fem_loss_raw:
                    fem_note += f" | fem_loss_raw={fem_loss_raw_k:.6e}"
                if optimizer == "gd":
                    print(
                        f"iter {k:5d}/{n_iter} | loss={float(loss_k):.6e} | {img_metric_label}={float(img_l2_k):.6e} | "
                        f"img_l2_rel={img_l2_rel_k:.6e} | "
                        f"img_l2_crack={float(img_l2_crack_k):.6e} | "
                        f"||grad||={float(grad_norm_k):.6e} | step={float(step_k):.3e} | ||x||={float(jnp.linalg.norm(x_curr)):.6e}"
                        f"{fem_note}"
                    )
                elif optimizer == "newton":
                    print(
                        f"iter {k:5d}/{n_iter} | loss={float(loss_k):.6e} | {img_metric_label}={float(img_l2_k):.6e} | "
                        f"img_l2_rel={img_l2_rel_k:.6e} | "
                        f"img_l2_crack={float(img_l2_crack_k):.6e} | "
                        f"||grad||={float(grad_norm_k):.6e} | step={float(step_k):.3e} | "
                        f"||p||={float(newton_dir_norm_hist[k]):.6e} | g·p={float(cg_dot_hist[k]):.6e} | "
                        f"||x||={float(jnp.linalg.norm(x_curr)):.6e}"
                        f"{fem_note}"
                    )
                else:
                    print(
                        f"iter {k:5d}/{n_iter} | loss={float(loss_k):.6e} | {img_metric_label}={float(img_l2_k):.6e} | "
                        f"img_l2_rel={img_l2_rel_k:.6e} | "
                        f"img_l2_crack={float(img_l2_crack_k):.6e} | "
                        f"||grad||={float(grad_norm_k):.6e} | ls_step={float(step_k):.3e} | "
                        f"||grad_lbfgs||={float(lbfgs_state.error):.6e} | ||x||={float(jnp.linalg.norm(x_curr)):.6e}"
                        f"{fem_note}"
                    )
            if do_plot and (k % n_plot == 0 or k == n_iter):
                maybe_update_plot(
                    plot_state,
                    a_true_f32,
                    np.asarray(decoded_k, dtype=np.float32),
                    p,
                    it=k,
                    loss_val=float(loss_k),
                    img_l2_val=float(img_l2_k),
                )

            if optimizer == "lbfgs" and float(lbfgs_state.error) < lbfgs_tol and k < n_iter:
                for j in range(k + 1, n_iter + 1):
                    loss_hist[j] = loss_hist[k]
                    img_l2_hist[j] = img_l2_hist[k]
                    img_l2_rel_hist[j] = img_l2_rel_hist[k]
                    img_l2_crack_hist[j] = img_l2_crack_hist[k]
                    if log_fem_loss:
                        fem_loss_hist[j] = fem_loss_hist[k]
                    if log_fem_loss_raw:
                        fem_loss_raw_hist[j] = fem_loss_raw_hist[k]
                    grad_norm_hist[j] = grad_norm_hist[k]
                    z_hist[j] = z_hist[k]
                    pred_img_hist[j] = pred_img_hist[k]
                    step_hist[j] = np.asarray(0.0, dtype=dtype_np)
                    z_norm_hist[j] = z_norm_hist[k]
                    newton_dir_norm_hist[j] = newton_dir_norm_hist[k]
                    cg_dot_hist[j] = cg_dot_hist[k]
                break

    except KeyboardInterrupt:
        interrupted_run = True
        print(
            f"\nOptimization interrupted by user after iter {last_completed_iter}/{n_iter}. "
            + ("Skipping save (--no-save)." if no_save else "Saving partial histories...")
        )
    finally:
        recon_elapsed_s += time.perf_counter() - t_recon0
        print(
            f"Total reconstruction time (opt iterations only, excl. load/save): "
            f"{recon_elapsed_s:.3f} s ({recon_elapsed_s / 60.0:.3f} min)",
            flush=True,
        )
        _save_reconstruction_outputs(last_completed_iter, interrupted=interrupted_run)

    if do_plot and plot_state is not None:
        plt.ioff()
        plt.show()


if __name__ == "__main__":
    main()
