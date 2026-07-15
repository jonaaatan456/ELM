import os
from pathlib import Path
import argparse
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from scipy.io import savemat
from jax.scipy.sparse.linalg import cg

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

_plt = None
_mpl_backend: str | None = None
_plot_backend_request: str | None = None
_plot_save_dir: Path | None = None


def _running_under_wsl() -> bool:
    proc = Path("/proc/version")
    if not proc.is_file():
        return False
    return "microsoft" in proc.read_text(encoding="utf-8", errors="ignore").lower()


def _ensure_display_for_wsl() -> None:
    """WSLg uses DISPLAY=:0; some shells drop it and matplotlib falls back to Agg."""
    if not _running_under_wsl():
        return
    if os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"):
        return
    os.environ.setdefault("DISPLAY", ":0")


def set_live_plot_backend(backend: str | None) -> None:
    global _plot_backend_request
    _plot_backend_request = (str(backend).strip() or None) if backend is not None else None


def set_live_plot_save_dir(path: str | None) -> None:
    global _plot_save_dir
    text = (str(path).strip() if path is not None else "")
    _plot_save_dir = Path(text) if text else None


def _gui_backend_candidates() -> tuple[str, ...]:
    if _running_under_wsl():
        # TkAgg often leaves a taskbar icon with no usable window on WSLg.
        return ("Qt5Agg", "TkAgg", "GTK3Agg")
    return ("TkAgg", "Qt5Agg", "GTK3Agg")


def _get_pyplot():
    """Lazy matplotlib import so --plot-backend can be applied before the first figure."""
    global _plt, _mpl_backend
    if _plt is not None:
        return _plt

    _ensure_display_for_wsl()
    import matplotlib

    backend = _plot_backend_request or os.environ.get("MPLBACKEND")
    if backend:
        matplotlib.use(str(backend), force=True)
    elif not os.environ.get("MPLBACKEND"):
        has_display = bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
        if has_display or not _running_under_wsl():
            for candidate in _gui_backend_candidates():
                try:
                    matplotlib.use(candidate, force=True)
                    break
                except (ImportError, ValueError):
                    continue

    matplotlib.rcParams["figure.raise_window"] = True
    import matplotlib.pyplot as plt

    _plt = plt
    _mpl_backend = str(matplotlib.get_backend())
    return _plt


def live_plot_backend_name() -> str | None:
    return _mpl_backend


_NON_INTERACTIVE_MPL_BACKENDS = frozenset(
    {"agg", "svg", "pdf", "ps", "cairo", "template"}
)


def live_plot_backend_is_interactive() -> bool:
    name = (live_plot_backend_name() or "").lower()
    if not name:
        return False
    # TkAgg/Qt5Agg/GTK3Agg end with "agg" but are interactive; only plain Agg is not.
    return name not in _NON_INTERACTIVE_MPL_BACKENDS


def _focus_figure_window(fig) -> None:
    """Raise/deiconify the GUI window (helps WSLg where only a taskbar icon appears)."""
    try:
        mgr = fig.canvas.manager
        if mgr is None:
            return
        if hasattr(mgr, "show"):
            mgr.show()
        if hasattr(mgr, "set_window_title"):
            mgr.set_window_title("Inverse reconstruction")
        win = getattr(mgr, "window", None)
        if win is None:
            return
        deiconify = getattr(win, "deiconify", None) or getattr(win, "wm_deiconify", None)
        if callable(deiconify):
            deiconify()
        wm_state = getattr(win, "wm_state", None)
        if callable(wm_state):
            try:
                wm_state("normal")
            except Exception:
                pass
        geometry = getattr(win, "geometry", None)
        if callable(geometry):
            try:
                geometry("+120+120")
            except Exception:
                pass
        lift = getattr(win, "lift", None)
        if callable(lift):
            lift()
        focus_force = getattr(win, "focus_force", None)
        if callable(focus_force):
            focus_force()
        show = getattr(win, "show", None)
        if callable(show):
            show()
        raise_ = getattr(win, "raise_", None)
        if callable(raise_):
            raise_()
        activate = getattr(win, "activateWindow", None)
        if callable(activate):
            activate()
        wm_attributes = getattr(win, "wm_attributes", None)
        if callable(wm_attributes):
            try:
                wm_attributes("-topmost", True)
                after = getattr(win, "after", None)
                if callable(after):
                    after(250, lambda: wm_attributes("-topmost", False))
            except Exception:
                pass
        update_idletasks = getattr(win, "update_idletasks", None)
        if callable(update_idletasks):
            update_idletasks()
    except Exception:
        pass


def _pump_figure_events(fig, *, pause_s: float = 0.05) -> None:
    try:
        plt = _get_pyplot()
    except ImportError:
        return
    try:
        fig.canvas.draw_idle()
    except Exception:
        pass
    fig.canvas.draw()
    fig.canvas.flush_events()
    start_loop = getattr(fig.canvas, "start_event_loop", None)
    if callable(start_loop):
        try:
            start_loop(pause_s)
        except Exception:
            plt.pause(pause_s)
    else:
        plt.pause(pause_s)


def _maybe_save_live_plot(fig, it: int) -> None:
    if _plot_save_dir is None:
        return
    try:
        _plot_save_dir.mkdir(parents=True, exist_ok=True)
        latest = _plot_save_dir / "live_reconstruction_latest.png"
        fig.savefig(latest, dpi=120, bbox_inches="tight")
        if it == 0 or it % 50 == 0:
            fig.savefig(_plot_save_dir / f"live_reconstruction_iter{int(it):05d}.png", dpi=120)
    except Exception as exc:
        print(f"WARNING: could not save live plot snapshot: {exc}")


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


def l2_image_loss(x_hat, x_true, p: int):
    """L^2 norm of (x_hat - x_true) on [-1,1]^2 with piecewise-constant pixel values."""
    diff = jnp.asarray(x_hat).reshape(-1) - jnp.asarray(x_true).reshape(-1)
    h = 2.0 / float(p)
    return jnp.sqrt((h * h) * jnp.sum(diff * diff))


def l2_image_norm(x, p: int):
    """L^2 norm of x on [-1,1]^2 with piecewise-constant pixel values."""
    a = jnp.asarray(x).reshape(-1)
    h = 2.0 / float(p)
    return jnp.sqrt((h * h) * jnp.sum(a * a))


def pixel_jump_l1(a_vec, p, eps):
    """Smoothed TV-style jump seminorm (Charbonnier) on a PxP pixel grid."""
    a_img = a_vec.reshape((p, p))
    h = 2.0 / p
    dx = a_img[:, 1:] - a_img[:, :-1]
    dy = a_img[1:, :] - a_img[:-1, :]
    return h * (
        jnp.sum(jnp.sqrt(dx * dx + eps * eps) - eps)
        + jnp.sum(jnp.sqrt(dy * dy + eps * eps) - eps)
    )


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


def maybe_init_plot(enabled, a_true_np, pred0_np, p):
    if not enabled:
        return None, None, None
    try:
        plt = _get_pyplot()
    except ImportError:
        print("matplotlib is not installed; disabling live plotting.")
        return None, None, None
    if not live_plot_backend_is_interactive():
        print(
            f"Live plot disabled: matplotlib backend={live_plot_backend_name()!r} is not interactive.\n"
            "  WSL: ensure WSLg is enabled, or run: export DISPLAY=:0\n"
            "  Or pass: --plot-backend Qt5Agg  (or TkAgg; install python3-tk / PyQt5)"
        )
        return None, None, None

    plt.ion()
    fig, axes = plt.subplots(1, 2, figsize=(8, 4), constrained_layout=True)
    axes[0].imshow(a_true_np.reshape(p, p), cmap="gray", vmin=0.0, vmax=1.0)
    axes[0].set_title("Target")
    axes[0].axis("off")
    pred_im = axes[1].imshow(
        np.asarray(pred0_np, dtype=np.float32).reshape(p, p),
        cmap="gray",
        vmin=0.0,
        vmax=1.0,
    )
    axes[1].set_title("Predicted")
    axes[1].axis("off")
    _focus_figure_window(fig)
    _pump_figure_events(fig, pause_s=0.1)
    _maybe_save_live_plot(fig, 0)
    return fig, axes, pred_im


def maybe_update_plot(fig, pred_im, decoded_np, p, it, loss_val=None, img_l2_val=None):
    if fig is None or pred_im is None:
        return
    pred_im.set_data(decoded_np.reshape(p, p))
    if loss_val is not None and img_l2_val is not None:
        pred_im.axes.set_title(
            f"Predicted (iter={it})\nloss={loss_val:.3e}, img_l2={img_l2_val:.3e}"
        )
    else:
        pred_im.axes.set_title(f"Predicted (iter={it})")
    _focus_figure_window(fig)
    _pump_figure_events(fig, pause_s=0.05)
    _maybe_save_live_plot(fig, int(it))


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
    p_file = int(np.asarray(zf["p"]).reshape(())) if "p" in zf.files else p_expected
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
    if nz_expected is not None:
        if "z_latent" in zf.files:
            nz_file = (
                int(np.asarray(zf["latent_dim"]).reshape(()))
                if "latent_dim" in zf.files
                else int(np.asarray(zf["z_latent"]).reshape(-1).shape[0])
            )
            if nz_file != int(nz_expected):
                raise ValueError(
                    f"Resume latent_dim={nz_file} does not match VAE latent_dim={nz_expected}."
                )
        elif "z_final" in zf.files or "z0" in zf.files:
            key = "z_final" if "z_final" in zf.files else "z0"
            nz_file = int(np.asarray(zf[key]).reshape(-1).shape[0])
            if nz_file != int(nz_expected):
                raise ValueError(
                    f"Resume latent_dim={nz_file} does not match VAE latent_dim={nz_expected}."
                )
    return zf


def _resume_z_vector(zf: np.lib.npyio.NpzFile) -> np.ndarray:
    for key in ("z_latent", "z_final", "z", "z0", "x_final"):
        if key not in zf.files:
            continue
        z = np.asarray(zf[key], dtype=np.float64).reshape(-1)
        opt_file = _npz_scalar_str(zf, "opt_space", "latent")
        if key == "x_final" and opt_file == "pixel":
            continue
        if key == "z0" and z.size == 0:
            continue
        return z
    raise KeyError(
        "Resume file has no latent vector (expected z_latent, z_final, z, z0, or x_final for latent runs)."
    )


def _resume_conductivity_raw(zf: np.lib.npyio.NpzFile, p: int) -> np.ndarray:
    for key in ("conductivity_raw", "a_phys_raw", "pred_img_final", "start_img"):
        if key not in zf.files:
            continue
        a = np.asarray(zf[key], dtype=np.float64).reshape(-1)
        if a.size == p * p:
            return a.reshape(-1)
    if "a_final" in zf.files:
        a = np.asarray(zf["a_final"], dtype=np.float64).reshape(-1)
        if a.size == p * p:
            return a
    if "pred_img_hist" in zf.files:
        hist = np.asarray(zf["pred_img_hist"], dtype=np.float64)
        if hist.ndim == 2 and hist.shape[0] > 0 and hist.shape[1] == p * p:
            return hist[-1].reshape(-1)
    opt_file = _npz_scalar_str(zf, "opt_space", "latent")
    if opt_file == "pixel" and "x_final" in zf.files:
        return np.asarray(zf["x_final"], dtype=np.float64).reshape(-1)
    raise KeyError(
        "Resume file has no conductivity (expected conductivity_raw, pred_img_final, "
        "a_final, pred_img_hist, or x_final for pixel runs)."
    )


def encode_z_from_conductivity(
    a_phys: np.ndarray,
    model_obj,
    model_param_dtype,
) -> np.ndarray:
    a = np.asarray(a_phys, dtype=np.float32).reshape(1, -1)
    z = model_obj.encode(jnp.asarray(a, dtype=model_param_dtype))[0]
    return np.asarray(z, dtype=np.float32).reshape(-1)


def save_warmstart_resume(
    path: Path,
    *,
    x_opt: np.ndarray,
    z_latent: np.ndarray,
    conductivity_raw: np.ndarray,
    p: int,
    nz: int,
    opt_space: str,
    surrogate_type: str,
    fem_opt_space: str,
    n_iter_completed: int,
    n_iter_requested: int,
    loss_final: float,
    interrupted: bool,
    vae_model_path: Path,
    target_seed: int,
    init_seed: int,
    step_rule: str,
    optimizer: str,
    use_double_precision: bool,
) -> None:
    """Small checkpoint for restarting optimization on the next run."""
    a_raw = np.asarray(conductivity_raw, dtype=np.float32).reshape(p, p)
    np.savez_compressed(
        path,
        warmstart_version=np.int32(WARMSTART_VERSION),
        p=np.int64(p),
        latent_dim=np.int64(nz),
        opt_space=np.asarray(opt_space),
        surrogate_type=np.asarray(surrogate_type),
        fem_opt_space=np.asarray(fem_opt_space),
        x_final=np.asarray(x_opt, dtype=np.float32).reshape(-1),
        z_latent=np.asarray(z_latent, dtype=np.float32).reshape(-1),
        conductivity_raw=a_raw,
        pred_img_final=a_raw,
        n_iter_completed=np.int64(n_iter_completed),
        n_iter_requested=np.int64(n_iter_requested),
        interrupted=np.asarray(bool(interrupted)),
        loss_final=np.float32(loss_final),
        vae_model_path=np.asarray(str(vae_model_path)),
        target_seed=np.int64(target_seed),
        init_seed=np.int64(init_seed),
        step_rule=np.asarray(step_rule),
        optimizer=np.asarray(optimizer),
        use_double_precision=np.asarray(bool(use_double_precision)),
    )


def reconstruction_mat_path(target_seed: int, surrogate_type: str, override: str = "") -> Path:
    """Default MATLAB history file: reconstruction_tgt<seed>_<surrogate>.mat"""
    if str(override or "").strip():
        return Path(override)
    return Path(f"reconstruction_tgt{int(target_seed)}_{surrogate_type}.mat")


def initial_data_mat_path(target_seed: int, surrogate_type: str) -> Path:
    return Path(f"initial_data_tgt{int(target_seed)}_{surrogate_type}.mat")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--use-double-precision", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--target-seed", type=int, default=None, help="Seed for target ellipse generation (defaults to --seed).")
    parser.add_argument("--init-seed", type=int, default=None, help="Seed for initial latent guess z0 (defaults to --seed + 1).")
    parser.add_argument("--n-iter", type=int, default=500)

    parser.add_argument(
        "--optimizer",
        type=str,
        choices=["gd", "newton"],
        default="newton",
        help=(
            "gd: gradient descent with --step-rule (fixed or Armijo). "
            "newton: Newton–CG + Armijo line search (latent space only; nn/fem/elm)."
        ),
    )
    parser.add_argument("--eta", type=float, default=1e-2)
    parser.add_argument("--step-rule", type=str, choices=["fixed", "armijo"], default="armijo", help="Step-size rule: fixed step (eta) or Armijo backtracking line search.")
    parser.add_argument("--ls-alpha0", type=float, default=1e0, help="Initial trial step size for Armijo line search.")
    parser.add_argument("--ls-rho", type=float, default=0.5, help="Backtracking shrink factor (0,1) for Armijo line search.")
    parser.add_argument("--ls-c1", type=float, default=1e-4, help="Armijo sufficient decrease parameter (0,1).")
    parser.add_argument("--ls-max-steps", type=int, default=10, help="Maximum backtracking trials per iteration.")
    parser.add_argument("--ls-alpha-min", type=float, default=1e-6, help="Minimum step size before stopping backtracking.")
    parser.add_argument("--cg-tol", type=float, default=1e-6, help="Relative tolerance for CG solve of H p = -g (--optimizer newton).",)
    parser.add_argument("--cg-atol", type=float, default=0.0)
    parser.add_argument(
        "--cg-maxiter",
        type=int,
        default=50,
        help="Max CG iterations for Newton step.",
    )
    
    parser.add_argument(
        "--hessian-damping",
        type=float,
        default=0.0,
        help="Levenberg-style damping: solve (H + mu I) p = -g with mu >= 0 (--optimizer newton).",
    )

    parser.add_argument("--n-log", type=int, default=10)
    parser.add_argument("--matrices-path", type=str, default="Matrices_ellipse.npz") ###CHANGEEE
    parser.add_argument("--latent-network-path", type=str, default="Network_boundary_latent_ep10000.npz")
    parser.add_argument("--latent-elm-path", type=str, default="ELM_boundary_latent_final.npz")
    
    parser.add_argument("--surrogate-type", type=str, choices=["elm", "nn", "fem"], default="fem", help="Use latent ELM surrogate ('elm'), trained latent NN ('nn'), or no surrogate ('fem').")
    parser.add_argument("--fem-opt-space", type=str, choices=["latent", "pixel"], default="latent", help="When surrogate-type=fem: optimize in latent z or directly in pixel space a.")
    parser.add_argument(
        "--pixel-projection",
        type=str,
        choices=["clip01", "none", "nonnegative"],
        default="clip01",
        help="Projection for pixel-space optimization (--fem-opt-space pixel): clip01, nonnegative, or none.",
    )
    parser.add_argument(
        "--pixel-jump-reg-weight",
        type=float,
        default=0.01,
        help="Weight for pixel-jump regularization in pixel mode (--fem-opt-space pixel).",
    )
    parser.add_argument(
        "--pixel-jump-reg-type",
        type=str,
        choices=["l1", "l2"],
        default="l1",
        help="Pixel-jump penalty: l1 (Charbonnier-smoothed TV) or l2.",
    )
    parser.add_argument(
        "--pixel-jump-reg-eps",
        type=float,
        default=1e-6,
        help="Charbonnier epsilon for --pixel-jump-reg-type l1.",
    )
    
    parser.add_argument("--vae-model-path", type=str, required=True)
    parser.add_argument("--out", type=str, default="reconstruction_iterations.npz")
    
    parser.add_argument("--ellipse-a-min", type=float, default=0.17) #Use this for target 900, init 212340 and target seed 54068, init 1023 
    #parser.add_argument("--ellipse-a-min", type=float, default=0.12)
    #parser.add_argument("--ellipse-a-max", type=float, default=0.45) #Use this for target 900, init 212340 and target seed 54068, init 1023 
    parser.add_argument("--ellipse-a-max", type=float, default=0.2)
    
    #parser.add_argument("--ellipse-b-min", type=float, default=0.12) #Use this for target seed 54068, init 1023 and
    parser.add_argument("--ellipse-b-min", type=float, default=0.3) #Use this for target 900, init 212340
    parser.add_argument("--ellipse-b-max", type=float, default=0.45) #Use this for target 900, init 212340 and target seed 54068, init 1023 
    
    parser.add_argument("--z-init-std", type=float, default=1.0)
    parser.add_argument("--plot", action="store_true")
    parser.add_argument("--n-plot", type=int, default=10)
    parser.add_argument(
        "--plot-backend",
        type=str,
        default="",
        help=(
            "Matplotlib GUI backend for --plot (Qt5Agg recommended on WSL, else TkAgg). "
            "Install PyQt5 for Qt5Agg or python3-tk for TkAgg."
        ),
    )
    parser.add_argument(
        "--plot-save-dir",
        type=str,
        default="",
        help=(
            "Also write live plot PNG snapshots here (live_reconstruction_latest.png). "
            "Useful on WSL if the GUI window is blank or unresponsive."
        ),
    )
    parser.add_argument(
        "--mat-out",
        type=str,
        default="",
        help=(
            "MATLAB history export path. Default: reconstruction_tgt<target_seed>_<surrogate_type>.mat "
            "(see plot_inverse_reconstruction_pipeline.m)."
        ),
    )
    parser.add_argument(
        "--resume-npz",
        type=str,
        default="",
        help=(
            "Warm-start from a previous run's resume file (see --resume-out) or full "
            "reconstruction .npz. Loads z and/or conductivity and skips random z0."
        ),
    )
    parser.add_argument(
        "--resume-out",
        type=str,
        default="",
        help=(
            "Path for the compact warm-start checkpoint (z + conductivity). "
            "Written only when --surrogate-type nn (on completion and Ctrl+C). "
            "Default: <out-stem>_resume.npz."
        ),
    )
    args = parser.parse_args()
    set_live_plot_backend(str(args.plot_backend or "").strip() or None)
    set_live_plot_save_dir(str(args.plot_save_dir or "").strip() or None)
    out_path = Path(args.out)
    resume_out_path = (
        Path(args.resume_out)
        if str(args.resume_out or "").strip()
        else out_path.with_name(f"{out_path.stem}_resume.npz")
    )
    resume_in_path = Path(args.resume_npz) if str(args.resume_npz or "").strip() else None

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
    pixel_projection = str(args.pixel_projection)
    pixel_jump_reg_weight = float(args.pixel_jump_reg_weight)
    pixel_jump_reg_type = str(args.pixel_jump_reg_type)
    pixel_jump_reg_eps = float(args.pixel_jump_reg_eps)
    optimize_in_pixel = surrogate_type == "fem" and fem_opt_space == "pixel"
    use_pgd = optimize_in_pixel and pixel_projection in ("clip01", "nonnegative")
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

    base_seed = int(args.seed)
    target_seed = base_seed if args.target_seed is None else int(args.target_seed)
    init_seed = (base_seed + 1) if args.init_seed is None else int(args.init_seed)
    key_tgt = jax.random.PRNGKey(target_seed)
    key_init = jax.random.PRNGKey(init_seed)
    opt_space_name = "pixel" if (surrogate_type == "fem" and fem_opt_space == "pixel") else "latent"
    mat_out_path = reconstruction_mat_path(target_seed, surrogate_type, args.mat_out)
    init_mat_path = initial_data_mat_path(target_seed, surrogate_type)
    print(f"MATLAB history file: {mat_out_path.resolve()}")

    resume_zf = None
    resume_conductivity_raw: np.ndarray | None = None
    if resume_in_path is not None:
        resume_zf = load_warmstart_resume(
            resume_in_path,
            p_expected=p,
            opt_space_expected=opt_space_name,
            nz_expected=nz_vae,
        )
        print(f"Warm-start from {resume_in_path.resolve()}")
        ts_resume = (
            int(np.asarray(resume_zf["target_seed"]).reshape(()))
            if "target_seed" in resume_zf.files
            else None
        )
        if ts_resume is not None and ts_resume != target_seed:
            print(
                f"Warning: resume target_seed={ts_resume} differs from this run target_seed={target_seed}."
            )

    print("Generating target ellipse image...")
    grid_centers = make_pixel_centers(p).astype(dtype)
    ellipse_params = sample_ellipse_params(
        n_samples=1,
        a_range=(args.ellipse_a_min, args.ellipse_a_max),
        b_range=(args.ellipse_b_min, args.ellipse_b_max),
        key=key_tgt,
    ).astype(dtype)
    a_true = ellipse_images_from_params(grid_centers, ellipse_params)[0].astype(dtype)  # (Na,)
    if resume_zf is not None:
        if opt_space_name == "latent":
            try:
                z0 = jnp.asarray(_resume_z_vector(resume_zf), dtype=dtype)
                print(f"Resume latent z0: ||z0||={float(jnp.linalg.norm(z0)):.4f}")
            except KeyError:
                resume_conductivity_raw = _resume_conductivity_raw(resume_zf, p)
                z0 = jnp.asarray(
                    encode_z_from_conductivity(
                        resume_conductivity_raw,
                        model_obj,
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
        else:
            resume_conductivity_raw = _resume_conductivity_raw(resume_zf, p)
            z0 = args.z_init_std * jax.random.normal(key_init, (nz_vae,), dtype=dtype)
            print(
                "Resume pixel init from conductivity_raw: "
                f"(min={float(np.min(resume_conductivity_raw)):.4g}, "
                f"max={float(np.max(resume_conductivity_raw)):.4g})."
            )
    else:
        # z0 depends only on seed + VAE latent dimension (independent of surrogate type).
        z0 = args.z_init_std * jax.random.normal(key_init, (nz_vae,), dtype=dtype)

    if resume_conductivity_raw is not None and opt_space_name == "pixel":
        a0 = project_jax(
            jnp.asarray(resume_conductivity_raw, dtype=dtype).reshape(-1),
            pixel_projection,
        )
    elif resume_zf is not None and opt_space_name == "latent":
        a0 = jnp.asarray(
            model_obj.decode(jnp.asarray(z0, dtype=model_param_dtype)[None, :])[0],
            dtype=dtype,
        )
    else:
        a0 = 0 * jnp.asarray(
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
    np.savez_compressed(
        init_npz_path,
        target_img=np.asarray(a_true, dtype=dtype_np).reshape((p, p)),
        z0=np.asarray(z0, dtype=dtype_np),
        target_seed=np.asarray(target_seed, dtype=np.int32),
        init_seed=np.asarray(init_seed, dtype=np.int32),
        p=np.asarray(p, dtype=np.int32),
        vae_model_path=np.asarray(str(vae_model_path)),
        surrogate_type=np.asarray(surrogate_type),
        surrogate_path=np.asarray(str(surrogate_path)),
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

    def fem_boundary_loss_latent(z):
        """Decode z, solve full FEM, boundary misfit (objective for --surrogate-type fem latent)."""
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
            scalar_loss = fem_boundary_loss_latent
        else:
            # Optimize directly in pixel space a (decoder not used during iterations).

            def _fem_pixel_data_loss(a_vec):
                a_vec = jnp.asarray(a_vec, dtype=dtype)
                if a_cells is not None:
                    u_all = solve_system_multi_rhs_dense(a_cells, b_mat, m_vec, a_vec)
                else:
                    u_all = solve_system_multi_rhs_compact(
                        elements, grad_inner, coeff0, quad_coeff, pixel_idx, b_mat, m_vec, a_vec
                    )
                return boundary_loss_from_fem_solution(u_all, boundary_nodes_jax, m_boundary, u_obs)

            def scalar_loss(a_vec):
                data_loss = _fem_pixel_data_loss(a_vec)
                if pixel_jump_reg_weight > 0.0:
                    if pixel_jump_reg_type == "l2":
                        reg = pixel_jump_l2(a_vec, p)
                    else:
                        reg = pixel_jump_l1(a_vec, p, pixel_jump_reg_eps)
                    return data_loss + pixel_jump_reg_weight * reg
                return data_loss

    log_fem_loss = surrogate_type == "nn"
    fem_loss_fn = fem_boundary_loss_latent if log_fem_loss else None

    if surrogate_type == "fem":
        loss_fn = scalar_loss
        grad_fn = jax.grad(scalar_loss)
    else:
        loss_fn = jax.jit(scalar_loss)
        grad_fn = jax.jit(jax.grad(scalar_loss))
    opt_grad_fn = jax.grad(scalar_loss)

    n_iter = int(args.n_iter)
    optimizer = str(args.optimizer)
    eta = dtype_np(args.eta)
    step_rule = str(args.step_rule)
    ls_alpha0 = float(args.ls_alpha0)
    ls_rho = float(args.ls_rho)
    ls_c1 = float(args.ls_c1)
    ls_max_steps = max(1, int(args.ls_max_steps))
    ls_alpha_min = float(args.ls_alpha_min)
    cg_tol = float(args.cg_tol)
    cg_atol = float(args.cg_atol)
    cg_maxiter = int(args.cg_maxiter)
    hessian_damping = float(args.hessian_damping)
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
    if do_plot:
        try:
            _get_pyplot()
        except ImportError:
            print("matplotlib is not installed; disabling live plotting.")
            do_plot = False
        else:
            if not live_plot_backend_is_interactive():
                print(
                    f"Live plot disabled: matplotlib backend={live_plot_backend_name()!r} "
                    "is not interactive.\n"
                    "  WSL: ensure WSLg is enabled, or run: export DISPLAY=:0\n"
                    "  Or pass: --plot-backend Qt5Agg  (or TkAgg)"
                )
                do_plot = False
            else:
                print(f"Live plotting enabled (matplotlib backend={live_plot_backend_name()}).")
                if _running_under_wsl() and (live_plot_backend_name() or "").lower() == "tkagg":
                    print(
                        "  WSL note: TkAgg often shows a taskbar icon with no window. "
                        "Try --plot-backend Qt5Agg, or --plot-save-dir ./_live_plots"
                    )
                if _plot_save_dir is not None:
                    print(f"  Live plot snapshots -> {_plot_save_dir.resolve()}")

    if optimizer == "newton":
        if optimize_in_pixel:
            raise ValueError("--optimizer newton requires latent-space optimization (not --fem-opt-space pixel).")
        if step_rule == "fixed":
            print("Note: --optimizer newton uses Armijo line search along the Newton direction (--step-rule fixed is ignored).")
    z_curr = a0 if optimize_in_pixel else z0
    loss_hist = np.zeros((n_iter + 1,), dtype=dtype_np)
    img_l2_hist = np.zeros((n_iter + 1,), dtype=dtype_np)
    img_l2_rel_hist = np.zeros((n_iter + 1,), dtype=dtype_np)
    target_l2_norm = float(l2_image_norm(a_true, p))
    target_l2_denom = max(target_l2_norm, 1e-30)
    grad_norm_hist = np.zeros((n_iter + 1,), dtype=dtype_np)
    z_hist = np.zeros((n_iter + 1, (na if optimize_in_pixel else nz)), dtype=dtype_np)
    pred_img_hist = np.zeros((n_iter + 1, na), dtype=dtype_np)
    step_hist = np.zeros((n_iter + 1,), dtype=dtype_np)
    z_norm_hist = np.zeros((n_iter + 1,), dtype=dtype_np)
    newton_dir_norm_hist = np.zeros((n_iter + 1,), dtype=dtype_np)
    cg_dot_hist = np.zeros((n_iter + 1,), dtype=dtype_np)
    fem_loss_hist = np.zeros((n_iter + 1,), dtype=dtype_np) if log_fem_loss else None

    def decode_for_img_l2(z_vec):
        z_model = jnp.asarray(z_vec, dtype=model_param_dtype)[None, :]
        x_hat = model_obj.decode(z_model)[0]
        x_hat = jnp.asarray(x_hat, dtype=dtype)
        return l2_image_loss(x_hat, a_true, p)

    loss0 = loss_fn(z_curr)
    grad0 = opt_grad_fn(z_curr) if optimizer == "newton" else grad_fn(z_curr)
    if optimize_in_pixel:
        decoded0 = np.asarray(z_curr, dtype=np.float32)
        img_l20 = l2_image_loss(jnp.asarray(decoded0, dtype=dtype), a_true, p)
    else:
        img_l20 = decode_for_img_l2(z_curr)
        decoded0 = np.asarray(
            model_obj.decode(jnp.asarray(z_curr, dtype=model_param_dtype)[None, :])[0],
            dtype=np.float32,
        )
    loss_hist[0] = np.asarray(loss0, dtype=dtype_np)
    img_l2_hist[0] = np.asarray(img_l20, dtype=dtype_np)
    img_l2_rel_hist[0] = np.asarray(float(img_l20) / target_l2_denom, dtype=dtype_np)
    grad_norm_hist[0] = np.asarray(jnp.linalg.norm(grad0), dtype=dtype_np)
    z_hist[0] = np.asarray(z_curr, dtype=dtype_np)
    pred_img_hist[0] = np.asarray(decoded0, dtype=dtype_np).reshape(-1)
    step_hist[0] = np.asarray(0.0, dtype=dtype_np)
    z_norm_hist[0] = np.asarray(jnp.linalg.norm(z_curr), dtype=dtype_np)
    newton_dir_norm_hist[0] = np.asarray(0.0, dtype=dtype_np)
    cg_dot_hist[0] = np.asarray(0.0, dtype=dtype_np)
    fem_loss0 = None
    if log_fem_loss:
        fem_loss0 = float(fem_loss_fn(z_curr).block_until_ready())
        fem_loss_hist[0] = np.asarray(fem_loss0, dtype=dtype_np)

    if optimizer == "gd":
        if step_rule == "fixed":
            print(f"Optimizer: gradient descent | n_iter={n_iter}, eta={float(eta)}")
        else:
            print(
                "Optimizer: gradient descent + Armijo | "
                f"n_iter={n_iter}, alpha0={ls_alpha0}, rho={ls_rho}, c1={ls_c1}, "
                f"max_steps={ls_max_steps}, alpha_min={ls_alpha_min}"
            )
    else:
        print(
            "Optimizer: Newton–CG + Armijo | "
            f"n_iter={n_iter}, cg_tol={cg_tol}, cg_atol={cg_atol}, "
            f"cg_maxiter={cg_maxiter}, hessian_damping={hessian_damping}, "
            f"alpha0={ls_alpha0}, rho={ls_rho}, c1={ls_c1}, "
            f"max_steps={ls_max_steps}, alpha_min={ls_alpha_min}"
        )
    print(f"Surrogate type = {surrogate_type}")
    if optimize_in_pixel:
        print(f"Pixel-space optimization | projection={pixel_projection} | PGD={use_pgd}")
        if pixel_jump_reg_weight > 0.0:
            print(
                f"  pixel-jump reg: weight={pixel_jump_reg_weight:.3e}, "
                f"type={pixel_jump_reg_type}, eps={pixel_jump_reg_eps:.3e}"
            )
    if log_fem_loss:
        print("Logging fem_loss each iter (decode(z) -> FEM boundary misfit); loss_hist is NN surrogate loss.")
    print(f"Initial loss = {float(loss0):.6e}")
    if log_fem_loss:
        print(f"Initial fem_loss = {fem_loss0:.6e}")
    print(f"Initial img_l2 = {float(img_l20):.6e}")
    print(f"Initial img_l2_rel = {float(img_l2_rel_hist[0]):.6e} (||target||_L2 = {target_l2_norm:.6e})")
    iter0_msg = (
        f"iter {0:5d}/{n_iter} | loss={float(loss0):.6e} | "
        f"img_l2={float(img_l20):.6e} | img_l2_rel={float(img_l2_rel_hist[0]):.6e} | "
        f"||grad||={float(jnp.linalg.norm(grad0)):.6e} | "
        f"||x||={float(jnp.linalg.norm(z_curr)):.6e}"
    )
    if log_fem_loss:
        iter0_msg += f" | fem_loss={fem_loss0:.6e}"
    print(iter0_msg)

    fig, _, pred_im = maybe_init_plot(
        enabled=do_plot,
        a_true_np=np.asarray(a_true, dtype=np.float32),
        pred0_np=decoded0,
        p=p,
    )
    maybe_update_plot(fig, pred_im, decoded0, p, it=0, loss_val=float(loss0), img_l2_val=float(img_l20))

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
        },
    )
    print(f"Saved {init_npz_path.resolve()}")
    print(f"Saved {init_mat_path.resolve()}")

    def _conductivity_from_state(x) -> np.ndarray:
        if optimize_in_pixel:
            return np.asarray(x, dtype=dtype_np).reshape(-1)
        return np.asarray(
            model_obj.decode(jnp.asarray(x, dtype=model_param_dtype)[None, :])[0],
            dtype=dtype_np,
        ).reshape(-1)

    def _save_reconstruction_outputs(last_k: int, *, interrupted: bool = False) -> None:
        n_hist = int(last_k) + 1
        if n_hist < 1:
            return
        tag = " (partial, interrupted)" if interrupted else ""
        a_raw_final = _conductivity_from_state(z_curr)
        z_latent_final = (
            np.asarray(z_curr, dtype=dtype_np).reshape(-1)
            if not optimize_in_pixel
            else encode_z_from_conductivity(
                a_raw_final, model_obj, model_param_dtype
            )
        )
        loss_final = float(loss_hist[last_k])

        out_payload = dict(
            z0=np.asarray(z0, dtype=dtype_np),
            a0=np.asarray(a0, dtype=dtype_np),
            z_final=(
                np.asarray(z_curr, dtype=dtype_np)
                if not optimize_in_pixel
                else np.empty((0,), dtype=dtype_np)
            ),
            a_final=(
                np.asarray(z_curr, dtype=dtype_np)
                if optimize_in_pixel
                else np.empty((0,), dtype=dtype_np)
            ),
            z_latent=np.asarray(z_latent_final, dtype=dtype_np),
            conductivity_raw=np.asarray(a_raw_final, dtype=dtype_np).reshape(p, p),
            z_hist=z_hist[:n_hist],
            loss_hist=loss_hist[:n_hist],
            img_l2_hist=img_l2_hist[:n_hist],
            img_l2_rel_hist=img_l2_rel_hist[:n_hist],
            target_l2_norm=np.asarray(target_l2_norm, dtype=dtype_np),
            grad_norm_hist=grad_norm_hist[:n_hist],
            a_true=np.asarray(a_true, dtype=dtype_np),
            ellipse_params=np.asarray(ellipse_params[0], dtype=dtype_np),
            U_true_boundary=np.asarray(u_obs, dtype=dtype_np),
            boundary_nodes=np.asarray(boundary_nodes, dtype=np.int32),
            n_iter=np.asarray(n_iter, dtype=np.int32),
            n_iter_completed=np.asarray(last_k, dtype=np.int32),
            interrupted=np.asarray(interrupted),
            eta=np.asarray(eta, dtype=dtype_np),
            n_log=np.asarray(n_log, dtype=np.int32),
            use_double_precision=np.asarray(use_double_precision),
            vae_model_path=np.asarray(str(vae_model_path)),
            surrogate_type=np.asarray(surrogate_type),
            fem_opt_space=np.asarray(fem_opt_space),
            surrogate_path=np.asarray(str(surrogate_path) if surrogate_path else ""),
            pred_img_hist=pred_img_hist[:n_hist],
            step_hist=step_hist[:n_hist],
            z_norm_hist=z_norm_hist[:n_hist],
            newton_dir_norm_hist=newton_dir_norm_hist[:n_hist],
            cg_dot_hist=cg_dot_hist[:n_hist],
            optimizer=np.asarray(optimizer),
            cg_tol=np.asarray(cg_tol, dtype=dtype_np),
            cg_atol=np.asarray(cg_atol, dtype=dtype_np),
            cg_maxiter=np.asarray(cg_maxiter, dtype=np.int32),
            hessian_damping=np.asarray(hessian_damping, dtype=dtype_np),
            target_img=np.asarray(a_true, dtype=dtype_np).reshape((p, p)),
            start_img=np.asarray(decoded0, dtype=dtype_np).reshape((p, p)),
            pred_img_final=pred_img_hist[last_k].reshape((p, p)),
            target_seed=np.asarray(target_seed, dtype=np.int32),
            init_seed=np.asarray(init_seed, dtype=np.int32),
            opt_space=np.asarray(opt_space_name),
        )
        if surrogate_type == "nn":
            out_payload["resume_out"] = np.asarray(str(resume_out_path))
        if log_fem_loss:
            out_payload["fem_loss_hist"] = fem_loss_hist[:n_hist]

        try:
            np.savez_compressed(out_path, **out_payload)
            print(f"Saved {out_path.resolve()}{tag}")
        except Exception as exc:
            print(f"ERROR: failed to save {out_path}: {exc}")

        try:
            mat_payload = {
                "loss_hist": loss_hist[:n_hist],
                "img_l2_hist": img_l2_hist[:n_hist],
                "img_l2_rel_hist": img_l2_rel_hist[:n_hist],
                "target_l2_norm": np.asarray(target_l2_norm, dtype=dtype_np),
                "grad_norm_hist": grad_norm_hist[:n_hist],
                "z_hist": z_hist[:n_hist],
                "a_hist": (z_hist[:n_hist] if optimize_in_pixel else np.empty((0,), dtype=dtype_np)),
                "pred_img_hist": pred_img_hist[:n_hist],
                "step_hist": step_hist[:n_hist],
                "z_norm_hist": z_norm_hist[:n_hist],
                "newton_dir_norm_hist": newton_dir_norm_hist[:n_hist],
                "cg_dot_hist": cg_dot_hist[:n_hist],
                "optimizer": np.asarray([optimizer], dtype=object),
                "target_img": np.asarray(a_true, dtype=dtype_np).reshape((p, p)),
                "start_img": np.asarray(decoded0, dtype=dtype_np).reshape((p, p)),
                "pred_img_final": pred_img_hist[last_k].reshape((p, p)),
                "ellipse_params": np.asarray(ellipse_params[0], dtype=dtype_np),
                "n_iter": np.asarray(n_iter, dtype=np.int32),
                "n_iter_completed": np.asarray(last_k, dtype=np.int32),
                "interrupted": np.asarray(interrupted),
                "p": np.asarray(p, dtype=np.int32),
                "eta": np.asarray(eta, dtype=dtype_np),
                "iter_idx": np.arange(n_hist, dtype=np.int32),
                "surrogate_type": np.asarray([surrogate_type], dtype=object),
                "fem_opt_space": np.asarray([fem_opt_space], dtype=object),
                "target_seed": np.asarray(target_seed, dtype=np.int32),
                "init_seed": np.asarray(init_seed, dtype=np.int32),
                "img_l2_pixel_area": np.asarray((2.0 / float(p)) ** 2, dtype=dtype_np),
            }
            if log_fem_loss:
                mat_payload["fem_loss_hist"] = fem_loss_hist[:n_hist]
            savemat(mat_out_path, mat_payload)
            print(f"Saved {mat_out_path.resolve()}{tag}")
        except Exception as exc:
            print(f"ERROR: failed to save {mat_out_path}: {exc}")

        try:
            if surrogate_type == "nn":
                save_warmstart_resume(
                    resume_out_path,
                    x_opt=np.asarray(z_curr, dtype=dtype_np).reshape(-1),
                    z_latent=z_latent_final,
                    conductivity_raw=a_raw_final,
                    p=p,
                    nz=nz_vae,
                    opt_space=opt_space_name,
                    surrogate_type=surrogate_type,
                    fem_opt_space=fem_opt_space,
                    n_iter_completed=last_k,
                    n_iter_requested=n_iter,
                    loss_final=loss_final,
                    interrupted=interrupted,
                    vae_model_path=vae_model_path,
                    target_seed=target_seed,
                    init_seed=init_seed,
                    step_rule=step_rule,
                    optimizer=optimizer,
                    use_double_precision=use_double_precision,
                )
                print(f"Saved warm-start resume: {resume_out_path.resolve()}{tag}")
        except Exception as exc:
            print(f"ERROR: failed to save warm-start {resume_out_path}: {exc}")

    last_completed_iter = 0
    interrupted_run = False
    try:
        for k in range(1, n_iter + 1):
            if optimizer == "gd":
                loss_prev = loss_fn(z_curr)
                g = grad_fn(z_curr)
                g_sq = float(jnp.vdot(g, g))

                if step_rule == "fixed":
                    step_k = float(eta)
                    z_next = z_curr - step_k * g
                    if use_pgd:
                        z_next = project_jax(z_next, pixel_projection)
                    loss_k = loss_fn(z_next)
                else:
                    alpha = ls_alpha0
                    rhs_coeff = ls_c1 * g_sq
                    z_next = z_curr
                    loss_k = loss_prev
                    accepted = False
                    for _ in range(ls_max_steps):
                        z_trial = z_curr - alpha * g
                        if use_pgd:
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
                        if use_pgd:
                            z_next = project_jax(z_next, pixel_projection)
                        loss_k = loss_fn(z_next)
                z_curr = z_next
                grad_norm_k = jnp.linalg.norm(g)
                newton_dir_norm_hist[k] = np.asarray(0.0, dtype=dtype_np)
                cg_dot_hist[k] = np.asarray(0.0, dtype=dtype_np)
            elif optimizer == "newton":
                loss_prev = loss_fn(z_curr)
                g = opt_grad_fn(z_curr)

                def hvp(v):
                    _, hv = jax.jvp(opt_grad_fn, (z_curr,), (v,))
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
                grad_norm_k = jnp.linalg.norm(g)
                newton_dir_norm_hist[k] = np.asarray(jnp.linalg.norm(p_newton), dtype=dtype_np)
                cg_dot_hist[k] = np.asarray(float(jnp.real(jnp.vdot(g, p_newton))), dtype=dtype_np)
            else:
                raise ValueError(f"Unknown optimizer: {optimizer}")
            if optimize_in_pixel:
                decoded_k = np.asarray(z_curr, dtype=dtype_np)
            else:
                z_model_k = jnp.asarray(z_curr, dtype=model_param_dtype)[None, :]
                decoded_k = np.asarray(model_obj.decode(z_model_k)[0], dtype=dtype_np)
            img_l2_k = l2_image_loss(jnp.asarray(decoded_k, dtype=dtype), a_true, p)
            img_l2_rel_k = float(img_l2_k) / target_l2_denom

            loss_hist[k] = np.asarray(loss_k, dtype=dtype_np)
            img_l2_hist[k] = np.asarray(img_l2_k, dtype=dtype_np)
            img_l2_rel_hist[k] = np.asarray(img_l2_rel_k, dtype=dtype_np)
            grad_norm_hist[k] = np.asarray(grad_norm_k, dtype=dtype_np)
            z_hist[k] = np.asarray(z_curr, dtype=dtype_np)
            pred_img_hist[k] = decoded_k.reshape(-1)
            step_hist[k] = np.asarray(step_k, dtype=dtype_np)
            z_norm_hist[k] = np.asarray(jnp.linalg.norm(z_curr), dtype=dtype_np)
            fem_loss_k = None
            if log_fem_loss:
                fem_loss_k = float(fem_loss_fn(z_curr).block_until_ready())
                fem_loss_hist[k] = np.asarray(fem_loss_k, dtype=dtype_np)

            if k % n_log == 0 or k == 1 or k == n_iter:
                fem_note = f" | fem_loss={fem_loss_k:.6e}" if log_fem_loss else ""
                if optimizer == "newton":
                    print(
                        f"iter {k:5d}/{n_iter} | loss={float(loss_k):.6e}{fem_note} | "
                        f"img_l2={float(img_l2_k):.6e} | img_l2_rel={img_l2_rel_k:.6e} | ||grad||={float(grad_norm_k):.6e} | "
                        f"step={float(step_k):.3e} | "
                        f"||p||={float(newton_dir_norm_hist[k]):.6e} | "
                        f"g·p={float(cg_dot_hist[k]):.6e} | "
                        f"||x||={float(jnp.linalg.norm(z_curr)):.6e}"
                    )
                else:
                    print(
                        f"iter {k:5d}/{n_iter} | loss={float(loss_k):.6e}{fem_note} | "
                        f"img_l2={float(img_l2_k):.6e} | img_l2_rel={img_l2_rel_k:.6e} | ||grad||={float(grad_norm_k):.6e} | "
                        f"step={float(step_k):.3e} | ||x||={float(jnp.linalg.norm(z_curr)):.6e}"
                    )

            # Keep iter=0 visible as true initial frame; do not auto-refresh at k=1.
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
        try:
            plt = _get_pyplot()
            _focus_figure_window(fig)
            plt.ioff()
            plt.show(block=True)
        except ImportError:
            pass


if __name__ == "__main__":
    main()
