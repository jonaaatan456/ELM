from pathlib import Path
import argparse
import re
import time

import jax
import jax.numpy as jnp
import numpy as np
import equinox as eqx

from autoencoder_shared import DiskAEModel
from train_autoencoder import (
    init_conv_vae,
    vae_forward_conv,
    binary_cross_entropy,
    mse_loss,
    beta_anneal,
    learning_rate_decay,
    save_model_checkpoint,
    save_loss_history_mat,
    save_val_loss_history_mat,
)

try:
    import matplotlib.pyplot as plt
except ImportError:  # pragma: no cover
    plt = None


def _draw_disk(mask: np.ndarray, cx: float, cy: float, radius: float) -> None:
    p = mask.shape[0]
    x0 = max(0, int(np.floor(cx - radius)))
    x1 = min(p - 1, int(np.ceil(cx + radius)))
    y0 = max(0, int(np.floor(cy - radius)))
    y1 = min(p - 1, int(np.ceil(cy + radius)))
    rr2 = radius * radius
    for x in range(x0, x1 + 1):
        dx2 = (x - cx) * (x - cx)
        for y in range(y0, y1 + 1):
            if dx2 + (y - cy) * (y - cy) <= rr2:
                mask[x, y] = 1.0


def _segment_exit_in_box(
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    lo: float = 0.0,
    hi: float | None = None,
) -> tuple[float, float] | None:
    """First point where segment (x0,y0)->(x1,y1) leaves [lo, hi]^2; None if endpoint stays inside."""
    if hi is None:
        raise ValueError("hi is required")
    dx = x1 - x0
    dy = y1 - y0
    t_enter, t_exit = 0.0, 1.0
    for p, dp, pmin, pmax in ((x0, dx, lo, hi), (y0, dy, lo, hi)):
        if abs(dp) < 1e-12:
            if p < pmin or p > pmax:
                return None
            continue
        ta = (pmin - p) / dp
        tb = (pmax - p) / dp
        t_near, t_far = min(ta, tb), max(ta, tb)
        t_enter = max(t_enter, t_near)
        t_exit = min(t_exit, t_far)
    if t_enter > t_exit or t_exit >= 1.0:
        return None
    t_hit = max(t_exit, 0.0)
    return (x0 + t_hit * dx, y0 + t_hit * dy)


def _stamp_line_segment(
    mask: np.ndarray,
    x0: float, y0: float,
    x1: float, y1: float,
    half_width: float,
) -> None:
    """Stamp disks along a straight line segment from (x0,y0) to (x1,y1)."""
    dx = x1 - x0
    dy = y1 - y0
    length = np.sqrt(dx * dx + dy * dy)
    n_stamps = max(2, int(np.ceil(length / (half_width * 0.5))))
    for t in np.linspace(0.0, 1.0, n_stamps):
        cx = x0 + t * dx
        cy = y0 + t * dy
        _draw_disk(mask, cx, cy, half_width)


def _grow_polyline(
    mask: np.ndarray,
    x: float, y: float, theta: float,
    n_steps: int,
    segment_len_px: float,
    crack_width_px: float,
    p: int,
    rng: np.random.Generator,
    angle_std: float = 0.25,
    segment_len_range: tuple[float, float] | None = None,
) -> int:
    """Grow a polyline crack from (x,y) in direction theta.

    Per-step heading jitter: ``theta += N(0, angle_std)``. Set ``angle_std=0`` for straight polylines.

    If ``segment_len_range`` is set, each step uses ``Uniform(min, max)`` length; otherwise
    every step uses the fixed ``segment_len_px``.

    Returns the number of unused steps (remaining when the crack left the domain).
    """
    half_w = max(0.5, crack_width_px / 2.0)
    jitter = max(0.0, float(angle_std))
    if segment_len_range is not None:
        seg_min, seg_max = float(segment_len_range[0]), float(segment_len_range[1])
        if seg_max < seg_min:
            seg_min, seg_max = seg_max, seg_min
        seg_min = max(1e-6, seg_min)
        seg_max = max(seg_min, seg_max)
    else:
        seg_min = seg_max = float(segment_len_px)

    for step in range(n_steps):
        if jitter > 0.0:
            theta += rng.normal(0.0, jitter)
        step_len = seg_min if seg_min == seg_max else float(rng.uniform(seg_min, seg_max))
        x_new = x + step_len * np.cos(theta)
        y_new = y + step_len * np.sin(theta)
        hi = float(p - 1)
        if x_new < 0.0 or x_new > hi or y_new < 0.0 or y_new > hi:
            hit = _segment_exit_in_box(x, y, x_new, y_new, lo=0.0, hi=hi)
            if hit is not None:
                _stamp_line_segment(mask, x, y, hit[0], hit[1], half_w)
            return n_steps - step - 1
        _stamp_line_segment(mask, x, y, x_new, y_new, half_w)
        x, y = x_new, y_new
    return 0


def generate_crack_mask(
    p: int,
    n_cracks: int,
    crack_width_px: float,
    segment_len_px: float,
    n_steps_range: tuple[int, int],
    rng: np.random.Generator,
    angle_std: float = 0.25,
) -> np.ndarray:
    """Generate a random polyline crack mask. Grows from the other end on boundary escape."""
    mask = np.zeros((p, p), dtype=np.float32)
    n_steps_min, n_steps_max = n_steps_range
    n_steps_min = max(1, int(n_steps_min))
    n_steps_max = max(n_steps_min, int(n_steps_max))

    for _ in range(max(1, int(n_cracks))):
        x0 = rng.uniform(0.0, p - 1.0)
        y0 = rng.uniform(0.0, p - 1.0)
        theta = rng.uniform(0.0, 2.0 * np.pi)
        n_steps = int(rng.integers(n_steps_min, n_steps_max + 1))

        remaining = _grow_polyline(
            mask, x0, y0, theta, n_steps,
            segment_len_px, crack_width_px, p, rng,
            angle_std=angle_std,
        )
        if remaining > 0:
            _grow_polyline(
                mask, x0, y0, theta + np.pi, remaining,
                segment_len_px, crack_width_px, p, rng,
                angle_std=angle_std,
            )

    return mask


def generate_crack_mask_polyline_variable(
    p: int,
    n_cracks: int,
    crack_width_px: float,
    segment_len_range: tuple[float, float],
    n_steps_range: tuple[int, int],
    rng: np.random.Generator,
    angle_std: float = 0.25,
) -> np.ndarray:
    """Polyline random walk like ``generate_crack_mask``, with per-step segment length.

    Each step advances by ``Uniform(segment_len_range[0], segment_len_range[1])`` pixels
    (same boundary-exit / reverse-growth logic as the fixed-length polyline model).
    """
    mask = np.zeros((p, p), dtype=np.float32)
    n_steps_min, n_steps_max = n_steps_range
    n_steps_min = max(1, int(n_steps_min))
    n_steps_max = max(n_steps_min, int(n_steps_max))
    seg_range = (float(segment_len_range[0]), float(segment_len_range[1]))

    for _ in range(max(1, int(n_cracks))):
        x0 = rng.uniform(0.0, p - 1.0)
        y0 = rng.uniform(0.0, p - 1.0)
        theta = rng.uniform(0.0, 2.0 * np.pi)
        n_steps = int(rng.integers(n_steps_min, n_steps_max + 1))

        remaining = _grow_polyline(
            mask, x0, y0, theta, n_steps,
            0.0, crack_width_px, p, rng,
            angle_std=angle_std,
            segment_len_range=seg_range,
        )
        if remaining > 0:
            _grow_polyline(
                mask, x0, y0, theta + np.pi, remaining,
                0.0, crack_width_px, p, rng,
                angle_std=angle_std,
                segment_len_range=seg_range,
            )

    return mask


def generate_crack_mask_segments(
    p: int,
    n_cracks: int,
    crack_width_px: float,
    n_vertices_range: tuple[int, int],
    rng: np.random.Generator,
    segment_len_range: tuple[float, float] = (8.0, 25.0),
    angle_std: float = 0.6,
) -> np.ndarray:
    """Generate cracks as random polylines with straight segments between vertices."""
    mask = np.zeros((p, p), dtype=np.float32)
    nv_min, nv_max = n_vertices_range
    nv_min = max(2, int(nv_min))
    nv_max = max(nv_min, int(nv_max))
    seg_min, seg_max = segment_len_range

    half_w = max(0.5, crack_width_px / 2.0)

    for _ in range(max(1, int(n_cracks))):
        n_verts = int(rng.integers(nv_min, nv_max + 1))
        vx = rng.uniform(0.0, p - 1.0)
        vy = rng.uniform(0.0, p - 1.0)
        theta = rng.uniform(0.0, 2.0 * np.pi)

        vertices = [(vx, vy)]
        for _ in range(n_verts - 1):
            seg_len = rng.uniform(seg_min, seg_max)
            theta += rng.normal(0.0, angle_std)
            nx = vx + seg_len * np.cos(theta)
            ny = vy + seg_len * np.sin(theta)
            hi = float(p - 1)
            if nx < 0.0 or nx > hi or ny < 0.0 or ny > hi:
                hit = _segment_exit_in_box(vx, vy, nx, ny, lo=0.0, hi=hi)
                if hit is not None:
                    nx, ny = hit
                else:
                    nx = np.clip(nx, 0.0, hi)
                    ny = np.clip(ny, 0.0, hi)
            vertices.append((nx, ny))
            vx, vy = nx, ny

        for i in range(len(vertices) - 1):
            ax, ay = vertices[i]
            bx, by = vertices[i + 1]
            _stamp_line_segment(mask, ax, ay, bx, by, half_w)

    return mask


def generate_crack_mask_realistic(
    p: int,
    n_cracks: int,
    crack_width_px: float,
    segment_len_px: float,
    n_steps_range: tuple[int, int],
    rng: np.random.Generator,
    branch_prob: float = 0.06,
) -> np.ndarray:
    """Generate more realistic crack masks with persistence and occasional branching."""
    mask = np.zeros((p, p), dtype=np.float32)
    n_steps_min, n_steps_max = n_steps_range
    n_steps_min = max(1, int(n_steps_min))
    n_steps_max = max(n_steps_min, int(n_steps_max))
    branch_prob = float(np.clip(branch_prob, 0.0, 0.4))

    active: list[tuple[float, float, float, int, float]] = []
    for _ in range(max(1, int(n_cracks))):
        x0 = rng.uniform(0.1 * (p - 1.0), 0.9 * (p - 1.0))
        y0 = rng.uniform(0.1 * (p - 1.0), 0.9 * (p - 1.0))
        th0 = rng.uniform(0.0, 2.0 * np.pi)
        n0 = int(rng.integers(n_steps_min, n_steps_max + 1))
        active.append((x0, y0, th0, n0, 1.0))

    while active:
        x, y, theta, n_left, w_scale = active.pop()
        for _ in range(max(0, n_left)):
            w_scale = np.clip(w_scale + rng.normal(0.0, 0.02), 0.65, 1.35)
            local_width = max(1.0, crack_width_px * w_scale)
            _draw_disk(mask, x, y, local_width / 2.0)

            theta += rng.normal(0.0, 0.12)
            if rng.random() < 0.08:
                theta += rng.normal(0.0, 0.45)

            x_new = x + segment_len_px * np.cos(theta)
            y_new = y + segment_len_px * np.sin(theta)

            if x_new < 0.0 or x_new > p - 1.0:
                theta = np.pi - theta
                x_new = np.clip(x_new, 0.0, p - 1.0)
            if y_new < 0.0 or y_new > p - 1.0:
                theta = -theta
                y_new = np.clip(y_new, 0.0, p - 1.0)

            if n_left > 8 and rng.random() < branch_prob:
                b_theta = theta + rng.normal(0.0, 0.55)
                b_steps = max(6, int(n_left * rng.uniform(0.35, 0.65)))
                b_scale = np.clip(w_scale * rng.uniform(0.7, 0.95), 0.5, 1.0)
                active.append((x_new, y_new, b_theta, b_steps, b_scale))

            x, y = x_new, y_new
            n_left -= 1
            if n_left <= 0:
                break

    return mask


def generate_grf_sample(
    p: int,
    corr_len_px: float,
    sigma: float,
    abs_clip: float | None,
    rng: np.random.Generator,
    conductivity_offset: float = 0.0,
) -> np.ndarray:
    white = rng.normal(0.0, 1.0, size=(p, p))
    kx = 2.0 * np.pi * np.fft.fftfreq(p)
    ky = 2.0 * np.pi * np.fft.fftfreq(p)
    kxx, kyy = np.meshgrid(kx, ky, indexing="ij")
    k2 = kxx * kxx + kyy * kyy
    filt = np.exp(-0.5 * (corr_len_px * corr_len_px) * k2)
    field = np.fft.ifft2(np.fft.fft2(white) * filt).real
    field = field - field.mean()
    std = field.std()
    if std > 0:
        field = field / std
    field = sigma * field
    if abs_clip is not None:
        field = np.clip(field, -abs_clip, abs_clip)
    return field + conductivity_offset


def generate_kl_grf_sample(
    p: int,
    corr_len_px: float,
    sigma: float,
    kl_rank: int,
    abs_clip: float | None,
    rng: np.random.Generator,
    conductivity_offset: float = 0.0,
) -> np.ndarray:
    """Generate one GRF sample from a truncated KL expansion of Fourier modes."""
    kx = 2.0 * np.pi * np.fft.fftfreq(p)
    ky = 2.0 * np.pi * np.fft.fftfreq(p)
    kxx, kyy = np.meshgrid(kx, ky, indexing="ij")
    k2 = kxx * kxx + kyy * kyy
    spec = np.exp(-0.5 * (corr_len_px * corr_len_px) * k2)
    spec[0, 0] = 0.0

    flat_idx = np.argsort(spec.ravel())[::-1]
    rank_eff = max(1, min(int(kl_rank), p * p))
    keep = flat_idx[:rank_eff]

    coeff_hat = np.zeros((p, p), dtype=np.complex128)
    for idx in keep:
        i, j = np.unravel_index(int(idx), (p, p))
        amp = np.sqrt(float(spec[i, j]))
        if amp <= 0.0:
            continue
        coeff_hat[i, j] = amp * (rng.normal() + 1j * rng.normal()) / np.sqrt(2.0)

    coeff_hat = 0.5 * (coeff_hat + np.conj(np.flip(np.flip(coeff_hat, axis=0), axis=1)))
    field = np.fft.ifft2(coeff_hat).real
    field = field - field.mean()
    std = field.std()
    if std > 0:
        field = field / std
    field = sigma * field
    if abs_clip is not None:
        field = np.clip(field, -abs_clip, abs_clip)
    return field + conductivity_offset


def build_covariance_kl_basis(
    p: int,
    corr_len_px: float,
    kl_rank: int,
    jitter: float = 1e-8,
) -> tuple[np.ndarray, np.ndarray]:
    """Truncated KL basis from explicit squared-exponential covariance eigendecomposition."""
    coords = np.stack(np.meshgrid(np.arange(p), np.arange(p), indexing="ij"), axis=-1)
    coords = coords.reshape((-1, 2)).astype(np.float64)
    diffs = coords[:, None, :] - coords[None, :, :]
    dist2 = np.sum(diffs * diffs, axis=-1)
    ell = max(float(corr_len_px), 1e-8)
    cov = np.exp(-0.5 * dist2 / (ell * ell))
    cov = cov + float(jitter) * np.eye(cov.shape[0], dtype=np.float64)

    evals, evecs = np.linalg.eigh(cov)
    idx = np.argsort(evals)[::-1]
    rank_eff = max(1, min(int(kl_rank), p * p))
    idx = idx[:rank_eff]
    lam = np.maximum(evals[idx], 0.0)
    phi = evecs[:, idx]
    return lam, phi


def generate_kl_eig_grf_sample(
    p: int,
    sigma: float,
    abs_clip: float | None,
    rng: np.random.Generator,
    kl_evals: np.ndarray,
    kl_evecs: np.ndarray,
    conductivity_offset: float = 0.0,
) -> np.ndarray:
    """One GRF sample via truncated covariance KL eigenpairs."""
    rank_eff = int(kl_evals.shape[0])
    xi = rng.normal(0.0, 1.0, size=(rank_eff,))
    coeffs = np.sqrt(np.maximum(kl_evals, 0.0)) * xi
    field = (kl_evecs @ coeffs).reshape((p, p))
    field = field - field.mean()
    field_std = field.std()
    if field_std > 0:
        field = field / field_std
    field = sigma * field
    if abs_clip is not None:
        field = np.clip(field, -abs_clip, abs_clip)
    return field + conductivity_offset


def generate_background_sample(
    *,
    background_model: str,
    p: int,
    corr_len_px: float,
    sigma: float,
    kl_rank: int,
    abs_clip: float | None,
    rng: np.random.Generator,
    conductivity_offset: float,
    kl_evals: np.ndarray | None,
    kl_evecs: np.ndarray | None,
) -> np.ndarray:
    """Draw one physical background field (before combining with cracks)."""
    if background_model == "none":
        # Uniform conductivity at the same offset used for GRF samples (no random field).
        return np.full((p, p), float(conductivity_offset), dtype=np.float64)
    if background_model == "kl_grf":
        return generate_kl_grf_sample(
            p=p,
            corr_len_px=corr_len_px,
            sigma=sigma,
            kl_rank=kl_rank,
            abs_clip=abs_clip,
            rng=rng,
            conductivity_offset=conductivity_offset,
        )
    if background_model == "kl_eig":
        if kl_evals is None or kl_evecs is None:
            raise ValueError("kl_eig requires kl_evals and kl_evecs")
        return generate_kl_eig_grf_sample(
            p=p,
            sigma=sigma,
            abs_clip=abs_clip,
            rng=rng,
            kl_evals=kl_evals,
            kl_evecs=kl_evecs,
            conductivity_offset=conductivity_offset,
        )
    return generate_grf_sample(
        p=p,
        corr_len_px=corr_len_px,
        sigma=sigma,
        abs_clip=abs_clip,
        rng=rng,
        conductivity_offset=conductivity_offset,
    )


def combine_background_and_cracks(
    background: np.ndarray,
    crack_mask: np.ndarray,
    crack_strength: float,
    crack_mode: str,
) -> np.ndarray:
    if crack_mode == "subtractive":
        raw = background - crack_strength * crack_mask
    elif crack_mode == "replace_low":
        raw = background * (1.0 - crack_mask) + (-crack_strength) * crack_mask
    elif crack_mode == "replace_high":
        raw = background * (1.0 - crack_mask) + crack_strength * crack_mask
    else:
        raise ValueError(f"Unknown crack_mode: {crack_mode}")
    return raw


def _cfg_scalar(x):
    """Unpack numpy scalars / 0-d arrays from checkpoint metadata."""
    try:
        a = np.asarray(x)
        if a.shape == ():
            return a.item()
    except Exception:
        pass
    return x


def _normalize_checkpoint_path(path: Path | str) -> Path:
    """Resolve checkpoint sidecar paths (handles WSL ``/mnt/c/...`` on Windows)."""
    p = Path(path).expanduser()
    if p.is_file():
        return p.resolve()
    s = str(path).replace("\\", "/")
    if s.startswith("/mnt/c/"):
        win = Path("C:/" + s[7:])
        if win.is_file():
            return win.resolve()
    if len(s) > 2 and s[1] == ":":
        win = Path(s)
        if win.is_file():
            return win.resolve()
    return p


def training_prefix_from_model_checkpoint(model_path: Path | str) -> str:
    """``grf_crack_vae_model.npz`` / ``..._model_ep20000.npz`` -> ``grf_crack_vae``."""
    stem = Path(model_path).stem
    return re.sub(r"_model(_ep\d+)?$", "", stem)


def resolve_training_fixed_background_npz(
    model_path: Path | str,
    model_cfg: dict | None = None,
    dataset_config: dict | None = None,
    cli_path: str = "",
) -> Path | None:
    """Locate ``{save_prefix}_fixed_background.npz`` written when training starts."""
    model_path = Path(model_path)
    model_cfg = model_cfg if isinstance(model_cfg, dict) else {}
    dc = dataset_config if isinstance(dataset_config, dict) else {}

    candidates: list[Path] = []
    if str(cli_path or "").strip():
        candidates.append(_normalize_checkpoint_path(cli_path))
    for src in (dc, model_cfg):
        pth = str(src.get("fixed_background_path", "") or "").strip()
        if pth:
            candidates.append(_normalize_checkpoint_path(pth))
    prefix = training_prefix_from_model_checkpoint(model_path)
    candidates.append(model_path.with_name(f"{prefix}_fixed_background.npz"))
    if model_path.parent.is_dir():
        candidates.extend(sorted(model_path.parent.glob("*_fixed_background.npz")))

    seen: set[str] = set()
    for cand in candidates:
        cand_norm = _normalize_checkpoint_path(cand)
        key = str(cand_norm.resolve()) if cand_norm.is_file() else str(cand_norm)
        if key in seen:
            continue
        seen.add(key)
        if cand_norm.is_file():
            return cand_norm.resolve()
    return None


def regenerate_training_shared_background(gen_args) -> np.ndarray:
    """Same single GRF background as ``build_dataset`` with ``--fixed-background``."""
    p = int(gen_args.p)
    background_model = str(gen_args.background_model)
    abs_clip = None if gen_args.grf_abs_clip is None else max(0.0, float(gen_args.grf_abs_clip))
    offset = float(gen_args.base_conductivity) + (0.0 if abs_clip is None else abs_clip)

    kl_evals = kl_evecs = None
    if background_model == "kl_eig":
        kl_evals, kl_evecs = build_covariance_kl_basis(
            p=p,
            corr_len_px=float(gen_args.corr_len_px),
            kl_rank=int(gen_args.kl_rank),
        )

    bg_seed = (
        int(gen_args.fixed_background_seed)
        if getattr(gen_args, "fixed_background_seed", None) is not None
        else int(gen_args.seed)
    )
    rng_bg = np.random.default_rng(bg_seed)
    return generate_background_sample(
        background_model=background_model,
        p=p,
        corr_len_px=float(gen_args.corr_len_px),
        sigma=float(gen_args.sigma),
        kl_rank=int(gen_args.kl_rank),
        abs_clip=abs_clip,
        rng=rng_bg,
        conductivity_offset=offset,
        kl_evals=kl_evals,
        kl_evecs=kl_evecs,
    ).astype(np.float32)


def load_training_shared_background(
    gen_args,
    model_path: Path | str,
    model_cfg: dict | None = None,
    dataset_config: dict | None = None,
    cli_npz: str = "",
) -> tuple[np.ndarray, str, str]:
    """
    Load (or exactly regenerate) the shared training background.

    Returns ``(background[p,p], npz_path_or_empty, description)`` and sets
    ``gen_args.fixed_background`` / ``gen_args.fixed_background_npz`` for ``build_dataset``.
    """
    model_cfg = model_cfg if isinstance(model_cfg, dict) else {}
    dc = dataset_config if isinstance(dataset_config, dict) else {}
    p = int(gen_args.p)

    npz_path = resolve_training_fixed_background_npz(
        model_path, model_cfg=model_cfg, dataset_config=dc, cli_path=cli_npz
    )
    if npz_path is not None:
        z = np.load(npz_path, allow_pickle=False)
        bg = np.asarray(z["background"], dtype=np.float32).reshape(p, p)
        gen_args.fixed_background_npz = str(npz_path)
        gen_args.fixed_background = True
        return bg, str(npz_path), f"loaded {npz_path.name}"

    used_fixed = bool(dc.get("use_fixed_background", model_cfg.get("use_fixed_background", False)))
    if used_fixed:
        if "fixed_background_seed" in dc and getattr(gen_args, "fixed_background_seed", None) is None:
            gen_args.fixed_background_seed = int(_cfg_scalar(dc["fixed_background_seed"]))
        bg = regenerate_training_shared_background(gen_args)
        gen_args.fixed_background = True
        gen_args.fixed_background_npz = ""
        expected = Path(model_path).with_name(
            f"{training_prefix_from_model_checkpoint(model_path)}_fixed_background.npz"
        )
        hint = f" (expected file: {expected})"
        return (
            bg,
            "",
            f"regenerated with fixed_background_seed={getattr(gen_args, 'fixed_background_seed', gen_args.seed)}{hint}",
        )

    raise FileNotFoundError(
        "Training shared background not found.\n"
        f"  Model checkpoint: {Path(model_path).resolve()}\n"
        f"  Looked for: {training_prefix_from_model_checkpoint(model_path)}_fixed_background.npz "
        f"next to the model and paths in the checkpoint.\n"
        "Train with --fixed-background (saves *_fixed_background.npz) or pass "
        "--fixed-background-npz explicitly."
    )


def build_dataset_config(args, *, fixed_bg_path_str: str = "") -> dict:
    """Serializable GRF+crack dataset knobs (saved in VAE ``model_config`` for inverse/diffusion sync)."""
    abs_clip = getattr(args, "grf_abs_clip", None)
    abs_clip_f = None if abs_clip is None else float(abs_clip)
    offset = float(args.base_conductivity) + (
        0.0 if abs_clip_f is None else max(0.0, abs_clip_f)
    )
    fixed_npz_cli = str(getattr(args, "fixed_background_npz", "") or "").strip()
    use_fixed = bool(getattr(args, "fixed_background", False)) or bool(
        fixed_bg_path_str or fixed_npz_cli
    )
    bg_seed = getattr(args, "fixed_background_seed", None)
    return {
        "dataset_config_version": 1,
        "dataset_seed": int(args.seed),
        "n_samples": int(args.n_samples),
        "p": int(args.p),
        "background_model": str(args.background_model),
        "kl_rank": int(args.kl_rank),
        "corr_len_px": float(args.corr_len_px),
        "sigma": float(args.sigma),
        "grf_abs_clip": abs_clip_f,
        "base_conductivity": float(args.base_conductivity),
        "conductivity_offset": float(offset),
        "crack_strength": float(args.crack_strength),
        "crack_mode": str(args.crack_mode),
        "crack_model": str(args.crack_model),
        "n_cracks": int(args.n_cracks),
        "crack_width_px": float(args.crack_width_px),
        "crack_segment_len_px": float(args.crack_segment_len_px),
        "crack_steps_min": int(args.crack_steps_min),
        "crack_steps_max": int(args.crack_steps_max),
        "crack_n_vertices_min": int(args.crack_n_vertices_min),
        "crack_n_vertices_max": int(args.crack_n_vertices_max),
        "crack_seg_len_min": float(args.crack_seg_len_min),
        "crack_seg_len_max": float(args.crack_seg_len_max),
        "crack_branch_prob": float(args.crack_branch_prob),
        "crack_polyline_angle_std": float(getattr(args, "crack_polyline_angle_std", 0.25)),
        "use_fixed_background": use_fixed,
        "fixed_background_seed": int(bg_seed) if bg_seed is not None else int(args.seed),
        "fixed_background_path": str(fixed_bg_path_str or fixed_npz_cli),
    }


def dataset_config_from_model_config(model_cfg: dict) -> dict:
    """Read ``dataset_config`` from a checkpoint; fall back to legacy flat ``model_config`` keys."""
    if not isinstance(model_cfg, dict):
        return {}
    dc = model_cfg.get("dataset_config")
    if isinstance(dc, dict) and dc:
        return dict(dc)
    legacy_keys = (
        "background_model",
        "kl_rank",
        "crack_model",
        "use_fixed_background",
        "fixed_background_seed",
        "fixed_background_path",
    )
    if not any(k in model_cfg for k in legacy_keys):
        return {}
    out = {"dataset_config_version": 0}
    for k in legacy_keys:
        if k in model_cfg:
            out[k] = model_cfg[k]
    return out


def maybe_sync_target_dataset_from_vae(args, model_cfg: dict) -> list[str]:
    """Apply VAE training dataset metadata to ``args`` for target / init field generation."""
    if getattr(args, "no_sync_target_from_vae", False):
        return []

    dc = dataset_config_from_model_config(model_cfg)
    if not dc:
        print(
            "Note: VAE checkpoint has no dataset_config metadata; "
            "target generation uses inverse CLI flags only."
        )
        return []

    applied: list[str] = []

    def _set(attr: str, key: str, conv=None):
        if key not in dc:
            return
        val = _cfg_scalar(dc[key])
        if conv is not None:
            val = conv(val)
        setattr(args, attr, val)
        applied.append(key)

    _set("background_model", "background_model", str)
    _set("kl_rank", "kl_rank", int)
    _set("corr_len_px", "corr_len_px", float)
    _set("sigma", "sigma", float)
    _set("base_conductivity", "base_conductivity", float)
    _set("crack_strength", "crack_strength", float)
    _set("crack_mode", "crack_mode", str)
    _set("crack_model", "crack_model", str)
    _set("n_cracks", "n_cracks", int)
    _set("crack_width_px", "crack_width_px", float)
    _set("crack_segment_len_px", "crack_segment_len_px", float)
    _set("crack_steps_min", "crack_steps_min", int)
    _set("crack_steps_max", "crack_steps_max", int)
    _set("crack_n_vertices_min", "crack_n_vertices_min", int)
    _set("crack_n_vertices_max", "crack_n_vertices_max", int)
    _set("crack_seg_len_min", "crack_seg_len_min", float)
    _set("crack_seg_len_max", "crack_seg_len_max", float)
    _set("crack_branch_prob", "crack_branch_prob", float)

    if "grf_abs_clip" in dc:
        gac = _cfg_scalar(dc["grf_abs_clip"])
        if gac is None or (isinstance(gac, float) and np.isnan(gac)):
            args.grf_abs_clip = None
        else:
            args.grf_abs_clip = float(gac)
        applied.append("grf_abs_clip")

    explicit_bg = str(getattr(args, "fixed_background_npz", "") or "").strip()
    pth = str(dc.get("fixed_background_path", "") or model_cfg.get("fixed_background_path", "")).strip()
    if pth and not explicit_bg:
        bg_file = Path(pth)
        if bg_file.is_file():
            args.fixed_background_npz = str(bg_file.resolve())
            applied.append("fixed_background_npz")
        else:
            print(
                f"Warning: VAE fixed_background_path not found ({bg_file.resolve()}); "
                "pass --fixed-background-npz explicitly."
            )

    ver = dc.get("dataset_config_version", "?")
    print(
        f"Synced target dataset flags from VAE metadata (dataset_config_version={ver}): "
        + ", ".join(applied)
    )
    return applied


def build_dataset(
    args,
    *,
    shared_background: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    rng = np.random.default_rng(int(args.seed))
    background_model = str(args.background_model)
    abs_clip = None if args.grf_abs_clip is None else max(0.0, float(args.grf_abs_clip))
    offset = float(args.base_conductivity) + (0.0 if abs_clip is None else abs_clip)

    kl_evals = kl_evecs = None
    if background_model == "kl_eig":
        print(
            "Building explicit KL covariance eigendecomposition for backgrounds "
            f"(p={int(args.p)}, kl_rank={int(args.kl_rank)})..."
        )
        kl_evals, kl_evecs = build_covariance_kl_basis(
            p=int(args.p),
            corr_len_px=float(args.corr_len_px),
            kl_rank=int(args.kl_rank),
        )

    fixed_npz = str(getattr(args, "fixed_background_npz", "") or "").strip()
    fixed_bg_out: np.ndarray | None = None
    bg_shared: np.ndarray | None = None

    if shared_background is not None:
        bg_shared = np.asarray(shared_background, dtype=np.float32).reshape(int(args.p), int(args.p))
        fixed_bg_out = np.copy(bg_shared)
        use_fixed_bg = True
        print(
            f"Fixed background (preloaded): {int(args.n_samples)} crack samples on the same field."
        )
    elif fixed_npz:
        npz_path = Path(fixed_npz)
        if not npz_path.is_file():
            raise FileNotFoundError(
                f"--fixed-background-npz not found: {npz_path.resolve()}\n"
                "Use the *_fixed_background.npz saved next to your VAE training run, "
                "or train with --fixed-background and the same --save-prefix."
            )
        z_bg = np.load(npz_path, allow_pickle=False)
        bg_shared = np.asarray(z_bg["background"], dtype=np.float32).reshape(int(args.p), int(args.p))
        if bg_shared.shape != (int(args.p), int(args.p)):
            raise ValueError(
                f"Loaded background has shape {bg_shared.shape}, expected ({int(args.p)}, {int(args.p)})."
            )
        if "p" in z_bg.files and int(z_bg["p"]) != int(args.p):
            raise ValueError(
                f"npz reports p={int(z_bg['p'])} but --p={int(args.p)}; they must match the VAE grid."
            )
        fixed_bg_out = np.copy(bg_shared)
        use_fixed_bg = True
        print(f"Fixed background from file: {npz_path.resolve()} ({int(args.n_samples)} crack samples on this field).")
    elif bool(args.fixed_background):
        use_fixed_bg = True
        bg_seed = (
            int(args.fixed_background_seed)
            if args.fixed_background_seed is not None
            else int(args.seed)
        )
        rng_bg = np.random.default_rng(bg_seed)
        bg_shared = generate_background_sample(
            background_model=background_model,
            p=int(args.p),
            corr_len_px=float(args.corr_len_px),
            sigma=float(args.sigma),
            kl_rank=int(args.kl_rank),
            abs_clip=abs_clip,
            rng=rng_bg,
            conductivity_offset=offset,
            kl_evals=kl_evals,
            kl_evecs=kl_evecs,
        ).astype(np.float32)
        fixed_bg_out = np.copy(bg_shared)
        print(
            f"Fixed background mode: one shared background (seed={bg_seed}), "
            f"{int(args.n_samples)} crack realizations on the same field."
        )
    else:
        use_fixed_bg = False

    imgs = []
    for _ in range(int(args.n_samples)):
        if use_fixed_bg:
            bg = bg_shared
        else:
            bg = generate_background_sample(
                background_model=background_model,
                p=int(args.p),
                corr_len_px=float(args.corr_len_px),
                sigma=float(args.sigma),
                kl_rank=int(args.kl_rank),
                abs_clip=abs_clip,
                rng=rng,
                conductivity_offset=offset,
                kl_evals=kl_evals,
                kl_evecs=kl_evecs,
            )
        crack_model = str(args.crack_model)
        if crack_model == "realistic":
            crack = generate_crack_mask_realistic(
                p=int(args.p),
                n_cracks=int(args.n_cracks),
                crack_width_px=float(args.crack_width_px),
                segment_len_px=float(args.crack_segment_len_px),
                n_steps_range=(int(args.crack_steps_min), int(args.crack_steps_max)),
                rng=rng,
                branch_prob=float(args.crack_branch_prob),
            )
        elif crack_model == "segments":
            crack = generate_crack_mask_segments(
                p=int(args.p),
                n_cracks=int(args.n_cracks),
                crack_width_px=float(args.crack_width_px),
                n_vertices_range=(int(args.crack_n_vertices_min), int(args.crack_n_vertices_max)),
                rng=rng,
                segment_len_range=(float(args.crack_seg_len_min), float(args.crack_seg_len_max)),
            )
        elif crack_model == "polyline_variable":
            crack = generate_crack_mask_polyline_variable(
                p=int(args.p),
                n_cracks=int(args.n_cracks),
                crack_width_px=float(args.crack_width_px),
                segment_len_range=(float(args.crack_seg_len_min), float(args.crack_seg_len_max)),
                n_steps_range=(int(args.crack_steps_min), int(args.crack_steps_max)),
                rng=rng,
                angle_std=float(args.crack_polyline_angle_std),
            )
        else:
            crack = generate_crack_mask(
                p=int(args.p),
                n_cracks=int(args.n_cracks),
                crack_width_px=float(args.crack_width_px),
                segment_len_px=float(args.crack_segment_len_px),
                n_steps_range=(int(args.crack_steps_min), int(args.crack_steps_max)),
                rng=rng,
                angle_std=float(args.crack_polyline_angle_std),
            )
        cond = combine_background_and_cracks(
            background=bg,
            crack_mask=crack,
            crack_strength=float(args.crack_strength),
            crack_mode=str(args.crack_mode),
        )
        imgs.append(cond.astype(np.float32).reshape(-1)) ###CHANGE CRACK TO COND
    x_raw = np.stack(imgs, axis=0)
    x_min = float(np.min(x_raw))
    x_max = float(np.max(x_raw))
    if x_max <= x_min:
        x_max = x_min + 1e-6
    x_norm = (x_raw - x_min) / (x_max - x_min)
    return (
        x_norm,
        np.asarray(x_min, dtype=np.float32),
        np.asarray(x_max, dtype=np.float32),
        fixed_bg_out,
    )


def edge_aware_loss(x_hat_flat: jnp.ndarray, x_true_flat: jnp.ndarray, p: int) -> jnp.ndarray:
    """L2 loss on image gradients (x/y forward differences)."""
    x_hat = x_hat_flat.reshape((-1, p, p))
    x_true = x_true_flat.reshape((-1, p, p))
    dx_hat = x_hat[:, :, 1:] - x_hat[:, :, :-1]
    dy_hat = x_hat[:, 1:, :] - x_hat[:, :-1, :]
    dx_true = x_true[:, :, 1:] - x_true[:, :, :-1]
    dy_true = x_true[:, 1:, :] - x_true[:, :-1, :]
    return jnp.mean((dx_hat - dx_true) ** 2) + jnp.mean((dy_hat - dy_true) ** 2)


def l1_loss(x_hat: jnp.ndarray, x: jnp.ndarray) -> jnp.ndarray:
    return jnp.mean(jnp.abs(jnp.asarray(x_hat) - jnp.asarray(x)))


def relative_abs_loss(x_hat: jnp.ndarray, x: jnp.ndarray, eps: float) -> jnp.ndarray:
    """Mean |x_hat - x| / (|x| + eps) per pixel, averaged over the batch."""
    xh = jnp.asarray(x_hat)
    xt = jnp.asarray(x)
    e = jnp.asarray(eps, dtype=xh.dtype)
    return jnp.mean(jnp.abs(xh - xt) / (jnp.abs(xt) + e))


def reconstruction_loss(
    xh: jnp.ndarray,
    xb: jnp.ndarray,
    name: str,
    rel_eps: float,
) -> jnp.ndarray:
    if name == "bce":
        return binary_cross_entropy(xh, xb)
    if name == "mse":
        return mse_loss(xh, xb)
    if name == "l1":
        return l1_loss(xh, xb) + mse_loss(xh, xb)
    if name == "rel":
        return relative_abs_loss(xh, xb, rel_eps)
    raise ValueError(f"Unknown recon loss: {name}")


def plot_dataset_preview(x_data_np: np.ndarray, p: int, n_show: int = 10) -> None:
    """Plot a small dataset preview with shared color scale + colorbar."""
    if plt is None:
        return
    n = min(int(n_show), int(x_data_np.shape[0]))
    if n <= 0:
        return
    cols = min(5, n)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(2.4 * cols, 2.3 * rows), constrained_layout=True)
    axes = np.atleast_2d(axes)

    x_show = x_data_np[:n].reshape((n, p, p))
    vmin = float(np.min(x_show))
    vmax = float(np.max(x_show))
    if vmax <= vmin:
        vmax = vmin + 1e-6

    im = None
    for i in range(rows * cols):
        ax = axes[i // cols, i % cols]
        if i < n:
            im = ax.imshow(x_show[i], cmap="viridis", vmin=vmin, vmax=vmax)
            ax.set_title(f"Sample {i + 1}")
        ax.axis("off")
    if im is not None:
        fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.9, label="Normalized conductivity")
    fig.suptitle("Dataset preview before training")
    plt.show()
    #plt.pause(0.1)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train conv VAE on GRF+crack conductivity images.")
    parser.add_argument("--p", type=int, default=64)
    parser.add_argument("--n-samples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=0)

    parser.add_argument("--epochs", type=int, default=10000)
    parser.add_argument("--checkpoint-every", type=int, default=500)

    parser.add_argument("--latent-dim", type=int, default=8)
    parser.add_argument("--conv-vae-size", type=str, choices=["base", "large", "xlarge"], default="base", help="Model size preset for conv VAE channel widths.",)
    parser.add_argument("--conv-vae-depth", type=int, choices=[4, 5], default=4, help="Number of down/up-sampling levels in conv VAE.",)

    parser.add_argument(
        "--batch-size",
        type=int,
        default=128,
        help="Minibatch size (try 256 if memory allows; lower if OOM).",
    )
    parser.add_argument("--lr", type=float, default=5e-1)
    #parser.add_argument("--lr", type=float, default=5e-1)

    parser.add_argument("--lr-decay-rate", type=float, default=0.75)
    parser.add_argument("--lr-decay-every", type=int, default=10000)

    parser.add_argument("--beta-kl", type=float, default=2e-3)
    parser.add_argument("--beta-kl-start", type=float, default=1*1e-8)
    parser.add_argument("--beta-warmup-frac", type=float, default=0.7)
    parser.add_argument(
        "--beta-warmup-schedule",
        type=str,
        choices=["linear", "power", "cosine"],
        default="power",
        help=(
            "How KL weight ramps from --beta-kl-start to --beta-kl over the warmup span: "
            "linear (uniform in epoch); power (see --beta-warmup-power: low longer, steep at end); "
            "cosine (smooth S-curve)."
        ),
    )
    parser.add_argument(
        "--beta-warmup-power",
        type=float,
        default=4.0,
        help="Exponent for --beta-warmup-schedule power (p>1 keeps beta low longer, then rises faster near end).",
    )

    parser.add_argument(
        "--background-model",
        type=str,
        choices=["none", "fft_grf", "kl_grf", "kl_eig"],
        default="kl_eig",
        help=(
            "Random field for the physical layer before cracks: none = flat conductivity at the usual offset "
            "(only crack pattern varies); fft_grf / kl_grf / kl_eig = GRF variants."
        ),
    )
    parser.add_argument("--kl-rank", type=int, default=100)
    parser.add_argument(
        "--fixed-background",
        action="store_true",
        help="Use one shared physical background for all samples; only cracks vary. Saves *_fixed_background.npz.",
    )
    parser.add_argument(
        "--fixed-background-seed",
        type=int,
        default=None,
        help="RNG seed for the shared background (defaults to --seed). Crack masks still use --seed only.",
    )
    parser.add_argument(
        "--fixed-background-npz",
        type=str,
        default="",
        help=(
            "Load the shared physical background from this *_fixed_background.npz (key 'background'). "
            "Implies fixed-background mode without re-sampling the GRF. --p must match the file."
        ),
    )

    parser.add_argument("--corr-len-px", type=float, default=2.0)
    parser.add_argument("--sigma", type=float, default=0.1)
    parser.add_argument("--grf-abs-clip", type=float, default=0.1)
    parser.add_argument("--base-conductivity", type=float, default=0.0)

    parser.add_argument("--crack-strength", type=float, default=1.0)
    parser.add_argument("--crack-mode", type=str, choices=["subtractive", "replace_low", "replace_high"], default="replace_high")
    parser.add_argument(
        "--crack-model",
        type=str,
        choices=["polyline", "polyline_variable", "realistic", "segments"],
        default="polyline",
        help=(
            "Crack generator: polyline (fixed step length), polyline_variable (uniform random "
            "step length per segment), realistic (branching/variable width), segments "
            "(straight segments between vertices)."
        ),
    )
    parser.add_argument("--n-cracks", type=int, default=1)
    
    parser.add_argument("--crack-width-px", type=float, default=3.0)
    parser.add_argument("--crack-segment-len-px", type=float, default=30)
    parser.add_argument("--crack-steps-min", type=int, default=10)
    parser.add_argument("--crack-steps-max", type=int, default=30)
    
    parser.add_argument("--crack-n-vertices-min", type=int, default=3, help="Min vertices per crack (segments model).")
    parser.add_argument("--crack-n-vertices-max", type=int, default=6, help="Max vertices per crack (segments model).")
    parser.add_argument(
        "--crack-seg-len-min",
        type=float,
        default=8.0,
        help="Min segment length (segments and polyline_variable models).",
    )
    parser.add_argument(
        "--crack-seg-len-max",
        type=float,
        default=25.0,
        help="Max segment length (segments and polyline_variable models).",
    )

    parser.add_argument("--crack-branch-prob", type=float, default=0.06, help="Branch probability (realistic model).")
    parser.add_argument(
        "--crack-polyline-angle-std",
        type=float,
        default=0.25,
        help=(
            "Per-step heading noise for polyline cracks: theta += N(0, std). "
            "Use 0 for perfectly straight polylines (boundary exit uses box intersection, not corner clip)."
        ),
    )

    parser.add_argument("--recon-loss", type=str, choices=["bce", "mse", "l1", "rel"], default="mse", help="Base reconstruction loss: bce, mse, l1 (mean |err|), rel (mean |err|/(|x|+eps)).",)
    parser.add_argument("--rel-loss-eps", type=float, default=1e-3, help="Epsilon in denominator for --recon-loss rel (stability when |x| is small).",)
    parser.add_argument("--edge-loss-weight", type=float, default=1.0, help="Optional weight for edge-aware gradient loss term.",)
    parser.add_argument("--decoder-output-activation", type=str, choices=["sigmoid", "linear"], default="sigmoid", help="Output activation for conv decoder. Use 'linear' to remove sigmoid.",)
    parser.add_argument(
        "--hidden-activation",
        type=str,
        choices=["relu", "elu", "sigmoid"],
        default="relu",
        help="Activation on conv VAE hidden layers (encoder/decoder conv blocks and MLP heads).",
    )

    parser.add_argument("--save-prefix", type=str, default="grf_crack_vae")
    parser.add_argument("--plot", action="store_true")
    parser.add_argument(
        "--no-save",
        action="store_true",
        help=(
            "Timing / dry-run mode: do not write model checkpoints, loss .mat files, "
            "recon figures, or fixed-background npz; also skip full train/val loss "
            "evaluations used only for printing/logging."
        ),
    )
    parser.add_argument(
        "--matmul-precision",
        type=str,
        choices=["default", "high", "highest"],
        default="default",
        help=(
            "JAX matmul/conv precision: high enables TensorFloat-32 on NVIDIA GPUs; "
            "highest is full float32; default leaves JAX unset. "
            "On some Blackwell setups, default is as fast or faster than high for this VAE."
        ),
    )
    args = parser.parse_args()

    matmul_precision = str(args.matmul_precision)
    if matmul_precision != "default":
        jax.config.update("jax_default_matmul_precision", matmul_precision)
    print("JAX backend:", jax.default_backend())
    print("JAX devices:", jax.devices())
    print(f"Matmul precision: {matmul_precision}")
    if jax.default_backend() == "gpu":
        print(
            "GPU tip: try --batch-size 256–384 first; 512 may OOM on 16 GB during "
            "conv backward. If you see large preallocate retries, set "
            "XLA_PYTHON_CLIENT_PREALLOCATE=false (or a capped MEM_FRACTION)."
        )

    dtype = jnp.float32
    dtype_np = np.float32
    no_save = bool(args.no_save)
    if no_save:
        print("Saving disabled (--no-save): no VAE/loss/background files will be written.")

    print("Generating GRF+crack dataset...")
    print(f"Background model: {args.background_model}, kl_rank={int(args.kl_rank)}")
    if str(args.background_model) == "none":
        print("  (no GRF: uniform background + crack masks only)")
    print(f"Crack model: {args.crack_model}")
    if bool(args.fixed_background) or str(getattr(args, "fixed_background_npz", "") or "").strip():
        print("Dataset mode: fixed shared background (--fixed-background and/or --fixed-background-npz)")
    x_data_np, x_min, x_max, fixed_bg_np = build_dataset(args)

    out_prefix = Path(args.save_prefix)
    fixed_bg_path_str = ""
    if fixed_bg_np is not None:
        if no_save:
            print("Skipped shared background save (--no-save).")
        else:
            bg_npz_path = out_prefix.with_name(f"{out_prefix.name}_fixed_background.npz")
            abs_clip_np = (
                np.float32(args.grf_abs_clip)
                if args.grf_abs_clip is not None
                else np.float32(np.nan)
            )
            offset_np = np.float32(
                float(args.base_conductivity)
                + (0.0 if args.grf_abs_clip is None else max(0.0, float(args.grf_abs_clip)))
            )
            bg_seed_saved = (
                int(args.fixed_background_seed)
                if args.fixed_background_seed is not None
                else int(args.seed)
            )
            np.savez_compressed(
                bg_npz_path,
                background=fixed_bg_np.astype(np.float32),
                p=np.int32(args.p),
                background_model=np.asarray(str(args.background_model)),
                kl_rank=np.int32(args.kl_rank),
                corr_len_px=np.float32(args.corr_len_px),
                sigma=np.float32(args.sigma),
                grf_abs_clip=abs_clip_np,
                base_conductivity=np.float32(args.base_conductivity),
                conductivity_offset=offset_np,
                crack_dataset_seed=np.int32(args.seed),
                fixed_background_seed=np.int32(bg_seed_saved),
                use_fixed_background=np.asarray(True),
            )
            fixed_bg_path_str = str(bg_npz_path.resolve())
            print(f"Saved shared physical background: {fixed_bg_path_str}")
    if bool(args.plot):
        plot_dataset_preview(x_data_np=x_data_np, p=int(args.p), n_show=10)
    n_samples = x_data_np.shape[0]
    n_train = int(0.9 * n_samples)
    n_val = n_samples - n_train
    x_train_np = x_data_np[:n_train].astype(dtype_np)
    x_val_np = x_data_np[n_train:].astype(dtype_np)
    print(f"Train/val split: {n_train} train + {n_val} val (sequential, last {n_val} held out)")
    p = int(args.p)
    input_dim = p * p

    key = jax.random.PRNGKey(int(args.seed))
    key_model, key_perm = jax.random.split(key, 2)
    latent_dim = int(args.latent_dim)
    size_to_mult = {"base": 1.0, "large": 1.5, "xlarge": 2.0}
    channel_mult = float(size_to_mult[str(args.conv_vae_size)])
    conv_vae_depth = int(args.conv_vae_depth)
    base_hw = p // (2 ** conv_vae_depth)
    resize_targets = [base_hw * (2 ** (i + 1)) for i in range(conv_vae_depth)]
    recon_loss_name = str(args.recon_loss)
    rel_loss_eps = max(float(args.rel_loss_eps), 1e-12)
    edge_loss_weight = max(0.0, float(args.edge_loss_weight))
    apply_output_sigmoid = str(args.decoder_output_activation) == "sigmoid"
    hidden_activation = str(args.hidden_activation)
    print(
        f"Conv VAE size: {args.conv_vae_size} (channel_mult={channel_mult:.2f}), "
        f"depth={conv_vae_depth}, hidden_activation={hidden_activation}"
    )
    print(
        f"Beta KL warmup: schedule={args.beta_warmup_schedule}, "
        f"frac={float(args.beta_warmup_frac):.3g}, "
        f"{float(args.beta_kl_start):.3e} -> {float(args.beta_kl):.3e}"
        + (
            f", power={float(args.beta_warmup_power):.3g}"
            if str(args.beta_warmup_schedule) == "power"
            else ""
        )
    )
    params = init_conv_vae(
        p=p,
        latent_dim=latent_dim,
        key=key_model,
        channel_mult=channel_mult,
        depth_levels=conv_vae_depth,
    )
    model_obj = DiskAEModel(
        params=params,
        model_type="conv_vae",
        latent_dim=latent_dim,
        p=p,
        model_config={
            "shape_type": "grf_crack",
            "trained_shape_type": "grf_crack",
            "background_model": str(args.background_model),
            "kl_rank": int(args.kl_rank),
            "crack_model": str(args.crack_model),
            "use_fixed_background": bool(args.fixed_background),
            "fixed_background_seed": (
                int(args.fixed_background_seed)
                if args.fixed_background_seed is not None
                else int(args.seed)
            ),
            "fixed_background_path": fixed_bg_path_str,
            "conv_vae_size": str(args.conv_vae_size),
            "conv_vae_depth": conv_vae_depth,
            "channel_mult": channel_mult,
            "recon_loss": recon_loss_name,
            "rel_loss_eps": rel_loss_eps,
            "edge_loss_weight": edge_loss_weight,
            "decoder_output_activation": str(args.decoder_output_activation),
            "hidden_activation": hidden_activation,
            "decoder_resize_targets": resize_targets,
            "decoder_base_hw": base_hw,
            "decoder_base_channels": int(params["dec_conv1"]["w"].shape[2]),
            "data_min": float(x_min),
            "data_max": float(x_max),
            "beta_warmup_schedule": str(args.beta_warmup_schedule),
            "beta_warmup_power": float(args.beta_warmup_power),
            "dataset_config": build_dataset_config(args, fixed_bg_path_str=fixed_bg_path_str),
        },
    )

    @eqx.filter_jit
    def train_step(model_in, xb, lr_local, beta_kl_cur, key_in):
        def loss_fn(m):
            xh, _, mu, logvar = vae_forward_conv(
                m.params,
                xb,
                p,
                32,
                key_in,
                apply_output_sigmoid=apply_output_sigmoid,
                hidden_activation=hidden_activation,
            )
            recon = reconstruction_loss(xh, xb, recon_loss_name, rel_loss_eps)
            edge_term = (
                edge_aware_loss(xh, xb, p)
                if edge_loss_weight > 0.0
                else jnp.array(0.0, dtype=xh.dtype)
            )
            kl = 0.5 * jnp.mean(
                jnp.sum(jnp.exp(logvar) + mu * mu - 1.0 - logvar, axis=1)
            )
            return recon + edge_loss_weight * edge_term + beta_kl_cur * kl

        loss_val, grads = eqx.filter_value_and_grad(loss_fn)(model_in)
        updates = jax.tree_util.tree_map(lambda g: (-lr_local * g) if g is not None else None, grads)
        return eqx.apply_updates(model_in, updates), loss_val

    @eqx.filter_jit
    def eval_losses(model_in, xb):
        xh, _, _, _ = vae_forward_conv(
            model_in.params,
            xb,
            p,
            32,
            jax.random.PRNGKey(0),
            apply_output_sigmoid=apply_output_sigmoid,
            hidden_activation=hidden_activation,
        )
        recon = reconstruction_loss(xh, xb, recon_loss_name, rel_loss_eps)
        edge_term = (
            edge_aware_loss(xh, xb, p)
            if edge_loss_weight > 0.0
            else jnp.array(0.0, dtype=xh.dtype)
        )
        return recon, mse_loss(xh, xb), edge_term

    @eqx.filter_jit
    def eval_batch_loss_components(model_in, xb, beta_kl_cur, key_in):
        xh, _, mu, logvar = vae_forward_conv(
            model_in.params,
            xb,
            p,
            32,
            key_in,
            apply_output_sigmoid=apply_output_sigmoid,
            hidden_activation=hidden_activation,
        )
        recon = reconstruction_loss(xh, xb, recon_loss_name, rel_loss_eps)
        edge_raw = (
            edge_aware_loss(xh, xb, p)
            if edge_loss_weight > 0.0
            else jnp.array(0.0, dtype=xh.dtype)
        )
        edge_weighted = dtype(edge_loss_weight) * edge_raw
        kl_raw = 0.5 * jnp.mean(
            jnp.sum(jnp.exp(logvar) + mu * mu - 1.0 - logvar, axis=1)
        )
        kl_weighted = beta_kl_cur * kl_raw
        total = recon + edge_weighted + kl_weighted
        return recon, edge_raw, edge_weighted, kl_raw, kl_weighted, total

    def eval_dataset_loss_components(model_in, x_arr, beta_kl_cur, batch_eval_size=256):
        n = int(x_arr.shape[0])
        recon_num = edge_raw_num = edge_w_num = kl_raw_num = kl_w_num = total_num = 0.0
        for s in range(0, n, batch_eval_size):
            e = min(s + batch_eval_size, n)
            xb = x_arr[s:e]
            recon_b, edge_raw_b, edge_w_b, kl_raw_b, kl_w_b, total_b = eval_batch_loss_components(
                model_in, xb, beta_kl_cur, jax.random.PRNGKey(0)
            )
            w = (e - s)
            recon_num += float(recon_b.block_until_ready()) * w
            edge_raw_num += float(edge_raw_b.block_until_ready()) * w
            edge_w_num += float(edge_w_b.block_until_ready()) * w
            kl_raw_num += float(kl_raw_b.block_until_ready()) * w
            kl_w_num += float(kl_w_b.block_until_ready()) * w
            total_num += float(total_b.block_until_ready()) * w
        inv_n = 1.0 / n
        return (
            recon_num * inv_n,
            edge_raw_num * inv_n,
            edge_w_num * inv_n,
            kl_raw_num * inv_n,
            kl_w_num * inv_n,
            total_num * inv_n,
        )

    def eval_dataset_losses_batched(model_in, x_arr, batch_eval_size=256):
        n = int(x_arr.shape[0])
        recon_num = mse_num = edge_num = 0.0
        for s in range(0, n, batch_eval_size):
            e = min(s + batch_eval_size, n)
            xb = x_arr[s:e]
            recon_b, mse_b, edge_b = eval_losses(model_in, xb)
            w = (e - s)
            recon_num += float(recon_b.block_until_ready()) * w
            mse_num += float(mse_b.block_until_ready()) * w
            edge_num += float(edge_b.block_until_ready()) * w
        inv_n = 1.0 / n
        return recon_num * inv_n, mse_num * inv_n, edge_num * inv_n

    # Nested JIT (filter_jit step inside filter_jit scan) — faster on this GPU in benches.
    @eqx.filter_jit
    def train_epoch(model_in, x_batches, lr_local, beta_kl_cur, key_in):
        def body(carry, xb):
            model_c, key_c, loss_sum = carry
            key_c, sub = jax.random.split(key_c)
            model_n, loss_b = train_step(model_c, xb, lr_local, beta_kl_cur, sub)
            return (model_n, key_c, loss_sum + loss_b), None

        init = (model_in, key_in, jnp.array(0.0, dtype=dtype))
        (model_out, key_out, loss_sum), _ = jax.lax.scan(body, init, x_batches)
        return model_out, key_out, loss_sum / dtype(x_batches.shape[0])

    x_train = jnp.asarray(x_train_np, dtype=dtype)
    x_val = jnp.asarray(x_val_np, dtype=dtype)
    batch_size = max(1, int(args.batch_size))
    epochs = max(1, int(args.epochs))
    n_train_eff = (n_train // batch_size) * batch_size
    if n_train_eff == 0:
        raise ValueError("batch_size is larger than number of training samples.")
    num_batches = n_train_eff // batch_size

    def _epoch_batches(key_in):
        """Device shuffle; return (key_out, batches [N_b, B, D])."""
        key_out, sub = jax.random.split(key_in)
        perm = jax.random.permutation(sub, n_train_eff)
        xb = x_train[:n_train_eff][perm].reshape((num_batches, batch_size, input_dim))
        return key_out, xb

    train_hist, val_hist = [], []
    epoch_hist: list[int] = []
    train_total_hist: list[float] = []
    train_recon_hist: list[float] = []
    train_edge_hist: list[float] = []
    train_edge_weighted_hist: list[float] = []
    train_kl_hist: list[float] = []
    train_kl_weighted_hist: list[float] = []
    val_total_hist: list[float] = []
    val_recon_hist: list[float] = []
    val_edge_hist: list[float] = []
    val_edge_weighted_hist: list[float] = []
    val_kl_hist: list[float] = []
    val_kl_weighted_hist: list[float] = []
    val_mse_hist: list[float] = []
    beta_kl_hist: list[float] = []
    lr_hist: list[float] = []
    dataset_path = out_prefix.with_name(f"{out_prefix.name}_dataset.npz")
    model_path = out_prefix.with_name(f"{out_prefix.name}_model.npz")
    loss_mat_path = out_prefix.with_name(f"{out_prefix.name}_loss_history.mat")
    val_loss_mat_path = out_prefix.with_name(f"{out_prefix.name}_val_loss_history.mat")
    checkpoint_every = max(1, int(args.checkpoint_every))

    def persist_loss_history() -> None:
        save_loss_history_mat(
            loss_mat_path,
            epoch_hist=epoch_hist,
            train_total_hist=train_total_hist,
            train_recon_hist=train_recon_hist,
            train_edge_hist=train_edge_hist,
            train_edge_weighted_hist=train_edge_weighted_hist,
            train_kl_hist=train_kl_hist,
            train_kl_weighted_hist=train_kl_weighted_hist,
            val_total_hist=val_total_hist,
            val_recon_hist=val_recon_hist,
            val_edge_hist=val_edge_hist,
            val_edge_weighted_hist=val_edge_weighted_hist,
            val_kl_hist=val_kl_hist,
            val_kl_weighted_hist=val_kl_weighted_hist,
            beta_kl_hist=beta_kl_hist,
            lr_hist=lr_hist,
            edge_loss_weight=float(edge_loss_weight),
            use_vae=True,
        )
        save_val_loss_history_mat(
            val_loss_mat_path,
            epoch_hist=epoch_hist,
            val_total_hist=val_total_hist,
            val_recon_hist=val_recon_hist,
            val_edge_hist=val_edge_hist,
            val_edge_weighted_hist=val_edge_weighted_hist,
            val_kl_hist=val_kl_hist,
            val_kl_weighted_hist=val_kl_weighted_hist,
            val_mse_hist=val_mse_hist,
            beta_kl_hist=beta_kl_hist,
            edge_loss_weight=float(edge_loss_weight),
            use_vae=True,
        )
        print(f"Saved loss history: {loss_mat_path.resolve()}")
        print(f"Saved val loss history: {val_loss_mat_path.resolve()}")

    def save_epoch_checkpoint(ep: int) -> None:
        ckpt_path = out_prefix.with_name(f"{out_prefix.name}_model_ep{ep:05d}.npz")
        save_model_checkpoint(
            ckpt_path,
            model_obj.params,
            train_hist,
            val_hist,
            latent_dim,
            float(args.lr),
            ep,
            batch_size,
            False,
            "conv_vae",
            True,
            float(args.beta_kl),
            dtype_np,
            p,
            model_obj.model_config,
            lr_decay_rate=float(args.lr_decay_rate),
            lr_decay_every=int(args.lr_decay_every),
            trained_shape_type="grf_crack",
        )
        print(f"Saved checkpoint: {ckpt_path.resolve()}")

    def save_reconstruction_figure(ep: int) -> None:
        if not (plt is not None and len(x_val_np) >= 10):
            return
        xh_val, _, _, _ = vae_forward_conv(
            model_obj.params,
            jnp.asarray(x_val_np[:10], dtype=dtype),
            p,
            32,
            jax.random.PRNGKey(0),
            apply_output_sigmoid=apply_output_sigmoid,
            hidden_activation=hidden_activation,
        )
        xh_val = np.asarray(xh_val)
        fig, axes = plt.subplots(2, 10, figsize=(14, 5), constrained_layout=True)
        fig.suptitle(f"Validation reconstructions at epoch {ep}")
        for i in range(10):
            axes[0, i].imshow(x_val_np[i].reshape(p, p), cmap="viridis", vmin=0, vmax=1)
            axes[0, i].set_title("Input")
            axes[0, i].axis("off")
            axes[1, i].imshow(xh_val[i].reshape(p, p), cmap="viridis", vmin=0, vmax=1)
            axes[1, i].set_title("Recon")
            axes[1, i].axis("off")
        fig_path = out_prefix.with_name(f"{out_prefix.name}_recon_ep{ep:05d}.png")
        fig.savefig(fig_path, dpi=150)
        plt.close(fig)
        print(f"Saved recon figure: {fig_path.resolve()}")
      
    #np.savez_compressed(
    #    dataset_path,
    #    p=np.asarray(p),
    #    X=x_data_np.astype(dtype_np),
    #    X_train=x_train_np,
    #    X_val=x_val_np,
    #    data_min=x_min,
    #    data_max=x_max,
    #    generator=np.asarray("grf_crack"),
    #    background_model=np.asarray(str(args.background_model)),
    #    kl_rank=np.asarray(int(args.kl_rank)),
    #)
    #print(f"Saved dataset: {dataset_path.resolve()}")

    def record_loss_snapshot(
        ep: int,
        beta_kl_cur,
        lr_cur,
        *,
        train_obj_loss: float | None = None,
        time_note: str | None = None,
        verbose: bool = True,
    ) -> None:
        (
            train_recon_f,
            train_edge_raw_f,
            train_edge_w_f,
            train_kl_raw_f,
            train_kl_w_f,
            train_total_f,
        ) = eval_dataset_loss_components(model_obj, x_train, beta_kl_cur)
        (
            val_recon_f,
            val_edge_raw_f,
            val_edge_w_f,
            val_kl_raw_f,
            val_kl_w_f,
            val_total_f,
        ) = eval_dataset_loss_components(model_obj, x_val, beta_kl_cur)
        _, val_mse_f, _ = eval_dataset_losses_batched(model_obj, x_val)

        train_hist.append(train_total_f)
        val_hist.append(val_recon_f)
        epoch_hist.append(ep)
        train_total_hist.append(train_total_f)
        train_recon_hist.append(train_recon_f)
        train_edge_hist.append(train_edge_raw_f)
        train_edge_weighted_hist.append(train_edge_w_f)
        train_kl_hist.append(train_kl_raw_f)
        train_kl_weighted_hist.append(train_kl_w_f)
        val_total_hist.append(val_total_f)
        val_recon_hist.append(val_recon_f)
        val_edge_hist.append(val_edge_raw_f)
        val_edge_weighted_hist.append(val_edge_w_f)
        val_kl_hist.append(val_kl_raw_f)
        val_kl_weighted_hist.append(val_kl_w_f)
        val_mse_hist.append(val_mse_f)
        beta_kl_hist.append(float(beta_kl_cur))
        lr_hist.append(float(lr_cur))

        if verbose:
            train_obj_note = (
                f" | train_obj={train_obj_loss:.6e}"
                if train_obj_loss is not None
                else ""
            )
            time_suffix = f" | {time_note}" if time_note else ""
            print(
                f"epoch {ep:4d}/{epochs} | "
                f"train_total={train_total_f:.6e} "
                f"(recon={train_recon_f:.6e}, edge={train_edge_raw_f:.6e}, "
                f"edge_w={train_edge_w_f:.6e}, kl={train_kl_raw_f:.6e}, "
                f"kl_w={train_kl_w_f:.6e}) | "
                f"val_total={val_total_f:.6e} "
                f"(recon={val_recon_f:.6e}, edge={val_edge_raw_f:.6e}, "
                f"edge_w={val_edge_w_f:.6e}, kl={val_kl_raw_f:.6e}, "
                f"kl_w={val_kl_w_f:.6e}) | "
                f"val_mse={val_mse_f:.6e}{train_obj_note} | "
                f"beta={float(beta_kl_cur):.3e} | lr={float(lr_cur):.3e}{time_suffix}"
            )

    last_completed_epoch = 0
    last_log_time = time.perf_counter()
    last_log_epoch = 0
    progress_every = max(1, checkpoint_every)
    if no_save:
        print(
            "--no-save: skipping disk writes and full train/val loss snapshots "
            "(only VAE train steps run)."
        )
    else:
        print("Loss .mat files written once at end of training (epochs 0, 1, 10, 20, ... logged).")
        beta_kl_init = dtype(
            beta_anneal(
                1,
                max(1, int(np.ceil(float(args.beta_warmup_frac) * epochs))),
                float(args.beta_kl_start),
                float(args.beta_kl),
                schedule=str(args.beta_warmup_schedule),
                power=float(args.beta_warmup_power),
            )
        )
        lr_init = dtype(
            learning_rate_decay(
                1,
                float(args.lr),
                int(args.lr_decay_every),
                float(args.lr_decay_rate),
            )
        )
        print("Recording initialization losses at epoch 0 (before training).")
        record_loss_snapshot(0, beta_kl_init, lr_init)

    # Untimed warmup epoch: compile/autotune outside the measured training loop.
    print("Warmup: running one untimed train_epoch (JIT/autotune)...", flush=True)
    beta_warmup = dtype(
        beta_anneal(
            1,
            max(1, int(np.ceil(float(args.beta_warmup_frac) * epochs))),
            float(args.beta_kl_start),
            float(args.beta_kl),
            schedule=str(args.beta_warmup_schedule),
            power=float(args.beta_warmup_power),
        )
    )
    lr_warmup = dtype(
        learning_rate_decay(
            1,
            float(args.lr),
            int(args.lr_decay_every),
            float(args.lr_decay_rate),
        )
    )
    key_perm, x_batches_warm = _epoch_batches(key_perm)
    model_obj, key_perm, ep_loss_warm = train_epoch(
        model_obj, x_batches_warm, lr_warmup, beta_warmup, key_perm
    )
    del x_batches_warm
    float(ep_loss_warm.block_until_ready())
    print("Warmup complete.", flush=True)

    # Training wall time: epoch loop only (excl. dataset gen, init, warmup, saves).
    train_elapsed_s = 0.0
    t_train0 = time.perf_counter()
    last_log_time = t_train0
    print(
        f"Starting training loop: {epochs} epochs"
        + (
            f" (progress every {progress_every} epochs)"
            if no_save
            else ""
        ),
        flush=True,
    )
    try:
        for ep in range(1, epochs + 1):
            need_sync = (
                (ep == 1 or ep % progress_every == 0 or ep == epochs)
                if no_save
                else (ep == 1 or ep % 10 == 0 or ep == epochs or ep % checkpoint_every == 0)
            )
            if no_save and need_sync:
                print(f"  ... running epoch {ep}/{epochs}", flush=True)

            beta_kl_cur = dtype(
                beta_anneal(
                    ep,
                    max(1, int(np.ceil(float(args.beta_warmup_frac) * epochs))),
                    float(args.beta_kl_start),
                    float(args.beta_kl),
                    schedule=str(args.beta_warmup_schedule),
                    power=float(args.beta_warmup_power),
                )
            )
            lr_cur = dtype(
                learning_rate_decay(
                    ep,
                    float(args.lr),
                    int(args.lr_decay_every),
                    float(args.lr_decay_rate),
                )
            )
            key_perm, x_batches = _epoch_batches(key_perm)

            model_obj, key_perm, ep_loss = train_epoch(
                model_obj, x_batches, lr_cur, beta_kl_cur, key_perm
            )
            # Always sync the scalar epoch loss. Skipping this lets many epochs
            # queue on-device and can inflate memory / slow autotuned runs.
            # Expensive full train/val evals remain gated by need_log below.
            ep_loss = float(ep_loss.block_until_ready())
            last_completed_epoch = ep

            if no_save:
                # Lightweight progress only (no extra forward passes).
                if need_sync:
                    print(
                        f"epoch {ep:4d}/{epochs} | train_obj={ep_loss:.6e} | "
                        f"beta={float(beta_kl_cur):.3e} | lr={float(lr_cur):.3e}",
                        flush=True,
                    )
            else:
                log_losses = ep == 1 or ep % 10 == 0 or ep == epochs
                if log_losses:
                    now = time.perf_counter()
                    elapsed_since_last_log = now - last_log_time
                    epochs_since_last_log = ep - last_log_epoch
                    record_loss_snapshot(
                        ep,
                        beta_kl_cur,
                        lr_cur,
                        train_obj_loss=ep_loss,
                        time_note=f"time_{epochs_since_last_log}ep={elapsed_since_last_log:.2f}s",
                    )
                    last_log_time = now
                    last_log_epoch = ep
                if ep % checkpoint_every == 0:
                    train_elapsed_s += time.perf_counter() - t_train0
                    save_epoch_checkpoint(ep)
                    save_reconstruction_figure(ep)
                    t_train0 = time.perf_counter()
                    last_log_time = t_train0
    except KeyboardInterrupt:
        print(
            "Training interrupted by user."
            + ("" if no_save else " Saving latest model state...")
        )
    finally:
        # Final barrier so total time includes all queued GPU work.
        jax.block_until_ready(eqx.filter(model_obj, eqx.is_array))
        train_elapsed_s += time.perf_counter() - t_train0
        print(
            f"Total training time (epochs only, excl. data gen/init/warmup/save): "
            f"{train_elapsed_s:.3f} s ({train_elapsed_s / 60.0:.3f} min)"
        )

    if no_save:
        print("Skipped final model/loss/recon save (--no-save).")
        return

    save_model_checkpoint(
        model_path,
        model_obj.params,
        train_hist,
        val_hist,
        latent_dim,
        float(args.lr),
        last_completed_epoch,
        batch_size,
        False,
        "conv_vae",
        True,
        float(args.beta_kl),
        dtype_np,
        p,
        model_obj.model_config,
        lr_decay_rate=float(args.lr_decay_rate),
        lr_decay_every=int(args.lr_decay_every),
        trained_shape_type="grf_crack",
    )
    print(f"Saved model:   {model_path.resolve()}")
    if len(epoch_hist) > 0:
        persist_loss_history()

    if bool(args.plot):
        save_reconstruction_figure(last_completed_epoch)


if __name__ == "__main__":
    main()
