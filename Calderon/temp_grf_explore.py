from __future__ import annotations

import argparse

import matplotlib.pyplot as plt
import numpy as np


def _segment_exit_in_box(
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    lo: float = 0.0,
    hi: float | None = None,
) -> tuple[float, float] | None:
    """Point where segment (x0,y0)->(x1,y1) first leaves the axis-aligned box [lo, hi]^2.

    Returns None if the endpoint is still inside (or the segment misses the box).
    """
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
    if t_enter > t_exit:
        return None
    if t_exit >= 1.0:
        return None
    t_hit = max(t_exit, 0.0)
    return (x0 + t_hit * dx, y0 + t_hit * dy)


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


def _grow_polyline(
    mask: np.ndarray,
    x: float, y: float, theta: float,
    n_steps: int,
    segment_len_px: float,
    crack_width_px: float,
    p: int,
    rng: np.random.Generator,
) -> int:
    """Grow a polyline crack from (x,y) in direction theta.

    Returns the number of unused steps (remaining when the crack left the domain).
    """
    half_w = max(0.5, crack_width_px / 2.0)
    for step in range(n_steps):
        theta += rng.normal(0.0, 0.1)
        x_new = x + segment_len_px * np.cos(theta)
        y_new = y + segment_len_px * np.sin(theta)
        hi = float(p - 1)
        if x_new < 0.0 or x_new > hi or y_new < 0.0 or y_new > hi:
            # Clip each coordinate separately would bend the segment toward a corner.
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
) -> np.ndarray:
    """Generate a random polyline crack mask (1=crack, 0=background).

    When the crack escapes the domain it continues growing from the
    original start point in the opposite direction.
    """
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
        )
        if remaining > 0:
            _grow_polyline(
                mask, x0, y0, theta + np.pi, remaining,
                segment_len_px, crack_width_px, p, rng,
            )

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
            nx = np.clip(nx, 0.0, p - 1.0)
            ny = np.clip(ny, 0.0, p - 1.0)
            vertices.append((nx, ny))
            vx, vy = nx, ny

        for i in range(len(vertices) - 1):
            ax, ay = vertices[i]
            bx, by = vertices[i + 1]
            _stamp_line_segment(mask, ax, ay, bx, by, half_w)

    return mask


def combine_background_and_cracks(
    background: np.ndarray,
    crack_mask: np.ndarray,
    crack_strength: float,
    crack_mode: str,
) -> np.ndarray:
    """Combine GRF background and crack mask into one conductivity map."""
    if crack_mode == "subtractive":
        raw = background - crack_strength * crack_mask
    elif crack_mode == "replace_low":
        raw = background * (1.0 - crack_mask) + (-crack_strength) * crack_mask
    elif crack_mode == "replace_high":
        raw = background * (1.0 - crack_mask) + crack_strength * crack_mask
    else:
        raise ValueError(f"Unknown crack_mode: {crack_mode}")
    return raw


def generate_grf_sample(
    p: int,
    corr_len_px: float,
    sigma: float,
    abs_clip: float | None,
    rng: np.random.Generator,
    conductivity_offset: float = 0.0,
) -> np.ndarray:
    """Generate one Gaussian random field sample on a p x p grid."""
    white = rng.normal(0.0, 1.0, size=(p, p))

    # Angular frequencies in radians per pixel.
    kx = 2.0 * np.pi * np.fft.fftfreq(p)
    ky = 2.0 * np.pi * np.fft.fftfreq(p)
    kxx, kyy = np.meshgrid(kx, ky, indexing="ij")
    k2 = kxx * kxx + kyy * kyy

    # Gaussian low-pass in frequency domain.
    # corr_len_px is an approximate correlation length in pixels.
    filt = np.exp(-0.5 * (corr_len_px * corr_len_px) * k2)
    field = np.fft.ifft2(np.fft.fft2(white) * filt).real

    field = field - field.mean()
    field_std = field.std()
    if field_std > 0:
        field = field / field_std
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
    """Generate one GRF sample from a truncated KL expansion using Fourier modes."""
    kx = 2.0 * np.pi * np.fft.fftfreq(p)
    ky = 2.0 * np.pi * np.fft.fftfreq(p)
    kxx, kyy = np.meshgrid(kx, ky, indexing="ij")
    k2 = kxx * kxx + kyy * kyy

    # Target GRF spectral density used earlier for FFT-based sampling.
    spec = np.exp(-0.5 * (corr_len_px * corr_len_px) * k2)
    spec[0, 0] = 0.0  # keep zero-mean background

    # Keep the top-energy modes as a finite-dimensional KL basis.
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

    # Enforce Hermitian symmetry for a real-valued spatial field.
    coeff_hat = 0.5 * (coeff_hat + np.conj(np.flip(np.flip(coeff_hat, axis=0), axis=1)))
    field = np.fft.ifft2(coeff_hat).real

    field = field - field.mean()
    field_std = field.std()
    if field_std > 0:
        field = field / field_std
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
    """Build truncated KL basis from explicit covariance eigendecomposition."""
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
    """Generate one GRF sample via explicit covariance KL eigenpairs."""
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


def plot_kl_modes(
    background_model: str,
    p: int,
    corr_len_px: float,
    kl_rank: int,
    kl_evals: np.ndarray | None = None,
    kl_evecs: np.ndarray | None = None,
) -> None:
    """Plot the first kl_rank KL modes in a grid."""
    if background_model == "kl_eig":
        if kl_evals is None or kl_evecs is None:
            return
        n_modes = min(int(kl_rank), kl_evals.shape[0])
        modes = [kl_evecs[:, i].reshape((p, p)) for i in range(n_modes)]
        eigenvalues = kl_evals[:n_modes]
        title_prefix = "KL-eig"
    elif background_model == "kl_grf":
        kx = 2.0 * np.pi * np.fft.fftfreq(p)
        ky = 2.0 * np.pi * np.fft.fftfreq(p)
        kxx, kyy = np.meshgrid(kx, ky, indexing="ij")
        k2 = kxx * kxx + kyy * kyy
        spec = np.exp(-0.5 * (corr_len_px * corr_len_px) * k2)
        spec[0, 0] = 0.0
        flat_idx = np.argsort(spec.ravel())[::-1]
        n_modes = min(int(kl_rank), p * p)
        keep = flat_idx[:n_modes]
        modes = []
        eigenvalues = np.zeros(n_modes)
        for rank_i, idx in enumerate(keep):
            ii, jj = np.unravel_index(int(idx), (p, p))
            eigenvalues[rank_i] = spec[ii, jj]
            basis_hat = np.zeros((p, p), dtype=np.complex128)
            basis_hat[ii, jj] = 1.0
            mode = np.fft.ifft2(basis_hat).real
            modes.append(mode)
        title_prefix = "KL-Fourier"
    else:
        return

    cols = min(5, n_modes)
    rows = int(np.ceil(n_modes / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.0 * cols, 3.0 * rows), constrained_layout=True)
    axes_flat = np.atleast_1d(axes).ravel()

    for i in range(n_modes):
        ax = axes_flat[i]
        im = ax.imshow(modes[i], cmap="RdBu_r")
        ax.set_title(f"Mode {i+1}\n$\\lambda$={eigenvalues[i]:.4g}", fontsize=9)
        ax.axis("off")
        fig.colorbar(im, ax=ax, shrink=0.75)

    for i in range(n_modes, len(axes_flat)):
        axes_flat[i].axis("off")

    fig.suptitle(
        f"{title_prefix} modes | p={p}, corr_len_px={corr_len_px:.3g}, rank={n_modes}",
        fontsize=12,
    )
    plt.show()


def main() -> None:
    parser = argparse.ArgumentParser(description="Temporary GRF image exploration tool.")
    parser.add_argument("--background-model", type=str, choices=["fft_grf", "kl_grf", "kl_eig"], default="kl_eig")
    parser.add_argument("--kl-rank", type=int, default=10)
    parser.add_argument("--crack-model", type=str, choices=["polyline", "realistic", "segments"], default="polyline")
    args = parser.parse_args()

    seed=1204347
    p = 64
    n_samples = 10
    corr_len_px = 2.0
    sigma = 0.05
    abs_clip = 0.15+0.15
    #sigma = 0.15
    #abs_clip = 0.05


    crack_strength = 1.0
    crack_mode = "replace_high"
    n_cracks = 1
    crack_width_px = 3.0
    crack_segment_len_px = 30
    crack_steps_min = 10
    crack_steps_max = 30

    rng = np.random.default_rng(int(seed))
    print(f"Using corr_len_px={corr_len_px:.6g}")
    print(f"Background model: {args.background_model}, kl_rank={int(args.kl_rank)}")
    if args.background_model == "kl_grf":
        plot_kl_modes(
            background_model="kl_grf",
            p=p,
            corr_len_px=corr_len_px,
            kl_rank=int(args.kl_rank),
        )
        samples = [
            generate_kl_grf_sample(
                p=p,
                corr_len_px=corr_len_px,
                sigma=sigma,
                kl_rank=int(args.kl_rank),
                abs_clip=abs_clip,
                rng=rng,
                conductivity_offset=(0.0 if abs_clip is None else abs_clip),
            )
            for _ in range(n_samples)
        ]
    elif args.background_model == "kl_eig":
        print("Building explicit KL covariance eigendecomposition...")
        kl_evals, kl_evecs = build_covariance_kl_basis(
            p=p,
            corr_len_px=corr_len_px,
            kl_rank=int(args.kl_rank),
        )
        plot_kl_modes(
            background_model="kl_eig",
            p=p,
            corr_len_px=corr_len_px,
            kl_rank=int(args.kl_rank),
            kl_evals=kl_evals,
            kl_evecs=kl_evecs,
        )
        samples = [
            generate_kl_eig_grf_sample(
                p=p,
                sigma=sigma,
                abs_clip=abs_clip,
                rng=rng,
                kl_evals=kl_evals,
                kl_evecs=kl_evecs,
                conductivity_offset=(0.0 if abs_clip is None else abs_clip),
            )
            for _ in range(n_samples)
        ]
    else:
        samples = [
            generate_grf_sample(
                p=p,
                corr_len_px=corr_len_px,
                sigma=sigma,
                abs_clip=abs_clip,
                rng=rng,
                conductivity_offset=(0.0 if abs_clip is None else abs_clip),
            )
            for _ in range(n_samples)
        ]
    if args.crack_model == "realistic":
        crack_masks = [
            generate_crack_mask_realistic(
                p=p,
                n_cracks=n_cracks,
                crack_width_px=crack_width_px,
                segment_len_px=crack_segment_len_px,
                n_steps_range=(crack_steps_min, crack_steps_max),
                rng=rng,
            )
            for _ in range(n_samples)
        ]
    elif args.crack_model == "segments":
        crack_masks = [
            generate_crack_mask_segments(
                p=p,
                n_cracks=n_cracks,
                crack_width_px=crack_width_px,
                n_vertices_range=(2, 5),
                rng=rng,
            )
            for _ in range(n_samples)
        ]
    else:
        crack_masks = [
            generate_crack_mask(
                p=p,
                n_cracks=n_cracks,
                crack_width_px=crack_width_px,
                segment_len_px=crack_segment_len_px,
                n_steps_range=(crack_steps_min, crack_steps_max),
                rng=rng,
            )
            for _ in range(n_samples)
        ]
    combined = [
        combine_background_and_cracks(
            background=sample,
            crack_mask=crack_mask,
            crack_strength=crack_strength,
            crack_mode=crack_mode,
            
        )
        for sample, crack_mask in zip(samples, crack_masks)
    ]

    vmin = min(float(np.min(s)) for s in samples)
    vmax = max(float(np.max(s)) for s in samples)
    if vmax <= vmin:
        vmax = vmin + 1e-6

    comb_vmin = min(float(np.min(c)) for c in combined)
    comb_vmax = max(float(np.max(c)) for c in combined)
    if comb_vmax <= comb_vmin:
        comb_vmax = comb_vmin + 1e-6

    fig, axes = plt.subplots(n_samples, 3, figsize=(10.8, 3.0 * n_samples), constrained_layout=True)
    axes = np.atleast_2d(axes)

    for i, (sample, crack_mask, cond) in enumerate(zip(samples, crack_masks, combined)):
        ax_bg = axes[i, 0]
        im = ax_bg.imshow(sample, cmap="viridis", vmin=vmin, vmax=vmax)
        ax_bg.set_title(f"Background GRF #{i + 1}")
        ax_bg.axis("off")

        ax_cr = axes[i, 1]
        ax_cr.imshow(crack_mask, cmap="viridis", vmin=0.0, vmax=1.0)
        ax_cr.set_title(f"Crack mask #{i + 1}")
        ax_cr.axis("off")

        ax_co = axes[i, 2]
        im_comb = ax_co.imshow(cond, cmap="viridis", vmin=comb_vmin, vmax=comb_vmax)
        ax_co.set_title(f"Combined conductivity #{i + 1}")
        ax_co.axis("off")

    fig.colorbar(im, ax=axes[:, 0].ravel().tolist(), shrink=0.85, label="Background conductivity")
    fig.colorbar(im_comb, ax=axes[:, 2].ravel().tolist(), shrink=0.85, label="Combined conductivity")
    fig.suptitle(
        f"{args.background_model} + crack exploration | p={p}, corr_len_px={corr_len_px:.3g}, sigma={sigma:.3g}, "
        f"kl_rank={int(args.kl_rank)}, "
        f"crack_model={args.crack_model}, "
        f"grf_abs_clip={('None' if abs_clip is None else f'{abs_clip:.3g}')}, "
        f"crack_strength={crack_strength:.3g}, mode={crack_mode}, "
        f"n_cracks={n_cracks}, crack_width_px={crack_width_px:.3g}, seed={int(seed)}"
    )
    plt.show()


if __name__ == "__main__":
    main()
