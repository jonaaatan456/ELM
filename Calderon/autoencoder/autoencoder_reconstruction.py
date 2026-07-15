from pathlib import Path
import argparse

import jax
import jax.numpy as jnp
import numpy as np
from disk_ae_shared import decode_by_model_type, encode_by_model_type, load_checkpoint

try:
    import matplotlib.pyplot as plt
except ImportError:  # pragma: no cover
    plt = None


def make_pixel_centers(p: int):
    h = 2.0 / p
    coords_1d = jnp.linspace(-1.0 + 0.5 * h, 1.0 - 0.5 * h, p)
    xx, yy = jnp.meshgrid(coords_1d, coords_1d, indexing="xy")
    return jnp.stack([xx.reshape(-1), yy.reshape(-1)], axis=1)


def sample_disk_center(radius: float, key):
    min_c = -1.0 + radius
    max_c = 1.0 - radius
    return jax.random.uniform(key, shape=(2,), minval=min_c, maxval=max_c)


@jax.jit
def disk_image_from_center(centers_grid, center, radius):
    diff = centers_grid - center[None, :]
    dist2 = jnp.sum(diff * diff, axis=1)
    return (dist2 <= (radius * radius)).astype(jnp.float32)


def sample_ellipse_target_params(
    a_range: tuple[float, float],
    b_range: tuple[float, float],
    key,
):
    """Sample a single contained ellipse parameter vector [cx, cy, a, b, theta]."""
    ka, kb, kth, ku = jax.random.split(key, 4)
    a = jax.random.uniform(ka, shape=(), minval=a_range[0], maxval=a_range[1])
    b = jax.random.uniform(kb, shape=(), minval=b_range[0], maxval=b_range[1])
    theta = jax.random.uniform(kth, shape=(), minval=-jnp.pi, maxval=jnp.pi)
    c = jnp.cos(theta)
    s = jnp.sin(theta)
    hx = jnp.sqrt((a * c) ** 2 + (b * s) ** 2)
    hy = jnp.sqrt((a * s) ** 2 + (b * c) ** 2)
    u = jax.random.uniform(ku, shape=(2,))
    cx = (-1.0 + hx) + u[0] * (2.0 - 2.0 * hx)
    cy = (-1.0 + hy) + u[1] * (2.0 - 2.0 * hy)
    return jnp.stack([cx, cy, a, b, theta], axis=0)


@jax.jit
def ellipse_image_from_params(centers_grid, ellipse_params):
    """Render one binary ellipse image from [cx, cy, a, b, theta]."""
    cx, cy, a, b, th = ellipse_params
    dx = centers_grid[:, 0] - cx
    dy = centers_grid[:, 1] - cy
    c = jnp.cos(th)
    s = jnp.sin(th)
    xr = c * dx + s * dy
    yr = -s * dx + c * dy
    val = (xr / a) ** 2 + (yr / b) ** 2
    return (val <= 1.0).astype(jnp.float32)


def mlp_forward(params, x, final_sigmoid=False):
    h = x
    for i, lyr in enumerate(params):
        h = h @ lyr["w"] + lyr["b"]
        if i < len(params) - 1:
            h = jax.nn.relu(h)
        elif final_sigmoid:
            h = jax.nn.sigmoid(h)
    return h


def conv2d_same(x, params):
    y = jax.lax.conv_general_dilated(
        x,
        params["w"],
        window_strides=(1, 1),
        padding="SAME",
        dimension_numbers=("NHWC", "HWIO", "NHWC"),
    )
    return y + params["b"]


def conv2d_stride2_k4_p1(x, params):
    y = jax.lax.conv_general_dilated(
        x,
        params["w"],
        window_strides=(2, 2),
        padding=((1, 1), (1, 1)),
        dimension_numbers=("NHWC", "HWIO", "NHWC"),
    )
    return y + params["b"]


def encode_mlp(params, x):
    if "enc_shared" in params:
        h = mlp_forward(params["enc_shared"], x, final_sigmoid=False)
        return mlp_forward(params["enc_mu"], h, final_sigmoid=False)
    return mlp_forward(params["enc"], x, final_sigmoid=False)


def encode_conv(params, x_flat, p):
    bsz = x_flat.shape[0]
    x = x_flat.reshape((bsz, p, p, 1))
    h = jax.nn.relu(conv2d_stride2_k4_p1(x, params["enc_conv1"]))
    h = jax.nn.relu(conv2d_stride2_k4_p1(h, params["enc_conv2"]))
    h = jax.nn.relu(conv2d_stride2_k4_p1(h, params["enc_conv3"]))
    h = jax.nn.relu(conv2d_stride2_k4_p1(h, params["enc_conv4"]))
    h_flat = h.reshape((bsz, -1))
    if "enc_mu" in params:
        return h_flat @ params["enc_mu"]["w"] + params["enc_mu"]["b"]
    return h_flat @ params["enc_fc"]["w"] + params["enc_fc"]["b"]


def build_3d_latent_plot_coords(Z_ds: np.ndarray):
    """Map latents (N, d) to (N, 3) for plotting: first three coordinates only (no PCA).

    Uses z[:, :3]; if d < 3, remaining axes are padded with zeros.
    """
    Z_ds = np.asarray(Z_ds, dtype=np.float32)
    d = int(Z_ds.shape[1])

    def project(z: np.ndarray) -> np.ndarray:
        z = np.atleast_2d(np.asarray(z, dtype=np.float32))
        m = z.shape[0]
        out = np.zeros((m, 3), dtype=np.float32)
        take = min(d, 3)
        if take > 0:
            out[:, :take] = z[:, :take]
        return out

    return project(Z_ds), project


def _set_axes3d_equal_box(ax, mins: np.ndarray, maxs: np.ndarray):
    """Cube-like limits so 3D aspect is not wildly skewed."""
    ctr = 0.5 * (mins + maxs)
    span = float(np.max(maxs - mins))
    if span < 1e-12:
        span = 1.0
    half = 0.5 * span
    ax.set_xlim3d(ctr[0] - half, ctr[0] + half)
    ax.set_ylim3d(ctr[1] - half, ctr[1] + half)
    ax.set_zlim3d(ctr[2] - half, ctr[2] + half)


def encode_images_batch(params, model_type: str, p: int, x_flat: np.ndarray, batch_size: int) -> np.ndarray:
    """Encode flat images (N, p*p) to latent vectors (N, latent_dim)."""
    n = x_flat.shape[0]
    out = []
    for s in range(0, n, batch_size):
        e = min(s + batch_size, n)
        xb = jnp.asarray(x_flat[s:e], dtype=jnp.float32)
        zb = encode_by_model_type(params, model_type, xb, p)
        out.append(np.asarray(zb, dtype=np.float32))
    return np.concatenate(out, axis=0)


def valid_center_bounds(radius: float) -> tuple[float, float]:
    """Disk centers lie in [lo, hi]^2 with lo = -1+radius, hi = 1-radius."""
    lo = -1.0 + float(radius)
    hi = 1.0 - float(radius)
    return lo, hi


def square_grid_triangles(nx: int, ny: int) -> np.ndarray:
    """Triangles for meshgrid(xs, ys, indexing='xy').ravel() order: idx = ix*ny + jy."""
    tris = []
    for ix in range(nx - 1):
        for jy in range(ny - 1):
            a = ix * ny + jy
            b = (ix + 1) * ny + jy
            c = (ix + 1) * ny + (jy + 1)
            d = ix * ny + (jy + 1)
            tris.append([a, b, c])
            tris.append([a, c, d])
    return np.asarray(tris, dtype=np.int32)


def build_center_square_mesh(nx: int, ny: int, lo: float, hi: float) -> tuple[np.ndarray, np.ndarray]:
    """Vertices (nx*ny, 2) in [lo,hi]^2 and triangle list (nt, 3)."""
    xs = np.linspace(lo, hi, nx, dtype=np.float32)
    ys = np.linspace(lo, hi, ny, dtype=np.float32)
    xi, yi = np.meshgrid(xs, ys, indexing="xy")
    centers = np.column_stack([xi.ravel(), yi.ravel()])
    tri = square_grid_triangles(nx, ny)
    return centers, tri


def disk_images_for_centers(
    centers_grid: jnp.ndarray,
    centers_xy: np.ndarray,
    radius: float,
    chunk: int,
) -> np.ndarray:
    """Render disk images for each center; shape (N, p*p)."""
    imgs = []
    n = centers_xy.shape[0]
    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        csub = jnp.asarray(centers_xy[s:e], dtype=jnp.float32)
        batch = jax.vmap(lambda c: disk_image_from_center(centers_grid, c, radius))(csub)
        imgs.append(np.asarray(batch, dtype=np.float32))
    return np.concatenate(imgs, axis=0)


def compute_encoded_center_mesh(
    params,
    model_type: str,
    p: int,
    centers_grid: jnp.ndarray,
    radius: float,
    n_mesh: int,
    disk_chunk: int,
    encode_batch: int,
) -> dict:
    """Triangular mesh on valid center square → disk images → encoder → latent 3D plot coords."""
    lo, hi = valid_center_bounds(radius)
    n_mesh = max(2, int(n_mesh))
    centers_xy, surf_triangles = build_center_square_mesh(n_mesh, n_mesh, lo, hi)
    print(
        f"Valid center mesh {n_mesh}×{n_mesh} on [{lo:.4f},{hi:.4f}]² "
        f"→ {centers_xy.shape[0]} disk images → encoder → latent surface..."
    )
    x_flat = disk_images_for_centers(
        centers_grid,
        centers_xy,
        radius,
        max(1, int(disk_chunk)),
    )
    Z_enc = encode_images_batch(
        params,
        model_type,
        p,
        x_flat,
        max(1, int(encode_batch)),
    )
    Z_surf_3d, proj_latent_3d = build_3d_latent_plot_coords(Z_enc)
    return {
        "centers_xy": centers_xy,
        "surf_triangles": surf_triangles,
        "Z_enc": Z_enc,
        "Z_surf_3d": Z_surf_3d,
        "proj_latent_3d": proj_latent_3d,
        "center_lo": lo,
        "center_hi": hi,
        "center_mesh_n": n_mesh,
    }


def upsample2x(x):
    return jnp.repeat(jnp.repeat(x, 2, axis=1), 2, axis=2)


def resize_to(x, h, w):
    return jax.image.resize(x, (x.shape[0], h, w, x.shape[3]), method="nearest")


def decode_mlp(params, z):
    return mlp_forward(params["dec"], z, final_sigmoid=True)


def decode_conv(params, z, p):
    bsz = z.shape[0]
    flat_dim = int(params["dec_fc"]["b"].shape[0])
    d = jax.nn.relu(z @ params["dec_fc"]["w"] + params["dec_fc"]["b"])

    if ("dec_conv3" in params) and ("dec_out" in params) and (flat_dim % 36 == 0):
        c2 = flat_dim // (6 * 6)
        d = d.reshape((bsz, 6, 6, c2))
        d = resize_to(d, 12, 12)
        d = jax.nn.relu(conv2d_same(d, params["dec_conv1"]))
        d = resize_to(d, 25, 25)
        d = jax.nn.relu(conv2d_same(d, params["dec_conv2"]))
        d = resize_to(d, 50, 50)
        d = jax.nn.relu(conv2d_same(d, params["dec_conv3"]))
        d = resize_to(d, 100, 100)
        d = jax.nn.sigmoid(conv2d_same(d, params["dec_out"]))
    else:
        h2 = p // 4
        c2_old = flat_dim // (h2 * h2)
        d = d.reshape((bsz, h2, h2, c2_old))
        d = upsample2x(d)
        d = jax.nn.relu(conv2d_same(d, params["dec_conv1"]))
        d = upsample2x(d)
        d = jax.nn.sigmoid(conv2d_same(d, params["dec_conv2"]))

    return d.reshape((bsz, p * p))


def _normalize_shape_type(val) -> str:
    """Normalize shape metadata loaded from npz/object dicts."""
    if isinstance(val, np.ndarray):
        if val.shape == ():
            val = val.item()
        elif val.size == 1:
            val = val.reshape(()).item()
    if isinstance(val, bytes):
        val = val.decode("utf-8", errors="ignore")
    s = str(val).strip().lower()
    if s.startswith("b'") and s.endswith("'"):
        s = s[2:-1]
    return s


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=str, default="disk_ae_model_final_6.npz")
    #parser.add_argument("--model-path", type=str, default="disk_ae_model_final_6.npz")
    parser.add_argument(
        "--dataset-path",
        type=str,
        default="",
        help=(
            "Dataset .npz path. If omitted, inferred from --model-path prefix "
            "(e.g., myrun_model*.npz/.eqx -> myrun_dataset.npz)."
        ),
    )
    parser.add_argument("--radius", type=float, default=0.35)
    parser.add_argument(
        "--target-shape-type",
        type=str,
        default="ellipse",
        choices=["auto", "disk", "ellipse"],
        help=(
            "Target shape to invert. 'auto' uses dataset metadata; "
            "'disk'/'ellipse' overrides dataset shape_type."
        ),
    )
    parser.add_argument("--seed", type=int, default=1258)
    parser.add_argument(
        "--z-init-seed",
        type=int,
        default=None,
        help=(
            "Seed used only for latent initialization (and restart sampling). "
            "If omitted, uses --seed."
        ),
    )
    parser.add_argument("--n-iter", type=int, default=12000)
    parser.add_argument("--lr", type=float, default=1e-1)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--n-restarts", type=int, default=1)
    parser.add_argument("--loss-type", type=str, default="bce", choices=["mse", "bce"])
    parser.add_argument(
        "--z-penalty",
        type=float,
        default=0.0,
        help="L2 penalty weight on latent vector: adds z_penalty * mean(z^2) to loss.",
    )
    parser.add_argument("--output-prefix", type=str, default="latent_inverse")
    parser.add_argument("--plot", action="store_true")
    parser.add_argument(
        "--plot-live",
        action="store_true",
        help="During optimization, refresh: target | decode | loss | 3D mesh surface + trajectory.",
    )
    parser.add_argument(
        "--plot-every",
        type=int,
        default=10,
        help="Update live plot every this many iterations (also at iter 1 and final).",
    )
    parser.add_argument(
        "--plot-multi-inits",
        "--multi-inits",
        action="store_true",
        help=(
            "After optimization, show decoded images over iterations for each restart "
            "(suppresses loss subplot and latent-surface subplot)."
        ),
    )
    parser.add_argument(
        "--plot-multi-steps",
        type=int,
        default=8,
        help="Number of iteration snapshots per restart in --plot-multi-inits mode.",
    )
    parser.add_argument(
        "--center-mesh-n",
        type=int,
        default=48,
        help="Regular grid size per side on valid center square [-1+r,1-r]^2 for latent surface.",
    )
    parser.add_argument(
        "--disk-render-chunk",
        type=int,
        default=256,
        help="Batch size for vmap disk rendering along the center mesh.",
    )
    parser.add_argument(
        "--encode-batch-size",
        type=int,
        default=256,
        help="Batch size when encoding mesh images through the encoder.",
    )
    parser.add_argument(
        "--no-export-matlab",
        action="store_true",
        help="Do not write a MATLAB .mat file; skip building the center mesh if not needed for plotting.",
    )
    parser.add_argument(
        "--matlab-out",
        type=str,
        default="",
        help="Path for .mat export (default: same as --output-prefix with .mat).",
    )
    args = parser.parse_args()

    model_path = Path(args.model_path)
    if args.dataset_path:
        dataset_path = Path(args.dataset_path)
    else:
        stem = model_path.stem
        run_prefix = stem.split("_model", 1)[0] if "_model" in stem else stem
        dataset_path = model_path.with_name(f"{run_prefix}_dataset.npz")
        print(f"Inferred dataset path from model path: {dataset_path}")
    if args.plot_live and plt is None:
        raise RuntimeError("--plot-live requires matplotlib; install it or omit --plot-live.")

    bundle = load_checkpoint(model_path=model_path, dataset_path=dataset_path)
    model_npz = bundle["model"]
    data = bundle["data"]
    p = int(bundle["p"])
    latent_dim = int(bundle["latent_dim"])
    model_type = bundle["model_type"]
    params = bundle["params"]
    model_config = bundle["model_config"]
    shape_type_ds = _normalize_shape_type(data["shape_type"]) if ("shape_type" in data) else "disk"
    if args.target_shape_type == "auto":
        shape_type = shape_type_ds
    else:
        shape_type = args.target_shape_type
    model_shape_type = None
    if model_npz is not None and ("trained_shape_type" in model_npz):
        model_shape_type = _normalize_shape_type(model_npz["trained_shape_type"])
    elif "trained_shape_type" in model_config:
        model_shape_type = _normalize_shape_type(model_config["trained_shape_type"])
    elif "shape_type" in model_config:
        model_shape_type = _normalize_shape_type(model_config["shape_type"])
    if model_shape_type is not None:
        print(f"model trained_shape_type: {model_shape_type}")
    print(f"dataset shape_type: {shape_type_ds}")
    if args.target_shape_type != "auto":
        print(f"target shape_type override: {shape_type}")
    if (model_shape_type is not None) and (model_shape_type != shape_type_ds):
        raise ValueError(
            "Model and dataset shape types disagree: "
            f"model trained_shape_type={model_shape_type}, dataset shape_type={shape_type_ds}. "
            "Use matching --model-path/--dataset-path files from the same run."
        )
    if shape_type == "ellipse" and ("ellipse_a_range" in data) and ("ellipse_b_range" in data):
        ea = np.asarray(data["ellipse_a_range"], dtype=np.float32)
        eb = np.asarray(data["ellipse_b_range"], dtype=np.float32)
        print(
            f"ellipse ranges: a in [{float(ea[0]):.4f}, {float(ea[1]):.4f}], "
            f"b in [{float(eb[0]):.4f}, {float(eb[1]):.4f}]"
        )

    key_tgt = jax.random.PRNGKey(args.seed)
    z_init_seed = int(args.z_init_seed) if args.z_init_seed is not None else int(args.seed)
    key_z0 = jax.random.PRNGKey(z_init_seed)

    centers_grid = make_pixel_centers(p)
    target_center = None
    target_ellipse_params = None
    if shape_type == "disk":
        target_center = sample_disk_center(args.radius, key_tgt)
        target = disk_image_from_center(centers_grid, target_center, args.radius)
    elif shape_type == "ellipse":
        if ("ellipse_a_range" in data) and ("ellipse_b_range" in data):
            a_rng = tuple(np.asarray(data["ellipse_a_range"], dtype=np.float32).tolist())
            b_rng = tuple(np.asarray(data["ellipse_b_range"], dtype=np.float32).tolist())
        else:
            a_rng = (0.12, 0.45)
            b_rng = (0.12, 0.45)
        target_ellipse_params = sample_ellipse_target_params(a_rng, b_rng, key_tgt)
        target = ellipse_image_from_params(centers_grid, target_ellipse_params)
    else:
        raise ValueError(f"Unsupported shape_type in dataset: {shape_type}")

    def decode(z_batch):
        return decode_by_model_type(
            params, model_type, z_batch, p=p, model_config=model_config
        )

    def loss_fn(z_vec):
        pred = decode(z_vec[None, :])[0]
        if args.loss_type == "mse":
            recon = jnp.mean((pred - target) ** 2)
        else:
            eps = 1e-7
            pred = jnp.clip(pred, eps, 1.0 - eps)
            recon = -jnp.mean(
                target * jnp.log(pred) + (1.0 - target) * jnp.log(1.0 - pred)
            )
        z_reg = args.z_penalty * jnp.mean(z_vec * z_vec)
        return recon + z_reg

    grad_fn = jax.jit(jax.grad(loss_fn))
    loss_jit = jax.jit(loss_fn)

    use_latent_surface_plot = (latent_dim <= 3) and (shape_type == "disk")
    if not use_latent_surface_plot and (args.plot or args.plot_live):
        if latent_dim > 3:
            print(
                "latent_dim > 3: skipping latent-surface subplot and trajectory plot; "
                "showing target/reconstruction/loss only."
            )
        elif shape_type != "disk":
            print(
                f"shape_type={shape_type}: latent-surface mesh visualization is only "
                "implemented for disk-center parameterization. Showing target/reconstruction/loss only."
            )

    mesh_pack = None
    Z_surf_3d = None
    proj_latent_3d = None
    surf_triangles = None
    centers_xy = None
    if (args.plot or args.plot_live) and use_latent_surface_plot:
        mesh_pack = compute_encoded_center_mesh(
            params,
            model_type,
            p,
            centers_grid,
            args.radius,
            args.center_mesh_n,
            args.disk_render_chunk,
            args.encode_batch_size,
        )
        Z_surf_3d = mesh_pack["Z_surf_3d"]
        proj_latent_3d = mesh_pack["proj_latent_3d"]
        surf_triangles = mesh_pack["surf_triangles"]
        centers_xy = mesh_pack["centers_xy"]

    n_iter = int(args.n_iter)
    lr = float(args.lr)
    log_every = max(1, int(args.log_every))
    n_restarts = max(1, int(args.n_restarts))
    plot_every_live = max(1, int(args.plot_every))

    target_mean = float(jnp.mean(target))
    mse_zero_baseline = target_mean
    print(f"target occupancy (mean pixel value): {target_mean:.6e}")
    print(f"mse zero-image baseline:             {mse_zero_baseline:.6e}")

    print(
        f"model_type={model_type} | latent_dim={latent_dim} | "
        f"shape_type={shape_type} | z_penalty={float(args.z_penalty):.3e}"
    )
    print(f"target seed={int(args.seed)} | z-init seed={z_init_seed}")
    best_loss = np.inf
    best_z = None
    best_hist = None
    best_z_hist = None
    x_init_pool = np.asarray(
        data["X_train"] if "X_train" in data else data["X"],
        dtype=np.float32,
    )
    print(f"initial-z pool images: {x_init_pool.shape[0]}")

    target_np = np.asarray(target, dtype=np.float32).reshape(p, p)
    loss_ylab = "BCE" if args.loss_type == "bce" else "MSE"
    ax3_xl, ax3_yl, ax3_zl = r"$z_0$", r"$z_1$", r"$z_2$"
    latent3d_title_extra = (
        f" — first 3 of d={latent_dim}" if latent_dim > 3 else ""
    )

    live_fig = None
    live_axes = None
    live_im = None
    loss_line = None
    live_traj_line = None
    live_z_curr = None
    multi_pred_frames = []
    multi_frame_iters = None
    if args.plot_multi_inits:
        n_steps = max(2, int(args.plot_multi_steps))
        multi_frame_iters = np.linspace(0, n_iter, n_steps, dtype=np.int32)
        multi_frame_iters = np.unique(multi_frame_iters)

    if args.plot_live and args.plot_multi_inits and plt is not None:
        restart_z = []
        restart_loss_hist = []
        restart_z_hist = []
        restart_idx = []
        for r in range(n_restarts):
            key_z0, sub = jax.random.split(key_z0)
            idx = int(jax.random.randint(sub, shape=(), minval=0, maxval=x_init_pool.shape[0]))
            z = jax.random.normal(sub, (latent_dim,))
            loss_hist = np.zeros((n_iter + 1,), dtype=np.float32)
            z_hist = np.zeros((n_iter + 1, latent_dim), dtype=np.float32)
            loss_hist[0] = float(loss_jit(z))
            z_hist[0] = np.asarray(z, dtype=np.float32)
            z_norm0 = float(jnp.linalg.norm(z))
            print(
                f"restart {r+1}/{n_restarts} | init idx={idx} | "
                f"initial loss: {loss_hist[0]:.6e} | ||z||={z_norm0:.6e}"
            )
            restart_z.append(z)
            restart_loss_hist.append(loss_hist)
            restart_z_hist.append(z_hist)
            restart_idx.append(idx)

        plt.ion()
        n_panels = n_restarts + 1  # include target panel
        n_cols = int(np.ceil(np.sqrt(n_panels)))
        n_rows = int(np.ceil(n_panels / max(1, n_cols)))
        live_fig, live_axes_grid = plt.subplots(
            n_rows,
            n_cols,
            figsize=(2.4 * n_cols, 2.4 * n_rows),
            constrained_layout=True,
            squeeze=False,
        )
        # First panel is the fixed target for reference.
        ax_t = live_axes_grid[0, 0]
        ax_t.imshow(target_np, cmap="gray", vmin=0, vmax=1)
        ax_t.set_title("Target")
        ax_t.axis("off")
        live_ims = []
        for panel_idx in range(1, n_rows * n_cols):
            rr = panel_idx // n_cols
            cc = panel_idx % n_cols
            ax = live_axes_grid[rr, cc]
            r = panel_idx - 1
            if r < n_restarts:
                pred_init = np.asarray(
                    decode(restart_z[r][None, :])[0], dtype=np.float32
                ).reshape(p, p)
                im = ax.imshow(pred_init, cmap="gray", vmin=0, vmax=1)
                ax.set_title(f"restart {r+1} (iter 0)")
                ax.axis("off")
                live_ims.append(im)
            else:
                ax.axis("off")
        live_fig.suptitle("Live decoded evolution for all initial guesses")
        live_fig.canvas.draw_idle()
        plt.pause(0.01)

        for k in range(1, n_iter + 1):
            for r in range(n_restarts):
                z = restart_z[r]
                g = grad_fn(z)
                z = z - lr * g
                restart_z[r] = z
                lk = loss_jit(z)
                restart_loss_hist[r][k] = float(lk)
                restart_z_hist[r][k] = np.asarray(z, dtype=np.float32)
                if (k == 1 or k % log_every == 0 or k == n_iter):
                    z_norm = float(jnp.linalg.norm(z))
                    print(
                        f"restart {r+1}/{n_restarts} | iter {k:5d}/{n_iter} | "
                        f"loss={restart_loss_hist[r][k]:.6e} | ||z||={z_norm:.6e}"
                    )

            if k % plot_every_live == 0 or k == 1 or k == n_iter:
                for r in range(n_restarts):
                    pred_np = np.asarray(
                        decode(restart_z[r][None, :])[0], dtype=np.float32
                    ).reshape(p, p)
                    live_ims[r].set_data(pred_np)
                    panel_idx = r + 1
                    rr = panel_idx // n_cols
                    cc = panel_idx % n_cols
                    live_axes_grid[rr, cc].set_title(f"restart {r+1} (iter {k})")
                live_fig.suptitle(f"Live decoded evolution for all initial guesses | iter {k}")
                live_fig.canvas.draw_idle()
                plt.pause(0.01)

        for r in range(n_restarts):
            loss_hist = restart_loss_hist[r]
            z_hist = restart_z_hist[r]
            z = restart_z[r]
            if loss_hist[-1] < best_loss:
                best_loss = float(loss_hist[-1])
                best_z = z
                best_hist = loss_hist.copy()
                best_z_hist = z_hist.copy()
            if args.plot_multi_inits:
                zh_sel = np.asarray(z_hist[multi_frame_iters], dtype=np.float32)
                pred_sel = np.asarray(
                    decode(jnp.asarray(zh_sel)), dtype=np.float32
                ).reshape(-1, p, p)
                multi_pred_frames.append(pred_sel)
    else:
        for r in range(n_restarts):
            key_z0, sub = jax.random.split(key_z0)
            idx = int(jax.random.randint(sub, shape=(), minval=0, maxval=x_init_pool.shape[0]))
            x0 = jnp.asarray(x_init_pool[idx : idx + 1], dtype=jnp.float32)
            z = jax.random.normal(sub, (latent_dim,))
            #z = encode_by_model_type(params, model_type, x0, p)[0]
            loss_hist = np.zeros((n_iter + 1,), dtype=np.float32)
            z_hist = np.zeros((n_iter + 1, latent_dim), dtype=np.float32)
            loss_hist[0] = float(loss_jit(z))
            z_hist[0] = np.asarray(z, dtype=np.float32)
            z_norm0 = float(jnp.linalg.norm(z))
            print(
                f"restart {r+1}/{n_restarts} | init idx={idx} | "
                f"initial loss: {loss_hist[0]:.6e} | ||z||={z_norm0:.6e}"
            )

            if args.plot_live and plt is not None and r == 0 and live_fig is None:
                plt.ion()
                if use_latent_surface_plot:
                    live_fig = plt.figure(figsize=(16, 4), constrained_layout=True)
                    live_axes = [
                        live_fig.add_subplot(1, 4, 1),
                        live_fig.add_subplot(1, 4, 2),
                        live_fig.add_subplot(1, 4, 3),
                        live_fig.add_subplot(1, 4, 4, projection="3d"),
                    ]
                else:
                    live_fig, live_axes = plt.subplots(1, 3, figsize=(12, 4), constrained_layout=True)
                pred_init = np.asarray(decode(z[None, :])[0], dtype=np.float32).reshape(p, p)
                live_axes[0].imshow(target_np, cmap="gray", vmin=0, vmax=1)
                live_axes[0].set_title("Target")
                live_axes[0].axis("off")
                live_im = live_axes[1].imshow(pred_init, cmap="gray", vmin=0, vmax=1)
                live_axes[1].set_title("Decoded z (iter 0)")
                live_axes[1].axis("off")
                loss_line, = live_axes[2].semilogy([0], [loss_hist[0] + 1e-12], lw=1.5)
                live_axes[2].set_xlim(0, n_iter)
                live_axes[2].set_xlabel("Iteration")
                live_axes[2].set_ylabel(loss_ylab)
                live_axes[2].set_title(f"Loss ({loss_ylab})")
                live_axes[2].grid(True, alpha=0.3)
                if use_latent_surface_plot:
                    ax3 = live_axes[3]
                    z0_3 = proj_latent_3d(z_hist[0:1])[0]
                    ax3.plot_trisurf(
                        Z_surf_3d[:, 0],
                        Z_surf_3d[:, 1],
                        Z_surf_3d[:, 2],
                        triangles=surf_triangles,
                        cmap="viridis",
                        linewidth=0.08,
                        antialiased=True,
                        alpha=0.88,
                    )
                    live_traj_line, = ax3.plot(
                        [z0_3[0]],
                        [z0_3[1]],
                        [z0_3[2]],
                        color="crimson",
                        lw=1.4,
                        alpha=0.95,
                    )
                    ax3.plot(
                        [z0_3[0]],
                        [z0_3[1]],
                        [z0_3[2]],
                        "o",
                        color="red",
                        ms=5,
                        zorder=5,
                        label="start",
                    )
                    live_z_curr, = ax3.plot(
                        [z0_3[0]],
                        [z0_3[1]],
                        [z0_3[2]],
                        "o",
                        color="black",
                        ms=6,
                        zorder=6,
                        label="current z",
                    )
                    pts0 = np.vstack([Z_surf_3d, z0_3.reshape(1, 3)])
                    _set_axes3d_equal_box(ax3, pts0.min(axis=0), pts0.max(axis=0))
                    ax3.set_title(f"Encoded center mesh + path{latent3d_title_extra}")
                    ax3.set_xlabel(ax3_xl)
                    ax3.set_ylabel(ax3_yl)
                    ax3.set_zlabel(ax3_zl)
                    ax3.legend(loc="upper right", fontsize=8)
                live_fig.canvas.draw_idle()
                plt.pause(0.01)

            for k in range(1, n_iter + 1):
                g = grad_fn(z)
                z = z - lr * g
                lk = loss_jit(z)
                loss_hist[k] = float(lk)
                z_hist[k] = np.asarray(z, dtype=np.float32)
                if (k == 1 or k % log_every == 0 or k == n_iter):
                    z_norm = float(jnp.linalg.norm(z))
                    print(f"iter {k:5d}/{n_iter} | loss={loss_hist[k]:.6e} | ||z||={z_norm:.6e}")

                if (
                    args.plot_live
                    and plt is not None
                    and r == 0
                    and live_fig is not None
                    and (k % plot_every_live == 0 or k == 1 or k == n_iter)
                ):
                    pred_np = np.asarray(decode(z[None, :])[0], dtype=np.float32).reshape(p, p)
                    live_im.set_data(pred_np)
                    iters = np.arange(0, k + 1)
                    loss_line.set_data(iters, loss_hist[: k + 1] + 1e-12)
                    live_axes[2].relim()
                    live_axes[2].autoscale_view()
                    live_axes[1].set_title(f"Decoded z (iter {k})")
                    if (
                        use_latent_surface_plot
                        and live_traj_line is not None
                        and live_z_curr is not None
                    ):
                        traj3 = proj_latent_3d(z_hist[: k + 1])
                        live_traj_line.set_data_3d(
                            traj3[:, 0],
                            traj3[:, 1],
                            traj3[:, 2],
                        )
                        c = traj3[-1]
                        live_z_curr.set_data_3d([c[0]], [c[1]], [c[2]])
                        pts = np.vstack([Z_surf_3d, traj3])
                        _set_axes3d_equal_box(
                            live_axes[3],
                            pts.min(axis=0),
                            pts.max(axis=0),
                        )
                    live_fig.canvas.draw_idle()
                    plt.pause(0.01)

            if loss_hist[-1] < best_loss:
                best_loss = float(loss_hist[-1])
                best_z = z
                best_hist = loss_hist.copy()
                best_z_hist = z_hist.copy()

            if args.plot_multi_inits:
                zh_sel = np.asarray(z_hist[multi_frame_iters], dtype=np.float32)
                pred_sel = np.asarray(
                    decode(jnp.asarray(zh_sel)), dtype=np.float32
                ).reshape(-1, p, p)
                multi_pred_frames.append(pred_sel)

    z = best_z
    loss_hist = best_hist
    z_hist = best_z_hist

    pred_final = np.asarray(decode(z[None, :])[0], dtype=np.float32).reshape(p, p)
    print(f"best final loss over restarts: {float(loss_hist[-1]):.6e}")
    print(f"predicted image mean:          {float(np.mean(pred_final)):.6e}")

    export_matlab = not bool(args.no_export_matlab)
    if export_matlab and mesh_pack is None and shape_type == "disk":
        mesh_pack = compute_encoded_center_mesh(
            params,
            model_type,
            p,
            centers_grid,
            args.radius,
            args.center_mesh_n,
            args.disk_render_chunk,
            args.encode_batch_size,
        )
        Z_surf_3d = mesh_pack["Z_surf_3d"]
        proj_latent_3d = mesh_pack["proj_latent_3d"]
        surf_triangles = mesh_pack["surf_triangles"]
        centers_xy = mesh_pack["centers_xy"]
    elif export_matlab and mesh_pack is None and shape_type != "disk":
        print(
            f"shape_type={shape_type}: skipping latent-surface export fields "
            "(disk-only mesh parameterization)."
        )

    traj_latent_3d = (
        np.asarray(proj_latent_3d(z_hist), dtype=np.float32)
        if mesh_pack is not None
        else None
    )

    pred_hist = None
    if export_matlab:
        print("Decoding z_hist (batched) for MATLAB animation frames...")
        zh = np.asarray(z_hist, dtype=np.float32)
        t_steps = zh.shape[0]
        batch_d = 128
        chunks = []
        for s in range(0, t_steps, batch_d):
            e = min(s + batch_d, t_steps)
            dec = decode(jnp.asarray(zh[s:e]))
            chunks.append(np.asarray(dec, dtype=np.float32).reshape(-1, p, p))
        pred_hist = np.concatenate(chunks, axis=0)
        print(f"pred_hist shape {pred_hist.shape} (per-iter decode for MATLAB animation).")

    out_prefix = Path(args.output_prefix)
    out_npz = out_prefix.with_suffix(".npz")
    npz_payload = dict(
        target=target_np,
        pred_final=pred_final,
        target_shape_type=np.asarray(shape_type),
        target_center=(
            np.asarray(target_center, dtype=np.float32)
            if target_center is not None
            else np.asarray([np.nan, np.nan], dtype=np.float32)
        ),
        target_ellipse_params=(
            np.asarray(target_ellipse_params, dtype=np.float32)
            if target_ellipse_params is not None
            else np.asarray([np.nan, np.nan, np.nan, np.nan, np.nan], dtype=np.float32)
        ),
        radius=np.asarray(args.radius, dtype=np.float32),
        z_final=np.asarray(z, dtype=np.float32),
        z_hist=z_hist,
        loss_hist=loss_hist,
        model_type=np.asarray(model_type),
        latent_dim=np.asarray(latent_dim, dtype=np.int32),
        p=np.asarray(p, dtype=np.int32),
        n_iter=np.asarray(n_iter, dtype=np.int32),
        lr=np.asarray(lr, dtype=np.float32),
        #seed=np.asarray(args.seed, dtype=np.int32),
        #z_init_seed=np.asarray(z_init_seed, dtype=np.int32),
        loss_type=np.asarray(args.loss_type),
    )
    if mesh_pack is not None:
        npz_payload.update(
            Z_surface_3d=mesh_pack["Z_surf_3d"],
            Z_enc_mesh=mesh_pack["Z_enc"],
            surface_triangles_0based=np.asarray(mesh_pack["surf_triangles"], dtype=np.int32),
            surface_triangles_1based=np.asarray(mesh_pack["surf_triangles"] + 1, dtype=np.int32),
            centers_xy=mesh_pack["centers_xy"],
            center_lo=np.float32(mesh_pack["center_lo"]),
            center_hi=np.float32(mesh_pack["center_hi"]),
            center_mesh_n=np.asarray(mesh_pack["center_mesh_n"], dtype=np.int32),
            traj_latent_3d=traj_latent_3d,
        )
        if pred_hist is not None:
            npz_payload["pred_hist"] = pred_hist
    np.savez_compressed(out_npz, **npz_payload)
    print(f"Saved inversion results: {out_npz.resolve()}")

    mat_path = Path(args.matlab_out) if str(args.matlab_out).strip() else out_prefix.with_suffix(".mat")
    if export_matlab:
        try:
            from scipy.io import savemat
        except ImportError:
            savemat = None
        if savemat is not None:
            mdict = {
                "target": target_np,
                "pred_final": pred_final,
                "loss_hist": loss_hist.reshape(-1, 1),
                "iterations": np.arange(loss_hist.shape[0], dtype=np.float64).reshape(-1, 1),
                "z_hist": z_hist,
                "z_final": np.asarray(z, dtype=np.float32).reshape(1, -1),
                "target_shape_type": shape_type,
                "target_center": (
                    np.asarray(target_center, dtype=np.float64).reshape(1, 2)
                    if target_center is not None
                    else np.full((1, 2), np.nan, dtype=np.float64)
                ),
                "target_ellipse_params": (
                    np.asarray(target_ellipse_params, dtype=np.float64).reshape(1, 5)
                    if target_ellipse_params is not None
                    else np.full((1, 5), np.nan, dtype=np.float64)
                ),
                "p": float(p),
                "latent_dim": float(latent_dim),
                "radius": float(args.radius),
                "n_iter": float(n_iter),
                "lr": float(lr),
                #"seed": float(args.seed),
                #"z_init_seed": float(z_init_seed),
                "loss_type": args.loss_type,
                "model_type": model_type,
            }
            if mesh_pack is not None:
                mdict.update(
                    {
                        "traj_latent_3d": traj_latent_3d,
                        "Z_surface_3d": mesh_pack["Z_surf_3d"],
                        "Z_enc_mesh": mesh_pack["Z_enc"],
                        "surface_triangles": np.asarray(
                            mesh_pack["surf_triangles"] + 1, dtype=np.int64
                        ),
                        "centers_xy": mesh_pack["centers_xy"],
                        "center_lo": float(mesh_pack["center_lo"]),
                        "center_hi": float(mesh_pack["center_hi"]),
                        "center_mesh_n": float(mesh_pack["center_mesh_n"]),
                    }
                )
            if pred_hist is not None:
                mdict["pred_hist"] = pred_hist
            savemat(mat_path, mdict, do_compression=True)
            print(f"Saved MATLAB export: {mat_path.resolve()}")
        else:
            print(
                "MATLAB .mat export skipped: install scipy (pip install scipy) "
                f"or load the extended fields from {out_npz.resolve()}"
            )
    if args.plot and plt is not None:
        if args.plot_multi_inits:
            n_restarts_plot = len(multi_pred_frames)
            n_steps_plot = int(len(multi_frame_iters))
            n_cols = int(np.ceil(np.sqrt(n_restarts_plot)))
            n_rows = int(np.ceil(n_restarts_plot / max(1, n_cols)))
            fig, axes = plt.subplots(
                n_rows,
                n_cols,
                figsize=(2.4 * n_cols, 2.4 * n_rows),
                constrained_layout=True,
                squeeze=False,
            )
            im_handles = []
            for r in range(n_rows * n_cols):
                rr = r // n_cols
                cc = r % n_cols
                ax = axes[rr, cc]
                if r < n_restarts_plot:
                    im = ax.imshow(
                        multi_pred_frames[r][0], cmap="gray", vmin=0, vmax=1
                    )
                    ax.set_title(f"restart {r+1}")
                    ax.axis("off")
                    im_handles.append(im)
                else:
                    ax.axis("off")
            for c in range(n_steps_plot):
                for r in range(n_restarts_plot):
                    im_handles[r].set_data(multi_pred_frames[r][c])
                fig.suptitle(
                    "Decoded images across restarts | "
                    f"iteration {int(multi_frame_iters[c])}"
                )
                fig.canvas.draw_idle()
                plt.pause(0.15)
        else:
            if use_latent_surface_plot:
                fig = plt.figure(figsize=(16, 4), constrained_layout=True)
                axes = [
                    fig.add_subplot(1, 4, 1),
                    fig.add_subplot(1, 4, 2),
                    fig.add_subplot(1, 4, 3),
                    fig.add_subplot(1, 4, 4, projection="3d"),
                ]
            else:
                fig, axes = plt.subplots(1, 3, figsize=(12, 4), constrained_layout=True)
            axes[0].imshow(target_np, cmap="gray", vmin=0, vmax=1)
            axes[0].set_title("Target disk")
            axes[0].axis("off")
            axes[1].imshow(pred_final, cmap="gray", vmin=0, vmax=1)
            axes[1].set_title("Decoded from optimized z")
            axes[1].axis("off")
            axes[2].semilogy(loss_hist + 1e-12)
            axes[2].set_title("Latent optimization loss")
            axes[2].set_xlabel("Iteration")
            axes[2].set_ylabel(loss_ylab)
            if use_latent_surface_plot:
                traj3 = proj_latent_3d(z_hist)
                ax3 = axes[3]
                ax3.plot_trisurf(
                    Z_surf_3d[:, 0],
                    Z_surf_3d[:, 1],
                    Z_surf_3d[:, 2],
                    triangles=surf_triangles,
                    cmap="viridis",
                    linewidth=0.08,
                    antialiased=True,
                    alpha=0.88,
                )
                ax3.plot(traj3[:, 0], traj3[:, 1], traj3[:, 2], color="crimson", lw=1.4, alpha=0.95)
                ax3.plot(
                    [traj3[0, 0]],
                    [traj3[0, 1]],
                    [traj3[0, 2]],
                    "o",
                    color="seagreen",
                    ms=5,
                    zorder=5,
                    label="start",
                )
                ax3.plot(
                    [traj3[-1, 0]],
                    [traj3[-1, 1]],
                    [traj3[-1, 2]],
                    "o",
                    color="black",
                    ms=6,
                    zorder=6,
                    label="final z",
                )
                pts = np.vstack([Z_surf_3d, traj3])
                _set_axes3d_equal_box(ax3, pts.min(axis=0), pts.max(axis=0))
                ax3.set_title(f"Encoded center mesh + path{latent3d_title_extra}")
                ax3.set_xlabel(ax3_xl)
                ax3.set_ylabel(ax3_yl)
                ax3.set_zlabel(ax3_zl)
                ax3.legend(loc="upper right", fontsize=8)
        out_png = out_prefix.with_suffix(".png")
        plt.savefig(out_png, dpi=150)
        print(f"Saved plot: {out_png.resolve()}")
        plt.show()
    elif args.plot:
        print("Plot requested, but matplotlib is not installed.")


if __name__ == "__main__":
    main()
