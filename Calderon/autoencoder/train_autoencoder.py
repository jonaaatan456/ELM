import math
from functools import partial
from pathlib import Path
import argparse

import jax
import jax.numpy as jnp
import numpy as np
import equinox as eqx
from scipy.io import savemat
from autoencoder.autoencoder_shared import (
    DiskAEModel,
    apply_hidden_activation,
    save_eqx_checkpoint,
)

try:
    import matplotlib.pyplot as plt
except ImportError:  # pragma: no cover
    plt = None


def make_pixel_centers(p: int):
    """Centers of a P x P partition of [-1,1]^2."""
    h = 2.0 / p
    coords_1d = jnp.linspace(-1.0 + 0.5 * h, 1.0 - 0.5 * h, p)
    xx, yy = jnp.meshgrid(coords_1d, coords_1d, indexing="xy")
    centers = jnp.stack([xx.reshape(-1), yy.reshape(-1)], axis=1)  # (P*P, 2)
    return centers


def sample_disk_centers(n_samples: int, radius: float, key):
    """
    Uniform random centers with guaranteed containment in [-1,1]^2:
      cx, cy in [-1+r, 1-r]
    """
    min_c = -1.0 + radius
    max_c = 1.0 - radius
    return jax.random.uniform(
        key, shape=(n_samples, 2), minval=min_c, maxval=max_c
    )


def sample_ellipse_params(
    n_samples: int,
    a_range: tuple[float, float],
    b_range: tuple[float, float],
    key,
):
    """Sample contained ellipses in [-1,1]^2.

    Returns array of shape (N, 5): [cx, cy, a, b, theta].
    a,b are semi-axis lengths, theta is rotation in radians.
    """
    ka, kb, kth, ku = jax.random.split(key, 4)
    a = jax.random.uniform(ka, (n_samples,), minval=a_range[0], maxval=a_range[1])
    b = jax.random.uniform(kb, (n_samples,), minval=b_range[0], maxval=b_range[1])
    theta = jax.random.uniform(kth, (n_samples,), minval=-jnp.pi, maxval=jnp.pi)

    c = jnp.cos(theta)
    s = jnp.sin(theta)
    # Axis-aligned bounding box half-widths of rotated ellipse.
    hx = jnp.sqrt((a * c) ** 2 + (b * s) ** 2)
    hy = jnp.sqrt((a * s) ** 2 + (b * c) ** 2)

    u = jax.random.uniform(ku, (n_samples, 2))
    cx = (-1.0 + hx) + u[:, 0] * (2.0 - 2.0 * hx)
    cy = (-1.0 + hy) + u[:, 1] * (2.0 - 2.0 * hy)
    return jnp.stack([cx, cy, a, b, theta], axis=1)


def smooth_inside_from_level(level_sq, sharpness: float):
    """Smooth approximation to the indicator ``1{level_sq <= 1}``.

    For ``sharpness > 0`` uses ``sigmoid(sharpness * (1 - level_sq))``, which is
    smooth (infinitely differentiable) in the level-set variable and in all smooth
    parameter dependencies feeding into ``level_sq``. ``sharpness <= 0`` recovers
    the hard binary map.
    """
    if sharpness <= 0.0:
        return (level_sq <= 1.0).astype(level_sq.dtype)
    return jax.nn.sigmoid(sharpness * (1.0 - level_sq)).astype(level_sq.dtype)


@partial(jax.jit, static_argnums=(3,))
def disk_images_from_centers(centers_grid, disk_centers, radius, smooth_sharpness: float = 0.0):
    """
    Build piecewise-constant (or smoothed) images:
      value≈1 if pixel center inside disk, else ≈0 when smooth_sharpness>0.

    centers_grid: (K,2), K=P*P
    disk_centers: (N,2)
    smooth_sharpness: sigmoid steepness for C^1 parameter-to-image map (0 = binary).
    returns: (N,K)
    """
    diff = centers_grid[None, :, :] - disk_centers[:, None, :]  # (N,K,2)
    dist2 = jnp.sum(diff * diff, axis=2)  # (N,K)
    level_sq = dist2 / jnp.maximum(radius * radius, 1e-12)
    return smooth_inside_from_level(level_sq, smooth_sharpness)


@partial(jax.jit, static_argnums=(2,))
def ellipse_images_from_params(centers_grid, ellipse_params, smooth_sharpness: float = 0.0):
    """Render ellipse images from parameters [cx,cy,a,b,theta].

    For each pixel center, value is 1 if inside the ellipse and 0 otherwise when
    ``smooth_sharpness <= 0`` (hard indicator). For ``smooth_sharpness > 0``, uses a
    sigmoid-smoothed inside indicator (C^1 in shape parameters).
    """
    cx = ellipse_params[:, 0:1]
    cy = ellipse_params[:, 1:2]
    a = ellipse_params[:, 2:3]
    b = ellipse_params[:, 3:4]
    th = ellipse_params[:, 4:5]

    xg = centers_grid[None, :, 0]
    yg = centers_grid[None, :, 1]
    dx = xg - cx
    dy = yg - cy

    c = jnp.cos(th)
    s = jnp.sin(th)
    # Rotate coordinates by -theta to ellipse-aligned frame.
    xr = c * dx + s * dy
    yr = -s * dx + c * dy
    level_sq = (xr / jnp.maximum(a, 1e-12)) ** 2 + (yr / jnp.maximum(b, 1e-12)) ** 2
    return smooth_inside_from_level(level_sq, smooth_sharpness)


def init_mlp_params(layer_sizes, key, scale=0.05):
    params = []
    keys = jax.random.split(key, len(layer_sizes) - 1)
    for k, (din, dout) in zip(keys, zip(layer_sizes[:-1], layer_sizes[1:])):
        w = scale * jax.random.normal(k, (din, dout))
        b = jnp.zeros((dout,))
        params.append({"w": w, "b": b})
    return params


def mlp_forward(params, x, final_sigmoid=False, hidden_activation: str = "relu"):
    h = x
    for i, lyr in enumerate(params):
        h = h @ lyr["w"] + lyr["b"]
        if i < len(params) - 1:
            h = apply_hidden_activation(h, hidden_activation)
        elif final_sigmoid:
            h = jax.nn.sigmoid(h)
    return h


def init_autoencoder(input_dim, latent_dim, key):
    key_enc, key_dec = jax.random.split(key)
    enc_sizes = [input_dim, 256, 128, latent_dim]
    dec_sizes = [latent_dim, 128, 256, input_dim]
    return {
        "enc": init_mlp_params(enc_sizes, key_enc),
        "dec": init_mlp_params(dec_sizes, key_dec),
    }


def init_mlp_vae(input_dim, latent_dim, key):
    key_sh, key_mu, key_lv, key_dec = jax.random.split(key, 4)
    sh_sizes = [input_dim, 256, 128]
    shared = init_mlp_params(sh_sizes, key_sh)
    last_dim = sh_sizes[-1]
    mu = init_mlp_params([last_dim, latent_dim], key_mu)
    logvar = init_mlp_params([last_dim, latent_dim], key_lv)
    dec_sizes = [latent_dim, 128, 256, input_dim]
    dec = init_mlp_params(dec_sizes, key_dec)
    return {"enc_shared": shared, "enc_mu": mu, "enc_logvar": logvar, "dec": dec}


def autoencoder_forward_mlp(params, x):
    z = mlp_forward(params["enc"], x, final_sigmoid=False)
    x_hat = mlp_forward(params["dec"], z, final_sigmoid=True)
    return x_hat, z


def vae_forward_mlp(params, x, key):
    h = mlp_forward(params["enc_shared"], x, final_sigmoid=False)
    mu = mlp_forward(params["enc_mu"], h, final_sigmoid=False)
    logvar = mlp_forward(params["enc_logvar"], h, final_sigmoid=False)
    eps = jax.random.normal(key, mu.shape)
    z = mu + jnp.exp(0.5 * logvar) * eps
    x_hat = mlp_forward(params["dec"], z, final_sigmoid=True)
    return x_hat, z, mu, logvar


def init_conv_params(in_ch, out_ch, ksize, key, scale=0.05):
    w = scale * jax.random.normal(key, (ksize, ksize, in_ch, out_ch))
    b = jnp.zeros((out_ch,))
    return {"w": w, "b": b}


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

def upsample2x(x):
    return jnp.repeat(jnp.repeat(x, 2, axis=1), 2, axis=2)


def resize_to(x, h, w):
    return jax.image.resize(x, (x.shape[0], h, w, x.shape[3]), method="nearest")


def init_conv_autoencoder(p, latent_dim, key):
    if p < 16:
        raise ValueError("Conv architecture requires p >= 16.")
    k1, k2, k3, k4, k5, k6, k7, k8, k9, k10, k11 = jax.random.split(key, 11)
    base_hw = p // 16
    flat_dim = base_hw * base_hw * 256
    enc_head = init_mlp_params([flat_dim, 512, 256], k5)
    dec_head = init_mlp_params([latent_dim, 256, 512], k6)
    return {
        "enc_conv1": init_conv_params(1, 32, 4, k1),
        "enc_conv2": init_conv_params(32, 64, 4, k2),
        "enc_conv3": init_conv_params(64, 128, 4, k3),
        "enc_conv4": init_conv_params(128, 256, 4, k4),
        "enc_head": enc_head,
        "enc_fc": {
            "w": 0.05 * jax.random.normal(k7, (256, latent_dim)),
            "b": jnp.zeros((latent_dim,)),
        },
        "dec_head": dec_head,
        "dec_fc": {
            "w": 0.05 * jax.random.normal(k8, (512, flat_dim)),
            "b": jnp.zeros((flat_dim,)),
        },
        "dec_conv1": init_conv_params(256, 128, 3, k9),
        "dec_conv2": init_conv_params(128, 64, 3, k10),
        "dec_conv3": init_conv_params(64, 32, 3, k11),
        "dec_conv4": init_conv_params(32, 16, 3, k1),
        "dec_out": init_conv_params(16, 1, 3, k2),
    }


def init_conv_vae(p, latent_dim, key, channel_mult=1.0, depth_levels=4):
    if p < 16:
        raise ValueError("Conv architecture requires p >= 16.")
    cm = float(channel_mult)
    if cm <= 0.0:
        raise ValueError("channel_mult must be positive.")
    depth_levels = int(depth_levels)
    if depth_levels < 4:
        raise ValueError("depth_levels must be >= 4.")
    if p % (2 ** depth_levels) != 0:
        raise ValueError(f"p={p} must be divisible by 2**depth_levels={2**depth_levels}.")

    def sc(v):
        return int(max(8, round(v * cm)))

    enc_channels = [sc(32 * (2 ** i)) for i in range(depth_levels)]
    bottleneck_ch = enc_channels[-1]
    dec_channels = enc_channels[-2::-1] + [sc(16)]
    head_hidden = sc(512)
    head_out = sc(256)

    n_keys = 7 + 2 * depth_levels
    ks = jax.random.split(key, n_keys)
    k_enc = ks[:depth_levels]
    k_head = ks[depth_levels]
    k_mu = ks[depth_levels + 1]
    k_logvar = ks[depth_levels + 2]
    k_dec_head = ks[depth_levels + 3]
    k_dec_fc = ks[depth_levels + 4]
    k_dec = ks[depth_levels + 5 : depth_levels + 5 + depth_levels]
    k_out = ks[-1]

    base_hw = p // (2 ** depth_levels)
    flat_dim = base_hw * base_hw * bottleneck_ch
    enc_head = init_mlp_params([flat_dim, head_hidden, head_out], k_head)
    dec_head = init_mlp_params([latent_dim, head_out, head_hidden], k_dec_head)
    params = {
        "enc_head": enc_head,
        "enc_mu": {"w": 0.05 * jax.random.normal(k_mu, (head_out, latent_dim)), "b": jnp.zeros((latent_dim,))},
        "enc_logvar": {"w": 0.05 * jax.random.normal(k_logvar, (head_out, latent_dim)), "b": jnp.zeros((latent_dim,))},
        "dec_head": dec_head,
        "dec_fc": {"w": 0.05 * jax.random.normal(k_dec_fc, (head_hidden, flat_dim)), "b": jnp.zeros((flat_dim,))},
        "dec_out": init_conv_params(dec_channels[-1], 1, 3, k_out),
    }
    in_ch = 1
    for i, out_ch in enumerate(enc_channels, start=1):
        params[f"enc_conv{i}"] = init_conv_params(in_ch, out_ch, 4, k_enc[i - 1])
        in_ch = out_ch
    in_ch = bottleneck_ch
    for i, out_ch in enumerate(dec_channels, start=1):
        params[f"dec_conv{i}"] = init_conv_params(in_ch, out_ch, 3, k_dec[i - 1])
        in_ch = out_ch
    return params


def autoencoder_forward_conv(
    params,
    x_flat,
    p,
    _c2_unused,
    apply_output_sigmoid=True,
    hidden_activation: str = "relu",
):
    bsz = x_flat.shape[0]

    enc_keys = sorted([k for k in params.keys() if k.startswith("enc_conv")], key=lambda s: int(s[len("enc_conv") :]))
    dec_keys = sorted([k for k in params.keys() if k.startswith("dec_conv")], key=lambda s: int(s[len("dec_conv") :]))
    n_levels = len(enc_keys)
    base_hw = p // (2 ** n_levels)

    x = x_flat.reshape((bsz, p, p, 1))
    h = x
    for k in enc_keys:
        h = apply_hidden_activation(conv2d_stride2_k4_p1(h, params[k]), hidden_activation)
    h_flat = h.reshape((bsz, -1))
    h_lat = mlp_forward(
        params["enc_head"], h_flat, final_sigmoid=False, hidden_activation=hidden_activation
    )
    z = h_lat @ params["enc_fc"]["w"] + params["enc_fc"]["b"]

    d_lat = mlp_forward(
        params["dec_head"], z, final_sigmoid=False, hidden_activation=hidden_activation
    )
    d = apply_hidden_activation(
        d_lat @ params["dec_fc"]["w"] + params["dec_fc"]["b"], hidden_activation
    )
    c_base = int(params["dec_conv1"]["w"].shape[2])
    d = d.reshape((bsz, base_hw, base_hw, c_base))
    for i, k in enumerate(dec_keys):
        target_hw = min(int(base_hw * (2 ** (i + 1))), int(p))
        d = resize_to(d, target_hw, target_hw)
        d = apply_hidden_activation(conv2d_same(d, params[k]), hidden_activation)
    d = conv2d_same(d, params["dec_out"])
    if apply_output_sigmoid:
        d = jax.nn.sigmoid(d)
    x_hat = d.reshape((bsz, p * p))
    return x_hat, z


def vae_forward_conv(
    params,
    x_flat,
    p,
    _c2_unused,
    key,
    apply_output_sigmoid=True,
    hidden_activation: str = "relu",
):
    bsz = x_flat.shape[0]
    enc_keys = sorted([k for k in params.keys() if k.startswith("enc_conv")], key=lambda s: int(s[len("enc_conv") :]))
    dec_keys = sorted([k for k in params.keys() if k.startswith("dec_conv")], key=lambda s: int(s[len("dec_conv") :]))
    n_levels = len(enc_keys)
    base_hw = p // (2 ** n_levels)
    x = x_flat.reshape((bsz, p, p, 1))
    h = x
    for k in enc_keys:
        h = apply_hidden_activation(conv2d_stride2_k4_p1(h, params[k]), hidden_activation)
    h_flat = h.reshape((bsz, -1))
    h_lat = mlp_forward(
        params["enc_head"], h_flat, final_sigmoid=False, hidden_activation=hidden_activation
    )
    mu = h_lat @ params["enc_mu"]["w"] + params["enc_mu"]["b"]
    logvar = h_lat @ params["enc_logvar"]["w"] + params["enc_logvar"]["b"]
    eps = jax.random.normal(key, mu.shape)
    z = mu + jnp.exp(0.5 * logvar) * eps

    d_lat = mlp_forward(
        params["dec_head"], z, final_sigmoid=False, hidden_activation=hidden_activation
    )
    d = apply_hidden_activation(
        d_lat @ params["dec_fc"]["w"] + params["dec_fc"]["b"], hidden_activation
    )
    c_base = int(params["dec_conv1"]["w"].shape[2])
    d = d.reshape((bsz, base_hw, base_hw, c_base))
    for i, k in enumerate(dec_keys):
        target_hw = min(int(base_hw * (2 ** (i + 1))), int(p))
        d = resize_to(d, target_hw, target_hw)
        d = apply_hidden_activation(conv2d_same(d, params[k]), hidden_activation)
    d = conv2d_same(d, params["dec_out"])
    if apply_output_sigmoid:
        d = jax.nn.sigmoid(d)
    x_hat = d.reshape((bsz, p * p))
    return x_hat, z, mu, logvar


def binary_cross_entropy(x_hat, x):
    eps = 1e-7
    x_hat = jnp.clip(x_hat, eps, 1.0 - eps)
    return -jnp.mean(x * jnp.log(x_hat) + (1.0 - x) * jnp.log(1.0 - x_hat))


def mse_loss(x_hat, x):
    return jnp.mean((x_hat - x) ** 2)


def edge_aware_loss(x_hat_flat: jnp.ndarray, x_true_flat: jnp.ndarray, p: int) -> jnp.ndarray:
    """L2 loss on image gradients (x/y forward differences)."""
    x_hat = x_hat_flat.reshape((-1, p, p))
    x_true = x_true_flat.reshape((-1, p, p))
    dx_hat = x_hat[:, :, 1:] - x_hat[:, :, :-1]
    dy_hat = x_hat[:, 1:, :] - x_hat[:, :-1, :]
    dx_true = x_true[:, :, 1:] - x_true[:, :, :-1]
    dy_true = x_true[:, 1:, :] - x_true[:, :-1, :]
    return jnp.mean((dx_hat - dx_true) ** 2) + jnp.mean((dy_hat - dy_true) ** 2)

def kl_loss(mu, logvar):
    return 0.5 * jnp.mean(jnp.sum(jnp.exp(logvar) + mu * mu - 1.0 - logvar, axis=1))

def beta_anneal(
    epoch,
    warmup_epochs,
    beta_start,
    beta_end,
    *,
    schedule: str = "linear",
    power: float = 2.0,
):
    """KL weight beta during warmup: maps epoch 1 .. warmup_epochs to beta_start .. beta_end.

    Normalized time ``t = (epoch - 1) / (warmup_epochs - 1)`` in ``[0, 1]`` (clamped); for
    ``epoch >= warmup_epochs``, ``t = 1`` so beta stays at ``beta_end``.

    Schedules (applied to the interpolation factor between start and end):
    - ``linear``: factor ``t`` (original behavior).
    - ``power``: factor ``t**p``. For ``p > 1``, beta stays near ``beta_start`` longer and rises
      more steeply near the end of warmup (common for beta-VAE).
    - ``cosine``: factor ``0.5 * (1 - cos(pi * t))`` (smooth S-shaped curve, not delayed-end heavy).
    """
    if warmup_epochs <= 1:
        return float(beta_end)
    t = (float(epoch) - 1.0) / float(warmup_epochs - 1)
    t = max(0.0, min(1.0, t))
    sch = str(schedule or "linear").lower().strip()
    if sch in ("linear", "lin"):
        te = t
    elif sch in ("power", "poly"):
        p = max(float(power), 1e-8)
        te = t**p
    elif sch in ("cosine", "cos"):
        te = 0.5 * (1.0 - math.cos(math.pi * t))
    else:
        raise ValueError(
            f"Unknown beta warmup schedule {schedule!r}. "
            "Use 'linear', 'power', or 'cosine'."
        )
    return float(beta_start + te * (beta_end - beta_start))


def learning_rate_decay(epoch, base_lr, decay_every, decay_rate):
    """Step decay: multiply base learning rate by decay_rate every decay_every epochs.

    Epochs 1..decay_every use base_lr; epochs decay_every+1..2*decay_every use
    base_lr * decay_rate; etc. If decay_every <= 0 or decay_rate >= 1, returns base_lr.
    """
    if decay_every <= 0 or decay_rate >= 1.0 - 1e-15:
        return float(base_lr)
    n = (int(epoch) - 1) // int(decay_every)
    return float(base_lr * (decay_rate**n))


def sgd_update(params, grads, lr):
    return jax.tree_util.tree_map(lambda p, g: p - lr * g, params, grads)


def save_model_checkpoint(
    model_path,
    params,
    train_hist,
    val_hist,
    latent_dim,
    lr,
    epochs_completed,
    batch_size,
    use_double_precision,
    model_type,
    use_vae,
    beta_kl,
    dtype_np,
    p,
    model_config,
    lr_decay_rate=None,
    lr_decay_every=None,
    trained_shape_type=None,
):
    np.savez_compressed(
        model_path,
        train_bce=np.asarray(train_hist, dtype=dtype_np),
        val_bce=np.asarray(val_hist, dtype=dtype_np),
        latent_dim=np.asarray(latent_dim),
        lr=np.asarray(lr, dtype=dtype_np),
        lr_decay_rate=np.asarray(
            lr_decay_rate if lr_decay_rate is not None else 1.0, dtype=dtype_np
        ),
        lr_decay_every=np.asarray(
            lr_decay_every if lr_decay_every is not None else 0, dtype=np.int32
        ),
        epochs=np.asarray(epochs_completed),
        batch_size=np.asarray(batch_size),
        use_double_precision=np.asarray(use_double_precision),
        model_type=np.asarray(model_type),
        trained_shape_type=np.asarray(
            trained_shape_type if trained_shape_type is not None else "unknown"
        ),
        use_vae=np.asarray(use_vae),
        beta_kl=np.asarray(beta_kl, dtype=dtype_np),
        p=np.asarray(p),
        model_config=np.asarray([model_config], dtype=object),
        params=np.asarray([jax.tree_util.tree_map(np.asarray, params)], dtype=object),
    )
    eqx_path = model_path.with_suffix(".eqx")
    try:
        save_eqx_checkpoint(
            eqx_path,
            params=params,
            model_type=model_type,
            latent_dim=latent_dim,
            p=p,
            model_config=model_config,
        )
    except Exception as exc:  # pragma: no cover
        print(f"Warning: failed to save Equinox checkpoint {eqx_path}: {exc}")


def plot_ellipse_training_samples(
    images_np: np.ndarray,
    ellipse_params: np.ndarray,
    *,
    p: int,
    smooth_sharpness: float,
    save_prefix: str,
    show: bool,
    n_show: int = 8,
) -> None:
    """Preview a row of sampled ellipse conductivity images before training."""
    if plt is None:
        print("matplotlib is not installed; skipping ellipse sample plot.")
        return

    n_show = max(1, min(int(n_show), int(images_np.shape[0])))
    cols = min(n_show, 8)
    rows = int(np.ceil(n_show / cols))
    fig, axes = plt.subplots(
        rows,
        cols,
        figsize=(1.5 * cols, 1.5 * rows),
        constrained_layout=True,
        squeeze=False,
    )
    sharp_note = (
        f"smooth κ={smooth_sharpness:.3g}"
        if smooth_sharpness > 0.0
        else "binary"
    )
    fig.suptitle(f"Sample ellipse images ({sharp_note})")

    for idx in range(rows * cols):
        r, c = divmod(idx, cols)
        ax = axes[r, c]
        if idx >= n_show:
            ax.axis("off")
            continue
        img = images_np[idx].reshape(p, p)
        ax.imshow(img, cmap="gray", vmin=0.0, vmax=1.0, origin="lower")
        cx, cy, a, b, th = ellipse_params[idx]
        ax.set_title(
            f"a={a:.2f}, b={b:.2f}\nθ={np.degrees(th):.0f}°",
            fontsize=8,
        )
        ax.axis("off")

    out_prefix = Path(save_prefix)
    fig_path = out_prefix.with_name(f"{out_prefix.name}_ellipse_samples.png")
    fig.savefig(fig_path, dpi=150)
    print(f"Saved ellipse samples: {fig_path.resolve()}")
    if show:
        plt.show()
    else:
        plt.close(fig)


def save_loss_history_mat(
    path: Path,
    *,
    epoch_hist: list[int],
    train_total_hist: list[float],
    train_recon_hist: list[float],
    train_edge_hist: list[float],
    train_edge_weighted_hist: list[float],
    train_kl_hist: list[float],
    train_kl_weighted_hist: list[float],
    val_total_hist: list[float],
    val_recon_hist: list[float],
    val_edge_hist: list[float],
    val_edge_weighted_hist: list[float],
    val_kl_hist: list[float],
    val_kl_weighted_hist: list[float],
    beta_kl_hist: list[float],
    lr_hist: list[float],
    edge_loss_weight: float,
    use_vae: bool,
) -> None:
    """Write per-epoch loss curves for MATLAB (load with load('..._loss_history.mat'))."""
    n = len(epoch_hist)
    if n == 0:
        return
    payload = {
        "epoch": np.asarray(epoch_hist, dtype=np.float64).reshape(-1, 1),
        "train_total": np.asarray(train_total_hist, dtype=np.float64).reshape(-1, 1),
        "train_recon": np.asarray(train_recon_hist, dtype=np.float64).reshape(-1, 1),
        "train_edge": np.asarray(train_edge_hist, dtype=np.float64).reshape(-1, 1),
        "train_edge_weighted": np.asarray(train_edge_weighted_hist, dtype=np.float64).reshape(
            -1, 1
        ),
        "train_kl": np.asarray(train_kl_hist, dtype=np.float64).reshape(-1, 1),
        "train_kl_weighted": np.asarray(train_kl_weighted_hist, dtype=np.float64).reshape(
            -1, 1
        ),
        "val_total": np.asarray(val_total_hist, dtype=np.float64).reshape(-1, 1),
        "val_recon": np.asarray(val_recon_hist, dtype=np.float64).reshape(-1, 1),
        "val_edge": np.asarray(val_edge_hist, dtype=np.float64).reshape(-1, 1),
        "val_edge_weighted": np.asarray(val_edge_weighted_hist, dtype=np.float64).reshape(
            -1, 1
        ),
        "val_kl": np.asarray(val_kl_hist, dtype=np.float64).reshape(-1, 1),
        "val_kl_weighted": np.asarray(val_kl_weighted_hist, dtype=np.float64).reshape(-1, 1),
        "beta_kl": np.asarray(beta_kl_hist, dtype=np.float64).reshape(-1, 1),
        "lr": np.asarray(lr_hist, dtype=np.float64).reshape(-1, 1),
        "edge_loss_weight": np.asarray(edge_loss_weight, dtype=np.float64),
        "use_vae": np.asarray(int(use_vae), dtype=np.int32),
        "n_epochs_saved": np.asarray(n, dtype=np.int32),
    }
    savemat(str(path), payload)


def save_val_loss_history_mat(
    path: Path,
    *,
    epoch_hist: list[int],
    val_total_hist: list[float],
    val_recon_hist: list[float],
    val_edge_hist: list[float],
    val_edge_weighted_hist: list[float],
    val_kl_hist: list[float],
    val_kl_weighted_hist: list[float],
    val_mse_hist: list[float],
    beta_kl_hist: list[float],
    edge_loss_weight: float,
    use_vae: bool,
) -> None:
    """Validation-only loss curves for MATLAB (load with load('..._val_loss_history.mat'))."""
    n = len(epoch_hist)
    if n == 0:
        return
    payload = {
        "epoch": np.asarray(epoch_hist, dtype=np.float64).reshape(-1, 1),
        "total": np.asarray(val_total_hist, dtype=np.float64).reshape(-1, 1),
        "recon": np.asarray(val_recon_hist, dtype=np.float64).reshape(-1, 1),
        "edge": np.asarray(val_edge_hist, dtype=np.float64).reshape(-1, 1),
        "edge_weighted": np.asarray(val_edge_weighted_hist, dtype=np.float64).reshape(-1, 1),
        "kl": np.asarray(val_kl_hist, dtype=np.float64).reshape(-1, 1),
        "kl_weighted": np.asarray(val_kl_weighted_hist, dtype=np.float64).reshape(-1, 1),
        "mse": np.asarray(val_mse_hist, dtype=np.float64).reshape(-1, 1),
        "beta_kl": np.asarray(beta_kl_hist, dtype=np.float64).reshape(-1, 1),
        "edge_loss_weight": np.asarray(edge_loss_weight, dtype=np.float64),
        "use_vae": np.asarray(int(use_vae), dtype=np.int32),
        "n_epochs_saved": np.asarray(n, dtype=np.int32),
    }
    savemat(str(path), payload)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--hidden-activation",
        type=str,
        choices=["relu", "elu"],
        default="elu",
        help="Activation on conv VAE/AE hidden layers (encoder/decoder conv blocks and MLP heads).",
    )
    parser.add_argument(
        "--shape-smooth-sharpness",
        type=float,
        default=0.0,
        help=(
            "Sigmoid steepness for disk/ellipse rendering: >0 gives a smooth inside "
            "indicator on pixel centers; 0 uses the original hard binary {0,1} map. "
            "Ignored when --binary-ellipse is set."
        ),
    )
    parser.add_argument(
        "--binary-ellipse",
        action="store_true",
        help=(
            "Render ellipses (and disks) with a hard indicator on pixel centers: "
            "1 inside, 0 outside. Equivalent to --shape-smooth-sharpness 0."
        ),
    )
    args = parser.parse_args()
    hidden_activation = str(args.hidden_activation)
    if bool(args.binary_ellipse):
        shape_smooth_sharpness = 0.0
        if float(args.shape_smooth_sharpness) != 50.0:
            print(
                "Note: --binary-ellipse overrides --shape-smooth-sharpness "
                f"({float(args.shape_smooth_sharpness):.3g} -> 0)."
            )
    else:
        shape_smooth_sharpness = float(args.shape_smooth_sharpness)

    use_double_precision=False
    jax.config.update("jax_enable_x64", use_double_precision)
    dtype = jnp.float64 if use_double_precision else jnp.float32
    dtype_np = np.float64 if use_double_precision else np.float32
    print(f"Double precision: {'ON (float64)' if use_double_precision else 'OFF (float32)'}")

    p = 64
    input_dim = p * p
    n_samples = 10000
    batch_size = 128
    epochs = 10000
    latent_dim = 6
    radius=0.35
    shape_type = "ellipse"  # "disk" or "ellipse"
    ellipse_a_range = (0.12, 0.45)
    ellipse_b_range = (0.12, 0.45)
    lr=1e-1
    lr_decay_rate = 0.75  # multiply LR by this factor each decay step (1.0 = no decay)
    lr_decay_every = 3000  # apply decay every this many epochs (0 = disable step decay)

    plot=True
    save_prefix="ellipse_ae"
    checkpoint_every = 1000  # save model + recon figure every N epochs (0 = only final)
    n_recon_samples = 10  # validation images in recon PNG at each checkpoint
    use_conv_autoencoder = True
    use_vae = True
    #beta_kl = 5e-3
    beta_kl = 1e-3
    beta_kl_start = 1e-8
    beta_warmup_frac = 0.7  # warmup over 30% of epochs
    edge_loss_weight = 1.0 # set > 0 (e.g. 0.1) to add gradient-matching edge-aware term

    seed=0

    key = jax.random.PRNGKey(seed)
    key_data, key_model, key_perm = jax.random.split(key, 3)

    print("Generating dataset...")
    grid_centers = make_pixel_centers(p).astype(dtype)
    if shape_smooth_sharpness > 0.0:
        print(f"Shape rendering: smooth indicator on pixel centers (sharpness={shape_smooth_sharpness:.3g})")
    else:
        print("Shape rendering: hard binary indicator on pixel centers (inside=1, outside=0)")
    if shape_type == "disk":
        shape_params = sample_disk_centers(n_samples, radius, key_data).astype(dtype)
        x_data = disk_images_from_centers(
            grid_centers, shape_params, dtype(radius), shape_smooth_sharpness
        )
        disk_centers = shape_params
        ellipse_params = None
    elif shape_type == "ellipse":
        ellipse_params = sample_ellipse_params(
            n_samples, ellipse_a_range, ellipse_b_range, key_data
        ).astype(dtype)
        x_data = ellipse_images_from_params(
            grid_centers, ellipse_params, shape_smooth_sharpness
        )
        # Keep this key for downstream compatibility (uses centers for coloring).
        disk_centers = ellipse_params[:, :2]
    else:
        raise ValueError(f"Unsupported shape_type: {shape_type}")
    x_data = x_data.astype(dtype)

    # Keep large datasets on host memory to reduce persistent GPU memory use.
    x_data_np = np.asarray(x_data, dtype=dtype_np)
    n_train = int(0.9 * n_samples)
    x_train_np = x_data_np[:n_train]
    x_val_np = x_data_np[n_train:]

    if shape_type == "ellipse":
        plot_ellipse_training_samples(
            x_data_np,
            np.asarray(ellipse_params, dtype=dtype_np),
            p=p,
            smooth_sharpness=shape_smooth_sharpness,
            save_prefix=save_prefix,
            show=plot,
            n_show=min(12, n_samples),
        )

    print("Initializing autoencoder...")
    model_config = {}
    if use_conv_autoencoder:
        if use_vae:
            params = init_conv_vae(p=p, latent_dim=latent_dim, key=key_model)
        else:
            params = init_conv_autoencoder(p=p, latent_dim=latent_dim, key=key_model)
        conv_c2 = 32
        if use_vae:
            forward_fn = lambda par, xb, k: vae_forward_conv(par, xb, p, conv_c2, k)
            model_type = "conv_vae"
        else:
            forward_fn = lambda par, xb, k: (*autoencoder_forward_conv(par, xb, p, conv_c2), None, None)
            model_type = "conv_ae"
        decoder_base_hw = p // 16
        model_config = {
            "decoder_resize_targets": [
                decoder_base_hw * 2,
                decoder_base_hw * 4,
                decoder_base_hw * 8,
                p,
            ],
            "decoder_base_hw": decoder_base_hw,
            "decoder_base_channels": 256,
            "hidden_activation": hidden_activation,
        }
    else:
        if use_vae:
            params = init_mlp_vae(input_dim=input_dim, latent_dim=latent_dim, key=key_model)
            forward_fn = lambda par, xb, k: vae_forward_mlp(par, xb, key=k)
            model_type = "mlp_vae"
        else:
            params = init_autoencoder(input_dim=input_dim, latent_dim=latent_dim, key=key_model)
            forward_fn = lambda par, xb, k: (*autoencoder_forward_mlp(par, xb), None, None)
            model_type = "mlp_ae"
        model_config = {}

    model_config["shape_type"] = shape_type
    model_config["trained_shape_type"] = shape_type
    model_config["edge_loss_weight"] = float(edge_loss_weight)
    model_config["shape_smooth_sharpness"] = float(shape_smooth_sharpness)

    model_obj = DiskAEModel(
        params=params,
        model_type=model_type,
        latent_dim=latent_dim,
        p=p,
        model_config=model_config,
    )

    @eqx.filter_jit
    def train_step(model_in, xb, lr, beta_kl_cur, key):
        def loss_fn(m):
            xh, _, mu, logvar = m.forward(xb, key)
            recon = binary_cross_entropy(xh, xb)
            edge_term = (
                edge_aware_loss(xh, xb, p)
                if edge_loss_weight > 0.0
                else jnp.array(0.0, dtype=xh.dtype)
            )
            total = recon + dtype(edge_loss_weight) * edge_term
            if use_vae:
                return total + beta_kl_cur * kl_loss(mu, logvar)
            return total

        loss_val, grads = eqx.filter_value_and_grad(loss_fn)(model_in)
        updates = jax.tree_util.tree_map(
            lambda g: (-lr * g) if g is not None else None, grads
        )
        model_out = eqx.apply_updates(model_in, updates)
        return model_out, loss_val

    @eqx.filter_jit
    def eval_batch_loss_components(model_in, xb, beta_kl_cur, key):
        xh, _, mu, logvar = model_in.forward(xb, key)
        recon = binary_cross_entropy(xh, xb)
        edge_raw = (
            edge_aware_loss(xh, xb, p)
            if edge_loss_weight > 0.0
            else jnp.array(0.0, dtype=xh.dtype)
        )
        edge_weighted = dtype(edge_loss_weight) * edge_raw
        if use_vae:
            kl_raw = kl_loss(mu, logvar)
            kl_weighted = beta_kl_cur * kl_raw
        else:
            kl_raw = jnp.array(0.0, dtype=xh.dtype)
            kl_weighted = jnp.array(0.0, dtype=xh.dtype)
        total = recon + edge_weighted + kl_weighted
        return recon, edge_raw, edge_weighted, kl_raw, kl_weighted, total

    def eval_dataset_loss_components(model_in, x_arr, beta_kl_cur, batch_eval_size=256):
        n = x_arr.shape[0]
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

    @eqx.filter_jit
    def eval_losses(model_in, xb):
        key = jax.random.PRNGKey(0)
        xh, _, _, _ = model_in.forward(xb, key)
        edge_term = (
            edge_aware_loss(xh, xb, p)
            if edge_loss_weight > 0.0
            else jnp.array(0.0, dtype=xh.dtype)
        )
        return binary_cross_entropy(xh, xb), mse_loss(xh, xb), edge_term

    def eval_dataset_losses(model_in, x_arr, batch_eval_size=256):
        n = x_arr.shape[0]
        bce_num = 0.0
        mse_num = 0.0
        edge_num = 0.0
        for s in range(0, n, batch_eval_size):
            e = min(s + batch_eval_size, n)
            xb = x_arr[s:e]
            bce_b, mse_b, edge_b = eval_losses(model_in, xb)
            w = (e - s)
            bce_num += float(bce_b.block_until_ready()) * w
            mse_num += float(mse_b.block_until_ready()) * w
            edge_num += float(edge_b.block_until_ready()) * w
        return bce_num / n, mse_num / n, edge_num / n

    # Keep train/val tensors on device to avoid host->device transfers every batch.
    x_train = jnp.asarray(x_train_np, dtype=dtype)
    print(x_train.shape)
    x_val = jnp.asarray(x_val_np, dtype=dtype)

    train_hist = []
    val_hist = []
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
    num_batches = int(np.ceil(n_train / batch_size))

    print(
        f"Training autoencoder ({model_type}): epochs={epochs}, batch_size={batch_size}, "
        f"latent_dim={latent_dim}, hidden_activation={hidden_activation}"
    )
    print(
        f"LR schedule: base_lr={lr} | decay_rate={lr_decay_rate} | "
        f"decay_every={lr_decay_every} epochs (0 disables)"
    )
    if edge_loss_weight > 0.0:
        print(f"Edge-aware loss weight = {edge_loss_weight:.3e}")
    if checkpoint_every > 0:
        print(f"Checkpoint every {checkpoint_every} epochs (model + recon PNG)")
    print("Loss .mat files written once at end of training (epochs 0, 1, 10, 20, ... logged).")

    out_prefix = Path(save_prefix)
    dataset_path = out_prefix.with_name(f"{out_prefix.name}_dataset.npz")
    model_path = out_prefix.with_name(f"{out_prefix.name}_model.npz")
    loss_mat_path = out_prefix.with_name(f"{out_prefix.name}_loss_history.mat")
    val_loss_mat_path = out_prefix.with_name(f"{out_prefix.name}_val_loss_history.mat")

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
            use_vae=bool(use_vae),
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
            use_vae=bool(use_vae),
        )
        print(f"Saved loss history: {loss_mat_path.resolve()}")
        print(f"Saved val loss history: {val_loss_mat_path.resolve()}")

    # Save dataset early so interrupting training still preserves it.
    np.savez_compressed(
        dataset_path,
        p=np.asarray(p),
        radius=np.asarray(radius, dtype=dtype_np),
        disk_centers=np.asarray(disk_centers, dtype=dtype_np),
        shape_type=np.asarray(shape_type),
        shape_params=np.asarray(shape_params if shape_type == "disk" else ellipse_params, dtype=dtype_np),
        ellipse_params=(
            np.asarray(ellipse_params, dtype=dtype_np)
            if ellipse_params is not None
            else np.empty((0, 5), dtype=dtype_np)
        ),
        ellipse_a_range=np.asarray(ellipse_a_range, dtype=dtype_np),
        ellipse_b_range=np.asarray(ellipse_b_range, dtype=dtype_np),
        X=x_data_np,
        X_train=x_train_np,
        X_val=x_val_np,
        use_double_precision=np.asarray(use_double_precision),
        edge_loss_weight=np.asarray(edge_loss_weight, dtype=dtype_np),
        shape_smooth_sharpness=np.asarray(shape_smooth_sharpness, dtype=dtype_np),
    )
    print(f"Saved dataset: {dataset_path.resolve()}")

    def save_epoch_checkpoint(ep: int) -> None:
        ckpt_path = out_prefix.with_name(f"{out_prefix.name}_model_ep{ep}.npz")
        save_model_checkpoint(
            ckpt_path,
            model_obj.params,
            train_hist,
            val_hist,
            latent_dim,
            lr,
            ep,
            batch_size,
            use_double_precision,
            model_type,
            use_vae,
            beta_kl,
            dtype_np,
            p,
            model_config,
            lr_decay_rate=lr_decay_rate,
            lr_decay_every=lr_decay_every,
            trained_shape_type=shape_type,
        )
        print(f"Saved checkpoint: {ckpt_path.resolve()}")

    def save_reconstruction_figure(ep: int) -> None:
        n_show = min(int(n_recon_samples), int(x_val_np.shape[0]))
        if plt is None or n_show < 1:
            return
        xh_val, _, _, _ = model_obj.forward(
            jnp.asarray(x_val_np[:n_show], dtype=dtype),
            jax.random.PRNGKey(0),
        )
        xh_val = np.asarray(xh_val, dtype=dtype_np)
        fig, axes = plt.subplots(2, n_show, figsize=(1.4 * n_show, 5), constrained_layout=True)
        fig.suptitle(f"Validation reconstructions at epoch {ep}")
        for i in range(n_show):
            axes[0, i].imshow(x_val_np[i].reshape(p, p), cmap="gray", vmin=0.0, vmax=1.0)
            axes[0, i].set_title("Input")
            axes[0, i].axis("off")
            axes[1, i].imshow(xh_val[i].reshape(p, p), cmap="gray", vmin=0.0, vmax=1.0)
            axes[1, i].set_title("Recon")
            axes[1, i].axis("off")
        fig_path = out_prefix.with_name(f"{out_prefix.name}_recon_ep{ep}.png")
        fig.savefig(fig_path, dpi=150)
        plt.close(fig)
        print(f"Saved recon figure: {fig_path.resolve()}")

    def record_loss_snapshot(ep: int, beta_kl_cur, lr_cur) -> None:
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
        _, val_mse_f, _ = eval_dataset_losses(
            model_obj, x_val, batch_eval_size=256
        )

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

        msg = (
            f"epoch {ep:4d}/{epochs} | "
            f"train_total={train_total_f:.6e} "
            f"(recon={train_recon_f:.6e}, edge={train_edge_raw_f:.6e}, "
            f"edge_w={train_edge_w_f:.6e}, kl={train_kl_raw_f:.6e}, "
            f"kl_w={train_kl_w_f:.6e}) | "
            f"val_total={val_total_f:.6e} "
            f"(recon={val_recon_f:.6e}, edge={val_edge_raw_f:.6e}, "
            f"edge_w={val_edge_w_f:.6e}, kl={val_kl_raw_f:.6e}, "
            f"kl_w={val_kl_w_f:.6e}) | "
            f"val_mse={val_mse_f:.6e}"
        )
        msg += f" | beta={float(beta_kl_cur):.3e} | lr={float(lr_cur):.3e}"
        print(msg)

    last_completed_epoch = 0
    beta_kl_init = dtype(
        beta_anneal(
            1,
            max(1, int(np.ceil(beta_warmup_frac * epochs))),
            beta_kl_start,
            beta_kl,
        )
    )
    lr_init = dtype(learning_rate_decay(1, float(lr), lr_decay_every, lr_decay_rate))
    print("Recording initialization losses at epoch 0 (before training).")
    record_loss_snapshot(0, beta_kl_init, lr_init)
    try:
        for ep in range(1, epochs + 1):
            beta_kl_cur = dtype(
                beta_anneal(
                    ep,
                    max(1, int(np.ceil(beta_warmup_frac * epochs))),
                    beta_kl_start,
                    beta_kl,
                )
            )
            lr_cur = dtype(
                learning_rate_decay(ep, float(lr), lr_decay_every, lr_decay_rate)
            )
            key_perm, subperm = jax.random.split(key_perm)
            perm = jax.random.permutation(subperm, n_train)
            x_train_perm = x_train[perm]

            for bi in range(num_batches):
                s = bi * batch_size
                e = min((bi + 1) * batch_size, n_train)
                xb = x_train_perm[s:e]
                key_perm, sub = jax.random.split(key_perm)
                model_obj, _ = train_step(model_obj, xb, lr_cur, beta_kl_cur, sub)

            last_completed_epoch = ep
            log_losses = ep == 1 or ep % 10 == 0 or ep == epochs
            if log_losses:
                record_loss_snapshot(ep, beta_kl_cur, lr_cur)

            if checkpoint_every > 0 and ep % checkpoint_every == 0:
                save_epoch_checkpoint(ep)
                save_reconstruction_figure(ep)
    except KeyboardInterrupt:
        print("Training interrupted by user. Saving latest model state...")

    save_model_checkpoint(
        model_path,
        model_obj.params,
        train_hist,
        val_hist,
        latent_dim,
        lr,
        last_completed_epoch,
        batch_size,
        use_double_precision,
        model_type,
        use_vae,
        beta_kl,
        dtype_np,
        p,
        model_config,
        lr_decay_rate=lr_decay_rate,
        lr_decay_every=lr_decay_every,
        trained_shape_type=shape_type,
    )
    print(f"Saved model:   {model_path.resolve()}")
    if len(epoch_hist) > 0:
        persist_loss_history()

    if last_completed_epoch > 0:
        save_reconstruction_figure(last_completed_epoch)

    if plot and plt is not None:
        n_show = min(int(n_recon_samples), int(x_val_np.shape[0]))
        if n_show >= 1:
            xh_val, _, _, _ = model_obj.forward(
                jnp.asarray(x_val_np[:n_show], dtype=dtype),
                jax.random.PRNGKey(0),
            )
            xh_val = np.asarray(xh_val, dtype=dtype_np)
            fig, axes = plt.subplots(2, n_show, figsize=(1.4 * n_show, 5), constrained_layout=True)
            fig.suptitle(f"Validation reconstructions at epoch {last_completed_epoch}")
            for i in range(n_show):
                axes[0, i].imshow(x_val_np[i].reshape(p, p), cmap="gray", vmin=0.0, vmax=1.0)
                axes[0, i].set_title("Input")
                axes[0, i].axis("off")
                axes[1, i].imshow(xh_val[i].reshape(p, p), cmap="gray", vmin=0.0, vmax=1.0)
                axes[1, i].set_title("Recon")
                axes[1, i].axis("off")
            plt.show()
    elif plot and plt is None:
        print("Plot requested, but matplotlib is not installed.")


if __name__ == "__main__":
    main()
