from pathlib import Path
import argparse

import jax
import jax.numpy as jnp
import numpy as np
from scipy.io import savemat

from autoencoder.autoencoder_shared import apply_hidden_activation, load_checkpoint
from autoencoder.train_autoencoder import learning_rate_decay


def init_mlp_params(nz: int, m_hidden: int, out_dim: int, key):
    k1, k2 = jax.random.split(key, 2)
    scale = 0.05
    params = {
        "w1": scale * jax.random.normal(k1, (nz, m_hidden)),
        "b1": jnp.zeros((m_hidden,)),
        "w2": scale * jax.random.normal(k2, (m_hidden, out_dim)),
        "b2": jnp.zeros((out_dim,)),
    }
    return params


def mlp_forward(params, z_batch, hidden_activation: str = "relu"):
    h1 = apply_hidden_activation(
        z_batch @ params["w1"] + params["b1"], hidden_activation
    )
    out = h1 @ params["w2"] + params["b2"]
    return out


def mse_loss(pred, target):
    return jnp.mean((pred - target) ** 2)


def init_adam_state(params):
    m = jax.tree_util.tree_map(jnp.zeros_like, params)
    v = jax.tree_util.tree_map(jnp.zeros_like, params)
    return {"m": m, "v": v, "t": jnp.array(0, dtype=jnp.int32)}


def adam_update(params, grads, state, lr, beta1=0.9, beta2=0.999, eps=1e-8):
    t = state["t"] + 1
    m = jax.tree_util.tree_map(lambda m_old, g: beta1 * m_old + (1.0 - beta1) * g, state["m"], grads)
    v = jax.tree_util.tree_map(lambda v_old, g: beta2 * v_old + (1.0 - beta2) * (g * g), state["v"], grads)

    b1_corr = 1.0 - beta1**t
    b2_corr = 1.0 - beta2**t
    params_new = jax.tree_util.tree_map(
        lambda p, m_t, v_t: p - lr * (m_t / b1_corr) / (jnp.sqrt(v_t / b2_corr) + eps),
        params,
        m,
        v,
    )
    return params_new, {"m": m, "v": v, "t": t}


def encode_in_batches(model_obj, x_images, batch_size, model_dtype=None):
    n = int(x_images.shape[0])
    z_batches = []
    for s in range(0, n, batch_size):
        e = min(s + batch_size, n)
        xb = x_images[s:e]
        if model_dtype is not None:
            xb = xb.astype(model_dtype)
        z_batches.append(np.asarray(model_obj.encode(xb)))
    return np.concatenate(z_batches, axis=0)


def save_loss_history_mat(
    path: Path,
    *,
    epoch_hist: list[int],
    train_mse_hist: list[float],
    val_mse_hist: list[float],
    lr_hist: list[float],
) -> None:
    """Per-epoch train/val MSE for MATLAB (load with load('..._loss_history.mat'))."""
    n = len(epoch_hist)
    if n == 0:
        return
    payload = {
        "epoch": np.asarray(epoch_hist, dtype=np.float64).reshape(-1, 1),
        "train_mse": np.asarray(train_mse_hist, dtype=np.float64).reshape(-1, 1),
        "train_total": np.asarray(train_mse_hist, dtype=np.float64).reshape(-1, 1),
        "val_mse": np.asarray(val_mse_hist, dtype=np.float64).reshape(-1, 1),
        "val_total": np.asarray(val_mse_hist, dtype=np.float64).reshape(-1, 1),
        "lr": np.asarray(lr_hist, dtype=np.float64).reshape(-1, 1),
        "n_epochs_saved": np.asarray(n, dtype=np.int32),
    }
    savemat(str(path), payload)


def save_val_loss_history_mat(
    path: Path,
    *,
    epoch_hist: list[int],
    val_mse_hist: list[float],
) -> None:
    """Validation MSE only for MATLAB (load with load('..._val_loss_history.mat'))."""
    n = len(epoch_hist)
    if n == 0:
        return
    payload = {
        "epoch": np.asarray(epoch_hist, dtype=np.float64).reshape(-1, 1),
        "mse": np.asarray(val_mse_hist, dtype=np.float64).reshape(-1, 1),
        "total": np.asarray(val_mse_hist, dtype=np.float64).reshape(-1, 1),
        "n_epochs_saved": np.asarray(n, dtype=np.int32),
    }
    savemat(str(path), payload)


def main():
    parser = argparse.ArgumentParser()                                                                                                                                                                                                                           
    parser.add_argument("--use-double-precision", action="store_true")
    parser.add_argument("--dataset-path", type=str, default="Dataset_boundary_ellipse.npz") #######
    parser.add_argument("--out", type=str, default="Network_boundary_latent.npz")
    parser.add_argument("--vae-model-path", type=str, default="ellipse_ae_model_ep10000.npz")
    parser.add_argument("--encode-batch-size", type=int, default=512)
    parser.add_argument("--seed", type=int, default=125)
    parser.add_argument("--epochs", type=int, default=10000)
    parser.add_argument("--batch-size", type=int, default=100)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument(
        "--lr-decay-rate",
        type=float,
        default=.75,
        help="Multiply LR by this factor every --lr-decay-every epochs (1.0 = no decay).",
    )
    parser.add_argument(
        "--lr-decay-every",
        type=int,
        default=2000,
        help="Apply LR decay every this many epochs (0 disables decay).",
    )
    parser.add_argument(
        "--hidden-multiplier",
        type=int,
        default=4,
        help="Hidden width M = hidden_multiplier * J (default 4*J).",
    )
    parser.add_argument(
        "--hidden-activation",
        type=str,
        choices=["relu", "elu"],
        default="elu",
        help="Activation on the hidden layer of the boundary MLP.",
    )
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument(
        "--loss-mat-every",
        type=int,
        default=10,
        help="Record train/val MSE for .mat export every N epochs (written once at end).",
    )
    parser.add_argument(
        "--val-frac",
        type=float,
        default=0.1,
        help="Fraction of samples held out for validation (last indices, sequential split).",
    )
    parser.add_argument(
        "--full-eval-every",
        type=int,
        default=1000,
        help="Evaluate full-dataset loss every this many epochs.",
    )
    parser.add_argument(
        "--checkpoint-every",
        type=int,
        default=1000,
        help="Save network checkpoint every this many epochs.",
    )
    args = parser.parse_args()

    use_double_precision = bool(args.use_double_precision)
    jax.config.update("jax_enable_x64", use_double_precision)
    dtype = jnp.float64 if use_double_precision else jnp.float32
    dtype_np = np.float64 if use_double_precision else np.float32
    print(f"Double precision: {'ON (float64)' if use_double_precision else 'OFF (float32)'}")

    dataset_path = Path(args.dataset_path)
    if not dataset_path.exists():
        raise FileNotFoundError(
            f"{dataset_path} not found. Run create_data_boundary.py first."
        )

    dataset = np.load(dataset_path, allow_pickle=False)
    if "U_cells" not in dataset:
        raise KeyError("Dataset must contain 'U_cells'.")
    if "z_latent" in dataset:
        z = jnp.asarray(dataset["z_latent"], dtype=dtype)  # (J, Nz)
    else:
        if "a" not in dataset:
            raise KeyError("Dataset must contain either 'z_latent' or raw 'a'.")
        vae_model_path = args.vae_model_path
        if vae_model_path is None:
            if "vae_model_path" in dataset:
                vae_model_path = str(dataset["vae_model_path"])
            else:
                raise ValueError(
                    "Dataset has raw 'a' only; provide --vae-model-path to encode."
                )
        vae_model_path = Path(vae_model_path)
        if not vae_model_path.exists():
            raise FileNotFoundError(f"VAE model not found: {vae_model_path}")
        ckpt = load_checkpoint(vae_model_path)
        model_obj = ckpt["model_obj"]
        p_data = int(dataset["P"]) if "P" in dataset else int(round(np.sqrt(dataset["a"].shape[1])))
        if int(model_obj.p) != p_data:
            raise ValueError(
                f"VAE grid mismatch: model p={int(model_obj.p)} but dataset P={p_data}."
            )
        print("Encoding raw dataset parameters to latent space...")
        a_raw = np.asarray(dataset["a"], dtype=dtype_np)
        model_param_dtype = jax.tree_util.tree_leaves(model_obj.params)[0].dtype
        z = jnp.asarray(
            encode_in_batches(
                model_obj=model_obj,
                x_images=a_raw,
                batch_size=max(1, int(args.encode_batch_size)),
                model_dtype=model_param_dtype,
            ),
            dtype=dtype,
        )
    u_cells = jnp.asarray(dataset["U_cells"], dtype=dtype)  # (L, J, Nbnd)

    j_count = int(z.shape[0])
    nz = int(z.shape[1])
    l_count = int(u_cells.shape[0])
    nbnd = int(u_cells.shape[2])
    out_dim = l_count * nbnd
    hidden_multiplier = int(args.hidden_multiplier)
    if hidden_multiplier <= 0:
        raise ValueError("--hidden-multiplier must be positive.")
    m_hidden = hidden_multiplier * j_count
    hidden_activation = str(args.hidden_activation)

    # Arrange targets as (J, out_dim)
    y = jnp.transpose(u_cells, (1, 0, 2)).reshape(j_count, out_dim)

    val_frac = float(args.val_frac)
    if not (0.0 < val_frac < 1.0):
        raise ValueError("--val-frac must be in (0, 1).")
    n_train = int(round(j_count * (1.0 - val_frac)))
    n_train = max(1, min(n_train, j_count - 1))
    n_val = j_count - n_train
    z_train = z[:n_train]
    y_train = y[:n_train]
    z_val = z[n_train:]
    y_val = y[n_train:]
    print(f"Train/val split: {n_train} train + {n_val} val (sequential, last {n_val} held out)")

    key = jax.random.PRNGKey(int(args.seed))
    params = init_mlp_params(nz, m_hidden, out_dim, key)
    adam_state = init_adam_state(params)

    batch_size = max(1, int(args.batch_size))
    epochs = max(1, int(args.epochs))
    lr_base = float(args.lr)
    lr_decay_rate = float(args.lr_decay_rate)
    lr_decay_every = int(args.lr_decay_every)
    log_every = max(1, int(args.log_every))
    loss_mat_every = max(1, int(args.loss_mat_every))
    full_eval_every = max(1, int(args.full_eval_every))
    checkpoint_every = max(1, int(args.checkpoint_every))

    out_path = Path(args.out)
    loss_mat_path = out_path.with_name(f"{out_path.stem}_loss_history.mat")
    val_loss_mat_path = out_path.with_name(f"{out_path.stem}_val_loss_history.mat")

    epoch_hist: list[int] = []
    train_mse_logged: list[float] = []
    val_mse_logged: list[float] = []
    lr_logged: list[float] = []

    def persist_loss_history() -> None:
        save_loss_history_mat(
            loss_mat_path,
            epoch_hist=epoch_hist,
            train_mse_hist=train_mse_logged,
            val_mse_hist=val_mse_logged,
            lr_hist=lr_logged,
        )
        save_val_loss_history_mat(
            val_loss_mat_path,
            epoch_hist=epoch_hist,
            val_mse_hist=val_mse_logged,
        )

    @jax.jit
    def train_step(params_in, state_in, z_batch, y_batch, lr_local):
        def loss_fn(p):
            pred = mlp_forward(p, z_batch, hidden_activation)
            return mse_loss(pred, y_batch)

        loss_val, grads = jax.value_and_grad(loss_fn)(params_in)
        params_out, state_out = adam_update(params_in, grads, state_in, lr_local)
        return params_out, state_out, loss_val

    @jax.jit
    def eval_loss(params_in, z_all, y_all):
        pred = mlp_forward(params_in, z_all, hidden_activation)
        return mse_loss(pred, y_all)

    train_loss_hist = np.zeros((epochs,), dtype=dtype_np)
    full_train_loss_hist = np.full((epochs,), np.nan, dtype=dtype_np)
    full_val_loss_hist = np.full((epochs,), np.nan, dtype=dtype_np)
    num_batches = int(np.ceil(n_train / batch_size))
    key_perm = key

    print(
        f"Training latent NN surrogate with Adam: epochs={epochs}, batch_size={batch_size}, "
        f"lr_init={lr_base:.3e}, nz={nz}, M={m_hidden}, out_dim={out_dim}, "
        f"hidden_activation={hidden_activation}"
    )
    print(
        f"LR schedule: decay_rate={lr_decay_rate} | decay_every={lr_decay_every} epochs "
        f"(0 disables decay)"
    )
    print(f"Loss curves logged every {loss_mat_every} epochs; .mat saved at end only.")

    lr_prev_log = -1.0
    try:
        for ep in range(1, epochs + 1):
            lr_ep = dtype(learning_rate_decay(ep, lr_base, lr_decay_every, lr_decay_rate))
            key_perm, sub = jax.random.split(key_perm)
            perm = jax.random.permutation(sub, n_train)
            z_perm = z_train[perm]
            y_perm = y_train[perm]

            ep_loss_num = jnp.array(0.0, dtype=dtype)
            for bi in range(num_batches):
                s = bi * batch_size
                e = min((bi + 1) * batch_size, n_train)
                zb = z_perm[s:e]
                yb = y_perm[s:e]
                params, adam_state, lb = train_step(params, adam_state, zb, yb, lr_ep)
                ep_loss_num = ep_loss_num + lb * dtype(e - s)

            ep_loss = float((ep_loss_num / dtype(n_train)).block_until_ready())
            train_loss_hist[ep - 1] = np.asarray(ep_loss, dtype=dtype_np)

            do_full_eval = (ep == 1) or (ep % full_eval_every == 0) or (ep == epochs)
            full_train_loss = None
            full_val_loss = None
            if do_full_eval:
                full_train_loss = float(eval_loss(params, z_train, y_train).block_until_ready())
                full_val_loss = float(eval_loss(params, z_val, y_val).block_until_ready())
                full_train_loss_hist[ep - 1] = np.asarray(full_train_loss, dtype=dtype_np)
                full_val_loss_hist[ep - 1] = np.asarray(full_val_loss, dtype=dtype_np)

            log_losses = ep == 1 or ep % loss_mat_every == 0 or ep == epochs
            if log_losses:
                if full_train_loss is None:
                    full_train_loss = float(
                        eval_loss(params, z_train, y_train).block_until_ready()
                    )
                if full_val_loss is None:
                    full_val_loss = float(eval_loss(params, z_val, y_val).block_until_ready())
                epoch_hist.append(ep)
                train_mse_logged.append(full_train_loss)
                val_mse_logged.append(full_val_loss)
                lr_logged.append(float(lr_ep))

            lr_changed = abs(float(lr_ep) - lr_prev_log) > 0.0 and (
                ep == 1
                or lr_prev_log < 0.0
                or abs(float(lr_ep) / max(lr_prev_log, 1e-30) - 1.0) > 1e-6
            )
            lr_note = f" | lr={float(lr_ep):.3e}" if (ep == 1 or lr_changed) else ""
            if lr_changed:
                lr_prev_log = float(lr_ep)

            if ep == 1 or ep % log_every == 0 or ep == epochs:
                if full_train_loss is None or full_val_loss is None:
                    print(f"epoch {ep:4d}/{epochs} | train_minibatch_mse={ep_loss:.6e}{lr_note}")
                else:
                    print(
                        f"epoch {ep:4d}/{epochs} | train_minibatch_mse={ep_loss:.6e} | "
                        f"train_mse={full_train_loss:.6e} | val_mse={full_val_loss:.6e}{lr_note}"
                    )

            if ep % checkpoint_every == 0:
                ckpt_path = out_path.with_name(f"{out_path.stem}_ep{ep}.npz")
                lr_ckpt = float(learning_rate_decay(ep, lr_base, lr_decay_every, lr_decay_rate))
                np.savez_compressed(
                    ckpt_path,
                    w1=np.asarray(params["w1"], dtype=dtype_np),
                    b1=np.asarray(params["b1"], dtype=dtype_np),
                    w2=np.asarray(params["w2"], dtype=dtype_np),
                    b2=np.asarray(params["b2"], dtype=dtype_np),
                    Nz=np.asarray(nz),
                    M=np.asarray(m_hidden),
                    L=np.asarray(l_count),
                    Nbnd=np.asarray(nbnd),
                    out_dim=np.asarray(out_dim),
                    hidden_multiplier=np.asarray(hidden_multiplier),
                    hidden_activation=np.asarray(hidden_activation),
                    epochs=np.asarray(ep),
                    batch_size=np.asarray(batch_size),
                    lr=np.asarray(lr_ckpt, dtype=dtype_np),
                    lr_init=np.asarray(lr_base, dtype=dtype_np),
                    lr_decay_rate=np.asarray(lr_decay_rate, dtype=dtype_np),
                    lr_decay_every=np.asarray(lr_decay_every, dtype=np.int32),
                    n_train=np.asarray(n_train),
                    n_val=np.asarray(n_val),
                    val_frac=np.asarray(val_frac, dtype=dtype_np),
                    train_loss_hist=train_loss_hist[:ep],
                    full_train_loss_hist=full_train_loss_hist[:ep],
                    full_val_loss_hist=full_val_loss_hist[:ep],
                    loss_mat_epoch=np.asarray(epoch_hist, dtype=np.int32),
                    loss_mat_train_mse=np.asarray(train_mse_logged, dtype=dtype_np),
                    loss_mat_val_mse=np.asarray(val_mse_logged, dtype=dtype_np),
                    model_type=np.asarray("latent_nn_mlp"),
                    use_double_precision=np.asarray(use_double_precision),
                )
                print(f"Saved checkpoint {ckpt_path.resolve()}")
    except KeyboardInterrupt:
        print("Training interrupted by user.")

    lr_final = float(learning_rate_decay(epochs, lr_base, lr_decay_every, lr_decay_rate))
    np.savez_compressed(
        out_path,
        w1=np.asarray(params["w1"], dtype=dtype_np),
        b1=np.asarray(params["b1"], dtype=dtype_np),
        w2=np.asarray(params["w2"], dtype=dtype_np),
        b2=np.asarray(params["b2"], dtype=dtype_np),
        Nz=np.asarray(nz),
        M=np.asarray(m_hidden),
        L=np.asarray(l_count),
        Nbnd=np.asarray(nbnd),
        out_dim=np.asarray(out_dim),
        hidden_multiplier=np.asarray(hidden_multiplier),
        hidden_activation=np.asarray(hidden_activation),
        epochs=np.asarray(epochs),
        batch_size=np.asarray(batch_size),
        lr=np.asarray(lr_final, dtype=dtype_np),
        lr_init=np.asarray(lr_base, dtype=dtype_np),
        lr_decay_rate=np.asarray(lr_decay_rate, dtype=dtype_np),
        lr_decay_every=np.asarray(lr_decay_every, dtype=np.int32),
        n_train=np.asarray(n_train),
        n_val=np.asarray(n_val),
        val_frac=np.asarray(val_frac, dtype=dtype_np),
        train_loss_hist=train_loss_hist,
        full_train_loss_hist=full_train_loss_hist,
        full_val_loss_hist=full_val_loss_hist,
        loss_mat_epoch=np.asarray(epoch_hist, dtype=np.int32),
        loss_mat_train_mse=np.asarray(train_mse_logged, dtype=dtype_np),
        loss_mat_val_mse=np.asarray(val_mse_logged, dtype=dtype_np),
        model_type=np.asarray("latent_nn_mlp"),
        use_double_precision=np.asarray(use_double_precision),
    )
    if len(epoch_hist) > 0:
        persist_loss_history()
        print(f"Saved loss history: {loss_mat_path.resolve()}")
        print(f"Saved val loss history: {val_loss_mat_path.resolve()}")
    print(f"Saved {out_path.resolve()}")


if __name__ == "__main__":
    main()
