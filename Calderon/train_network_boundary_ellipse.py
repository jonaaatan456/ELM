"""
Train an MLP surrogate: ellipse parameters theta -> boundary FEM values U|_{dOmega}.

Expects a dataset from create_ellipse_param_boundary_dataset.py with keys:
  - ellipse_params : (J, 5)  [cx, cy, a, b, theta]
  - U_cells        : (L, J, Nbnd)

Same training loop as train_network_boundary.py (Adam, MSE), but input is the
analytical 5D parameter vector instead of a VAE latent code.
"""
from pathlib import Path
import argparse

import jax
import jax.numpy as jnp
import numpy as np

from train_network_boundary import (
    init_mlp_params,
    mlp_forward,
    mse_loss,
    init_adam_state,
    adam_update,
    save_loss_history_mat,
    save_val_loss_history_mat,
)
from autoencoder.train_autoencoder import learning_rate_decay


def normalize_ellipse_params(
    theta: np.ndarray, mean: np.ndarray, std: np.ndarray, dtype
) -> jnp.ndarray:
    return jnp.asarray((theta - mean) / std, dtype=dtype)


def save_checkpoint(
    path: Path,
    *,
    params,
    param_dim: int,
    m_hidden: int,
    l_count: int,
    nbnd: int,
    out_dim: int,
    hidden_multiplier: int,
    ep: int,
    batch_size: int,
    lr: float,
    train_loss_hist: np.ndarray,
    full_train_loss_hist: np.ndarray,
    full_val_loss_hist: np.ndarray,
    use_double_precision: bool,
    normalize_input: bool,
    param_mean: np.ndarray | None,
    param_std: np.ndarray | None,
    dataset_path: str,
    n_train: int = 0,
    n_val: int = 0,
    val_frac: float = 0.0,
    loss_mat_epoch: np.ndarray | None = None,
    loss_mat_train_mse: np.ndarray | None = None,
    loss_mat_val_mse: np.ndarray | None = None,
    hidden_activation: str = "relu",
    lr_init: float | None = None,
    lr_decay_rate: float = 1.0,
    lr_decay_every: int = 0,
) -> None:
    dtype_np = np.float64 if use_double_precision else np.float32
    payload = {
        "w1": np.asarray(params["w1"], dtype=dtype_np),
        "b1": np.asarray(params["b1"], dtype=dtype_np),
        "w2": np.asarray(params["w2"], dtype=dtype_np),
        "b2": np.asarray(params["b2"], dtype=dtype_np),
        "param_dim": np.asarray(param_dim),
        "Nz": np.asarray(param_dim),  # legacy alias for loaders expecting Nz
        "M": np.asarray(m_hidden),
        "L": np.asarray(l_count),
        "Nbnd": np.asarray(nbnd),
        "out_dim": np.asarray(out_dim),
        "hidden_multiplier": np.asarray(hidden_multiplier),
        "epochs": np.asarray(ep),
        "batch_size": np.asarray(batch_size),
        "lr": np.asarray(float(lr), dtype=dtype_np),
        "lr_init": np.asarray(float(lr_init if lr_init is not None else lr), dtype=dtype_np),
        "lr_decay_rate": np.asarray(lr_decay_rate, dtype=dtype_np),
        "lr_decay_every": np.asarray(lr_decay_every, dtype=np.int32),
        "train_loss_hist": train_loss_hist,
        "full_train_loss_hist": full_train_loss_hist,
        "full_val_loss_hist": full_val_loss_hist,
        "full_loss_hist": full_train_loss_hist,
        "model_type": np.asarray("ellipse_param_nn_mlp"),
        "input_type": np.asarray("ellipse_params"),
        "normalize_input": np.asarray(normalize_input),
        "hidden_activation": np.asarray(hidden_activation),
        "use_double_precision": np.asarray(use_double_precision),
        "dataset_path": np.asarray(dataset_path),
        "n_train": np.asarray(n_train, dtype=np.int32),
        "n_val": np.asarray(n_val, dtype=np.int32),
        "val_frac": np.asarray(val_frac, dtype=dtype_np),
    }
    if loss_mat_epoch is not None:
        payload["loss_mat_epoch"] = np.asarray(loss_mat_epoch, dtype=np.int32)
        payload["loss_mat_train_mse"] = np.asarray(loss_mat_train_mse, dtype=dtype_np)
        payload["loss_mat_val_mse"] = np.asarray(loss_mat_val_mse, dtype=dtype_np)
    if normalize_input and param_mean is not None and param_std is not None:
        payload["param_mean"] = np.asarray(param_mean, dtype=dtype_np)
        payload["param_std"] = np.asarray(param_std, dtype=dtype_np)
    np.savez_compressed(path, **payload)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train MLP: ellipse_params (cx,cy,a,b,theta) -> flattened boundary FEM."
    )
    parser.add_argument("--use-double-precision", action="store_true")
    parser.add_argument(
        "--dataset-path",
        type=str,
        default="Dataset_ellipse_param_boundary.npz",
        help="Output of create_ellipse_param_boundary_dataset.py",
    )
    parser.add_argument("--out", type=str, default="Network_boundary_ellipse_param.npz")
    parser.add_argument("--seed", type=int, default=125)
    parser.add_argument("--epochs", type=int, default=10000)
    parser.add_argument("--batch-size", type=int, default=100)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument(
        "--lr-decay-rate",
        type=float,
        default=0.75,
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
        help="Hidden width M = hidden_multiplier * J (same convention as train_network_boundary.py).",
    )
    parser.add_argument(
        "--hidden-size",
        type=int,
        default=0,
        help="If > 0, use this hidden width instead of hidden_multiplier * J.",
    )
    parser.add_argument(
        "--hidden-activation",
        type=str,
        choices=["relu", "elu"],
        default="elu",
        help="Activation on the hidden layer of the boundary MLP.",
    )
    parser.add_argument(
        "--normalize-input",
        action="store_true",
        help="Standardize ellipse_params per column (mean/std over the training set).",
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
    parser.add_argument("--full-eval-every", type=int, default=1000)
    parser.add_argument("--checkpoint-every", type=int, default=1000)
    args = parser.parse_args()

    use_double_precision = bool(args.use_double_precision)
    jax.config.update("jax_enable_x64", use_double_precision)
    dtype = jnp.float64 if use_double_precision else jnp.float32
    dtype_np = np.float64 if use_double_precision else np.float32
    print(f"Double precision: {'ON (float64)' if use_double_precision else 'OFF (float32)'}")

    dataset_path = Path(args.dataset_path)
    if not dataset_path.exists():
        raise FileNotFoundError(
            f"{dataset_path} not found. Run create_ellipse_param_boundary_dataset.py first."
        )

    dataset = np.load(dataset_path, allow_pickle=False)
    if "ellipse_params" not in dataset:
        raise KeyError("Dataset must contain 'ellipse_params' (J, 5).")
    if "U_cells" not in dataset:
        raise KeyError("Dataset must contain 'U_cells' (L, J, Nbnd).")

    theta_np = np.asarray(dataset["ellipse_params"], dtype=dtype_np)
    if theta_np.ndim != 2 or theta_np.shape[1] != 5:
        raise ValueError(
            f"ellipse_params must have shape (J, 5), got {theta_np.shape}."
        )

    u_cells = jnp.asarray(dataset["U_cells"], dtype=dtype)  # (L, J, Nbnd)

    j_count = int(theta_np.shape[0])
    param_dim = int(theta_np.shape[1])
    l_count = int(u_cells.shape[0])
    nbnd = int(u_cells.shape[2])
    out_dim = l_count * nbnd

    normalize_input = bool(args.normalize_input)
    param_mean = param_std = None
    if normalize_input:
        param_mean = np.mean(theta_np, axis=0)
        param_std = np.std(theta_np, axis=0)
        param_std = np.maximum(param_std, 1e-8)
        theta = normalize_ellipse_params(theta_np, param_mean, param_std, dtype)
        print("Input normalization: per-parameter mean/std over dataset.")
    else:
        theta = jnp.asarray(theta_np, dtype=dtype)

    hidden_multiplier = int(args.hidden_multiplier)
    if hidden_multiplier <= 0:
        raise ValueError("--hidden-multiplier must be positive.")
    hidden_size = int(args.hidden_size)
    m_hidden = hidden_size if hidden_size > 0 else hidden_multiplier * j_count

    # Targets: (J, L * Nbnd)
    y = jnp.transpose(u_cells, (1, 0, 2)).reshape(j_count, out_dim)

    val_frac = float(args.val_frac)
    if not (0.0 < val_frac < 1.0):
        raise ValueError("--val-frac must be in (0, 1).")
    n_train = int(round(j_count * (1.0 - val_frac)))
    n_train = max(1, min(n_train, j_count - 1))
    n_val = j_count - n_train
    theta_train = theta[:n_train]
    y_train = y[:n_train]
    theta_val = theta[n_train:]
    y_val = y[n_train:]
    print(f"Train/val split: {n_train} train + {n_val} val (sequential, last {n_val} held out)")

    key = jax.random.PRNGKey(int(args.seed))
    params = init_mlp_params(param_dim, m_hidden, out_dim, key)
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
    hidden_activation = str(args.hidden_activation)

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
    def train_step(params_in, state_in, theta_batch, y_batch, lr_local):
        def loss_fn(p):
            pred = mlp_forward(p, theta_batch, hidden_activation)
            return mse_loss(pred, y_batch)

        loss_val, grads = jax.value_and_grad(loss_fn)(params_in)
        params_out, state_out = adam_update(params_in, grads, state_in, lr_local)
        return params_out, state_out, loss_val

    @jax.jit
    def eval_loss(params_in, theta_all, y_all):
        pred = mlp_forward(params_in, theta_all, hidden_activation)
        return mse_loss(pred, y_all)

    train_loss_hist = np.zeros((epochs,), dtype=dtype_np)
    full_train_loss_hist = np.full((epochs,), np.nan, dtype=dtype_np)
    full_val_loss_hist = np.full((epochs,), np.nan, dtype=dtype_np)
    num_batches = int(np.ceil(n_train / batch_size))
    key_perm = key

    param_names = dataset["param_names"] if "param_names" in dataset else None
    print(
        f"Training ellipse-param NN surrogate: J={j_count}, param_dim={param_dim}, "
        f"L={l_count}, Nbnd={nbnd}, out_dim={out_dim}, M={m_hidden}"
    )
    if param_names is not None:
        print(f"  param_names: {list(np.asarray(param_names))}")
    print(
        f"  epochs={epochs}, batch_size={batch_size}, lr_init={lr_base:.3e}, "
        f"hidden_activation={hidden_activation}, dataset={dataset_path.resolve()}"
    )
    print(
        f"LR schedule: decay_rate={lr_decay_rate} | decay_every={lr_decay_every} epochs "
        f"(0 disables decay)"
    )
    print(f"Loss curves logged every {loss_mat_every} epochs; .mat saved at end only.")

    ckpt_common = dict(
        param_dim=param_dim,
        m_hidden=m_hidden,
        l_count=l_count,
        nbnd=nbnd,
        out_dim=out_dim,
        hidden_multiplier=hidden_multiplier,
        batch_size=batch_size,
        lr_init=lr_base,
        lr_decay_rate=lr_decay_rate,
        lr_decay_every=lr_decay_every,
        use_double_precision=use_double_precision,
        normalize_input=normalize_input,
        param_mean=param_mean,
        param_std=param_std,
        dataset_path=str(dataset_path.resolve()),
        n_train=n_train,
        n_val=n_val,
        val_frac=val_frac,
        hidden_activation=hidden_activation,
    )

    lr_prev_log = -1.0
    try:
        for ep in range(1, epochs + 1):
            lr_ep = dtype(learning_rate_decay(ep, lr_base, lr_decay_every, lr_decay_rate))
            key_perm, sub = jax.random.split(key_perm)
            perm = jax.random.permutation(sub, n_train)
            theta_perm = theta_train[perm]
            y_perm = y_train[perm]

            ep_loss_num = jnp.array(0.0, dtype=dtype)
            for bi in range(num_batches):
                s = bi * batch_size
                e = min((bi + 1) * batch_size, n_train)
                tb = theta_perm[s:e]
                yb = y_perm[s:e]
                params, adam_state, lb = train_step(params, adam_state, tb, yb, lr_ep)
                ep_loss_num = ep_loss_num + lb * dtype(e - s)

            ep_loss = float((ep_loss_num / dtype(n_train)).block_until_ready())
            train_loss_hist[ep - 1] = np.asarray(ep_loss, dtype=dtype_np)

            do_full_eval = (ep == 1) or (ep % full_eval_every == 0) or (ep == epochs)
            full_train_loss = None
            full_val_loss = None
            if do_full_eval:
                full_train_loss = float(
                    eval_loss(params, theta_train, y_train).block_until_ready()
                )
                full_val_loss = float(
                    eval_loss(params, theta_val, y_val).block_until_ready()
                )
                full_train_loss_hist[ep - 1] = np.asarray(full_train_loss, dtype=dtype_np)
                full_val_loss_hist[ep - 1] = np.asarray(full_val_loss, dtype=dtype_np)

            log_losses = ep == 1 or ep % loss_mat_every == 0 or ep == epochs
            if log_losses:
                if full_train_loss is None:
                    full_train_loss = float(
                        eval_loss(params, theta_train, y_train).block_until_ready()
                    )
                if full_val_loss is None:
                    full_val_loss = float(
                        eval_loss(params, theta_val, y_val).block_until_ready()
                    )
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
                save_checkpoint(
                    ckpt_path,
                    params=params,
                    ep=ep,
                    lr=float(learning_rate_decay(ep, lr_base, lr_decay_every, lr_decay_rate)),
                    train_loss_hist=train_loss_hist[:ep],
                    full_train_loss_hist=full_train_loss_hist[:ep],
                    full_val_loss_hist=full_val_loss_hist[:ep],
                    loss_mat_epoch=np.asarray(epoch_hist, dtype=np.int32),
                    loss_mat_train_mse=np.asarray(train_mse_logged, dtype=dtype_np),
                    loss_mat_val_mse=np.asarray(val_mse_logged, dtype=dtype_np),
                    **ckpt_common,
                )
                print(f"Saved checkpoint {ckpt_path.resolve()}")
    except KeyboardInterrupt:
        print("Training interrupted by user.")

    lr_final = float(learning_rate_decay(epochs, lr_base, lr_decay_every, lr_decay_rate))
    save_checkpoint(
        out_path,
        params=params,
        ep=epochs,
        lr=lr_final,
        train_loss_hist=train_loss_hist,
        full_train_loss_hist=full_train_loss_hist,
        full_val_loss_hist=full_val_loss_hist,
        loss_mat_epoch=np.asarray(epoch_hist, dtype=np.int32),
        loss_mat_train_mse=np.asarray(train_mse_logged, dtype=dtype_np),
        loss_mat_val_mse=np.asarray(val_mse_logged, dtype=dtype_np),
        **ckpt_common,
    )
    if len(epoch_hist) > 0:
        persist_loss_history()
        print(f"Saved loss history: {loss_mat_path.resolve()}")
        print(f"Saved val loss history: {val_loss_mat_path.resolve()}")
    print(f"Saved {out_path.resolve()}")


if __name__ == "__main__":
    main()
