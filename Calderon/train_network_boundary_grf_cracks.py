"""
Train an MLP surrogate: GRF-crack VAE latent z -> boundary FEM values U|_{dOmega}.

Expects a dataset from create_grf_crack_boundary_dataset.py with keys:
  - U_cells : (L, J, Nbnd)
  - z_latent : (J, Nz)  preferred, or physical 'a' + VAE checkpoint scales

Same training loop as train_network_boundary.py (Adam, MSE), with correct
VAE normalization when encoding raw conductivities.
"""
from __future__ import annotations

from pathlib import Path
import argparse
import time

import jax
import jax.numpy as jnp
import numpy as np

from autoencoder.autoencoder_shared import load_checkpoint
from autoencoder.train_autoencoder import learning_rate_decay
from train_network_boundary import (
    init_mlp_params,
    mlp_forward,
    mse_loss,
    init_adam_state,
    adam_update,
    save_loss_history_mat,
    save_val_loss_history_mat,
)


def encode_physical_to_latent(
    model_obj,
    a_phys: np.ndarray,
    *,
    data_min: float,
    data_max: float,
    batch_size: int,
    dtype_out,
) -> jnp.ndarray:
    model_param_dtype = jax.tree_util.tree_leaves(model_obj.params)[0].dtype
    inv_scale = max(float(data_max) - float(data_min), 1e-8)
    n = int(a_phys.shape[0])
    z_parts: list[np.ndarray] = []
    for s in range(0, n, batch_size):
        e = min(s + batch_size, n)
        a_norm = ((a_phys[s:e] - data_min) / inv_scale).astype(np.float32)
        xb = jnp.asarray(a_norm, dtype=model_param_dtype)
        z_parts.append(np.asarray(model_obj.encode(xb), dtype=np.float32))
    return jnp.asarray(np.concatenate(z_parts, axis=0), dtype=dtype_out)


def save_checkpoint(
    path: Path,
    *,
    params,
    nz: int,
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
    vae_model_path: str,
    data_min: float,
    data_max: float,
    dataset_path: str,
    n_train: int,
    n_val: int,
    val_frac: float,
    loss_mat_epoch: np.ndarray | None = None,
    loss_mat_train_mse: np.ndarray | None = None,
    loss_mat_val_mse: np.ndarray | None = None,
    lr_decay_rate: float = 1.0,
    lr_decay_every: int = 0,
    lr_init: float | None = None,
) -> None:
    dtype_np = np.float64 if use_double_precision else np.float32
    payload = dict(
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
        epochs=np.asarray(ep),
        batch_size=np.asarray(batch_size),
        lr=np.asarray(float(lr), dtype=dtype_np),
        lr_init=np.asarray(float(lr_init if lr_init is not None else lr), dtype=dtype_np),
        lr_decay_rate=np.asarray(float(lr_decay_rate), dtype=dtype_np),
        lr_decay_every=np.asarray(int(lr_decay_every), dtype=np.int32),
        train_loss_hist=train_loss_hist,
        full_train_loss_hist=full_train_loss_hist,
        full_val_loss_hist=full_val_loss_hist,
        n_train=np.asarray(n_train),
        n_val=np.asarray(n_val),
        val_frac=np.asarray(val_frac, dtype=dtype_np),
        model_type=np.asarray("grf_crack_latent_nn_mlp"),
        input_type=np.asarray("vae_latent"),
        use_double_precision=np.asarray(use_double_precision),
        vae_model_path=np.asarray(vae_model_path),
        data_min=np.asarray(data_min, dtype=dtype_np),
        data_max=np.asarray(data_max, dtype=dtype_np),
        dataset_path=np.asarray(dataset_path),
    )
    if loss_mat_epoch is not None:
        payload["loss_mat_epoch"] = loss_mat_epoch
        payload["loss_mat_train_mse"] = loss_mat_train_mse
        payload["loss_mat_val_mse"] = loss_mat_val_mse
    np.savez_compressed(path, **payload)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train MLP: GRF-crack VAE latent z -> flattened boundary FEM."
    )
    parser.add_argument("--use-double-precision", action="store_true")
    parser.add_argument(
        "--dataset-path",
        type=str,
        default="Dataset_grf_crack_boundary.npz",
        help="Output of create_grf_crack_boundary_dataset.py",
    )
    parser.add_argument(
        "--out",
        type=str,
        default="Network_boundary_grf_crack_latent.npz",
    )
    parser.add_argument(
        "--vae-model-path",
        type=str,
        default="",
        help="GRF-crack VAE checkpoint (required if dataset has 'a' but no z_latent).",
    )
    parser.add_argument("--encode-batch-size", type=int, default=512)
    parser.add_argument("--seed", type=int, default=125)
    parser.add_argument("--epochs", type=int, default=2000)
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
        default=1000,
        help="Step decay period in epochs (0 disables decay; constant --lr).",
    )
    parser.add_argument(
        "--hidden-multiplier",
        type=int,
        default=4,
        help="Hidden width M = hidden_multiplier * n_train (training set size only).",
    )
    parser.add_argument(
        "--hidden-size",
        type=int,
        default=0,
        help="If > 0, use this hidden width instead of hidden_multiplier * n_train.",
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
    parser.add_argument(
        "--no-save",
        action="store_true",
        help=(
            "Do not write network checkpoints or train/val loss .mat files "
            "(useful for timing runs without overwriting existing outputs)."
        ),
    )
    args = parser.parse_args()

    use_double_precision = bool(args.use_double_precision)
    jax.config.update("jax_enable_x64", use_double_precision)
    dtype = jnp.float64 if use_double_precision else jnp.float32
    dtype_np = np.float64 if use_double_precision else np.float32
    print(f"Double precision: {'ON (float64)' if use_double_precision else 'OFF (float32)'}")
    no_save = bool(args.no_save)
    if no_save:
        print("Saving disabled (--no-save): no network or loss files will be written.")

    dataset_path = Path(args.dataset_path)
    if not dataset_path.is_file():
        raise FileNotFoundError(
            f"{dataset_path} not found. Run create_grf_crack_boundary_dataset.py first."
        )

    dataset = np.load(dataset_path, allow_pickle=False)
    if "U_cells" not in dataset:
        raise KeyError("Dataset must contain 'U_cells' (L, J, Nbnd).")

    data_min = float(np.asarray(dataset["data_min"]).reshape(())) if "data_min" in dataset else None
    data_max = float(np.asarray(dataset["data_max"]).reshape(())) if "data_max" in dataset else None
    vae_path_str = str(args.vae_model_path or "").strip()
    if not vae_path_str and "vae_model_path" in dataset:
        vae_path_str = str(np.asarray(dataset["vae_model_path"]).reshape(()))

    if "z_latent" in dataset:
        z = jnp.asarray(dataset["z_latent"], dtype=dtype)
        print(f"Using pre-encoded z_latent from {dataset_path.name}")
    else:
        if "a" not in dataset:
            raise KeyError("Dataset must contain 'z_latent' or physical 'a'.")
        if not vae_path_str:
            raise ValueError(
                "Dataset has 'a' only; provide --vae-model-path or store vae_model_path in the dataset."
            )
        vae_path = Path(vae_path_str)
        if not vae_path.is_file():
            raise FileNotFoundError(f"VAE model not found: {vae_path.resolve()}")
        ckpt = load_checkpoint(vae_path)
        model_obj = ckpt["model_obj"]
        model_cfg = dict(ckpt.get("model_config", {}))
        if data_min is None:
            data_min = float(model_cfg.get("data_min", 0.0))
        if data_max is None:
            data_max = float(model_cfg.get("data_max", 1.0))
        if data_max <= data_min:
            data_max = data_min + 1.0
        p_data = int(dataset["P"]) if "P" in dataset else int(round(np.sqrt(dataset["a"].shape[1])))
        if int(model_obj.p) != p_data:
            raise ValueError(
                f"VAE grid p={int(model_obj.p)} but dataset P={p_data}."
            )
        print(
            f"Encoding physical 'a' with VAE scales data_min={data_min:.4g}, "
            f"data_max={data_max:.4g}..."
        )
        z = encode_physical_to_latent(
            model_obj,
            np.asarray(dataset["a"], dtype=np.float32),
            data_min=data_min,
            data_max=data_max,
            batch_size=max(1, int(args.encode_batch_size)),
            dtype_out=dtype,
        )
        vae_path_str = str(vae_path.resolve())

    if data_min is None or data_max is None:
        if vae_path_str:
            ckpt = load_checkpoint(Path(vae_path_str))
            model_cfg = dict(ckpt.get("model_config", {}))
            if data_min is None:
                data_min = float(model_cfg.get("data_min", 0.0))
            if data_max is None:
                data_max = float(model_cfg.get("data_max", 1.0))
        else:
            data_min = 0.0 if data_min is None else data_min
            data_max = 1.0 if data_max is None else data_max

    u_cells = jnp.asarray(dataset["U_cells"], dtype=dtype)

    j_count = int(z.shape[0])
    nz = int(z.shape[1])
    l_count = int(u_cells.shape[0])
    nbnd = int(u_cells.shape[2])
    out_dim = l_count * nbnd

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

    hidden_multiplier = int(args.hidden_multiplier)
    if hidden_multiplier <= 0:
        raise ValueError("--hidden-multiplier must be positive.")
    hidden_size = int(args.hidden_size)
    m_hidden = hidden_size if hidden_size > 0 else hidden_multiplier * n_train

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
        print(f"Saved loss history: {loss_mat_path.resolve()}")
        print(f"Saved val loss history: {val_loss_mat_path.resolve()}")

    @jax.jit
    def train_step(params_in, state_in, z_batch, y_batch, lr_local):
        def loss_fn(p):
            pred = mlp_forward(p, z_batch)
            return mse_loss(pred, y_batch)

        loss_val, grads = jax.value_and_grad(loss_fn)(params_in)
        params_out, state_out = adam_update(params_in, grads, state_in, lr_local)
        return params_out, state_out, loss_val

    @jax.jit
    def eval_loss(params_in, z_all, y_all):
        pred = mlp_forward(params_in, z_all)
        return mse_loss(pred, y_all)

    train_loss_hist = np.zeros((epochs,), dtype=dtype_np)
    full_train_loss_hist = np.full((epochs,), np.nan, dtype=dtype_np)
    full_val_loss_hist = np.full((epochs,), np.nan, dtype=dtype_np)
    num_batches = int(np.ceil(n_train / batch_size))
    key_perm = key

    print(
        f"Training GRF-crack latent NN: J={j_count} ({n_train} train / {n_val} val), "
        f"Nz={nz}, L={l_count}, Nbnd={nbnd}, out_dim={out_dim}, "
        f"M={m_hidden}"
        + (
            f" (hidden_multiplier={hidden_multiplier} * n_train={n_train})"
            if hidden_size <= 0
            else " (--hidden-size)"
        )
    )
    print(
        f"  epochs={epochs}, batch_size={batch_size}, lr_init={lr_base:.3e}, "
        f"lr_decay_rate={lr_decay_rate}, lr_decay_every={lr_decay_every}, "
        f"dataset={dataset_path.resolve()}"
    )
    print(f"Loss curves logged every {loss_mat_every} epochs; .mat saved at end only.")

    lr_prev_log = -1.0
    # Training wall time: epoch loop only (excludes load/init and all checkpoint saves).
    train_elapsed_s = 0.0
    t_train0 = time.perf_counter()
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

            if (not no_save) and (ep % checkpoint_every == 0):
                # Pause training clock around disk I/O.
                train_elapsed_s += time.perf_counter() - t_train0
                ckpt_path = out_path.with_name(f"{out_path.stem}_ep{ep}.npz")
                save_checkpoint(
                    ckpt_path,
                    params=params,
                    nz=nz,
                    m_hidden=m_hidden,
                    l_count=l_count,
                    nbnd=nbnd,
                    out_dim=out_dim,
                    hidden_multiplier=hidden_multiplier,
                    ep=ep,
                    batch_size=batch_size,
                    lr=float(learning_rate_decay(ep, lr_base, lr_decay_every, lr_decay_rate)),
                    train_loss_hist=train_loss_hist[:ep],
                    full_train_loss_hist=full_train_loss_hist[:ep],
                    full_val_loss_hist=full_val_loss_hist[:ep],
                    use_double_precision=use_double_precision,
                    vae_model_path=vae_path_str,
                    data_min=data_min,
                    data_max=data_max,
                    dataset_path=str(dataset_path.resolve()),
                    n_train=n_train,
                    n_val=n_val,
                    val_frac=val_frac,
                    loss_mat_epoch=np.asarray(epoch_hist, dtype=np.int32),
                    loss_mat_train_mse=np.asarray(train_mse_logged, dtype=dtype_np),
                    loss_mat_val_mse=np.asarray(val_mse_logged, dtype=dtype_np),
                    lr_decay_rate=lr_decay_rate,
                    lr_decay_every=lr_decay_every,
                    lr_init=lr_base,
                )
                print(f"Saved checkpoint {ckpt_path.resolve()}")
                t_train0 = time.perf_counter()
    except KeyboardInterrupt:
        print("Training interrupted by user.")
    finally:
        train_elapsed_s += time.perf_counter() - t_train0
        print(
            f"Total training time (epochs only, excl. load/init/save): "
            f"{train_elapsed_s:.3f} s ({train_elapsed_s / 60.0:.3f} min)"
        )

    if no_save:
        print("Skipped final network/loss save (--no-save).")
        return

    lr_final = float(learning_rate_decay(epochs, lr_base, lr_decay_every, lr_decay_rate))
    save_checkpoint(
        out_path,
        params=params,
        nz=nz,
        m_hidden=m_hidden,
        l_count=l_count,
        nbnd=nbnd,
        out_dim=out_dim,
        hidden_multiplier=hidden_multiplier,
        ep=epochs,
        batch_size=batch_size,
        lr=lr_final,
        lr_init=lr_base,
        train_loss_hist=train_loss_hist,
        full_train_loss_hist=full_train_loss_hist,
        full_val_loss_hist=full_val_loss_hist,
        use_double_precision=use_double_precision,
        vae_model_path=vae_path_str,
        data_min=data_min,
        data_max=data_max,
        dataset_path=str(dataset_path.resolve()),
        n_train=n_train,
        n_val=n_val,
        val_frac=val_frac,
        loss_mat_epoch=np.asarray(epoch_hist, dtype=np.int32),
        loss_mat_train_mse=np.asarray(train_mse_logged, dtype=dtype_np),
        loss_mat_val_mse=np.asarray(val_mse_logged, dtype=dtype_np),
        lr_decay_rate=lr_decay_rate,
        lr_decay_every=lr_decay_every,
    )
    if len(epoch_hist) > 0:
        persist_loss_history()
    print(f"Saved {out_path.resolve()}")


if __name__ == "__main__":
    main()
