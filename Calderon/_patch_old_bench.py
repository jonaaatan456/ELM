"""One-shot patcher: add --no-save + warmup timing to the exported old trainer."""
from pathlib import Path

path = Path(__file__).resolve().parent / "autoencoder" / "_bench_old_train_autoencoder_grf_cracks.py"
text = path.read_text(encoding="utf-8")
if "\x00" in text:
    raise SystemExit("old file still has null bytes")

old_args = """    parser.add_argument("--save-prefix", type=str, default="grf_crack_vae")
    parser.add_argument("--plot", action="store_true")
    args = parser.parse_args()

    dtype = jnp.float32
    dtype_np = np.float32

    print("Generating GRF+crack dataset...")"""

new_args = """    parser.add_argument("--save-prefix", type=str, default="grf_crack_vae")
    parser.add_argument("--plot", action="store_true")
    parser.add_argument(
        "--no-save",
        action="store_true",
        help="Bench mode: skip disk writes and full train/val loss snapshots.",
    )
    args = parser.parse_args()

    print("JAX backend:", jax.default_backend())
    print("JAX devices:", jax.devices())
    print("BENCH_VARIANT: old (nested JIT, sync every epoch, no TF32)")

    dtype = jnp.float32
    dtype_np = np.float32
    no_save = bool(args.no_save)
    if no_save:
        print("Saving disabled (--no-save).")

    print("Generating GRF+crack dataset...")"""

if old_args not in text:
    raise SystemExit("args block not found")
text = text.replace(old_args, new_args, 1)

old_savez = """        np.savez_compressed(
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
        print(f"Saved shared physical background: {fixed_bg_path_str}")"""

new_savez = """        if no_save:
            fixed_bg_path_str = str(bg_npz_path.resolve())
            print("Skipped shared background save (--no-save).")
        else:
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
            print(f"Saved shared physical background: {fixed_bg_path_str}")"""

if old_savez not in text:
    raise SystemExit("savez block not found")
text = text.replace(old_savez, new_savez, 1)

marker = "    last_completed_epoch = 0\n    train_start_time = time.perf_counter()"
idx = text.find(marker)
if idx < 0:
    raise SystemExit("loop marker not found")
end_main = text.rfind('\nif __name__ == "__main__":')
if end_main < 0:
    raise SystemExit("main guard not found")

new_loop = '''    last_completed_epoch = 0
    last_log_time = time.perf_counter()
    last_log_epoch = 0
    if no_save:
        print("--no-save: skipping disk writes and full train/val loss snapshots.")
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
    key_perm, subperm = jax.random.split(key_perm)
    perm = jax.random.permutation(subperm, n_train_eff)
    x_batches_warm = x_train[:n_train_eff][perm].reshape(
        (num_batches, batch_size, input_dim)
    )
    model_obj, key_perm, ep_loss_warm = train_epoch(
        model_obj, x_batches_warm, lr_warmup, beta_warmup, key_perm
    )
    float(ep_loss_warm.block_until_ready())
    print("Warmup complete.", flush=True)

    train_elapsed_s = 0.0
    t_train0 = time.perf_counter()
    print(f"Starting training loop: {epochs} epochs", flush=True)
    try:
        for ep in range(1, epochs + 1):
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
            key_perm, subperm = jax.random.split(key_perm)
            perm = jax.random.permutation(subperm, n_train_eff)
            x_train_perm = x_train[:n_train_eff][perm]
            x_batches = x_train_perm.reshape((num_batches, batch_size, input_dim))

            model_obj, key_perm, ep_loss = train_epoch(
                model_obj, x_batches, lr_cur, beta_kl_cur, key_perm
            )
            ep_loss = float(ep_loss.block_until_ready())
            last_completed_epoch = ep

            if no_save:
                if ep == 1 or ep == epochs or ep % max(1, checkpoint_every) == 0:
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
    except KeyboardInterrupt:
        print("Training interrupted by user.")
    finally:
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


'''

text = text[:idx] + new_loop + text[end_main:]
path.write_text(text, encoding="utf-8")
print("patched ok")
