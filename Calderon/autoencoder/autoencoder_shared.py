from pathlib import Path
import pickle

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np


def apply_hidden_activation(x, name: str = "relu"):
    """Hidden activation for conv/MLP blocks (output layer excluded)."""
    act = str(name).lower()
    if act == "relu":
        return jax.nn.relu(x)
    if act == "elu":
        return jax.nn.elu(x)
    if act == "sigmoid":
        return jax.nn.sigmoid(x)
    raise ValueError(f"Unknown hidden_activation: {name!r}. Use 'relu', 'elu', or 'sigmoid'.")


def hidden_activation_from_config(model_config: dict | None) -> str:
    if not isinstance(model_config, dict):
        return "relu"
    return str(model_config.get("hidden_activation", "relu"))


def hidden_activation_from_npz(net) -> str:
    """Read boundary-MLP hidden activation from a .npz checkpoint (default relu)."""
    if "hidden_activation" not in net.files:
        return "relu"
    return str(np.asarray(net["hidden_activation"]).item())


def mlp_forward(params, x, final_sigmoid=False, hidden_activation: str = "relu"):
    """Generic dense-network forward pass used by MLP encoder/decoder blocks."""
    h = x
    for i, lyr in enumerate(params):
        h = h @ lyr["w"] + lyr["b"]
        if i < len(params) - 1:
            h = apply_hidden_activation(h, hidden_activation)
        elif final_sigmoid:
            h = jax.nn.sigmoid(h)
    return h


def conv2d_same(x, params):
    """NHWC convolution with stride 1 and SAME padding."""
    y = jax.lax.conv_general_dilated(
        x,
        params["w"],
        window_strides=(1, 1),
        padding="SAME",
        dimension_numbers=("NHWC", "HWIO", "NHWC"),
    )
    return y + params["b"]


def conv2d_stride2_k4_p1(x, params):
    """Downsampling convolution (k=4, stride=2, padding=1) used by conv encoders."""
    y = jax.lax.conv_general_dilated(
        x,
        params["w"],
        window_strides=(2, 2),
        padding=((1, 1), (1, 1)),
        dimension_numbers=("NHWC", "HWIO", "NHWC"),
    )
    return y + params["b"]


def upsample2x(x):
    """Nearest-neighbor 2x upsampling implemented via repeats."""
    return jnp.repeat(jnp.repeat(x, 2, axis=1), 2, axis=2)


def resize_to(x, h, w):
    """Resize NHWC tensor to target spatial size using nearest-neighbor interpolation."""
    return jax.image.resize(x, (x.shape[0], h, w, x.shape[3]), method="nearest")


def _sorted_conv_keys(params, prefix):
    """Return keys like prefix1,prefix2,... sorted by numeric suffix."""
    keys = [k for k in params.keys() if k.startswith(prefix)]
    keys.sort(key=lambda k: int(k[len(prefix) :]))
    return keys


def encode_mlp(params, x):
    """Encode flat inputs with MLP AE/VAE encoder params.

    - AE path: uses `enc`
    - VAE path: uses `enc_shared` + `enc_mu` (returns mean latent)
    """
    if "enc_shared" in params:
        h = mlp_forward(params["enc_shared"], x, final_sigmoid=False)
        return mlp_forward(params["enc_mu"], h, final_sigmoid=False)
    return mlp_forward(params["enc"], x, final_sigmoid=False)


def encode_conv(params, x_flat, p, model_config=None):
    """Encode flat inputs with conv AE/VAE encoder params.

    Applies all `enc_conv*` blocks dynamically, then projects to latent via
    `enc_fc` (AE) or `enc_mu` (VAE mean).
    """
    act = hidden_activation_from_config(model_config)
    bsz = x_flat.shape[0]
    x = x_flat.reshape((bsz, p, p, 1))
    h = x
    for k in _sorted_conv_keys(params, "enc_conv"):
        h = apply_hidden_activation(conv2d_stride2_k4_p1(h, params[k]), act)
    h_flat = h.reshape((bsz, -1))
    if "enc_head" in params:
        h_flat = mlp_forward(params["enc_head"], h_flat, final_sigmoid=False, hidden_activation=act)
    if "enc_mu" in params:
        return h_flat @ params["enc_mu"]["w"] + params["enc_mu"]["b"]
    return h_flat @ params["enc_fc"]["w"] + params["enc_fc"]["b"]


def decode_mlp(params, z):
    """Decode latent vectors with the MLP decoder (`dec`) to image logits/probs."""
    return mlp_forward(params["dec"], z, final_sigmoid=True)


def decode_conv(params, z, p, model_config=None):
    """Decode latent vectors with conv decoder params.

    Supports:
    - Newer resize-based decoder (`dec_conv*` + `dec_out`), optionally guided by
      `model_config["decoder_resize_targets"]`.
    - Older two-upsample decoder fallback for backward compatibility.
    """
    bsz = z.shape[0]
    flat_dim = int(params["dec_fc"]["b"].shape[0])
    act = hidden_activation_from_config(model_config)
    z_in = z
    if "dec_head" in params:
        z_in = mlp_forward(params["dec_head"], z_in, final_sigmoid=False, hidden_activation=act)
    d = apply_hidden_activation(z_in @ params["dec_fc"]["w"] + params["dec_fc"]["b"], act)

    resize_targets = None
    decoder_base_hw = None
    decoder_base_channels = None
    use_output_sigmoid = True
    if model_config is not None:
        resize_targets = model_config.get("decoder_resize_targets", None)
        if resize_targets is not None:
            resize_targets = list(resize_targets)
        decoder_base_hw = model_config.get("decoder_base_hw", None)
        decoder_base_channels = model_config.get("decoder_base_channels", None)
        use_output_sigmoid = str(model_config.get("decoder_output_activation", "sigmoid")) != "linear"

    # Newer architecture path uses explicit resize targets.
    if ("dec_conv3" in params) and ("dec_out" in params):
        if decoder_base_hw is None:
            decoder_base_hw = int(round(np.sqrt(float(flat_dim) / 256.0)))
        decoder_base_hw = int(decoder_base_hw)
        if decoder_base_channels is None:
            denom = max(1, decoder_base_hw * decoder_base_hw)
            decoder_base_channels = flat_dim // denom
        decoder_base_channels = int(decoder_base_channels)
        d = d.reshape((bsz, decoder_base_hw, decoder_base_hw, decoder_base_channels))
        if resize_targets is None:
            resize_targets = [
                int(decoder_base_hw * 2),
                int(decoder_base_hw * 4),
                int(decoder_base_hw * 8),
                int(p),
            ]
        dec_conv_keys = _sorted_conv_keys(params, "dec_conv")
        for i, k in enumerate(dec_conv_keys):
            if i < len(resize_targets):
                d = resize_to(d, int(resize_targets[i]), int(resize_targets[i]))
            d = apply_hidden_activation(conv2d_same(d, params[k]), act)
        d = resize_to(d, int(resize_targets[-1]), int(resize_targets[-1]))
        d = conv2d_same(d, params["dec_out"])
        if use_output_sigmoid:
            d = jax.nn.sigmoid(d)
        return d.reshape((bsz, p * p))

    # Backward-compatible older path.
    h2 = p // 4
    c2_old = flat_dim // (h2 * h2)
    d = d.reshape((bsz, h2, h2, c2_old))
    d = upsample2x(d)
    d = apply_hidden_activation(conv2d_same(d, params["dec_conv1"]), act)
    d = upsample2x(d)
    d = conv2d_same(d, params["dec_conv2"])
    if use_output_sigmoid:
        d = jax.nn.sigmoid(d)
    return d.reshape((bsz, p * p))


def decode_by_model_type(params, model_type, z, p, model_config=None):
    """Dispatch decode to MLP or conv path based on checkpoint `model_type`."""
    if model_type in ("conv", "conv_ae", "conv_vae"):
        return decode_conv(params, z, p, model_config=model_config)
    if model_type in ("mlp", "mlp_ae", "mlp_vae"):
        return decode_mlp(params, z)
    raise ValueError(f"Unsupported model_type in checkpoint: {model_type}")


def encode_by_model_type(params, model_type, x_flat, p, model_config=None):
    """Dispatch encode to MLP or conv path based on checkpoint `model_type`."""
    if model_type in ("conv", "conv_ae", "conv_vae"):
        return encode_conv(params, x_flat, p, model_config=model_config)
    if model_type in ("mlp", "mlp_ae", "mlp_vae"):
        return encode_mlp(params, x_flat)
    raise ValueError(f"Unsupported model_type in checkpoint: {model_type}")


def load_checkpoint(model_path, dataset_path=None):
    """Load model checkpoint from `.eqx` (preferred) or legacy `.npz`.

    Returns a dictionary with:
    - `model_obj`: `DiskAEModel` wrapper for uniform encode/decode/forward calls
    - raw `params`, `model_type`, `latent_dim`, `p`
    - optional loaded dataset (`data`) when `dataset_path` is provided
    """
    model_path = Path(model_path)
    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")
    if model_path.suffix.lower() == ".eqx":
        loaded = load_eqx_checkpoint(model_path)
        model = None
        model_type = loaded["model_type"]
        latent_dim = int(loaded["latent_dim"])
        params = loaded["params"]
        model_config = loaded["model_config"]
        p = int(loaded["p"])
        model_obj = loaded["model"]
    else:
        model = np.load(model_path, allow_pickle=True)
        model_type = str(model["model_type"])
        latent_dim = int(model["latent_dim"])
        params = jax.tree_util.tree_map(jnp.asarray, model["params"][0])
        model_config = {}
        if "model_config" in model:
            model_config = dict(model["model_config"][0])
        p = None
        if "p" in model:
            p = int(model["p"])
        model_obj = DiskAEModel(
            params=params,
            model_type=model_type,
            latent_dim=latent_dim,
            p=int(p) if p is not None else 0,
            model_config=model_config,
        )

    data = None
    if dataset_path is not None:
        dataset_path = Path(dataset_path)
        if not dataset_path.exists():
            raise FileNotFoundError(f"Dataset file not found: {dataset_path}")
        data = np.load(dataset_path, allow_pickle=True)
        p = int(data["p"])
        if model_obj is not None and int(model_obj.p) != p:
            model_obj = eqx.tree_at(lambda m: m.p, model_obj, p)

    return {
        "model": model,
        "data": data,
        "params": params,
        "model_obj": model_obj,
        "model_type": model_type,
        "latent_dim": latent_dim,
        "p": p,
        "model_config": model_config,
    }


class DiskAECheckpoint(eqx.Module):
    """Equinox serialization container.

    Keeping the full `DiskAEModel` inside allows robust architecture-aware
    checkpointing without requiring each script to duplicate model logic.
    """
    model: "DiskAEModel"


class DiskAEModel(eqx.Module):
    """Unified runtime model wrapper used by training/inference scripts.

    This class does not define layers as separate Eqx modules yet; instead it
    wraps the learned param tree and centralizes architecture-specific behavior.
    """
    params: dict
    model_type: str = eqx.field(static=True)
    latent_dim: int = eqx.field(static=True)
    p: int = eqx.field(static=True)
    model_config: dict = eqx.field(static=True)

    def encode(self, x_flat):
        """Encode a batch of flattened images into latent coordinates."""
        return encode_by_model_type(
            self.params, self.model_type, x_flat, self.p, model_config=self.model_config
        )

    def decode(self, z):
        """Decode latent vectors back to flattened images."""
        return decode_by_model_type(
            self.params, self.model_type, z, self.p, model_config=self.model_config
        )

    def forward(self, x_flat, key):
        """Full forward pass used during training.

        Returns `(x_hat, z, mu, logvar)` for both AE and VAE:
        - AE: `mu`/`logvar` are `None`
        - VAE: computes reparameterized sample `z` from `mu`,`logvar`
        """
        if self.model_type in ("conv_vae", "mlp_vae"):
            z = self.encode(x_flat)
            if "enc_logvar" in self.params:
                if self.model_type == "conv_vae":
                    act = hidden_activation_from_config(self.model_config)
                    bsz = x_flat.shape[0]
                    x = x_flat.reshape((bsz, self.p, self.p, 1))
                    h = x
                    for k in _sorted_conv_keys(self.params, "enc_conv"):
                        h = apply_hidden_activation(
                            conv2d_stride2_k4_p1(h, self.params[k]), act
                        )
                    h_flat = h.reshape((bsz, -1))
                    if "enc_head" in self.params:
                        h_flat = mlp_forward(
                            self.params["enc_head"],
                            h_flat,
                            final_sigmoid=False,
                            hidden_activation=act,
                        )
                    mu = h_flat @ self.params["enc_mu"]["w"] + self.params["enc_mu"]["b"]
                    logvar = (
                        h_flat @ self.params["enc_logvar"]["w"] + self.params["enc_logvar"]["b"]
                    )
                else:
                    h = mlp_forward(self.params["enc_shared"], x_flat, final_sigmoid=False)
                    mu = mlp_forward(self.params["enc_mu"], h, final_sigmoid=False)
                    logvar = mlp_forward(self.params["enc_logvar"], h, final_sigmoid=False)
                eps = jax.random.normal(key, mu.shape)
                z = mu + jnp.exp(0.5 * logvar) * eps
                x_hat = self.decode(z)
                return x_hat, z, mu, logvar
            x_hat = self.decode(z)
            return x_hat, z, None, None
        z = self.encode(x_flat)
        x_hat = self.decode(z)
        return x_hat, z, None, None


def _dtype_skeleton(tree):
    """Build a dtype-only PyTree skeleton for reconstructing Eqx templates."""
    return jax.tree_util.tree_map(lambda x: np.asarray(x).dtype.str, tree)


def _shape_dtype_skeleton(tree):
    """Per-leaf (shape_tuple, dtype_str) for robust Equinox deserialisation."""
    return jax.tree_util.tree_map(
        lambda x: (tuple(int(i) for i in x.shape), str(np.asarray(x).dtype)),
        tree,
    )


def _is_shape_dtype_leaf(x) -> bool:
    return (
        isinstance(x, tuple)
        and len(x) == 2
        and isinstance(x[0], tuple)
        and all(isinstance(i, int) for i in x[0])
        and isinstance(x[1], str)
    )


def _shape_dtype_template(skel):
    """Zeros with correct shape/dtype for each leaf (matches serialised checkpoints)."""

    def leaf(x):
        shape, dstr = x
        return jnp.zeros(shape, dtype=jnp.dtype(dstr))

    return jax.tree_util.tree_map(leaf, skel, is_leaf=_is_shape_dtype_leaf)


def _dtype_template(skel):
    """Create a dummy array PyTree from dtype skeleton for deserialization."""
    return jax.tree_util.tree_map(lambda d: jnp.asarray(0.0, dtype=np.dtype(d)), skel)


def _params_template_from_meta(meta: dict) -> dict:
    """Rebuild a param PyTree with correct shapes when old checkpoints lack shape skeleton."""
    model_type = str(meta.get("model_type", ""))
    p = int(meta["p"])
    latent_dim = int(meta["latent_dim"])
    mc = dict(meta.get("model_config", {}))
    key0 = jax.random.PRNGKey(0)

    # Local imports avoid import cycles at module load time.
    if model_type == "conv_vae":
        from train_autoencoder import init_conv_vae

        return init_conv_vae(
            p,
            latent_dim,
            key0,
            channel_mult=float(mc.get("channel_mult", 1.0)),
            depth_levels=int(mc.get("conv_vae_depth", 4)),
        )
    if model_type in ("conv_ae", "conv"):
        from train_autoencoder import init_conv_autoencoder

        return init_conv_autoencoder(p, latent_dim, key0)
    if model_type == "mlp_vae":
        from train_autoencoder import init_mlp_vae

        return init_mlp_vae(p * p, latent_dim, key0)
    if model_type in ("mlp_ae", "mlp"):
        from train_autoencoder import init_autoencoder

        return init_autoencoder(p * p, latent_dim, key0)

    raise ValueError(
        f"Cannot infer param template for model_type={model_type!r} without "
        "`params_shape_dtype_skeleton` in checkpoint meta. Re-save the model with "
        "an updated autoencoder_shared.save_eqx_checkpoint, or add shape metadata."
    )


def save_eqx_checkpoint(path, params, model_type, latent_dim, p, model_config):
    """Save Equinox checkpoint and sidecar metadata.

    Writes:
    - `<path>`: serialized Eqx leaves
    - `<path>.meta.pkl`: static metadata + dtype skeleton required for restore
    """
    path = Path(path)
    model = DiskAEModel(
        params=jax.tree_util.tree_map(jnp.asarray, params),
        model_type=str(model_type),
        latent_dim=int(latent_dim),
        p=int(p),
        model_config=dict(model_config),
    )
    bundle = DiskAECheckpoint(model=model)
    eqx.tree_serialise_leaves(path, bundle)
    meta = {
        "model_type": str(model_type),
        "latent_dim": int(latent_dim),
        "p": int(p),
        "model_config": dict(model_config),
        "params_dtype_skeleton": _dtype_skeleton(params),
        "params_shape_dtype_skeleton": _shape_dtype_skeleton(params),
    }
    with open(path.with_suffix(path.suffix + ".meta.pkl"), "wb") as f:
        pickle.dump(meta, f)


def load_eqx_checkpoint(path):
    """Load Equinox checkpoint plus sidecar metadata into runtime structures."""
    path = Path(path)
    meta_path = path.with_suffix(path.suffix + ".meta.pkl")
    if not meta_path.exists():
        raise FileNotFoundError(
            f"Missing Equinox metadata sidecar: {meta_path} (required for loading)."
        )
    with open(meta_path, "rb") as f:
        meta = pickle.load(f)

    if "params_shape_dtype_skeleton" in meta:
        template_params = _shape_dtype_template(meta["params_shape_dtype_skeleton"])
    else:
        try:
            template_params = _params_template_from_meta(meta)
        except ValueError:
            template_params = _dtype_template(meta["params_dtype_skeleton"])

    template = DiskAECheckpoint(
        model=DiskAEModel(
            params=template_params,
            model_type=str(meta["model_type"]),
            latent_dim=int(meta["latent_dim"]),
            p=int(meta["p"]),
            model_config=dict(meta.get("model_config", {})),
        )
    )
    bundle = eqx.tree_deserialise_leaves(path, template)
    return {
        "model": bundle.model,
        "params": bundle.model.params,
        "model_type": bundle.model.model_type,
        "latent_dim": int(bundle.model.latent_dim),
        "p": int(bundle.model.p),
        "model_config": dict(bundle.model.model_config),
    }
