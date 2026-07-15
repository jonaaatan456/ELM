from __future__ import annotations
import time
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import optax

from computeNetworksolution_jax import computeNetworksolution

Array = jax.Array

def _row_normalize(x: Array, eps: float = 1e-12) -> Array:
    denom = jnp.linalg.norm(x, ord=2, axis=1, keepdims=True)
    return x / jnp.maximum(denom, eps)

def _init_inner_params(
    Nt: int,
    N_layers: int,
    t_train: Array,
    neg: bool,
    *,
    key: Array,
    dtype: jnp.dtype,
) -> tuple[Array, Array]:
    """
    Initialize inner parameters exactly like current ELM code:
      - b: normalized random rows
      - c: offsets from random pc using c_i = - <b_i, pc_i>
    """
    t_train = jnp.asarray(t_train, dtype=dtype)
    k_b, k_pc = jax.random.split(key, 2)

    b = jax.random.normal(k_b, shape=(int(N_layers), int(Nt)), dtype=t_train.dtype)
    b = _row_normalize(b)

    if bool(neg):
        pc = 2.0 * jax.random.uniform(k_pc, shape=(int(N_layers), int(Nt)), dtype=t_train.dtype) - 1.0
    else:
        pc = jax.random.uniform(k_pc, shape=(int(N_layers), int(Nt)), dtype=t_train.dtype)

    c = -jnp.sum(b * pc, axis=1)  # (N_layers,)
    return b, c

def _init_all_params(
    Nt: int,
    N_layers: int,
    N_out: int,
    t_train: Array,
    neg: bool,
    *,
    key: Array,
    dtype: jnp.dtype,
) -> tuple[Array, Array, Array, Array]:
    k_inner, k_w = jax.random.split(key, 2)
    b, c = _init_inner_params(Nt, N_layers, t_train, neg, key=k_inner, dtype=dtype)

    # Small random init for outer weights; zero bias.
    W = 1e-2 * jax.random.normal(k_w, shape=(int(N_layers), int(N_out)), dtype=dtype)
    v = jnp.zeros((int(N_out),), dtype=dtype)
    return b, c, W, v


class RFNetwork(eqx.Module):
    """
    Same architecture as random-feature case:
      ReLU(t @ b^T + c) @ W + v
    """

    b: Array  # (L, Nt)
    c: Array  # (L,)
    W: Array  # (L, N_out)
    v: Array  # (N_out,)

    def __call__(self, t: Array) -> Array:
        return computeNetworksolution(self.b, self.c, self.W, self.v, t)

def _l2_sq_params(model: RFNetwork) -> Array:
    leaves = jax.tree_util.tree_leaves(eqx.filter(model, eqx.is_inexact_array))
    return sum(jnp.sum(x * x) for x in leaves)

def _loss_fn(model: RFNetwork, t_train: Array, U_targets: Array, weight_decay: float) -> Array:
    pred = model(t_train)  # (N_train,N_out)
    mse = jnp.mean((pred - U_targets) ** 2)
    if weight_decay > 0.0:
        reg = _l2_sq_params(model)
        mse = mse + weight_decay * reg
    return mse

def trainNet_gd(
    Nt: int,
    N_train: int,
    t_train: Array,
    U_train: Array,
    neg: bool,
    *,
    seed: int = 0,
    n_steps: int = 2000,
    batch_size: int | None = None,
    shuffle_each_epoch: bool = True,
    lr: float = 1e-3,
    beta1: float = 0.9,
    beta2: float = 0.999,
    eps: float = 1e-8,
    weight_decay: float = 1.0,
    use_double_precision: bool = False,
    return_history: bool = False,
    history_stride: int = 10000,
    verbose: bool = True,
    enable_timing: bool = False,
) -> tuple[Array, Array, Array, Array] | tuple[Array, Array, Array, Array, dict[str, Any]]:
    """
    Train all network parameters (inner + outer) with Adam.

    This is an alternative to `trainNet`:
      - `trainNet`: random inner params + closed-form solve for outer weights
      - `trainNet_gd`: random inner params + gradient-based optimization of ALL params

    Inputs follow existing conventions:
      - t_train: (N_train, Nt)
      - U_train: (N_out, N_train)  (from FEM pipeline)

    Returns:
      - W, v, b, c
      - optionally history dict with sampled losses

    Batching:
      - batch_size=None (default): full-batch gradient descent (previous behavior)
      - batch_size < N_train: mini-batch updates
      - shuffle_each_epoch=True: reshuffle sample order every epoch
    """

    if bool(use_double_precision):
        jax.config.update("jax_enable_x64", True)
        dtype = jnp.float64
    else:
        dtype = jnp.float32

    t_train = jnp.asarray(t_train, dtype=dtype)
    U_targets = jnp.asarray(U_train, dtype=dtype).T  # (N_train, N_out)

    N_layers = 4 * int(N_train)
    N_out = int(U_targets.shape[1])
    key = jax.random.PRNGKey(int(seed))
    # Scale regularization by 1/m where m is number of features.
    weight_decay_eff = float(weight_decay) / float(max(N_layers, 1))

    b, c, W, vb = _init_all_params(
        Nt=int(Nt),
        N_layers=N_layers,
        N_out=N_out,
        t_train=t_train,
        neg=bool(neg),
        key=key,
        dtype=dtype,
    )
    model = RFNetwork(b=b, c=c, W=W, v=vb)

    decay_step = max(int(n_steps) // 2, 1)
    lr_schedule = optax.piecewise_constant_schedule(
        init_value=float(lr),
        boundaries_and_scales={decay_step: 0.25},
    )
    optimizer = optax.adam(learning_rate=lr_schedule, b1=float(beta1), b2=float(beta2), eps=float(eps))
    opt_state = optimizer.init(eqx.filter(model, eqx.is_inexact_array))

    @eqx.filter_jit
    def one_step(
        model: RFNetwork,
        opt_state: optax.OptState,
        t_batch: Array,
        u_batch: Array,
    ) -> tuple[RFNetwork, optax.OptState, Array]:
        loss, grads = eqx.filter_value_and_grad(_loss_fn)(model, t_batch, u_batch, weight_decay_eff)
        updates, opt_state = optimizer.update(grads, opt_state, eqx.filter(model, eqx.is_inexact_array))
        model = eqx.apply_updates(model, updates)
        return model, opt_state, loss

    n_samples = int(t_train.shape[0])
    if batch_size is None or int(batch_size) <= 0 or int(batch_size) >= n_samples:
        use_minibatch = False
        bs = n_samples
    else:
        use_minibatch = True
        bs = int(batch_size)
    steps_per_epoch = (n_samples + bs - 1) // bs

    key_data = jax.random.PRNGKey(int(seed) + 1234567)
    perm = jnp.arange(n_samples)

    loss_hist: list[float] = []
    chunk_t0 = time.perf_counter() if enable_timing else None
    for k in range(int(n_steps)):
        if use_minibatch:
            pos = k % steps_per_epoch
            if pos == 0:
                if bool(shuffle_each_epoch):
                    key_data, subkey = jax.random.split(key_data)
                    perm = jax.random.permutation(subkey, n_samples)
                else:
                    perm = jnp.arange(n_samples)

            start = pos * bs
            end = min(start + bs, n_samples)
            idx = perm[start:end]
            t_batch = t_train[idx]
            u_batch = U_targets[idx]
        else:
            t_batch = t_train
            u_batch = U_targets

        model, opt_state, loss = one_step(model, opt_state, t_batch, u_batch)
        if return_history and (k % int(history_stride) == 0 or k == int(n_steps) - 1):
            loss_hist.append(float(loss))
        if verbose and (k % int(history_stride) == 0 or k == int(n_steps) - 1):
            print(f"[trainNet_gd] step={k+1}/{n_steps} loss={float(loss):.6e}")
        if enable_timing and (((k + 1) % int(history_stride) == 0) or (k == int(n_steps) - 1)):
            # float(loss) synchronizes device work for accurate timing
            _ = float(loss)
            chunk_t1 = time.perf_counter()
            if ((k + 1) % int(history_stride) == 0):
                chunk_steps = int(history_stride)
            else:
                chunk_steps = (k + 1) % int(history_stride)
            start_step = k + 1 - chunk_steps + 1
            print(f"[trainNet_gd] steps {start_step}-{k+1} took {chunk_t1 - chunk_t0:.3f}s")
            chunk_t0 = time.perf_counter()

    W = model.W
    vb = model.v
    b = model.b
    c = model.c

    if return_history:
        hist = {"loss": jnp.asarray(loss_hist), "history_stride": int(history_stride), "n_steps": int(n_steps)}
        return W, vb, b, c, hist
    return W, vb, b, c

