from pathlib import Path
import argparse

import jax
import jax.numpy as jnp
import numpy as np


def predict_boundary_u(a, b, c, w_cells, v_cell):
    """ELM boundary prediction for all Neumann data: shape (L, Nbnd)."""
    z = b @ a + c  # (M,)
    phi = jnp.maximum(z, 0.0)  # (M,)
    return jnp.einsum("lmn,m->ln", w_cells, phi) + v_cell


def loss_L(a, b, c, w_cells, v_cell, m_boundary, u_obs):
    """
    Discrete version of:
      L(a) = sum_l 1/2 * int_{dOmega} (u_hat_l(a) - u_l^*)^2 ds

    Using boundary FE basis:
      L(a) = 1/2 * sum_l (d_l^T M_boundary d_l),
      d_l = u_hat_l(a) - u_obs_l.
    """
    u_hat = predict_boundary_u(a, b, c, w_cells, v_cell)  # (L, Nbnd)
    diff = u_hat - u_obs  # (L, Nbnd)
    mdiff_t = m_boundary @ diff.T  # (Nbnd, L)
    return 0.5 * jnp.sum(diff.T * mdiff_t)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--use-double-precision", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-iter", type=int, default=10000)
    parser.add_argument("--eta", type=float, default=1.0)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--use-lbfgs", action="store_true")
    args = parser.parse_args()

    use_double_precision = bool(args.use_double_precision)
    jax.config.update("jax_enable_x64", use_double_precision)
    dtype = jnp.float64 if use_double_precision else jnp.float32
    dtype_np = np.float64 if use_double_precision else np.float32
    print(f"Double precision: {'ON (float64)' if use_double_precision else 'OFF (float32)'}")

    matrices_path = Path("Matrices_jax.npz")
    network_path = Path("Network_boundary_jax.npz")
    precomp_path = Path("PreComputed_jax.npz")
    for p in [matrices_path, network_path, precomp_path]:
        if not p.exists():
            raise FileNotFoundError(f"Missing required file: {p}")

    mat = np.load(matrices_path, allow_pickle=False)
    net = np.load(network_path, allow_pickle=False)
    pre = np.load(precomp_path, allow_pickle=False)

    na = int(mat["na"])
    b = jnp.asarray(net["b"], dtype=dtype)  # (M, Na)
    c = jnp.asarray(net["c"], dtype=dtype)  # (M,)
    w_cells = jnp.asarray(net["W_cells"], dtype=dtype)  # (L, M, Nbnd)
    v_cell = jnp.asarray(net["v_cell"], dtype=dtype)  # (L, Nbnd)
    m_boundary = jnp.asarray(pre["M_boundary"], dtype=dtype)  # (Nbnd, Nbnd)
    b_obs = jnp.asarray(pre["B_obs"], dtype=dtype)  # (Nbnd, L)
    u_obs = jnp.asarray(pre["U_true_boundary"], dtype=dtype)  # (L, Nbnd)
    a_true = jnp.asarray(pre["a_true"], dtype=dtype)  # (Na,)

    key = jax.random.PRNGKey(args.seed)
    a0 = jax.random.uniform(key, (na,), minval=-1.0, maxval=1.0, dtype=dtype)
    print(a_true)
    print(a0)

    scalar_loss = lambda a: loss_L(a, b, c, w_cells, v_cell, m_boundary, u_obs)
    loss_fn = jax.jit(scalar_loss)
    grad_fn = jax.jit(jax.grad(scalar_loss))

    loss0 = loss_fn(a0)
    grad0 = grad_fn(a0)

    print("a0 shape:", tuple(a0.shape))
    print("loss(a0) =", float(loss0))
    print("grad shape:", tuple(grad0.shape))
    print("||grad||_2 =", float(jnp.linalg.norm(grad0)))

    # Gradient descent with projection to admissible box [-1, 1]^Na.
    n_iter = int(args.n_iter)
    eta = dtype_np(args.eta)
    log_every = max(1, int(args.log_every))

    a_curr = a0
    loss_hist = np.zeros((n_iter + 1,), dtype=dtype_np)
    grad_norm_hist = np.zeros((n_iter + 1,), dtype=dtype_np)
    err_hist = np.zeros((n_iter + 1,), dtype=dtype_np)
    a_hist = np.zeros((n_iter + 1, na), dtype=dtype_np)

    loss_hist[0] = np.asarray(loss0, dtype=dtype_np)
    grad_norm_hist[0] = np.asarray(jnp.linalg.norm(grad0), dtype=dtype_np)
    err_hist[0] = np.asarray(jnp.linalg.norm(a_curr - a_true), dtype=dtype_np)
    a_hist[0] = np.asarray(a_curr, dtype=dtype_np)

    use_lbfgs = bool(args.use_lbfgs)
    use_lbfgs = False
    if use_lbfgs:
        try:
            from jaxopt import LBFGS
        except ImportError as exc:
            raise ImportError(
                "LBFGS requested but jaxopt is not available. Install jaxopt or run without --use-lbfgs."
            ) from exc
        print(f"Starting LBFGS: maxiter={n_iter}")
        solver = LBFGS(fun=scalar_loss, stepsize=1.0 ,value_and_grad=False, maxiter=n_iter)
        state = solver.init_state(a_curr)
        for k in range(1, n_iter + 1):
            a_curr, state = solver.update(a_curr, state)
            # Keep parameters in admissible set as in the GD branch.
            a_curr = jnp.clip(a_curr, -1.0, 1.0)

            loss_k = loss_fn(a_curr)
            g = grad_fn(a_curr)
            grad_norm_k = jnp.linalg.norm(g)

            loss_hist[k] = np.asarray(loss_k, dtype=dtype_np)
            grad_norm_hist[k] = np.asarray(grad_norm_k, dtype=dtype_np)
            err_hist[k] = np.asarray(jnp.linalg.norm(a_curr - a_true), dtype=dtype_np)
            a_hist[k] = np.asarray(a_curr, dtype=dtype_np)

            if k % log_every == 0 or k == 1 or k == n_iter:
                print(
                    f"iter {k:5d}/{n_iter} | loss={float(loss_k):.6e} | "
                    f"||grad||={float(grad_norm_k):.6e} | "
                    f"||a-a_true||={float(err_hist[k]):.6e}"
                )
    else:
        print(f"Starting projected GD: n_iter={n_iter}, eta={float(eta)}")
        for k in range(1, n_iter + 1):
            g = grad_fn(a_curr)
            a_next = a_curr - eta * g
            a_curr = jnp.clip(a_next, -1.0, 1.0)

            loss_k = loss_fn(a_curr)
            grad_norm_k = jnp.linalg.norm(g)

            loss_hist[k] = np.asarray(loss_k, dtype=dtype_np)
            grad_norm_hist[k] = np.asarray(grad_norm_k, dtype=dtype_np)
            err_hist[k] = np.asarray(jnp.linalg.norm(a_curr - a_true), dtype=dtype_np)
            a_hist[k] = np.asarray(a_curr, dtype=dtype_np)

            if k % log_every == 0 or k == 1 or k == n_iter:
                print(
                    f"iter {k:5d}/{n_iter} | loss={float(loss_k):.6e} | "
                    f"||grad||={float(grad_norm_k):.6e} | "
                    f"||a-a_true||={float(err_hist[k]):.6e}"
                )

    out_path = Path("LossGrad_autodiff_jax.npz")
    np.savez_compressed(
        out_path,
        a0=np.asarray(a0, dtype=dtype_np),
        loss0=np.asarray(loss0, dtype=dtype_np),
        grad0=np.asarray(grad0, dtype=dtype_np),
        a_final=np.asarray(a_curr, dtype=dtype_np),
        loss_final=np.asarray(loss_hist[-1], dtype=dtype_np),
        n_iter=np.asarray(n_iter),
        eta=np.asarray(eta, dtype=dtype_np),
        a_true=np.asarray(a_true, dtype=dtype_np),
        a_hist=a_hist,
        loss_hist=loss_hist,
        grad_norm_hist=grad_norm_hist,
        err_hist=err_hist,
        use_double_precision=np.asarray(use_double_precision),
        use_lbfgs=np.asarray(use_lbfgs),
    )
    print(f"Saved {out_path.resolve()}")


if __name__ == "__main__":
    main()
