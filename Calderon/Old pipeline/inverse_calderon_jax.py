import math
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

try:
    import matplotlib.pyplot as plt
    from matplotlib.tri import Triangulation
except ImportError:  # pragma: no cover
    plt = None
    Triangulation = None


@jax.jit
def grad_step(a_iter, eta, b, c, w_cells, v_cell, m_boundary, b_obs):
    """
    One GD step with the hand-derived gradient used in MATLAB:
      z = b*a + c, d = 1_{z>=0}
      grad_hidden = sum_l W_l (M_boundary u_l - b_obs_l)
      grad_a = b^T (d .* grad_hidden)
    """
    z = b @ a_iter + c  # (M,)
    d = (z >= 0.0).astype(b.dtype)  # (M,)
    phi = jnp.maximum(z, 0.0)  # (M,)

    # u_pred[l, n] = phi^T W_l[:, n] + v_l[n]
    u_pred = jnp.einsum("lmn,m->ln", w_cells, phi) + v_cell  # (L, Nbnd)

    # residual on boundary load form:
    # r[:,l] = M_boundary @ u_pred[l,:] - B_obs[:,l]
    r = m_boundary @ u_pred.T - b_obs  # (Nbnd, L)

    # hidden gradient accumulation over l:
    # grad_hidden[m] = sum_l sum_n W_l[m,n] * r[n,l]
    grad_hidden_lm = jnp.einsum("lmn,nl->lm", w_cells, r)  # (L, M)
    grad_hidden = jnp.sum(grad_hidden_lm, axis=0)  # (M,)

    grad_a = b.T @ (d * grad_hidden)  # (Na,)
    a_new = a_iter - eta * grad_a
    return a_new, grad_a


def sigma_sum_nodes(nodes: np.ndarray, a_vec: np.ndarray):
    """Piecewise-constant conductivity on sqrt(Na)xsqrt(Na) blocks + sigma0=1.5."""
    na = a_vec.shape[0]
    n_sub = int(math.sqrt(na))
    x = nodes[:, 0]
    y = nodes[:, 1]
    h = 2.0 / n_sub
    col = np.floor((x + 1.0) / h).astype(np.int32)
    row = np.floor((y + 1.0) / h).astype(np.int32)
    col = np.clip(col, 0, n_sub - 1)
    row = np.clip(row, 0, n_sub - 1)
    idx = row * n_sub + col
    vals = np.full(nodes.shape[0], 1.5, dtype=np.float32)
    vals += a_vec[idx]
    return vals


def init_plot(nodes, elements, a_true, a_start, na, norms):
    if plt is None or Triangulation is None:
        raise RuntimeError("Plotting requested but matplotlib is not installed.")
    fig = plt.figure(figsize=(15, 7))
    tri = Triangulation(nodes[:, 0], nodes[:, 1], triangles=elements)

    fig.clf()
    ax1 = fig.add_subplot(2, 2, 1, projection="3d")
    ax1.scatter(a_true[0], a_true[1], a_true[2], c="r", marker="x")
    ax1.scatter(a_start[0], a_start[1], a_start[2], c="b", marker="x")
    ax1.set_xlim(-1, 1)
    ax1.set_ylim(-1, 1)
    ax1.set_zlim(-1, 1.5)
    ax1.set_xlabel("a1")
    ax1.set_ylabel("a2")
    ax1.set_zlabel("a3")
    ax1.set_title(f"a in [-1,1]^{na}")

    ax4 = fig.add_subplot(2, 2, 4, projection="3d")
    vals_true = sigma_sum_nodes(nodes, a_true)
    p4 = ax4.plot_trisurf(
        tri, vals_true, cmap="viridis", linewidth=0.0, antialiased=False
    )
    clim = p4.get_clim()
    ax4.set_xlim(-1, 1)
    ax4.set_ylim(-1, 1)
    ax4.set_zlim(0, 3.1)
    ax4.set_xlabel("x1")
    ax4.set_ylabel("x2")
    ax4.set_title("sigma(x, a_dagger)")

    ax2 = fig.add_subplot(2, 2, 2, projection="3d")
    vals_start = sigma_sum_nodes(nodes, a_start)
    p2 = ax2.plot_trisurf(
        tri, vals_start, cmap="viridis", linewidth=0.0, antialiased=False
    )
    p2.set_clim(clim)
    ax2.set_xlim(-1, 1)
    ax2.set_ylim(-1, 1)
    ax2.set_zlim(0, 3.1)
    ax2.set_xlabel("x1")
    ax2.set_ylabel("x2")
    ax2.set_title("sigma(x, a^(0))")

    ax3 = fig.add_subplot(2, 2, 3)
    ax3.plot([0], [norms[0]], "k-")
    ax3.set_xlabel("Iteration")
    ax3.set_ylabel("||a_dagger - a^(i)||")
    ax3.set_title("Error")
    ax3.set_xlim(0, 2)
    ax3.set_ylim(min(norms[0] / 10.0, 0.05), norms[0] + 0.5)

    plt.tight_layout()
    plt.draw()
    return fig, tri, clim


def update_plot(fig, tri, clim, nodes, a_true, a_start, a_vals, norms, it, na):
    if plt is None:
        return
    fig.clf()
    ax1 = fig.add_subplot(2, 2, 1, projection="3d")
    ax1.scatter(a_true[0], a_true[1], a_true[2], c="r", marker="x")
    ax1.scatter(a_start[0], a_start[1], a_start[2], c="b", marker="x")
    ax1.plot(a_vals[: it + 1, 0], a_vals[: it + 1, 1], a_vals[: it + 1, 2], "b-")
    ax1.set_xlim(-1, 1)
    ax1.set_ylim(-1, 1)
    ax1.set_zlim(-1, 1.5)
    ax1.set_xlabel("a1")
    ax1.set_ylabel("a2")
    ax1.set_zlabel("a3")
    ax1.set_title(f"a in [-1,1]^{na}")

    ax4 = fig.add_subplot(2, 2, 4, projection="3d")
    vals_true = sigma_sum_nodes(nodes, a_true)
    p4 = ax4.plot_trisurf(
        tri, vals_true, cmap="viridis", linewidth=0.0, antialiased=False
    )
    p4.set_clim(clim)
    ax4.set_xlim(-1, 1)
    ax4.set_ylim(-1, 1)
    ax4.set_zlim(0, 3.1)
    ax4.set_xlabel("x1")
    ax4.set_ylabel("x2")
    ax4.set_title("sigma(x, a_dagger)")

    ax2 = fig.add_subplot(2, 2, 2, projection="3d")
    vals_iter = sigma_sum_nodes(nodes, a_vals[it])
    p2 = ax2.plot_trisurf(
        tri, vals_iter, cmap="viridis", linewidth=0.0, antialiased=False
    )
    p2.set_clim(clim)
    ax2.set_xlim(-1, 1)
    ax2.set_ylim(-1, 1)
    ax2.set_zlim(0, 3.1)
    ax2.set_xlabel("x1")
    ax2.set_ylabel("x2")
    ax2.set_title(f"sigma(x, a^({it}))")

    ax3 = fig.add_subplot(2, 2, 3)
    ax3.semilogy(np.arange(it + 1), norms[: it + 1], "k-")
    ax3.set_xlabel("Iteration")
    ax3.set_ylabel("||a_dagger - a^(i)||")
    ax3.set_title("Error")
    ax3.set_xlim(0, max(2, int(1.5 * it)))
    ymin = max(min(np.min(norms[: it + 1]) / 10.0, 0.05), 1e-12)
    ax3.set_ylim(ymin, np.max(norms[: it + 1]) + 0.5)

    plt.tight_layout()
    plt.draw()
    plt.pause(0.01)


def main():
    matrices_path = Path("Matrices_jax.npz")
    network_path = Path("Network_boundary_jax.npz")
    precomp_path = Path("PreComputed_jax.npz")
    for p in [matrices_path, network_path, precomp_path]:
        if not p.exists():
            raise FileNotFoundError(f"Missing required file: {p}")

    mat = np.load(matrices_path, allow_pickle=False)
    net = np.load(network_path, allow_pickle=False)
    pre = np.load(precomp_path, allow_pickle=False)

    dtype = jnp.float32
    nodes = np.asarray(mat["nodes"], dtype=np.float32)
    elements = np.asarray(mat["elements"], dtype=np.int32)
    na = int(mat["na"])

    b = jnp.asarray(net["b"], dtype=dtype)  # (M, Na)
    c = jnp.asarray(net["c"], dtype=dtype)  # (M,)
    w_cells = jnp.asarray(net["W_cells"], dtype=dtype)  # (L, M, Nbnd)
    v_cell = jnp.asarray(net["v_cell"], dtype=dtype)  # (L, Nbnd)

    m_boundary = jnp.asarray(pre["M_boundary"], dtype=dtype)  # (Nbnd,Nbnd)
    b_obs = jnp.asarray(pre["B_obs"], dtype=dtype)  # (Nbnd,L)
    a_true = np.asarray(pre["a_true"], dtype=np.float32)  # (Na,)

    plotting = False
    if plotting and plt is None:
        print("matplotlib is not installed; continuing without visualization.")
        plotting = False
    n_iter = 10000
    eta = 1.0

    key = jax.random.PRNGKey(42)
    a_start = np.asarray(jax.random.uniform(key, (na,), minval=-1.0, maxval=1.0, dtype=dtype))
    print("a_true =", a_true)
    print("a_start =", a_start)

    a_vals = np.zeros((n_iter + 1, na), dtype=np.float32)
    norms = np.zeros((n_iter + 1,), dtype=np.float32)
    a_vals[0] = a_start
    norms[0] = np.linalg.norm(a_start - a_true)

    if plotting:
        plt.ion()
        fig, tri, clim = init_plot(nodes, elements, a_true, a_start, na, norms)

    a_curr = jnp.asarray(a_start, dtype=dtype)
    for it in range(1, n_iter + 1):
        if it % 100 == 0:
            print(f"iter {it}/{n_iter}")

        a_curr, _ = grad_step(a_curr, eta, b, c, w_cells, v_cell, m_boundary, b_obs)
        a_np = np.asarray(a_curr, dtype=np.float32)
        a_vals[it] = a_np
        norms[it] = np.linalg.norm(a_np - a_true)

        if it % 100 == 0:
            print(f"  norm = {norms[it]:.6e}")

        if plotting and (it % 10 == 0):
            update_plot(fig, tri, clim, nodes, a_true, a_start, a_vals, norms, it, na)

    out_path = Path("InverseResult_jax.npz")
    np.savez_compressed(
        out_path,
        a_vals=a_vals,
        norms=norms,
        a_true=a_true,
        a_start=a_start,
        eta=np.asarray(eta, dtype=np.float32),
        n_iter=np.asarray(n_iter, dtype=np.int32),
    )
    print(f"Saved {out_path.resolve()}")

    if plotting:
        plt.ioff()
        plt.show()


if __name__ == "__main__":
    main()
