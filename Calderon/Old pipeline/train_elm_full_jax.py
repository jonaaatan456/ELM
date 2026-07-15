import math
from pathlib import Path
import argparse

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.tri import Triangulation

try:
    from scipy.interpolate import CubicSpline
    from scipy.stats import qmc
except ImportError:  # pragma: no cover
    CubicSpline = None
    qmc = None


def generate_points(na: int, j_count: int, reorder: bool, dtype_np, seed: int = 0):
    if qmc is not None:
        sampler = qmc.Sobol(d=na, scramble=reorder, seed=seed)
        pts01 = sampler.random(n=j_count)
    else:
        rng = np.random.default_rng(seed)
        pts01 = rng.random((j_count, na))
    # Match MATLAB TrainELM.m scaling.
    return (0.9 * (2.0 * pts01 - 1.0)).astype(dtype_np)


def generate_network_parameters(m_hidden: int, a_samples: jnp.ndarray, key):
    _, na = a_samples.shape
    key_b, key_pc = jax.random.split(key)
    b = jax.random.normal(key_b, shape=(m_hidden, na))
    b = b / jnp.maximum(jnp.linalg.norm(b, axis=1, keepdims=True), 1e-12)
    pc = jax.random.uniform(key_pc, shape=(m_hidden, na), minval=-1.0, maxval=1.0)
    c = -jnp.sum(b * pc, axis=1)
    m_relu = jnp.maximum(a_samples @ b.T + c[None, :], 0.0)
    return b, c, m_relu


@jax.jit
def train_network(m_relu: jnp.ndarray, u: jnp.ndarray):
    n = m_relu.shape[0]
    one_n = jnp.ones((n, 1), dtype=m_relu.dtype)
    a = jnp.block(
        [
            [m_relu @ m_relu.T, one_n],
            [one_n.T, jnp.zeros((1, 1), dtype=m_relu.dtype)],
        ]
    )
    rhs = jnp.concatenate([u, jnp.zeros((1, u.shape[1]), dtype=u.dtype)], axis=0)
    x = jnp.linalg.solve(a, rhs)
    lam = x[:n, :]
    v = x[n, :]
    w = m_relu.T @ lam
    return w, v


@jax.jit
def evaluate_network(a_star, b, c, w, v):
    m_relu = jnp.maximum(a_star @ b.T + c[None, :], 0.0)
    return m_relu @ w + v


@jax.jit
def solve_system_single_rhs(a_cells, b_vec, m_vec, a_j):
    a = a_cells[0] + jnp.tensordot(a_j, a_cells[1:], axes=(0, 0))
    k = a.shape[0]
    aug = jnp.zeros((k + 1, k + 1), dtype=a.dtype)
    aug = aug.at[:k, :k].set(a)
    aug = aug.at[:k, k].set(m_vec)
    aug = aug.at[k, :k].set(m_vec)
    rhs = jnp.concatenate([b_vec, jnp.zeros((1,), dtype=b_vec.dtype)], axis=0)
    sol = jnp.linalg.solve(aug, rhs)
    return sol[:k]


def make_parameter_curve(na: int, j_tilde: int = 5, n_eval: int = 100, seed: int = 1):
    s = np.linspace(0.0, 1.0, j_tilde)
    ss = np.linspace(0.0, 1.0, n_eval)
    a_star = np.array([[-2.0, 2.0]])
    trial = 0
    while a_star.max() > 1.1 or a_star.min() < -1.0:
        trial += 1
        a_tilde = generate_points(na, j_tilde, reorder=True, dtype_np=np.float64, seed=seed + trial)
        a_star = np.zeros((n_eval, na), dtype=np.float64)
        for i in range(na):
            if CubicSpline is not None:
                spline = CubicSpline(s, a_tilde[:, i], bc_type="not-a-knot")
                a_star[:, i] = spline(ss)
            else:
                a_star[:, i] = np.interp(ss, s, a_tilde[:, i])
    return a_star


def sigma_sum_nodes(nodes: np.ndarray, a_vec: np.ndarray, n_sub: int):
    x = nodes[:, 0]
    y = nodes[:, 1]
    h = 2.0 / n_sub
    col = np.floor((x + 1.0) / h).astype(np.int32)
    row = np.floor((y + 1.0) / h).astype(np.int32)
    col = np.clip(col, 0, n_sub - 1)
    row = np.clip(row, 0, n_sub - 1)
    idx = row * n_sub + col
    vals = np.full(nodes.shape[0], 1.5, dtype=np.float64)
    vals += a_vec[idx]
    return vals


def visualize(
    nodes: np.ndarray,
    elements: np.ndarray,
    a_star: np.ndarray,
    u_net: np.ndarray,
    u_fem: np.ndarray,
    na: int,
):
    tri = Triangulation(nodes[:, 0], nodes[:, 1], triangles=elements)
    n_sub = int(math.sqrt(na))

    plt.ion()
    fig = plt.figure(figsize=(15, 7))
    for i in range(a_star.shape[0]):
        if (i + 1) % 50 == 0:
            print(f"  visual frame {i + 1}/{a_star.shape[0]}")
        fig.clf()

        ax1 = fig.add_subplot(2, 2, 1, projection="3d")
        ax1.scatter(a_star[i, 0], a_star[i, 1], a_star[i, 2], c="r", marker="x")
        ax1.plot(a_star[: i + 1, 0], a_star[: i + 1, 1], a_star[: i + 1, 2], "b-")
        ax1.set_xlim(-1, 1)
        ax1.set_ylim(-1, 1)
        ax1.set_zlim(-1, 1)
        ax1.set_xlabel("a1")
        ax1.set_ylabel("a2")
        ax1.set_zlabel("a3")
        ax1.set_title(f"a in [-1,1]^{na}")

        ax2 = fig.add_subplot(2, 2, 3, projection="3d")
        sigma_vals = sigma_sum_nodes(nodes, a_star[i], n_sub=n_sub)
        p2 = ax2.plot_trisurf(
            tri, sigma_vals, cmap="viridis", linewidth=0.0, antialiased=False
        )
        fig.colorbar(p2, ax=ax2, shrink=0.7)
        ax2.set_xlabel("x1")
        ax2.set_ylabel("x2")
        ax2.set_title("sigma(a,x)")

        mn = float(np.min(u_fem[i]))
        mx = float(np.max(u_fem[i]))
        upper = 0.032 if mx < 0.031 else mx + 0.001

        ax3 = fig.add_subplot(2, 2, 2, projection="3d")
        p3 = ax3.plot_trisurf(
            tri, u_net[i], cmap="viridis", linewidth=0.0, antialiased=False
        )
        p3.set_clim(mn, upper)
        fig.colorbar(p3, ax=ax3, shrink=0.7)
        ax3.set_zlim(mn, upper)
        ax3.set_xlabel("x1")
        ax3.set_ylabel("x2")
        ax3.set_title("Network u_h^g(a,x)")

        ax4 = fig.add_subplot(2, 2, 4, projection="3d")
        p4 = ax4.plot_trisurf(
            tri, u_fem[i], cmap="viridis", linewidth=0.0, antialiased=False
        )
        p4.set_clim(mn, upper)
        fig.colorbar(p4, ax=ax4, shrink=0.7)
        ax4.set_zlim(mn, upper)
        ax4.set_xlabel("x1")
        ax4.set_ylabel("x2")
        ax4.set_title("FEM u_h^g(a,x)")

        plt.tight_layout()
        plt.pause(0.05)
    plt.ioff()
    plt.show()


def plot_sanity_heatmaps(nodes, elements, u_exact, u_pred):
    """Plot exact vs predicted FEM solution heatmaps for one parameter."""
    tri = Triangulation(nodes[:, 0], nodes[:, 1], triangles=elements)
    vmin = float(min(np.min(u_exact), np.min(u_pred)))
    vmax = float(max(np.max(u_exact), np.max(u_pred)))

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), constrained_layout=True)
    m0 = axes[0].tripcolor(tri, u_exact, shading="gouraud", cmap="viridis")
    m0.set_clim(vmin, vmax)
    axes[0].set_title("Exact FEM (sample)")
    axes[0].set_xlabel("x1")
    axes[0].set_ylabel("x2")
    fig.colorbar(m0, ax=axes[0], shrink=0.85)

    m1 = axes[1].tripcolor(tri, u_pred, shading="gouraud", cmap="viridis")
    m1.set_clim(vmin, vmax)
    axes[1].set_title("ELM prediction (sample)")
    axes[1].set_xlabel("x1")
    axes[1].set_ylabel("x2")
    fig.colorbar(m1, ax=axes[1], shrink=0.85)

    m2 = axes[2].tripcolor(
        tri, np.abs(u_exact - u_pred), shading="gouraud", cmap="magma"
    )
    axes[2].set_title("Absolute error")
    axes[2].set_xlabel("x1")
    axes[2].set_ylabel("x2")
    fig.colorbar(m2, ax=axes[2], shrink=0.85)

    plt.show()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--use-double-precision", action="store_true")
    args = parser.parse_args()

    use_double_precision = bool(args.use_double_precision)
    jax.config.update("jax_enable_x64", use_double_precision)
    dtype = jnp.float64 if use_double_precision else jnp.float32
    dtype_np = np.float64 if use_double_precision else np.float32
    print(f"Double precision: {'ON (float64)' if use_double_precision else 'OFF (float32)'}")
    sanity_plot = True

    matrices_path = Path("Matrices_jax.npz")
    dataset_path = Path("DataSet_jax_full.npz")
    if not matrices_path.exists():
        raise FileNotFoundError(
            "Matrices_jax.npz not found. Run calderon_script_jax.py first."
        )
    if not dataset_path.exists():
        raise FileNotFoundError(
            "DataSet_jax_full.npz not found. Run create_data_jax.py first."
        )

    matrices = np.load(matrices_path, allow_pickle=False)
    dataset = np.load(dataset_path, allow_pickle=False)

    a_cells = jnp.asarray(matrices["A_cells"], dtype=dtype)  # (Na+1,K,K)
    b_vec = jnp.asarray(matrices["b_vec"], dtype=dtype)
    m_vec = jnp.asarray(matrices["m_vec"], dtype=dtype)
    na = int(matrices["na"])
    nodes = np.asarray(matrices["nodes"])
    elements = np.asarray(matrices["elements"])

    a = jnp.asarray(dataset["a"], dtype=dtype)  # (J,Na)
    u = jnp.asarray(dataset["U"], dtype=dtype)  # (J,K)
    j_count = int(a.shape[0])
    m_hidden = 4 * j_count

    print("Generating random parameters...")
    key = jax.random.PRNGKey(0)
    b, c, m_relu = generate_network_parameters(m_hidden=m_hidden, a_samples=a, key=key)

    print("Training ELM on full mesh...")
    w, v = train_network(m_relu, u)

    if sanity_plot:
        print("Running sanity plot (single sampled parameter)...")
        key_sanity = jax.random.PRNGKey(123)
        a_test = jax.random.uniform(
            key_sanity, shape=(na,), minval=-1.0, maxval=1.0, dtype=dtype
        )
        u_exact = np.asarray(
            solve_system_single_rhs(a_cells, b_vec, m_vec, a_test), dtype=dtype_np
        )
        u_pred = np.asarray(
            evaluate_network(a_test[None, :], b, c, w, v)[0], dtype=dtype_np
        )
        plot_sanity_heatmaps(nodes, elements, u_exact, u_pred)

    print("Generating random curve in parameter space...")
    a_star_np = make_parameter_curve(na=na, j_tilde=5, n_eval=100, seed=7)
    a_star = jnp.asarray(a_star_np, dtype=a.dtype)

    print("Computing FEM solutions on parameter curve...")
    u_fem = np.zeros((a_star.shape[0], nodes.shape[0]), dtype=dtype_np)
    for i in range(a_star.shape[0]):
        u_fem[i] = np.asarray(solve_system_single_rhs(a_cells, b_vec, m_vec, a_star[i]))

    print("Computing network solutions on parameter curve...")
    u_star = np.asarray(evaluate_network(a_star, b, c, w, v))

    out_path = Path("Network_full_jax.npz")
    np.savez_compressed(
        out_path,
        W=np.asarray(w, dtype=dtype_np),
        v=np.asarray(v, dtype=dtype_np),
        b=np.asarray(b, dtype=dtype_np),
        c=np.asarray(c, dtype=dtype_np),
        M=np.asarray(m_hidden),
        a_star=np.asarray(a_star, dtype=dtype_np),
        U_fem=u_fem,
        U_star=np.asarray(u_star, dtype=dtype_np),
        use_double_precision=np.asarray(use_double_precision),
    )
    print(f"Saved {out_path.resolve()}")

    visualize(nodes, elements, np.asarray(a_star), u_star, u_fem, na=na)


if __name__ == "__main__":
    main()
