from __future__ import annotations

import time
from datetime import datetime
from typing import Callable, Sequence

import matplotlib.pyplot as plt
import numpy as np

import jax
import jax.numpy as jnp

from assembMat_jax import Triangulation, assembMat
from computeFEMsolution_jax import computeFEMsolution
from computeNetworksolution_jax import computeNetworksolution
from fem_error_jax import fem_L2_error
from genData_network_jax import genData_network
from generatePoints_jax import generatePoints
from trainNet_gd_jax import trainNet_gd
from trainNet_jax import trainNet

Array = jax.Array

def _saved_at_for_npz() -> np.ndarray:
    """Scalar str array (ISO-8601, local timezone) for embedding in np.savez."""
    return np.asarray(
        datetime.now().astimezone().isoformat(timespec="seconds"),
        dtype=np.str_,
    )

def _load_mat_dict(path: str) -> dict:
    try:
        import scipy.io  # type: ignore
    except Exception as e:  # pragma: no cover
        raise ImportError("Loading .mat files requires SciPy (scipy.io.loadmat).") from e

    return scipy.io.loadmat(path)

def _load_v1_v2(v_mat_path: str, Nt: int) -> tuple[Array, Array]:
    d = _load_mat_dict(v_mat_path)
    if "v1" in d and "v2" in d:
        v1 = np.asarray(d["v1"]).reshape(-1)
        v2 = np.asarray(d["v2"]).reshape(-1)
    elif "v" in d:
        v = np.asarray(d["v"])
        if v.ndim != 2:
            raise ValueError("`v.mat` variable `v` must be 2D.")
        if v.shape[0] == 2:
            v1 = v[0, :].reshape(-1)
            v2 = v[1, :].reshape(-1)
        elif v.shape[1] == 2:
            v1 = v[:, 0].reshape(-1)
            v2 = v[:, 1].reshape(-1)
        else:
            raise ValueError("`v.mat` variable `v` must be shape (2,Nt) or (Nt,2).")
    else:
        raise ValueError("`v.mat` must contain (`v1`,`v2`) or `v`.")

    if v1.shape[0] < Nt or v2.shape[0] < Nt:
        raise ValueError(f"`v.mat` vectors are too short for Nt={Nt}.")

    return jnp.asarray(v1[:Nt], dtype=jnp.float32), jnp.asarray(v2[:Nt], dtype=jnp.float32)


def _load_centers(centers_mat_path: str, Nt: int) -> Array:
    d = _load_mat_dict(centers_mat_path)
    if "centers" not in d:
        raise ValueError("`centers.mat` must contain variable `centers`.")
    centers = np.asarray(d["centers"], dtype=np.float32)
    if centers.ndim != 2:
        raise ValueError("`centers` must be a 2D array.")
    if centers.shape[1] != 2 and centers.shape[0] == 2:
        centers = centers.T
    if centers.shape[1] != 2:
        raise ValueError("`centers` must have 2 columns (x,y).")
    if centers.shape[0] < Nt:
        raise ValueError(f"`centers` has only {centers.shape[0]} rows but Nt={Nt}.")
    return jnp.asarray(centers[:Nt, :], dtype=jnp.float32)


def _block_until_ready_tree(x):
    """
    Ensure all JAX computations for `x` finished (for accurate timing).
    """

    leaves = jax.tree.leaves(x)
    for leaf in leaves:
        if hasattr(leaf, "block_until_ready"):
            leaf.block_until_ready()
    return x


def _build_error_summaries(
    errors_mean: dict,
    interp_mse: dict,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Build the four summary arrays written by `run_testConv_highDim` from
    `ERRORS_mean` and `INTERP_MSE` dicts (keys (N_pts, N_train, iter_net)).
    """
    per_network_rows: list[list[float]] = []
    grouped: dict[tuple[int, int], list[float]] = {}
    for (n_pts, n_train, iter_net), val in sorted(errors_mean.items()):
        mean_over_mc = float(jnp.asarray(val))
        per_network_rows.append([float(n_pts), float(n_train), float(iter_net), mean_over_mc])
        grouped.setdefault((int(n_pts), int(n_train)), []).append(mean_over_mc)

    per_network_summary = np.asarray(per_network_rows, dtype=np.float64)

    pair_rows: list[list[float]] = []
    for (n_pts, n_train) in sorted(grouped.keys()):
        vals = np.asarray(grouped[(n_pts, n_train)], dtype=np.float64)
        pair_rows.append([float(n_pts), float(n_train), float(np.mean(vals)), float(np.std(vals))])
    pair_summary = np.asarray(pair_rows, dtype=np.float64)

    interp_per_network_rows: list[list[float]] = []
    interp_grouped: dict[tuple[int, int], list[float]] = {}
    for (n_pts, n_train, iter_net), val in sorted(interp_mse.items()):
        mse_v = float(val)
        interp_per_network_rows.append([float(n_pts), float(n_train), float(iter_net), mse_v])
        interp_grouped.setdefault((int(n_pts), int(n_train)), []).append(mse_v)
    per_network_interp_summary = np.asarray(interp_per_network_rows, dtype=np.float64)

    interp_pair_rows: list[list[float]] = []
    for (n_pts, n_train) in sorted(interp_grouped.keys()):
        vals = np.asarray(interp_grouped[(n_pts, n_train)], dtype=np.float64)
        interp_pair_rows.append([float(n_pts), float(n_train), float(np.mean(vals)), float(np.std(vals))])
    pair_interp_summary = np.asarray(interp_pair_rows, dtype=np.float64)

    return (
        per_network_summary,
        pair_summary,
        per_network_interp_summary,
        pair_interp_summary,
    )


def integrateErrorMC(
    Err_t: Callable[[Array], Array],
    Nt: int,
    N_samples: int,
    quasi_test: bool,
    neg: bool,
    scr: bool,
    *,
    seed: int = 0,
) -> Array:
    """
    JAX translation of MATLAB `integrateErrorMC` from `testConv_highDim.m`.
    Returns the Monte Carlo estimate of \\int Err_t(t) dt over parameter domain.
    """

    t_sample = generatePoints(int(Nt), int(N_samples), bool(quasi_test), bool(neg), bool(scr), seed=seed)

    # Vectorize Err_t over samples
    vals = jax.vmap(Err_t)(t_sample)  # (N_samples,)
    I = jnp.mean(vals)
    if bool(neg):
        I = I * (2.0 ** int(Nt))
    return I

def run_testConv_highDim(
    *,
    neural_net: bool = True,
    Nt: int = 10,
    quasi_train: bool = True,
    neg: bool = False,
    scr: bool = True,
    seed: int = 1,
    use_double_precision: bool = False,
    v_mat_path: str = "v.mat",
    centers_mat_path: str = "centers.mat",
    #N_pts_arr: Sequence[int] = (10,15,20,30,40),
    N_pts_arr: Sequence[int] = (10,15,20,30),
    #N_train_arr: Sequence[int] = (100, 200, 400, 800, 1600, 3200, 6400),
    #N_pts_arr: Sequence[int] = (40,),
    N_train_arr: Sequence[int] = (6400,),
    N_iter_net: int = 50,
    N_iter_MC: int = 10,
    N_mc_samples: int = 10_000,
    mu_sigma: float = 0.1,
    mu_amp: float = 500.0,
    sanity_plot: bool = False,
    save_results_path: str = "elm_error_results.npz",
    enable_timing: bool = False,
    use_gradient_descent_training: bool = True,
    regenerate_data_each_network: bool = True,
    gd_steps: int = 100000,
    gd_lr: float = 5e-4,
) -> dict:
    """
    Python/JAX equivalent of MATLAB `testConv_highDim.m` (neural_net branch).

    Returns a dict containing error arrays similar to the MATLAB `ERRORS_*` cell arrays.
    """

    # Toggle global JAX precision mode.
    jax.config.update("jax_enable_x64", bool(use_double_precision))

    # JIT hotspot for closed-form RF training.
    trainNet_jit = jax.jit(trainNet, static_argnames=("Nt", "N_train", "neg", "use_double_precision"))


    v1, v2 = _load_v1_v2(v_mat_path, int(Nt))
    centers = _load_centers(centers_mat_path, int(Nt))
    
    # If you don't want to load from .mat, sample randomly:
    # - v1, v2: unit vectors in [0,1]^Nt
    # - centers: Nt points in [-1,1]^2
    
    #key = jax.random.PRNGKey(int(seed))
    #k1, k2, k3 = jax.random.split(key, 3)
    #v1 = jax.random.uniform(k1, shape=(int(Nt),), minval=0.0, maxval=1.0, dtype=jnp.float32)
    #v2 = jax.random.uniform(k2, shape=(int(Nt),), minval=0.0, maxval=1.0, dtype=jnp.float32)
    #v1 = v1 / jnp.maximum(jnp.linalg.norm(v1), 1e-12)
    #v2 = v2 / jnp.maximum(jnp.linalg.norm(v2), 1e-12)
    #centers = 2.0 * jax.random.uniform(k3, shape=(int(Nt), 2), minval=0.0, maxval=1.0, dtype=jnp.float32) - 1.0
    
    # Define u_exact(t,x,y) and laplace_u(t,x,y)
    def u_exact(t: Array, x: Array, y: Array) -> Array:
        t = jnp.asarray(t, dtype=jnp.float32).reshape((Nt,))
        tv1 = jnp.dot(t, v1)
        tv2 = jnp.dot(t, v2)
        nt = jnp.linalg.norm(t)
        term1 = jnp.sin(jnp.pi * tv1 * x) * jnp.cos(jnp.pi * tv2 * y)
        term2 = 5.0 / (0.5 + 3.0 * nt) * (x**2) * y
        term3 = nt * jnp.exp(-((x**2 + y**2) / 0.75))
        return term1 + term2 + term3

    def laplace_u(t: Array, x: Array, y: Array) -> Array:
        t = jnp.asarray(t, dtype=jnp.float32).reshape((Nt,))
        tv1 = jnp.dot(t, v1)
        tv2 = jnp.dot(t, v2)
        nt = jnp.linalg.norm(t)
        trig = jnp.sin(jnp.pi * tv1 * x) * jnp.cos(jnp.pi * tv2 * y)
        term1 = -((jnp.pi * tv1) ** 2) * trig - ((jnp.pi * tv2) ** 2) * trig
        term2 = 10.0 / (0.5 + 3.0 * nt) * y
        r2 = x**2 + y**2
        term3 = nt * (-16.0 / 3.0 + 64.0 / 9.0 * r2) * jnp.exp(-(r2 / 0.75))
        return term1 + term2 + term3

    # Build mu list: mu_0 + Nt Gaussian bumps centered at centers[i]
    def mu0(x: Array, y: Array) -> Array:
        return 0.1 * jnp.ones_like(x)

    sigma = float(mu_sigma)
    amp = float(mu_amp)

    mu_list: list[Callable[[Array, Array], Array]] = [mu0]
    for i in range(int(Nt)):
        cx = float(centers[i, 0])
        cy = float(centers[i, 1])

        def mu_i(x: Array, y: Array, cx=cx, cy=cy) -> Array:
            return amp * jnp.exp(-0.5 * (((x - cx) ** 2 + (y - cy) ** 2) / (sigma**2)))

        mu_list.append(mu_i)

    def mu_tot(t: Array, x: Array, y: Array) -> Array:
        # MATLAB: [mu{1}(x,y), mu2(x,y), ...] * [1; t']
        feats = [mu_list[0](x, y)]
        for mh in mu_list[1:]:
            feats.append(mh(x, y))
        Phi = jnp.stack(feats, axis=-1)  # (..., Nt+1)
        coeff = jnp.concatenate([jnp.ones((1,), dtype=Phi.dtype), jnp.asarray(t, dtype=Phi.dtype).reshape((Nt,))])
        return Phi @ coeff  # (...)

    def f_rhs(t: Array, x: Array, y: Array) -> Array:
        return -laplace_u(t, x, y) + mu_tot(t, x, y) * u_exact(t, x, y)

    def g_dirichlet(t: Array, x: Array, y: Array) -> Array:
        return u_exact(t, x, y)

    # Storage analogous to MATLAB cell arrays
    ERRORS: dict = {}
    ERRORS_mean: dict = {}
    ERRORS_var: dict = {}
    ERRORS_max: dict = {}
    # Mean squared interpolation error on full training set: mean((pred - U_train)^2) over nodes and samples.
    INTERP_MSE: dict = {}

    effective_save_path = save_results_path
    if bool(use_gradient_descent_training) and save_results_path == "elm_error_results.npz":
        effective_save_path = "elm_error_results_gd.npz"

    did_checkpoint_save = False

    for N_pts in N_pts_arr:
        N_pts = int(N_pts)
        # MATLAB grid: meshgrid(linspace(-1,1,N_pts))
        xs = np.linspace(-1.0, 1.0, N_pts, dtype=np.float32)
        X, Y = np.meshgrid(xs, xs, indexing="xy")
        pts = np.stack([X.reshape(-1), Y.reshape(-1)], axis=1)  # (N,2)

        # Delaunay triangulation (SciPy)
        try:
            from scipy.spatial import Delaunay  # type: ignore
        except Exception as e:  # pragma: no cover
            raise ImportError("Mesh generation requires SciPy (scipy.spatial.Delaunay).") from e

        tri = Delaunay(pts)
        elements = tri.simplices.astype(np.int32)  # 0-based (E,3)

        nodes = pts
        nodes_j = jnp.asarray(nodes, dtype=jnp.float32)
        elements_j = jnp.asarray(elements, dtype=jnp.int32)

        # Boundary nodes: x==-1 or x==1 or y==-1 or y==1
        tol = 1e-10
        bn = np.where(
            (np.abs(nodes[:, 0] - (-1.0)) < tol)
            | (np.abs(nodes[:, 0] - (1.0)) < tol)
            | (np.abs(nodes[:, 1] - (-1.0)) < tol)
            | (np.abs(nodes[:, 1] - (1.0)) < tol)
        )[0].astype(np.int32)
        all_nodes = np.arange(nodes.shape[0], dtype=np.int32)
        fn = np.setdiff1d(all_nodes, bn, assume_unique=False).astype(np.int32)

        boundaryNodes = jnp.asarray(bn, dtype=jnp.int32)
        freeNodes = jnp.asarray(fn, dtype=jnp.int32)

        TR = Triangulation(Points=nodes_j, ConnectivityList=elements_j)

        # Assemble FEM matrices used in A(t)
        t0 = time.perf_counter() if enable_timing else None
        K, M, M0, f_vec, g_vec = assembMat(mu_list, f_rhs, g_dirichlet, TR, boundaryNodes)
        if enable_timing:
            _block_until_ready_tree((K.data, M0.data, [Mi.data for Mi in M], f_vec, g_vec))
            t1 = time.perf_counter()
            print(f"[N_pts={N_pts}] assembMat finished in {t1 - t0:.3f}s")
        else:
            print(f"[N_pts={N_pts}] assembMat finished")

        for N_train in N_train_arr:
            N_train = int(N_train)
            t_train = None
            U_train = None
            if not bool(regenerate_data_each_network):
                t0 = time.perf_counter() if enable_timing else None
                # One dataset reused by all network initializations for this (N_pts, N_train).
                data_seed = int(seed) * 1_000_003 + int(N_pts) * 10_007 + int(N_train) * 101
                t_train, U_train = genData_network(
                    Nt=int(Nt),
                    TR=TR,
                    boundaryNodes=boundaryNodes,
                    freeNodes=freeNodes,
                    K=K,
                    M=M,
                    M0=M0,
                    f_vec=f_vec,
                    g_vec=g_vec,
                    f=f_rhs,
                    g=g_dirichlet,
                    nodes=None,
                    elements=None,
                    N_train=N_train,
                    quasi=bool(quasi_train),
                    neg=bool(neg),
                    scr=bool(scr),
                    data_seed=data_seed,
                )
                if enable_timing:
                    _block_until_ready_tree((t_train, U_train))
                    t1 = time.perf_counter()
                    print(f"[N_pts={N_pts}, N_train={N_train}] genData_network finished in {t1 - t0:.3f}s")
                else:
                    print(f"[N_pts={N_pts}, N_train={N_train}] genData_network finished")

            for iter_net in range(1, int(N_iter_net) + 1):
                if bool(regenerate_data_each_network):
                    # Deterministic but distinct seed for each (N_pts, N_train, iter_net).
                    data_seed = int(seed) * 1_000_003 + int(N_pts) * 10_007 + int(N_train) * 101 + int(iter_net)
                    t0_data = time.perf_counter() if enable_timing else None
                    t_train, U_train = genData_network(
                        Nt=int(Nt),
                        TR=TR,
                        boundaryNodes=boundaryNodes,
                        freeNodes=freeNodes,
                        K=K,
                        M=M,
                        M0=M0,
                        f_vec=f_vec,
                        g_vec=g_vec,
                        f=f_rhs,
                        g=g_dirichlet,
                        nodes=None,
                        elements=None,
                        N_train=N_train,
                        quasi=bool(quasi_train),
                        neg=bool(neg),
                        scr=bool(scr),
                        data_seed=data_seed,
                    )
                    if enable_timing:
                        _block_until_ready_tree((t_train, U_train))
                        t1_data = time.perf_counter()
                        print(
                            f"[N_pts={N_pts}, N_train={N_train}, net={iter_net}] "
                            f"genData_network finished in {t1_data - t0_data:.3f}s"
                        )
                    else:
                        print(f"[N_pts={N_pts}, N_train={N_train}, net={iter_net}] genData_network finished")

                # Train network:
                # - closed-form outer weights (random features), or
                # - full gradient-based training (inner + outer weights)
                t0 = time.perf_counter() if enable_timing else None
                if bool(use_gradient_descent_training):
                    W, v, b, c = trainNet_gd(
                        int(Nt),
                        int(N_train),
                        t_train,
                        U_train,
                        bool(neg),
                        seed=iter_net,
                        n_steps=int(gd_steps),
                        batch_size=100,
                        lr=float(gd_lr),
                        use_double_precision=bool(use_double_precision),
                        return_history=False,
                        verbose=True,
                        enable_timing=bool(enable_timing),
                        weight_decay=0.0,
                    )
                else:
                    W, v, b, c = trainNet_jit(
                        int(Nt),
                        int(N_train),
                        t_train,
                        U_train,
                        bool(neg),
                        bool(use_double_precision),
                        seed=iter_net,
                    )
                if enable_timing:
                    _block_until_ready_tree((W, v, b, c))
                    t1 = time.perf_counter()
                    mode_name = "trainNet_gd" if use_gradient_descent_training else "trainNet"
                    print(f"[N_pts={N_pts}, N_train={N_train}, net={iter_net}] {mode_name} finished in {t1 - t0:.3f}s")
                else:
                    mode_name = "trainNet_gd" if use_gradient_descent_training else "trainNet"
                    print(f"[N_pts={N_pts}, N_train={N_train}, net={iter_net}] {mode_name} finished")

                # Mean interpolation error on entire training set (MSE over all nodes and samples).
                pred_train = computeNetworksolution(b, c, W, v, t_train)  # (N_train, N_nodes)
                u_tgt = jnp.asarray(U_train).T  # (N_train, N_nodes)
                interp_mse = jnp.mean((pred_train - u_tgt) ** 2)
                if enable_timing:
                    _block_until_ready_tree(interp_mse)
                key_interp = (N_pts, N_train, iter_net)
                INTERP_MSE[key_interp] = float(interp_mse)
                print(
                    f"[N_pts={N_pts}, N_train={N_train}, net={iter_net}] "
                    f"interp_mse_train={float(interp_mse):.6e}"
                )

                # One-shot sanity check after first network is trained:
                # sample one parameter, compare exact/FEM/network solutions.
                if sanity_plot:
                    t_sample = generatePoints(int(Nt), 1, bool(quasi_train), bool(neg), bool(scr), seed=seed + 12345)
                    U_sample = computeFEMsolution(
                        K,
                        M0,
                        M,
                        f_vec,
                        g_vec,
                        f_rhs,
                        g_dirichlet,
                        nodes_j,
                        elements_j,
                        boundaryNodes,
                        freeNodes,
                        t_sample,
                    )  # (N_nodes, 1)
                    _block_until_ready_tree(U_sample)

                    t0v = t_sample[0, :]
                    u_fem = np.asarray(U_sample[:, 0])
                    u_ex = np.asarray(u_exact(t0v, nodes_j[:, 0], nodes_j[:, 1]))
                    u_net = np.asarray(computeNetworksolution(b, c, W, v, t_sample).reshape((-1,)))

                    tri_plot = elements  # matplotlib expects zero-based triangles
                    fig, axes = plt.subplots(1, 3, figsize=(16, 4), constrained_layout=True)
                    for ax, vals, title in [
                        (axes[0], u_ex, "Exact solution"),
                        (axes[1], u_fem, "FEM solution"),
                        (axes[2], u_net, "Network solution"),
                    ]:
                        pcm = ax.tripcolor(nodes[:, 0], nodes[:, 1], tri_plot, vals, shading="gouraud")
                        ax.set_title(title)
                        ax.set_aspect("equal")
                        fig.colorbar(pcm, ax=ax, shrink=0.8)
                    fig.suptitle(f"Sanity check at sampled t={np.asarray(t0v)}", fontsize=10)
                    plt.show()
                    sanity_plot = False

                def Err_t(t: Array) -> Array:
                    # uh: (N_nodes,)
                    uh_row = computeNetworksolution(b, c, W, v, t.reshape((1, Nt)))  # (1,N_nodes)
                    uh = uh_row.reshape((-1,))

                    def uex_xy(x: Array, y: Array) -> Array:
                        return u_exact(t, x, y)

                    return fem_L2_error(uex_xy, uh, nodes_j, elements_j, quadOrder=2)

                err_iters = []
                for iter_mc in range(1, int(N_iter_MC) + 1):
                    t0 = time.perf_counter() if enable_timing else None
                    est = integrateErrorMC(
                        Err_t,
                        Nt=int(Nt),
                        N_samples=int(N_mc_samples),
                        quasi_test=True,
                        neg=bool(neg),
                        scr=bool(scr),
                        seed=1000 * iter_net + iter_mc+N_pts+N_train,
                    )
                    err_val = jnp.sqrt(est)
                    if enable_timing:
                        _block_until_ready_tree(err_val)
                        t1 = time.perf_counter()
                        print(
                            f"[N_pts={N_pts}, N_train={N_train}, net={iter_net}, mc={iter_mc}] "
                            f"integrateErrorMC finished in {t1 - t0:.3f}s"
                        )
                    else:
                        print(
                            f"[N_pts={N_pts}, N_train={N_train}, net={iter_net}, mc={iter_mc}] "
                            "integrateErrorMC finished"
                        )
                    err_iters.append(err_val)

                key = (N_pts, N_train, iter_net)
                err_arr = jnp.stack(err_iters, axis=0)
                ERRORS[key] = err_arr
                ERRORS_mean[key] = jnp.mean(err_arr)
                ERRORS_var[key] = jnp.var(err_arr)
                ERRORS_max[key] = jnp.max(err_arr)
                std_mc = float(jnp.std(err_arr))
                print(
                    f"[N_pts={N_pts}, N_train={N_train}, net={iter_net}] "
                    f"mean_over_mc={float(jnp.asarray(ERRORS_mean[key])):.6e}, "
                    f"std_over_mc={std_mc:.6e}"
                )

            # After all networks for this (N_pts, N_train), report aggregate over networks.
            net_means = [
                float(jnp.asarray(ERRORS_mean[(N_pts, N_train, k)]))
                for k in range(1, int(N_iter_net) + 1)
            ]
            mean_over_networks = float(np.mean(net_means))
            std_over_networks = float(np.std(net_means))
            print(
                f"[N_pts={N_pts}, N_train={N_train}] "
                f"mean_over_networks={mean_over_networks:.6e}, "
                f"std_over_networks={std_over_networks:.6e}"
            )

            net_interp = [
                float(INTERP_MSE[(N_pts, N_train, k)])
                for k in range(1, int(N_iter_net) + 1)
            ]
            mean_interp_over_networks = float(np.mean(net_interp))
            std_interp_over_networks = float(np.std(net_interp))
            print(
                f"[N_pts={N_pts}, N_train={N_train}] "
                f"interp_mse_mean_over_networks={mean_interp_over_networks:.6e}, "
                f"interp_mse_std_over_networks={std_interp_over_networks:.6e}"
            )

            if effective_save_path:
                (
                    per_network_summary,
                    pair_summary,
                    per_network_interp_summary,
                    pair_interp_summary,
                ) = _build_error_summaries(ERRORS_mean, INTERP_MSE)
                ts = _saved_at_for_npz()
                np.savez(
                    effective_save_path,
                    per_network_summary=per_network_summary,
                    pair_summary=pair_summary,
                    per_network_interp_summary=per_network_interp_summary,
                    pair_interp_summary=pair_interp_summary,
                    saved_at=ts,
                )
                print(
                    f"Saved checkpoint to {effective_save_path} "
                    f"(after N_pts={N_pts}, N_train={N_train}) at {str(ts)}"
                )
                did_checkpoint_save = True

    (
        per_network_summary,
        pair_summary,
        per_network_interp_summary,
        pair_interp_summary,
    ) = _build_error_summaries(ERRORS_mean, INTERP_MSE)

    if effective_save_path and not did_checkpoint_save:
        ts = _saved_at_for_npz()
        np.savez(
            effective_save_path,
            per_network_summary=per_network_summary,
            pair_summary=pair_summary,
            per_network_interp_summary=per_network_interp_summary,
            pair_interp_summary=pair_interp_summary,
            saved_at=ts,
        )
        print(
            f"Saved results to {effective_save_path} (no (N_pts, N_train) pairs ran) at {str(ts)}"
        )

    if effective_save_path and did_checkpoint_save:
        print(f"Finished run; latest results are in {effective_save_path}")

    return {
        "ERRORS": ERRORS,
        "ERRORS_mean": ERRORS_mean,
        "ERRORS_var": ERRORS_var,
        "ERRORS_max": ERRORS_max,
        "per_network_summary": per_network_summary,
        "pair_summary": pair_summary,
        "INTERP_MSE": INTERP_MSE,
        "per_network_interp_summary": per_network_interp_summary,
        "pair_interp_summary": pair_interp_summary,
    }


if __name__ == "__main__":
    # Minimal runnable entrypoint (adjust paths/arrays to match your dataset)
    out = run_testConv_highDim()
    print(f"Computed {len(out['ERRORS'])} error entries.")
    print("\nFinal errors:")
    for key in sorted(out["ERRORS"].keys()):
        err_raw = jnp.asarray(out["ERRORS"][key])
        err_mean = jnp.asarray(out["ERRORS_mean"][key])
        err_var = jnp.asarray(out["ERRORS_var"][key])
        err_max = jnp.asarray(out["ERRORS_max"][key])
        print(
            f"key={key} | raw={np.asarray(err_raw)} | "
            f"mean={float(err_mean):.6e} | var={float(err_var):.6e} | max={float(err_max):.6e}"
        )

    print("\nAggregated MC error over networks (per (N_pts, N_train)):")
    for row in np.asarray(out["pair_summary"]):
        n_pts = int(row[0])
        n_train = int(row[1])
        mean_over_nets = float(row[2])
        std_over_nets = float(row[3])
        print(
            f"(N_pts={n_pts}, N_train={n_train}) | "
            f"mean_over_networks={mean_over_nets:.6e} | std_over_networks={std_over_nets:.6e}"
        )

    print("\nAggregated train interpolation MSE over networks (per (N_pts, N_train)):")
    for row in np.asarray(out["pair_interp_summary"]):
        n_pts = int(row[0])
        n_train = int(row[1])
        mean_i = float(row[2])
        std_i = float(row[3])
        print(
            f"(N_pts={n_pts}, N_train={n_train}) | "
            f"interp_mse_mean_over_networks={mean_i:.6e} | interp_mse_std_over_networks={std_i:.6e}"
        )

