# --- cell 1 ---
# import numpy as np
# from sklearn.linear_model import LassoCV
# 
# def recover(X, y, groups):
    # """Return an estimate of the length-D coefficient vector w with y ~ X @ w.
# 
    # X: (N, D) sensing matrix with N < D, y: (N,) measurements,
    # groups: (D,) int array, groups[j] is the group of coefficient j.
    # """
    # # Minimum-norm least squares: fits y exactly, but spreads the signal over every coefficient.
    # col_norms = np.linalg.norm(X, axis=0)
    # col_norms = np.where(col_norms > 0, col_norms, 1.0)
    # X_norm = X / col_norms # We do norm here, and in the final w, we denorm.
    # 
    # coef_norm = LassoCV(cv=5, fit_intercept=False).fit(X_norm, y).coef_
    # 
    # support = np.flatnonzero(np.abs(coef_norm) > 1e-8)
    # w_hat = np.zeros(X.shape[1], dtype=float)
    # if len(support) > 0:
        # # Only run OLS on the indices kept nonzero.
        # w_sub, _, _, _ = np.linalg.lstsq(X[:, support], y, rcond=None)
        # # Only fill the support slots
        # w_hat[support] = w_sub
    # else:
        # w_hat = coef_norm / col_norms
    # 
    # return w_hat
    # # return np.linalg.pinv(X) @ y

import time
import numpy as np
from sklearn.linear_model import lasso_path


def _precondition_spiked_svd(X_norm, y, spike_mult=2.5):
    U, s, _ = np.linalg.svd(X_norm, full_matrices=False)
    med_s = np.median(s)
    tau = spike_mult * med_s
    if np.max(s) <= tau:
        return X_norm, y
    shrink = np.minimum(1.0, med_s / np.maximum(s, 1e-12))
    mask = s > tau
    U_sp = U[:, mask]
    d = 1.0 - shrink[mask]
    X_pre = X_norm - U_sp @ (d[:, None] * (U_sp.T @ X_norm))
    y_pre = y - U_sp @ (d * (U_sp.T @ y))
    cn = np.linalg.norm(X_pre, axis=0)
    cn = np.where(cn > 0, cn, 1.0)
    return X_pre / cn, y_pre


def _sparse_group_fista_supports(X_s, y_s, groups, n_steps=22):
    N, D = X_s.shape
    uniq_g, counts = np.unique(groups, return_counts=True)
    n_g = len(uniq_g)
    is_contig_equal = (
        np.all(counts == counts[0])
        and np.array_equal(groups, np.repeat(np.arange(n_g), counts[0]))
    )
    if not is_contig_equal:
        return []

    g_size = int(counts[0])
    s_max = np.linalg.norm(X_s, ord=2)
    step = 1.0 / ((s_max * s_max) / N + 1e-12)
    lam_max = float(np.max(np.abs(X_s.T @ y_s)) / N)
    if lam_max <= 0:
        return []

    supports = []
    max_k = int(0.65 * N)
    for alpha_mix in (0.35, 0.65):
        lams = np.geomspace(lam_max * 0.85, lam_max * 2e-3, n_steps)
        w = np.zeros(D)
        z = w.copy()
        t = 1.0
        for lam in lams:
            l1 = alpha_mix * lam * step
            l2 = (1.0 - alpha_mix) * lam * np.sqrt(g_size) * step
            for _ in range(35):
                grad = (X_s.T @ (X_s @ z - y_s)) / N
                v = z - step * grad
                v = np.sign(v) * np.maximum(np.abs(v) - l1, 0.0)
                V_g = v.reshape(n_g, g_size)
                g_norms = np.linalg.norm(V_g, axis=1, keepdims=True)
                scale = np.maximum(0.0, 1.0 - l2 / np.maximum(g_norms, 1e-12))
                w_next = (V_g * scale).ravel()
                t_next = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * t * t))
                z = w_next + ((t - 1.0) / t_next) * (w_next - w)
                w = w_next
                t = t_next
            supp = np.flatnonzero(np.abs(w) > 1e-7)
            if len(supp) > max_k:
                break
            if len(supp) > 0:
                supports.append(supp)
    return supports


def _debias_ridge(X_sub, y, lam_rel=1e-6):
    k = X_sub.shape[1]
    G = X_sub.T @ X_sub
    scale = np.trace(G) / max(1, k)
    G.flat[:: k + 1] += max(lam_rel * scale, 1e-12)
    return np.linalg.solve(G, X_sub.T @ y)


def _select_ebic(X, y, cand_supports, gamma=0.12):
    N, D = X.shape
    rss0 = float(np.dot(y, y))
    if rss0 <= 0.0:
        return np.zeros(D, dtype=np.float64)
    pen_per_var = np.log(N) + 2.0 * gamma * np.log(D)
    best_ebic = N * np.log(rss0 / N)
    best_w = np.zeros(D, dtype=np.float64)
    seen = set()
    for supp in cand_supports:
        key = supp.tobytes()
        if key in seen:
            continue
        seen.add(key)
        X_s = X[:, supp]
        w_s = _debias_ridge(X_s, y, lam_rel=1e-6)
        r = y - X_s @ w_s
        rss = max(float(np.dot(r, r)), 1e-30)
        ebic = N * np.log(rss / N) + len(supp) * pen_per_var
        if ebic < best_ebic:
            best_ebic = ebic
            best_w = np.zeros(D, dtype=np.float64)
            best_w[supp] = w_s
    return best_w


def recover(X, y, groups):
    """Return an estimate of the length-D coefficient vector w with y ~ X @ w."""
    t_start = time.perf_counter()
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64).ravel()
    groups = np.asarray(groups)
    N, D = X.shape

    col_norms = np.linalg.norm(X, axis=0)
    col_norms = np.where(col_norms > 0, col_norms, 1.0)
    X_norm = X / col_norms
    X_work, y_work = _precondition_spiked_svd(X_norm, y)

    max_k = int(0.65 * N)
    cand_supports = []

    # Pass 1: Lasso path extending deeper into dense/compressible regimes
    _, coefs, _ = lasso_path(
        X_work, y_work, eps=1.5e-4, n_alphas=55, max_iter=1000, tol=2e-4
    )
    for idx in range(coefs.shape[1]):
        supp = np.flatnonzero(np.abs(coefs[:, idx]) > 1e-8)
        if 0 < len(supp) <= max_k:
            cand_supports.append(supp)

    # Group-aware FISTA path when contiguous groups are present
    n_groups = len(np.unique(groups))
    if 1 < n_groups < D and (time.perf_counter() - t_start) < 12.0:
        cand_supports.extend(
            _sparse_group_fista_supports(X_work, y_work, groups, n_steps=22)
        )

    w1 = _select_ebic(X, y, cand_supports, gamma=0.12)

    # Pass 2: Iteratively Reweighted L1 (IRL1) to recover weak-norm spikes
    w1_norm = np.abs(w1) * col_norms
    if np.max(w1_norm) > 0 and (time.perf_counter() - t_start) < 12.0:
        nz = w1_norm[w1_norm > 0]
        tau = 0.05 * float(np.median(nz))
        rew = (w1_norm + max(tau, 1e-6)) ** 0.7
        rew /= np.mean(rew)
        _, coefs2, _ = lasso_path(
            X_work * rew, y_work, eps=2e-4, n_alphas=40, max_iter=900, tol=2e-4
        )
        for idx in range(coefs2.shape[1]):
            supp = np.flatnonzero(np.abs(coefs2[:, idx]) > 1e-8)
            if 0 < len(supp) <= max_k:
                cand_supports.append(supp)
        w1 = _select_ebic(X, y, cand_supports, gamma=0.12)

    return w1