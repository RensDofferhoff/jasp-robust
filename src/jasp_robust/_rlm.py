"""Exact pure-NumPy/SciPy implementation of `MASS::rlm` (M- and MM-estimation).

Reproduces `MASS:::rlm.default` (`psi.huber`, `psi.bisquare`, `psi.hampel`,
MAD scale estimation, `method = "M"` and `method = "MM"` with S-estimator
initialization) and `MASS:::summary.rlm` (`XtX` asymptotic covariance,
Huber/bisquare `kappa`, Wald `t`-values, and `confint.default` Wald CIs).
"""

from __future__ import annotations

import itertools
import math
from typing import Any, Callable

import numpy as np
from scipy import stats

import jasp
import jasp_stats as js


def psi_huber(u: np.ndarray, k: float = 1.345, deriv: int = 0) -> np.ndarray:
    """Huber weight function (`deriv=0`) and psi derivative (`deriv=1`) matching `MASS::psi.huber`."""
    arr = np.asarray(u, dtype=np.float64)
    if deriv == 0:
        au = np.abs(arr)
        out = np.ones_like(arr)
        mask = au > k
        out[mask] = k / au[mask]
        return out
    return (np.abs(arr) <= k).astype(np.float64)


def psi_bisquare(u: np.ndarray, c: float = 4.685, deriv: int = 0) -> np.ndarray:
    """Tukey bisquare weight function (`deriv=0`) and psi derivative (`deriv=1`) matching `MASS::psi.bisquare`."""
    arr = np.asarray(u, dtype=np.float64)
    if deriv == 0:
        r = np.minimum(1.0, np.abs(arr / c))
        return (1.0 - r * r) ** 2
    t = (arr / c) ** 2
    return np.where(t < 1.0, (1.0 - t) * (1.0 - 5.0 * t), 0.0)


def psi_hampel(
    u: np.ndarray,
    a: float = 2.0,
    b: float = 4.0,
    c: float = 8.0,
    deriv: int = 0,
) -> np.ndarray:
    """Hampel three-part redescending weight function (`MASS::psi.hampel`)."""
    arr = np.asarray(u, dtype=np.float64)
    au = np.abs(arr)
    if deriv == 0:
        out = np.zeros_like(arr)
        m1 = au <= a
        m2 = (au > a) & (au <= b)
        m3 = (au > b) & (au < c)
        out[m1] = 1.0
        out[m2] = a / au[m2]
        out[m3] = (a / au[m3]) * (c - au[m3]) / (c - b)
        return out
    out = np.zeros_like(arr)
    out[au <= a] = 1.0
    m3 = (au > b) & (au < c)
    out[m3] = -a / (c - b)
    return out


def _chi_tukey(u: np.ndarray, k0: float = 1.548) -> np.ndarray:
    t = (u / k0) ** 2
    return np.where(t < 1.0, 3.0 * t - 3.0 * (t ** 2) + (t ** 3), 1.0)


def _solve_s_scale(resid: np.ndarray, p: int, k0: float = 1.548, beta: float = 0.5) -> float:
    n = len(resid)
    s = float(np.median(np.abs(resid)) / 0.6745)
    if s <= 1e-12:
        return 1e-12
    denom = (n - p) * beta
    for _ in range(50):
        s_new = s * math.sqrt(float(np.sum(_chi_tukey(resid / s, k0))) / denom)
        if abs(s_new - s) <= 1e-10 * s:
            return s_new
        s = s_new
    return s


def _s_estimator_init(
    x_mat: np.ndarray,
    y: np.ndarray,
    k0: float = 1.548,
    seed: int = 1,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Tukey S-estimator initialization matching `MASS::lqs(..., method='S', k0=1.548)`."""
    n, p = x_mat.shape
    beta = 0.5
    denom = (n - p) * beta

    # Start with OLS candidate
    coef_ls, *_ = np.linalg.lstsq(x_mat, y, rcond=None)
    r_ls = y - x_mat @ coef_ls
    best_s = _solve_s_scale(r_ls, p, k0=k0, beta=beta)
    best_coef = coef_ls.copy()

    nexact = math.comb(n, p) if n <= 200 and p <= 4 else 10_000
    if nexact < 5000 and p <= 3:
        subsets: list[Any] = list(itertools.combinations(range(n), p))
    else:
        rng = np.random.default_rng(seed)
        nsamp = min(500 * p, 3000)
        subsets = [rng.choice(n, size=p, replace=False) for _ in range(nsamp)]

    for idx_i, idx in enumerate(subsets):
        if idx_i % 100 == 0:
            jasp.check_cancelled()
        xs = x_mat[list(idx), :]
        try:
            if abs(float(np.linalg.det(xs))) < 1e-12:
                continue
            b_cand = np.linalg.solve(xs, y[list(idx)])
        except np.linalg.LinAlgError:
            continue
        r = y - x_mat @ b_cand
        # Necessary condition to improve on best_s
        if float(np.sum(_chi_tukey(r / best_s, k0))) < denom:
            s_cand = _solve_s_scale(r, p, k0=k0, beta=beta)
            if s_cand < best_s:
                best_s = s_cand
                best_coef = b_cand

    # 30 refinement steps matching MASS:::lqs.default
    resid = y - x_mat @ best_coef
    scale = best_s
    coef_ref = best_coef
    for _ in range(30):
        jasp.check_cancelled()
        w = psi_bisquare(resid / scale, c=k0, deriv=0)
        sw = np.sqrt(w)
        coef_ref, *_ = np.linalg.lstsq(x_mat * sw[:, None], y * sw, rcond=None)
        resid = y - x_mat @ coef_ref
        s2 = scale * math.sqrt(float(np.sum(_chi_tukey(resid / scale, k0))) / denom)
        if abs(s2 / scale - 1.0) < 1e-5:
            break
        scale = s2

    return coef_ref, resid, scale


def fit_rlm(
    x_mat: np.ndarray,
    y: np.ndarray,
    method: str = "huber",
    *,
    maxit: int = 20,
    acc: float = 1e-4,
    seed: int = 1,
) -> dict[str, Any]:
    """Fit a robust linear model matching `MASS::rlm` and `MASS:::summary.rlm`.

    `method` is one of `"huber"`, `"bisquare"`, `"hampel"`, or `"mm"`.
    """
    x_arr = np.asarray(x_mat, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    n, p = x_arr.shape
    if n <= p:
        raise ValueError("Not enough observations to estimate all regression parameters.")
    # Column-scale X before rank/QR/IRLS so extreme predictor scales (e.g. 1e27) match R's
    # LINPACK column-norm QR rank check and remain well-conditioned.
    col_scales = np.linalg.norm(x_arr, axis=0)
    if np.any(col_scales == 0.0) or not np.all(np.isfinite(col_scales)):
        raise ValueError("Design matrix is singular: singular fits are not supported in robust regression.")
    x_scaled = x_arr / col_scales[None, :]
    if int(np.linalg.matrix_rank(x_scaled)) < p:
        raise ValueError("Design matrix is singular: singular fits are not supported in robust regression.")

    meth = method.lower()
    if meth == "mm":
        psi_fn: Callable[..., np.ndarray] = psi_bisquare
        coef_s, resid, scale = _s_estimator_init(x_scaled, y_arr, k0=1.548, seed=seed)
        fixed_scale = True
    else:
        if meth == "bisquare":
            psi_fn = psi_bisquare
        elif meth == "hampel":
            psi_fn = psi_hampel
        else:
            psi_fn = psi_huber
        coef_s, *_ = np.linalg.lstsq(x_scaled, y_arr, rcond=None)
        resid = y_arr - x_scaled @ coef_s
        scale = float(np.median(np.abs(resid)) / 0.6745)
        fixed_scale = False

    done = False
    w = np.ones(n, dtype=np.float64)
    for _ in range(maxit):
        jasp.check_cancelled()
        testpv = resid.copy()
        if not fixed_scale:
            scale = float(np.median(np.abs(resid)) / 0.6745)
            if scale == 0.0:
                done = True
                break
        w = psi_fn(resid / scale, deriv=0)
        sw = np.sqrt(w)
        coef_s, *_ = np.linalg.lstsq(x_scaled * sw[:, None], y_arr * sw, rcond=None)
        resid = y_arr - x_scaled @ coef_s
        convi = math.sqrt(
            float(np.sum((testpv - resid) ** 2)) / max(1e-20, float(np.sum(testpv ** 2)))
        )
        if convi <= acc:
            done = True
            break

    coef = coef_s / col_scales
    fitted = x_scaled @ coef_s
    resid = y_arr - fitted

    # Exact MASS:::summary.rlm asymptotic covariance (method = "XtX")
    rdf = n - p
    if scale <= 0.0:
        se = np.full(p, float("nan"), dtype=np.float64)
        tval = np.full(p, float("nan"), dtype=np.float64)
        pval = np.full(p, float("nan"), dtype=np.float64)
    else:
        w_s = psi_fn(resid / scale, deriv=0)
        s_sq = float(np.sum((resid * w_s) ** 2)) / rdf
        psip = psi_fn(resid / scale, deriv=1)
        mn = float(np.mean(psip))
        if abs(mn) < 1e-15:
            se = np.full(p, float("nan"), dtype=np.float64)
            tval = np.full(p, float("nan"), dtype=np.float64)
            pval = np.full(p, float("nan"), dtype=np.float64)
        else:
            kappa = 1.0 + p * js.safe_var(psip, ddof=1) / (n * mn * mn)
            stddev = math.sqrt(s_sq) * (kappa / mn)
            _, r_mat = np.linalg.qr(x_scaled, mode="reduced")
            rinv = np.linalg.solve(r_mat, np.eye(p, dtype=np.float64))
            rowlen = np.sqrt(np.sum(rinv ** 2, axis=1))
            se = (rowlen * stddev) / col_scales
            tval = coef / se
            pval = 2.0 * stats.norm.sf(np.abs(tval))

    return {
        "coefficients": coef.tolist(),
        "se": se.tolist(),
        "tval": tval.tolist(),
        "pval": pval.tolist(),
        "scale": float(scale),
        "weights": w.tolist(),
        "fitted": fitted.tolist(),
        "residuals": resid.tolist(),
        "n_obs": int(n),
        "n_downweight": int(np.sum(w < 1.0)),
        "converged": bool(done),
    }
