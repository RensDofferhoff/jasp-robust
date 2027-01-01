"""Pure-NumPy/SciPy implementations of WRS2 robust statistical procedures.

Covers trimmed-mean, median, and bootstrap ANOVA (`t1way`, `t1waybt`, `t2way`,
`t3way`, `med1way`, `med2way`), post-hocs (`lincon`, `mcppb20`), AKP robust
effect size (`akp_effect`), repeated-measures & mixed ANOVA (`rmanova`,
`rmanovab`, `rmmcp`, `pairdepb`, `bwtrim`, `sppba`, `sppbb`, `sppbi`), running-
interval smoother ANCOVA (`ancova`, `ancboot`), robust correlations (`pbcor`,
`wincor`), and robust descriptive summaries (`trimmed_mean`, `winvar`, `r_mad`).
"""

from __future__ import annotations

import itertools
import math
from functools import lru_cache
from typing import Any

import numpy as np
from scipy import integrate, optimize, stats

import jasp
import jasp_stats as js


# ── Core Robust Location, Scale & Critical Value Primitives ──────────────────


def trimmed_mean(x: np.ndarray, tr: float = 0.2) -> float:
    """Compute the symmetric trimmed mean matching R `mean(x, trim = tr)`."""
    arr = np.asarray(x, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    n = len(arr)
    if n == 0:
        return float("nan")
    if tr <= 0.0:
        return float(np.mean(arr))
    if tr >= 0.5:
        return float(np.median(arr))
    xs = np.sort(arr)
    g = int(math.floor(tr * n))
    if g == 0:
        return float(np.mean(xs))
    if 2 * g >= n:
        return float(np.median(xs))
    return float(np.mean(xs[g : n - g]))


def winval(x: np.ndarray, tr: float = 0.2) -> np.ndarray:
    """Winsorize a 1D numeric array matching `WRS2::winval`."""
    arr = np.asarray(x, dtype=np.float64)
    n = len(arr)
    if n == 0 or tr <= 0.0:
        return arr.copy()
    g = int(math.floor(tr * n))
    if g == 0:
        return arr.copy()
    if 2 * g >= n:
        return np.full(n, float(np.median(arr)), dtype=np.float64)
    y = np.sort(arr)
    return np.clip(arr, y[g], y[n - 1 - g])


def winvar(x: np.ndarray, tr: float = 0.2) -> float:
    """Sample Winsorized variance matching `WRS2::winvar`."""
    arr = np.asarray(x, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if len(arr) < 2:
        return float("nan")
    return js.safe_var(winval(arr, tr), ddof=1)


def wincov(x: np.ndarray, y: np.ndarray, tr: float = 0.2) -> float:
    """Sample Winsorized covariance matching `WRS2::wincov`."""
    ax = np.asarray(x, dtype=np.float64)
    ay = np.asarray(y, dtype=np.float64)
    if len(ax) < 2:
        return float("nan")
    wx = winval(ax, tr)
    wy = winval(ay, tr)
    return js.safe_cov_pair(wx, wy, ddof=1)


def trimse(x: np.ndarray, tr: float = 0.2) -> float:
    """Standard error of the trimmed mean matching `WRS2::trimse`."""
    arr = np.asarray(x, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    n = len(arr)
    if n < 2 or tr >= 0.5:
        return float("nan")
    return math.sqrt(winvar(arr, tr)) / ((1.0 - 2.0 * tr) * math.sqrt(n))


def r_mad(x: np.ndarray) -> float:
    """Median absolute deviation matching R `stats::mad` (constant = 1.4826)."""
    arr = np.asarray(x, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if len(arr) < 2:
        return float("nan")
    med = float(np.median(arr))
    return 1.4826 * float(np.median(np.abs(arr - med)))


def robust_summary(x: np.ndarray, tr: float = 0.2) -> dict[str, Any]:
    """Compute `{n, mean, median, winsorSd, mad}` matching `descriptivesHelpers.R`."""
    arr = np.asarray(x, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    n = int(len(arr))
    return {
        "n": n,
        "mean": trimmed_mean(arr, tr) if n > 0 else None,
        "median": float(np.median(arr)) if n > 0 else None,
        "winsorSd": math.sqrt(winvar(arr, tr)) if n > 1 else None,
        "mad": r_mad(arr) if n > 1 else None,
    }


def winvar_normal_const(tr: float = 0.2) -> float:
    """Standard deviation of a symmetrically Winsorized N(0, 1) distribution (`sqrt(winvarN(tr))`)."""
    if tr <= 0.0:
        return 1.0
    if tr >= 0.5:
        return 0.0
    z = float(stats.norm.ppf(1.0 - tr))
    wvar = (1.0 - 2.0 * tr) - 2.0 * z * float(stats.norm.pdf(z)) + 2.0 * tr * z * z
    return math.sqrt(max(wvar, 0.0))


def mom_est(x: np.ndarray, bend: float = 2.24) -> float:
    """Modified one-step M-estimator matching `WRS2::mom`."""
    arr = np.asarray(x, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if len(arr) == 0:
        return float("nan")
    med = float(np.median(arr))
    m = 1.4826 * float(np.median(np.abs(arr - med)))
    if m == 0.0:
        return med
    keep = np.abs(arr - med) <= bend * m
    if not np.any(keep):
        return med
    return float(np.mean(arr[keep]))


def msmedse(x: np.ndarray) -> float:
    """McKean-Schrader squared standard error of the sample median (`WRS2::msmedse^2`)."""
    arr = np.sort(np.asarray(x, dtype=np.float64))
    n = len(arr)
    if n < 3:
        raise ValueError("At least 3 observations per group are required for median ANOVA.")
    z = float(stats.norm.ppf(0.995))
    av = round((n + 1.0) / 2.0 - z * math.sqrt(n / 4.0))
    if av < 1:
        av = 1
    top = n - av + 1
    diff = float(arr[top - 1] - arr[av - 1])
    if diff == 0.0:
        raise ValueError("Tied observations prevent computing the McKean-Schrader median standard error.")
    return (diff / (2.0 * z)) ** 2


@lru_cache(maxsize=512)
def _smm_crit_cached(alpha_r: float, c_count: int, df_r: float) -> float:
    if c_count <= 1:
        return float(stats.t.ppf(1.0 - alpha_r / 2.0, df_r))
    if df_r >= 1e5:
        return float(stats.norm.ppf((1.0 + (1.0 - alpha_r) ** (1.0 / c_count)) / 2.0))

    target = 1.0 - alpha_r
    sqrt_df = math.sqrt(df_r)
    lo_y = max(0.0, float(stats.chi.ppf(1e-11, df_r)))
    hi_y = float(stats.chi.ppf(1.0 - 1e-11, df_r))

    def cdf(q: float) -> float:
        def integrand(y: float) -> float:
            return ((2.0 * float(stats.norm.cdf(q * y / sqrt_df)) - 1.0) ** c_count) * float(
                stats.chi.pdf(y, df_r)
            )

        val, _ = integrate.quad(integrand, lo_y, hi_y, epsabs=1e-10, epsrel=1e-8, limit=100)
        return val

    # Bracket cleanly around Sidak quantile
    sidak = float(stats.t.ppf(1.0 - (1.0 - target ** (1.0 / c_count)) / 2.0, df_r))
    lo_q = max(0.1, sidak * 0.7)
    hi_q = sidak * 1.3 + 1.0
    while cdf(lo_q) > target and lo_q > 1e-4:
        lo_q *= 0.5
    while cdf(hi_q) < target and hi_q < 500.0:
        hi_q *= 1.5
    return float(optimize.brentq(lambda q: cdf(q) - target, lo_q, hi_q, xtol=1e-7))


def smm_crit(alpha: float, c_count: int, df: float) -> float:
    """Exact Studentized Maximum Modulus critical value for `c_count` comparisons and `df`."""
    df_eff = max(float(df), 1.0)
    alpha_eff = min(max(float(alpha), 1e-6), 1.0 - 1e-6)
    return _smm_crit_cached(round(alpha_eff, 6), int(c_count), round(df_eff, 4))


def _contrast_mat(m: int) -> np.ndarray:
    """Adjacent-difference contrast matrix of shape `(m - 1, m)` via `jasp_stats.build_contrast_matrix`."""
    built = js.build_contrast_matrix([str(i) for i in range(m)], "repeated")
    if built is None:
        return np.zeros((0, max(m, 0)), dtype=np.float64)
    return built[0].T.copy()


def _johansen_q_and_p(
    c_mat: np.ndarray,
    mu: np.ndarray,
    v_diag: np.ndarray,
    h_vals: np.ndarray,
) -> tuple[float, float]:
    """Johansen (1980) Wald statistic `Q` and critical-value p-value matching `WRS2::t2way`/`t3way`."""
    v_mat = np.diag(v_diag)
    r_mat = c_mat @ v_mat @ c_mat.T
    c_mu = c_mat @ mu
    q_stat = float(c_mu.T @ np.linalg.solve(r_mat, c_mu))
    p_rank = c_mat.shape[0]
    proj = v_mat @ c_mat.T @ np.linalg.solve(r_mat, c_mat)
    diag_p = np.diag(proj)
    a_full = float(np.sum((diag_p ** 2) / (h_vals - 1.0)))

    def crit(alpha: float) -> float:
        chi_q = float(stats.chi2.ppf(1.0 - alpha, p_rank))
        return chi_q + (chi_q / (2.0 * p_rank)) * a_full * (1.0 + 3.0 * chi_q / (p_rank + 2.0))

    if q_stat >= crit(0.001):
        p_val = 0.001
    elif q_stat <= crit(0.999):
        p_val = 0.999
    else:
        p_exact = float(optimize.brentq(lambda a: crit(a) - q_stat, 1e-6, 1.0 - 1e-6, xtol=1e-8))
        # WRS2 searches 0.001..0.999 in steps of 0.001 and returns first grid point >= p_exact
        p_val = min(0.999, max(0.001, math.ceil(p_exact * 1000.0) / 1000.0))
    return q_stat, p_val


# ── One-Way, Two-Way, Three-Way Robust ANOVA ─────────────────────────────────


def _t1way_core(groups: list[np.ndarray], tr: float) -> tuple[float, float, float, float]:
    j_cnt = len(groups)
    if j_cnt < 2:
        raise ValueError("One-way robust ANOVA requires at least 2 groups.")
    ns = np.array([len(g) for g in groups], dtype=np.float64)
    gs = np.floor(tr * ns).astype(int)
    hs = ns - 2.0 * gs
    if np.any(hs < 2.0):
        raise ValueError("Too few observations remain after trimming in at least one group.")
    xbar = np.array([trimmed_mean(g, tr) for g in groups], dtype=np.float64)
    sw2 = np.array([winvar(g, tr) for g in groups], dtype=np.float64)
    d = (ns - 1.0) * sw2 / (hs * (hs - 1.0))
    if np.any(d <= 0.0) or not np.all(np.isfinite(d)):
        raise ValueError("Zero Winsorized variance in at least one group.")
    w = 1.0 / d
    u = float(np.sum(w))
    xtilde = float(np.sum(w * xbar)) / u
    a_term = float(np.sum(w * (xbar - xtilde) ** 2)) / (j_cnt - 1.0)
    b_sum = float(np.sum(((1.0 - w / u) ** 2) / (hs - 1.0)))
    b_term = (2.0 * (j_cnt - 2.0) / (j_cnt * j_cnt - 1.0)) * b_sum
    f_stat = a_term / (1.0 + b_term)
    df1 = float(j_cnt - 1)
    df2 = 1.0 / ((3.0 / (j_cnt * j_cnt - 1.0)) * b_sum) if b_sum > 0.0 else float("inf")
    p_val = float(stats.f.sf(f_stat, df1, df2))
    return f_stat, df1, df2, p_val


def explanatory_effect_size(
    groups: list[np.ndarray],
    tr: float = 0.2,
    nboot: int = 100,
    seed: int = 1,
) -> tuple[float, float]:
    """Explanatory measure of effect size `xi` and variance explained `xi^2` (`WRS2::t1way`)."""
    c_tr = winvar_normal_const(tr)
    if c_tr <= 0.0:
        return float("nan"), float("nan")
    c2 = c_tr * c_tr
    ns = [len(g) for g in groups]
    n_min = min(ns)

    def _equal_n_epow(gs: list[np.ndarray]) -> float:
        xbs = np.array([trimmed_mean(g, tr) for g in gs], dtype=np.float64)
        pooled = np.concatenate(gs)
        sw2 = winvar(pooled, tr)
        if not math.isfinite(sw2) or sw2 <= 0.0:
            return float("nan")
        val = float(np.var(xbs, ddof=1)) / (sw2 / c2)
        return min(max(val, 0.0), 1.0)

    if all(n == n_min for n in ns):
        epow = _equal_n_epow(groups)
        return (math.sqrt(epow) if math.isfinite(epow) else float("nan")), epow

    rng = np.random.default_rng(seed)
    vals: list[float] = []
    for i in range(nboot):
        if i % 25 == 0:
            jasp.check_cancelled()
        sub = [
            g if len(g) == n_min else g[rng.choice(len(g), size=n_min, replace=False)]
            for g in groups
        ]
        ev = _equal_n_epow(sub)
        if math.isfinite(ev):
            vals.append(ev)
    if not vals:
        return float("nan"), float("nan")
    epow = float(np.mean(vals))
    return math.sqrt(max(0.0, epow)), epow


def t1way(groups: list[np.ndarray], tr: float = 0.2, seed: int = 1) -> dict[str, float]:
    """Heteroscedastic one-way ANOVA for trimmed means (`WRS2::t1way`)."""
    f_stat, df1, df2, p_val = _t1way_core(groups, tr)
    xi, var_exp = explanatory_effect_size(groups, tr=tr, nboot=100, seed=seed)
    return {
        "test": f_stat,
        "df1": df1,
        "df2": df2,
        "p_value": p_val,
        "effsize": xi,
        "var_explained": var_exp,
    }


def t1waybt(
    groups: list[np.ndarray],
    tr: float = 0.2,
    nboot: int = 599,
    seed: int = 1,
) -> dict[str, float]:
    """Percentile-t bootstrap one-way ANOVA for trimmed means (`WRS2::t1waybt`)."""
    f_obs, _, _, _ = _t1way_core(groups, tr)
    xi, var_exp = explanatory_effect_size(groups, tr=tr, nboot=100, seed=seed)
    centered = [g - trimmed_mean(g, tr) for g in groups]
    rng = np.random.default_rng(seed)
    f_boots: list[float] = []
    for b in range(nboot):
        if b % 25 == 0:
            jasp.check_cancelled()
        boot_grps = [cg[rng.integers(0, len(cg), size=len(cg))] for cg in centered]
        try:
            fb, _, _, _ = _t1way_core(boot_grps, tr)
            if math.isfinite(fb):
                f_boots.append(fb)
        except ValueError:
            continue
    if not f_boots:
        raise ValueError("Bootstrap one-way ANOVA failed: all resamples had zero Winsorized variance.")
    p_val = float(np.mean(np.asarray(f_boots) >= f_obs))
    return {
        "test": f_obs,
        "p_value": p_val,
        "effsize": xi,
        "var_explained": var_exp,
        "nboot_eff": float(len(f_boots)),
    }


def t2way(
    cells: list[np.ndarray],
    j_cnt: int,
    k_cnt: int,
    tr: float = 0.2,
) -> dict[str, float]:
    """Two-way heteroscedastic ANOVA for trimmed means (`WRS2::t2way`).

    `cells` must be ordered row-major over `(level_A, level_B)` of length `j_cnt * k_cnt`.
    """
    if len(cells) != j_cnt * k_cnt:
        raise ValueError("Two-way robust ANOVA requires complete non-empty cells for all factor combinations.")
    tmeans = np.empty(j_cnt * k_cnt, dtype=np.float64)
    dvars = np.empty(j_cnt * k_cnt, dtype=np.float64)
    hs = np.empty(j_cnt * k_cnt, dtype=np.float64)
    for idx, y in enumerate(cells):
        n = len(y)
        h = n - 2 * int(math.floor(tr * n))
        if h < 2:
            raise ValueError("Too few observations remain after trimming in at least one cell.")
        sw2 = winvar(y, tr)
        if not math.isfinite(sw2) or sw2 <= 0.0:
            raise ValueError("Zero Winsorized variance in at least one cell.")
        tmeans[idx] = trimmed_mean(y, tr)
        dvars[idx] = (n - 1.0) * sw2 / (h * (h - 1.0))
        hs[idx] = float(h)

    c_a = np.kron(_contrast_mat(j_cnt), np.ones((1, k_cnt)))
    c_b = np.kron(np.ones((1, j_cnt)), _contrast_mat(k_cnt))
    c_ab = np.kron(_contrast_mat(j_cnt), _contrast_mat(k_cnt))

    qa, pa = _johansen_q_and_p(c_a, tmeans, dvars, hs)
    qb, pb = _johansen_q_and_p(c_b, tmeans, dvars, hs)
    qab, pab = _johansen_q_and_p(c_ab, tmeans, dvars, hs)
    return {
        "Qa": qa,
        "A_p_value": pa,
        "Qb": qb,
        "B_p_value": pb,
        "Qab": qab,
        "AB_p_value": pab,
    }


def t3way(
    cells: list[np.ndarray],
    j_cnt: int,
    k_cnt: int,
    l_cnt: int,
    tr: float = 0.2,
) -> dict[str, float]:
    """Three-way heteroscedastic ANOVA for trimmed means (`WRS2::t3way`)."""
    total = j_cnt * k_cnt * l_cnt
    if len(cells) != total:
        raise ValueError("Three-way robust ANOVA requires complete non-empty cells.")
    tmeans = np.empty(total, dtype=np.float64)
    dvars = np.empty(total, dtype=np.float64)
    hs = np.empty(total, dtype=np.float64)
    for idx, y in enumerate(cells):
        n = len(y)
        h = n - 2 * int(math.floor(tr * n))
        if h < 2:
            raise ValueError("Too few observations remain after trimming in at least one cell.")
        sw2 = winvar(y, tr)
        if not math.isfinite(sw2) or sw2 <= 0.0:
            raise ValueError("Zero Winsorized variance in at least one cell.")
        tmeans[idx] = trimmed_mean(y, tr)
        dvars[idx] = (n - 1.0) * sw2 / (h * (h - 1.0))
        hs[idx] = float(h)

    cj, ck, cl = _contrast_mat(j_cnt), _contrast_mat(k_cnt), _contrast_mat(l_cnt)
    oj, ok, ol = np.ones((1, j_cnt)), np.ones((1, k_cnt)), np.ones((1, l_cnt))

    qa, pa = _johansen_q_and_p(np.kron(np.kron(cj, ok), ol), tmeans, dvars, hs)
    qb, pb = _johansen_q_and_p(np.kron(np.kron(oj, ck), ol), tmeans, dvars, hs)
    qc, pc = _johansen_q_and_p(np.kron(np.kron(oj, ok), cl), tmeans, dvars, hs)
    qab, pab = _johansen_q_and_p(np.kron(np.kron(cj, ck), ol), tmeans, dvars, hs)
    qac, pac = _johansen_q_and_p(np.kron(np.kron(cj, ok), cl), tmeans, dvars, hs)
    qbc, pbc = _johansen_q_and_p(np.kron(np.kron(oj, ck), cl), tmeans, dvars, hs)
    qabc, pabc = _johansen_q_and_p(np.kron(np.kron(cj, ck), cl), tmeans, dvars, hs)
    return {
        "Qa": qa,
        "A_p_value": pa,
        "Qb": qb,
        "B_p_value": pb,
        "Qc": qc,
        "C_p_value": pc,
        "Qab": qab,
        "AB_p_value": pab,
        "Qac": qac,
        "AC_p_value": pac,
        "Qbc": qbc,
        "BC_p_value": pbc,
        "Qabc": qabc,
        "ABC_p_value": pabc,
    }


def med1way(
    groups: list[np.ndarray],
    niter: int = 1000,
    alpha: float = 0.05,
    seed: int = 123,
) -> dict[str, float]:
    """Heteroscedastic one-way ANOVA for medians (`WRS2::med1way`)."""
    j_cnt = len(groups)
    if j_cnt < 2:
        raise ValueError("Median ANOVA requires at least 2 groups.")
    meds = np.array([float(np.median(g)) for g in groups], dtype=np.float64)
    v = np.array([msmedse(g) for g in groups], dtype=np.float64)
    w = 1.0 / v
    u = float(np.sum(w))
    mtilde = float(np.sum(w * meds)) / u
    f_obs = float(np.sum(w * (meds - mtilde) ** 2)) / (j_cnt - 1.0)

    # Simulate null distribution using normal samples of the same group sizes (Wilcox 2012)
    ns = [len(g) for g in groups]
    rng = np.random.default_rng(seed)
    f_sim = np.empty(niter, dtype=np.float64)
    for b in range(niter):
        if b % 50 == 0:
            jasp.check_cancelled()
        m_b = np.empty(j_cnt, dtype=np.float64)
        v_b = np.empty(j_cnt, dtype=np.float64)
        for j, nj in enumerate(ns):
            z = rng.standard_normal(nj)
            m_b[j] = float(np.median(z))
            v_b[j] = msmedse(z)
        wb = 1.0 / v_b
        ub = float(np.sum(wb))
        mt_b = float(np.sum(wb * m_b)) / ub
        f_sim[b] = float(np.sum(wb * (m_b - mt_b) ** 2)) / (j_cnt - 1.0)

    f_sorted = np.sort(f_sim)
    ic = int(round((1.0 - alpha) * niter)) - 1
    ic = max(0, min(niter - 1, ic))
    crit_val = float(f_sorted[ic])
    p_val = float(np.mean(f_sim >= f_obs))
    return {"test": f_obs, "crit_val": crit_val, "p_value": p_val}


def med2way(cells: list[np.ndarray], j_cnt: int, k_cnt: int) -> dict[str, float]:
    """Two-way heteroscedastic ANOVA for medians matching `WRS2::med2way` (Wilcox, 2012).

    `cells` must be ordered row-major over `(level_A, level_B)` of length `j_cnt * k_cnt`.
    """
    if j_cnt < 2 or k_cnt < 2:
        raise ValueError("Two-way median ANOVA requires at least 2 levels for each factor.")
    if len(cells) != j_cnt * k_cnt:
        raise ValueError("Two-way median ANOVA requires complete non-empty cells.")

    arrs = [np.asarray(y, dtype=np.float64) for y in cells]
    # Shift & scale only under extreme magnitudes so normal inputs are bit-exact with WRS2::med2way
    # while extreme-scale inputs (e.g. 1e±200) never overflow/underflow squared SEs.
    all_vals = np.concatenate(arrs)
    med_all = float(np.median(all_vals))
    spread = float(np.max(np.abs(all_vals - med_all))) if all_vals.size else 0.0
    if spread > 0.0 and (spread > 1e50 or spread < 1e-50):
        arrs = [(a - med_all) / spread for a in arrs]

    xbar = np.array([float(np.median(y)) for y in arrs], dtype=np.float64).reshape(j_cnt, k_cnt)
    d = np.array([msmedse(y) for y in arrs], dtype=np.float64).reshape(j_cnt, k_cnt)
    h = np.array([float(len(y)) for y in arrs], dtype=np.float64).reshape(j_cnt, k_cnt)

    # Main effect A (rows): Welch-James adjustment with F(J - 1, 9999999)
    r_sums = np.sum(xbar, axis=1)
    d_row_sum = np.sum(d, axis=1)
    d_row_max = np.max(d, axis=1, keepdims=True)
    d_row_scaled = d / d_row_max
    nuhat = (np.sum(d_row_scaled, axis=1) ** 2) / np.sum((d_row_scaled ** 2) / (h - 1.0), axis=1)
    r_w = 1.0 / d_row_sum
    r_w_sum = float(np.sum(r_w))
    r_hat = float(np.sum(r_w * r_sums)) / r_w_sum
    b_a = float(np.sum(((1.0 - r_w / r_w_sum) ** 2) / nuhat))
    v_a = float(np.sum(r_w * (r_sums - r_hat) ** 2)) / (
        (j_cnt - 1.0) * (1.0 + 2.0 * (j_cnt - 2.0) * b_a / (j_cnt * j_cnt - 1.0))
    )
    sig_a = float(stats.f.sf(v_a, j_cnt - 1.0, 9999999.0))

    # Main effect B (columns): Welch-James adjustment with F(K - 1, 9999999)
    w_sums = np.sum(xbar, axis=0)
    d_col_sum = np.sum(d, axis=0)
    d_col_max = np.max(d, axis=0, keepdims=True)
    d_col_scaled = d / d_col_max
    omegahat = (np.sum(d_col_scaled, axis=0) ** 2) / np.sum((d_col_scaled ** 2) / (h - 1.0), axis=0)
    w_w = 1.0 / d_col_sum
    w_w_sum = float(np.sum(w_w))
    w_hat = float(np.sum(w_w * w_sums)) / w_w_sum
    b_b = float(np.sum(((1.0 - w_w / w_w_sum) ** 2) / omegahat))
    v_b = float(np.sum(w_w * (w_sums - w_hat) ** 2)) / (
        (k_cnt - 1.0) * (1.0 + 2.0 * (k_cnt - 2.0) * b_b / (k_cnt * k_cnt - 1.0))
    )
    sig_b = float(stats.f.sf(v_b, k_cnt - 1.0, 9999999.0))

    # Interaction A x B: Wilcox (2012) weighted additive projection with chi^2((J-1)(K-1))
    d_inv = 1.0 / d
    d_row_inv = np.sum(d_inv, axis=1)
    d_col_inv = np.sum(d_inv, axis=0)
    d_inv_tot = float(np.sum(d_inv))
    col_wmean = np.sum(d_inv * xbar, axis=0) / d_col_inv
    row_wmean = np.sum(d_inv * xbar, axis=1) / d_row_inv
    grand_wmean = float(np.sum(d_inv * xbar)) / d_inv_tot
    xtil = col_wmean[None, :] + row_wmean[:, None] - grand_wmean
    v_ab = float(np.sum(d_inv * (xbar - xtil) ** 2))
    df_inter = (j_cnt - 1) * (k_cnt - 1)
    sig_ab = float(stats.chi2.sf(v_ab, df_inter))

    return {
        "Qa": v_a,
        "A_p_value": sig_a,
        "Qb": v_b,
        "B_p_value": sig_b,
        "Qab": v_ab,
        "AB_p_value": sig_ab,
    }


# ── Post-Hoc & Effect Size Procedures ────────────────────────────────────────


def lincon(
    groups: list[np.ndarray],
    tr: float = 0.2,
    alpha: float = 0.05,
) -> list[dict[str, Any]]:
    """All pairwise trimmed-mean comparisons matching `WRS2::lincon` (returns raw p-values)."""
    j_cnt = len(groups)
    if j_cnt < 2:
        raise ValueError("Post-hoc comparisons require at least 2 groups.")
    ns = [len(g) for g in groups]
    hs = [n - 2 * int(math.floor(tr * n)) for n in ns]
    if any(h < 2 for h in hs):
        raise ValueError("Too few observations remain after trimming for post-hoc comparisons.")
    xbar = [trimmed_mean(g, tr) for g in groups]
    d = [(ns[i] - 1.0) * winvar(groups[i], tr) / (hs[i] * (hs[i] - 1.0)) for i in range(j_cnt)]

    pairs = list(itertools.combinations(range(j_cnt), 2))
    c_cnt = len(pairs)
    rows: list[dict[str, Any]] = []
    for i, j in pairs:
        psi = xbar[i] - xbar[j]
        se2 = d[i] + d[j]
        if se2 <= 0.0 or not math.isfinite(se2):
            rows.append(
                {
                    "i": i,
                    "j": j,
                    "psihat": psi,
                    "se": float("nan"),
                    "df": float("nan"),
                    "t": float("nan"),
                    "p_raw": float("nan"),
                    "ci_lower": float("nan"),
                    "ci_upper": float("nan"),
                }
            )
            continue
        se = math.sqrt(se2)
        m_d = max(d[i], d[j])
        if m_d <= 0.0 or not math.isfinite(m_d):
            df = float("nan")
        else:
            r1 = d[i] / m_d
            r2 = d[j] / m_d
            df = ((r1 + r2) ** 2) / ((r1 ** 2) / (hs[i] - 1.0) + (r2 ** 2) / (hs[j] - 1.0))
        t_val = abs(psi) / se
        p_raw = float(2.0 * stats.t.sf(t_val, df))
        crit = smm_crit(alpha, c_cnt, df)
        rows.append(
            {
                "i": i,
                "j": j,
                "psihat": psi,
                "se": se,
                "df": df,
                "t": psi / se,
                "p_raw": p_raw,
                "ci_lower": psi - crit * se,
                "ci_upper": psi + crit * se,
            }
        )
    return rows


def mcppb20(
    groups: list[np.ndarray],
    tr: float = 0.2,
    nboot: int = 599,
    alpha: float = 0.05,
    seed: int = 1,
) -> list[dict[str, Any]]:
    """Percentile bootstrap pairwise trimmed-mean comparisons matching `WRS2::mcppb20`."""
    j_cnt = len(groups)
    if j_cnt < 2:
        raise ValueError("Post-hoc comparisons require at least 2 groups.")
    pairs = list(itertools.combinations(range(j_cnt), 2))
    c_cnt = len(pairs)
    xbar = [trimmed_mean(g, tr) for g in groups]

    # WRS2::mcppb20 simultaneous alpha adjustment table for alpha = 0.05
    if abs(alpha - 0.05) < 1e-6 and c_cnt <= 10:
        wrs2_alpha_map = {
            1: 0.05,
            2: 0.025,
            3: 0.0169,
            4: 0.0127,
            5: 0.0102,
            6: 0.00851,
            7: 0.0073,
            8: 0.00639,
            9: 0.00568,
            10: 0.00511,
        }
        crit_alpha = wrs2_alpha_map[c_cnt]
    else:
        crit_alpha = alpha / c_cnt

    rng = np.random.default_rng(seed)
    boot_means = np.empty((nboot, j_cnt), dtype=np.float64)
    for b in range(nboot):
        if b % 25 == 0:
            jasp.check_cancelled()
        for g_idx, g in enumerate(groups):
            sample = g[rng.integers(0, len(g), size=len(g))]
            boot_means[b, g_idx] = trimmed_mean(sample, tr)

    ilow = max(0, int(round((crit_alpha / 2.0) * nboot)))
    iup = min(nboot - 1, nboot - max(1, int(round((crit_alpha / 2.0) * nboot))))

    rows: list[dict[str, Any]] = []
    for i, j in pairs:
        psi = xbar[i] - xbar[j]
        diffs = boot_means[:, i] - boot_means[:, j]
        p_star = float(np.mean(diffs < 0.0) + 0.5 * np.mean(diffs == 0.0))
        p_val = 2.0 * min(p_star, 1.0 - p_star)
        ds = np.sort(diffs)
        rows.append(
            {
                "i": i,
                "j": j,
                "psihat": psi,
                "p_raw": p_val,
                "ci_lower": float(ds[ilow]),
                "ci_upper": float(ds[iup]),
            }
        )
    return rows


def akp_effect(
    x1: np.ndarray,
    x2: np.ndarray,
    tr: float = 0.2,
    eqvar: bool = False,
    nboot: int = 200,
    alpha: float = 0.05,
    seed: int = 1,
) -> dict[str, float]:
    """Algina-Keselman-Penfield robust standardized mean difference (`WRS2::akp.effect`)."""
    a1 = np.asarray(x1, dtype=np.float64)
    a2 = np.asarray(x2, dtype=np.float64)
    a1 = a1[np.isfinite(a1)]
    a2 = a2[np.isfinite(a2)]
    c_tr = winvar_normal_const(tr)

    def _calc(u: np.ndarray, v: np.ndarray) -> float:
        if len(u) < 2 or len(v) < 2:
            return float("nan")
        if eqvar:
            sp2 = ((len(u) - 1.0) * winvar(u, tr) + (len(v) - 1.0) * winvar(v, tr)) / (
                len(u) + len(v) - 2.0
            )
            sd = math.sqrt(sp2) if sp2 > 0.0 else float("nan")
        else:
            wv = winvar(u, tr)
            sd = math.sqrt(wv) if wv > 0.0 else float("nan")
        if not math.isfinite(sd) or sd <= 0.0:
            return float("nan")
        return c_tr * (trimmed_mean(u, tr) - trimmed_mean(v, tr)) / sd

    boot_res = js.bootstrap_ci(
        (a1, a2),
        _calc,
        n_boot=nboot,
        ci_level=1.0 - alpha,
        method="percentile",
        seed=seed,
        paired=False,
        check_cancelled=jasp.check_cancelled,
    )
    est = boot_res.estimate
    if boot_res.n_boot >= 5:
        lo, hi = boot_res.ci_lower, boot_res.ci_upper
    else:
        lo, hi = float("nan"), float("nan")
    return {"xi": est, "ci_lower": lo, "ci_upper": hi}


# ── Repeated Measures & Mixed Robust ANOVA ───────────────────────────────────


def rmanova(x_mat: np.ndarray, tr: float = 0.2) -> dict[str, float]:
    """One-way within-subjects trimmed-mean ANOVA matching `WRS2::rmanova`."""
    arr = np.asarray(x_mat, dtype=np.float64)
    n, j_cnt = arr.shape
    if j_cnt < 2 or n < 3:
        raise ValueError("Repeated measures robust ANOVA requires at least 2 levels and 3 subjects.")
    g = int(math.floor(tr * n))
    h = n - 2 * g
    if h < 2:
        raise ValueError("Too few observations remain after trimming.")
    w_mat = np.column_stack([winval(arr[:, j], tr) for j in range(j_cnt)])
    xbar = np.array([trimmed_mean(arr[:, j], tr) for j in range(j_cnt)], dtype=np.float64)
    xbar_g = float(np.mean(xbar))

    w_col = np.mean(w_mat, axis=0)
    w_row = np.mean(w_mat, axis=1)
    w_grand = float(np.mean(w_mat))
    qe = float(np.sum((w_mat - w_row[:, None] - w_col[None, :] + w_grand) ** 2))
    if qe <= 0.0:
        raise ValueError("Zero error variance in repeated measures robust ANOVA.")

    f_stat = (h * (h - 1.0) * float(np.sum((xbar - xbar_g) ** 2))) / qe

    v_cov = np.cov(w_mat, rowvar=False, ddof=1)
    v_bar = float(np.mean(v_cov))
    v_row = np.mean(v_cov, axis=1)
    vtilde = v_cov - v_row[:, None] - v_row[None, :] + v_bar
    v_scale = float(np.max(np.abs(vtilde))) if vtilde.size else 0.0
    if v_scale > 0.0 and math.isfinite(v_scale):
        vt_s = vtilde / v_scale
        denom_gg = (j_cnt - 1.0) * float(np.sum(vt_s ** 2))
        eps_gg = (float(np.trace(vt_s)) ** 2) / denom_gg if denom_gg > 0.0 else 1.0
    else:
        eps_gg = 1.0
    # Huynh-Feldt adjustment (exact WRS2::rmanova formula)
    hf_denom = (j_cnt - 1.0) * (n - 1.0 - (j_cnt - 1.0) * eps_gg)
    eps_hf = (n * (j_cnt - 1.0) * eps_gg - 2.0) / hf_denom if hf_denom > 0.0 else 1.0
    eps = min(1.0, max(1.0 / (j_cnt - 1.0), eps_hf))

    df1 = (j_cnt - 1.0) * eps
    df2 = (h - 1.0) * df1
    p_val = float(stats.f.sf(f_stat, df1, df2))
    return {"test": f_stat, "df1": df1, "df2": df2, "p_value": p_val}


def rmanovab(
    x_mat: np.ndarray,
    tr: float = 0.2,
    nboot: int = 599,
    alpha: float = 0.05,
    seed: int = 1,
) -> dict[str, float | None]:
    """Bootstrap one-way within-subjects trimmed-mean ANOVA matching `WRS2::rmanovab`."""
    arr = np.asarray(x_mat, dtype=np.float64)
    n, j_cnt = arr.shape
    obs = rmanova(arr, tr=tr)
    f_obs = obs["test"]
    centered = np.column_stack([arr[:, j] - trimmed_mean(arr[:, j], tr) for j in range(j_cnt)])
    rng = np.random.default_rng(seed)
    f_boots: list[float] = []
    for b in range(nboot):
        if b % 25 == 0:
            jasp.check_cancelled()
        idx = rng.integers(0, n, size=n)
        try:
            fb = rmanova(centered[idx, :], tr=tr)["test"]
            if math.isfinite(fb):
                f_boots.append(fb)
        except ValueError:
            continue
    if not f_boots:
        raise ValueError("Bootstrap repeated measures ANOVA failed on all resamples.")
    fs = np.sort(np.asarray(f_boots))
    ic = max(0, min(len(fs) - 1, int(round((1.0 - alpha) * len(fs))) - 1))
    crit = float(fs[ic])
    return {"test": f_obs, "crit": crit, "p_value": None}


def rmmcp(
    x_mat: np.ndarray,
    tr: float = 0.2,
    alpha: float = 0.05,
) -> list[dict[str, Any]]:
    """Within-subjects pairwise trimmed-mean comparisons matching `WRS2::rmmcp`."""
    arr = np.asarray(x_mat, dtype=np.float64)
    n, j_cnt = arr.shape
    g = int(math.floor(tr * n))
    h = n - 2 * g
    if h < 2:
        raise ValueError("Too few observations remain after trimming for repeated-measures post-hoc.")
    pairs = list(itertools.combinations(range(j_cnt), 2))
    c_cnt = len(pairs)
    crit = float(stats.t.ppf(1.0 - alpha / (2.0 * c_cnt), h - 1))

    rows: list[dict[str, Any]] = []
    for i, j in pairs:
        diff = arr[:, i] - arr[:, j]
        psi = trimmed_mean(diff, tr)
        se = trimse(diff, tr)
        if not math.isfinite(se) or se <= 0.0:
            p_raw = 0.0 if abs(psi) > 0.0 else 1.0
            lo, hi = psi, psi
        else:
            p_raw = float(2.0 * stats.t.sf(abs(psi / se), h - 1))
            lo = psi - crit * se
            hi = psi + crit * se
        rows.append(
            {
                "i": i,
                "j": j,
                "psihat": psi,
                "se": se,
                "ci_lower": lo,
                "ci_upper": hi,
                "p_raw": p_raw,
            }
        )
    return rows


def pairdepb(
    x_mat: np.ndarray,
    tr: float = 0.2,
    nboot: int = 599,
    alpha: float = 0.05,
    seed: int = 1,
) -> list[dict[str, Any]]:
    """Bootstrap within-subjects pairwise trimmed-mean comparisons matching `WRS2::pairdepb`."""
    arr = np.asarray(x_mat, dtype=np.float64)
    n, j_cnt = arr.shape
    pairs = list(itertools.combinations(range(j_cnt), 2))
    c_cnt = len(pairs)
    diffs = np.column_stack([arr[:, i] - arr[:, j] for i, j in pairs])
    psihats = np.array([trimmed_mean(diffs[:, c], tr) for c in range(c_cnt)], dtype=np.float64)
    ses = np.array([trimse(diffs[:, c], tr) for c in range(c_cnt)], dtype=np.float64)
    t_obs = np.where(ses > 0.0, np.abs(psihats / ses), np.inf)

    centered = diffs - psihats[None, :]
    rng = np.random.default_rng(seed)
    t_boot = np.empty((nboot, c_cnt), dtype=np.float64)
    for b in range(nboot):
        if b % 25 == 0:
            jasp.check_cancelled()
        idx = rng.integers(0, n, size=n)
        sub = centered[idx, :]
        for c in range(c_cnt):
            sc = trimse(sub[:, c], tr)
            if math.isfinite(sc) and sc > 0.0:
                t_boot[b, c] = abs(trimmed_mean(sub[:, c], tr)) / sc
            else:
                t_boot[b, c] = 0.0

    t_max = np.max(t_boot, axis=1)
    t_max_s = np.sort(t_max)
    ic = max(0, min(nboot - 1, int(round((1.0 - alpha) * nboot)) - 1))
    crit = float(t_max_s[ic])

    rows: list[dict[str, Any]] = []
    for c, (i, j) in enumerate(pairs):
        psi = float(psihats[c])
        se = float(ses[c])
        p_raw = float(np.mean(t_boot[:, c] >= t_obs[c])) if math.isfinite(t_obs[c]) else 0.0
        rows.append(
            {
                "i": i,
                "j": j,
                "psihat": psi,
                "se": se,
                "ci_lower": psi - crit * se if math.isfinite(se) else float("nan"),
                "ci_upper": psi + crit * se if math.isfinite(se) else float("nan"),
                "p_raw": p_raw,
            }
        )
    return rows


def bwtrim(groups_x: list[np.ndarray], tr: float = 0.2) -> dict[str, Any]:
    """Between-by-within trimmed-mean mixed ANOVA matching `WRS2::bwtrim`."""
    j_cnt = len(groups_x)
    if j_cnt < 2:
        raise ValueError("Mixed robust ANOVA requires at least 2 between-subjects groups.")
    k_cnt = groups_x[0].shape[1]
    if k_cnt < 2:
        raise ValueError("Mixed robust ANOVA requires at least 2 within-subjects levels.")

    tmeans_list: list[np.ndarray] = []
    v_blocks: list[np.ndarray] = []
    hs: list[int] = []
    for xj in groups_x:
        nj = xj.shape[0]
        gj = int(math.floor(tr * nj))
        hj = nj - 2 * gj
        if hj < 2:
            raise ValueError("Too few observations remain after trimming in at least one group.")
        hs.append(hj)
        tmeans_list.append(np.array([trimmed_mean(xj[:, k], tr) for k in range(k_cnt)], dtype=np.float64))
        wj = np.column_stack([winval(xj[:, k], tr) for k in range(k_cnt)])
        cov_w = np.cov(wj, rowvar=False, ddof=1)
        v_blocks.append((nj - 1.0) * cov_w / (hj * (hj - 1.0)))

    mu = np.concatenate(tmeans_list)
    v_mat = np.zeros((j_cnt * k_cnt, j_cnt * k_cnt), dtype=np.float64)
    for j, vj in enumerate(v_blocks):
        v_mat[j * k_cnt : (j + 1) * k_cnt, j * k_cnt : (j + 1) * k_cnt] = vj

    c_a = np.kron(_contrast_mat(j_cnt), np.ones((1, k_cnt)))
    c_b = np.kron(np.ones((1, j_cnt)), _contrast_mat(k_cnt))
    c_ab = np.kron(_contrast_mat(j_cnt), _contrast_mat(k_cnt))

    out: dict[str, Any] = {}
    for prefix, c_mat in [("A", c_a), ("B", c_b), ("AB", c_ab)]:
        r_mat = c_mat @ v_mat @ c_mat.T
        c_mu = c_mat @ mu
        q_stat = float(c_mu.T @ np.linalg.solve(r_mat, c_mu))
        m_mat = v_mat @ c_mat.T @ np.linalg.solve(r_mat, c_mat)
        a_val = 0.0
        for j in range(j_cnt):
            mj = m_mat[j * k_cnt : (j + 1) * k_cnt, j * k_cnt : (j + 1) * k_cnt]
            a_val += (float(np.trace(mj @ mj)) + float(np.trace(mj)) ** 2) / (hs[j] - 1.0)
        a_val *= 0.5
        df1 = float(c_mat.shape[0])
        c_scale = df1 + 2.0 * a_val - 6.0 * a_val / (df1 + 2.0)
        f_stat = q_stat / c_scale
        df2 = df1 * (df1 + 2.0) / (3.0 * a_val) if a_val > 0.0 else float("inf")
        p_val = float(stats.f.sf(f_stat, df1, df2))
        out[f"Q{prefix.lower()}"] = f_stat
        out[f"{prefix}_df"] = (df1, df2)
        out[f"{prefix}_p_value"] = p_val
    return out


def _multivariate_bootstrap_pvalue(boot_mat: np.ndarray) -> float:
    """Bootstrap p-value for H0: psi = 0 using Mahalanobis depth (`WRS2::pbadepth` / `sppba/b/i`)."""
    nboot, d = boot_mat.shape
    if d == 1:
        col = boot_mat[:, 0]
        p_star = float(np.mean(col < 0.0) + 0.5 * np.mean(col == 0.0))
        return 2.0 * min(p_star, 1.0 - p_star)
    center = np.mean(boot_mat, axis=0)
    cov = np.cov(boot_mat, rowvar=False, ddof=1)
    # Regularize gently if singular
    cov_reg = cov + 1e-12 * np.eye(d)
    inv_cov = np.linalg.pinv(cov_reg)
    diff_b = boot_mat - center[None, :]
    d_boot = np.einsum("ij,jk,ik->i", diff_b, inv_cov, diff_b)
    d_zero = float(center @ inv_cov @ center)
    return float(np.mean(d_boot >= d_zero))


def sppba_sppbb_sppbi(
    groups_x: list[np.ndarray],
    nboot: int = 599,
    seed: int = 1,
) -> dict[str, dict[str, float]]:
    """Bootstrap mixed-design M-estimator tests matching `WRS2::sppba`, `sppbb`, `sppbi`."""
    j_cnt = len(groups_x)
    k_cnt = groups_x[0].shape[1]
    j_pairs = list(itertools.combinations(range(j_cnt), 2))
    k_pairs = list(itertools.combinations(range(k_cnt), 2))

    def _stats_for(gs: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        # A (between): pairwise diffs of average cell MOM across within levels
        a_means = np.array(
            [float(np.mean([mom_est(g[:, k]) for k in range(k_cnt)])) for g in gs],
            dtype=np.float64,
        )
        psi_a = np.array([a_means[i] - a_means[j] for i, j in j_pairs], dtype=np.float64)
        # B (within): pooled MOM of pairwise within-subject differences
        pooled = np.vstack(gs)
        psi_b = np.array([mom_est(pooled[:, k1] - pooled[:, k2]) for k1, k2 in k_pairs], dtype=np.float64)
        # AB (interaction): pairwise between diffs of within-subject difference MOMs
        cell_diffs = [
            [mom_est(g[:, k1] - g[:, k2]) for k1, k2 in k_pairs]
            for g in gs
        ]
        psi_ab = np.array(
            [cell_diffs[i][c] - cell_diffs[j][c] for i, j in j_pairs for c in range(len(k_pairs))],
            dtype=np.float64,
        )
        return psi_a, psi_b, psi_ab

    obs_a, obs_b, obs_ab = _stats_for(groups_x)
    rng = np.random.default_rng(seed)
    boot_a = np.empty((nboot, len(obs_a)), dtype=np.float64)
    boot_b = np.empty((nboot, len(obs_b)), dtype=np.float64)
    boot_ab = np.empty((nboot, len(obs_ab)), dtype=np.float64)
    for b in range(nboot):
        if b % 25 == 0:
            jasp.check_cancelled()
        gs_b = [g[rng.integers(0, len(g), size=len(g)), :] for g in groups_x]
        ba, bb, bab = _stats_for(gs_b)
        boot_a[b] = ba
        boot_b[b] = bb
        boot_ab[b] = bab

    return {
        "between": {"test": float(obs_a[0]), "p_value": _multivariate_bootstrap_pvalue(boot_a)},
        "within": {"test": float(obs_b[0]), "p_value": _multivariate_bootstrap_pvalue(boot_b)},
        "interaction": {"test": float(obs_ab[0]), "p_value": _multivariate_bootstrap_pvalue(boot_ab)},
    }


# ── Robust ANCOVA (Running Interval Smoother) ────────────────────────────────


def _near_mask(x: np.ndarray, pt: float, fr: float = 1.0) -> np.ndarray:
    m = r_mad(x)
    if not math.isfinite(m) or m <= 0.0:
        sd = js.safe_std(x, ddof=1) if len(x) > 1 else 0.0
        m = sd if (math.isfinite(sd) and sd > 0.0) else 1e-12
    return np.abs(x - pt) <= fr * m


def _select_ancova_eval_pts(
    x1: np.ndarray,
    x2: np.ndarray,
    fr1: float = 1.0,
    fr2: float = 1.0,
    min_n: int = 12,
) -> np.ndarray:
    """Select 5 default design points matching `WRS2::ancova` / `WRS2::ancboot`."""
    x1s = np.sort(x1)
    n1s = np.array([int(np.sum(_near_mask(x1, float(pt), fr1))) for pt in x1s])
    n2s = np.array([int(np.sum(_near_mask(x2, float(pt), fr2))) for pt in x1s])
    ok = np.where((n1s >= min_n) & (n2s >= min_n))[0]
    if len(ok) == 0:
        raise ValueError(
            "No covariate design points have enough nearby observations (at least 12 in each group) for robust ANCOVA."
        )
    # 1-based floor indexing matching WRS2::ancova
    i1 = int(ok[0]) + 1
    i5 = int(ok[-1]) + 1
    i3 = (i1 + i5) // 2
    i2 = (i1 + i3) // 2
    i4 = (i3 + i5) // 2
    idxs = [i1 - 1, i2 - 1, i3 - 1, i4 - 1, i5 - 1]
    return x1s[idxs]


def _yuen_two_sample(y1: np.ndarray, y2: np.ndarray, tr: float = 0.2) -> tuple[float, float, float, float, float]:
    n1, n2 = len(y1), len(y2)
    h1 = n1 - 2 * int(math.floor(tr * n1))
    h2 = n2 - 2 * int(math.floor(tr * n2))
    if h1 < 2 or h2 < 2:
        raise ValueError("Too few observations remain after trimming at a covariate design point.")
    d1 = (n1 - 1.0) * winvar(y1, tr) / (h1 * (h1 - 1.0))
    d2 = (n2 - 1.0) * winvar(y2, tr) / (h2 * (h2 - 1.0))
    diff = trimmed_mean(y1, tr) - trimmed_mean(y2, tr)
    se2 = d1 + d2
    if se2 <= 0.0 or not math.isfinite(se2):
        return diff, float("nan"), float("nan"), float("nan"), float("nan")
    se = math.sqrt(se2)
    m_d = max(d1, d2)
    if m_d <= 0.0 or not math.isfinite(m_d):
        return diff, se, float("nan"), float("nan"), float("nan")
    r1 = d1 / m_d
    r2 = d2 / m_d
    df = ((r1 + r2) ** 2) / ((r1 ** 2) / (h1 - 1.0) + (r2 ** 2) / (h2 - 1.0))
    t_signed = diff / se
    p_val = float(2.0 * stats.t.sf(abs(t_signed), df))
    return diff, se, df, t_signed, p_val


def ancova(
    x1: np.ndarray,
    y1: np.ndarray,
    x2: np.ndarray,
    y2: np.ndarray,
    tr: float = 0.2,
    fr1: float = 1.0,
    fr2: float = 1.0,
    alpha: float = 0.05,
) -> list[dict[str, Any]]:
    """Running-interval smoother ANCOVA matching `WRS2::ancova`."""
    pts = _select_ancova_eval_pts(x1, x2, fr1=fr1, fr2=fr2)
    n_pts = len(pts)
    rows: list[dict[str, Any]] = []
    for pt in pts:
        m1 = _near_mask(x1, float(pt), fr1)
        m2 = _near_mask(x2, float(pt), fr2)
        yy1, yy2 = y1[m1], y2[m2]
        diff, se, df, t_signed, p_val = _yuen_two_sample(yy1, yy2, tr=tr)
        if math.isfinite(se) and math.isfinite(df):
            crit = smm_crit(alpha, n_pts, df)
            ci_lo = diff - crit * se
            ci_hi = diff + crit * se
        else:
            ci_lo, ci_hi = float("nan"), float("nan")
        rows.append(
            {
                "covariate": float(pt),
                "n1": int(len(yy1)),
                "n2": int(len(yy2)),
                "trDiff": diff,
                "se": se,
                "ciLower": ci_lo,
                "ciUpper": ci_hi,
                "test": abs(t_signed) if math.isfinite(t_signed) else float("nan"),
                "p": p_val,
            }
        )
    return rows


def ancboot(
    x1: np.ndarray,
    y1: np.ndarray,
    x2: np.ndarray,
    y2: np.ndarray,
    tr: float = 0.2,
    fr1: float = 1.0,
    fr2: float = 1.0,
    nboot: int = 599,
    alpha: float = 0.05,
    seed: int = 1,
) -> list[dict[str, Any]]:
    """Bootstrap running-interval smoother ANCOVA matching `WRS2::ancboot`."""
    pts = _select_ancova_eval_pts(x1, x2, fr1=fr1, fr2=fr2)
    n_pts = len(pts)
    local_data: list[tuple[np.ndarray, np.ndarray, float, float, float]] = []
    for pt in pts:
        m1 = _near_mask(x1, float(pt), fr1)
        m2 = _near_mask(x2, float(pt), fr2)
        yy1, yy2 = y1[m1], y2[m2]
        diff, se, _, t_signed, _ = _yuen_two_sample(yy1, yy2, tr=tr)
        local_data.append((yy1, yy2, diff, se, t_signed))

    rng = np.random.default_rng(seed)
    t_boot = np.zeros((nboot, n_pts), dtype=np.float64)
    for k, (yy1, yy2, _, _, _) in enumerate(local_data):
        c1 = yy1 - trimmed_mean(yy1, tr)
        c2 = yy2 - trimmed_mean(yy2, tr)
        n1, n2 = len(c1), len(c2)
        for b in range(nboot):
            if b % 50 == 0:
                jasp.check_cancelled()
            s1 = c1[rng.integers(0, n1, size=n1)]
            s2 = c2[rng.integers(0, n2, size=n2)]
            try:
                _, _, _, tb, _ = _yuen_two_sample(s1, s2, tr=tr)
                t_boot[b, k] = abs(tb) if math.isfinite(tb) else 0.0
            except ValueError:
                t_boot[b, k] = 0.0

    t_max = np.sort(np.max(t_boot, axis=1))
    ic = max(0, min(nboot - 1, int(round((1.0 - alpha) * nboot)) - 1))
    crit = float(t_max[ic])

    rows: list[dict[str, Any]] = []
    for k, pt in enumerate(pts):
        yy1, yy2, diff, se, t_signed = local_data[k]
        p_val = float(np.mean(t_boot[:, k] >= abs(t_signed))) if math.isfinite(t_signed) else float("nan")
        ci_lo = diff - crit * se if math.isfinite(se) else float("nan")
        ci_hi = diff + crit * se if math.isfinite(se) else float("nan")
        rows.append(
            {
                "covariate": float(pt),
                "n1": int(len(yy1)),
                "n2": int(len(yy2)),
                "trDiff": diff,
                "se": None,
                "ciLower": ci_lo,
                "ciUpper": ci_hi,
                "test": t_signed,
                "p": p_val,
            }
        )
    return rows


# ── Robust Correlations ──────────────────────────────────────────────────────


def pbcor(x: np.ndarray, y: np.ndarray, beta: float = 0.2) -> dict[str, float | int]:
    """Percentage bend correlation matching `WRS2::pbcor`."""
    ax = np.asarray(x, dtype=np.float64)
    ay = np.asarray(y, dtype=np.float64)
    mask = np.isfinite(ax) & np.isfinite(ay)
    ax, ay = ax[mask], ay[mask]
    n = int(len(ax))
    if n < 3:
        raise ValueError("Percentage bend correlation requires at least 3 complete observations.")
    m = int(math.floor((1.0 - beta) * n))
    m = max(1, min(n, m))

    def _bend_scores(v: np.ndarray) -> np.ndarray:
        med = float(np.median(v))
        omhat = float(np.sort(np.abs(v - med))[m - 1])
        if omhat <= 0.0:
            raise ValueError("Zero scale (excessive ties) in percentage bend correlation.")
        psi = (v - med) / omhat
        i1 = int(np.sum(psi < -1.0))
        i2 = int(np.sum(psi > 1.0))
        denom = n - i1 - i2
        if denom <= 0:
            raise ValueError("All observations fall outside bending threshold.")
        sx = float(np.sum(v[(psi >= -1.0) & (psi <= 1.0)]))
        pbos = (omhat * (i2 - i1) + sx) / denom
        return np.clip((v - pbos) / omhat, -1.0, 1.0)

    a = _bend_scores(ax)
    b = _bend_scores(ay)
    denom = math.sqrt(float(np.sum(a * a)) * float(np.sum(b * b)))
    if denom <= 0.0:
        raise ValueError("Zero variance after percentage bending.")
    r = max(-1.0, min(1.0, float(np.sum(a * b)) / denom))
    if abs(r) >= 1.0:
        t_stat = math.copysign(float("inf"), r)
        p_val = 0.0
    else:
        t_stat = r * math.sqrt((n - 2.0) / (1.0 - r * r))
        p_val = float(2.0 * stats.t.sf(abs(t_stat), df=n - 2))
    return {"cor": r, "test": t_stat, "p_value": p_val, "n": n}


def wincor(x: np.ndarray, y: np.ndarray, tr: float = 0.2) -> dict[str, float | int]:
    """Winsorized correlation matching `WRS2::wincor`."""
    ax = np.asarray(x, dtype=np.float64)
    ay = np.asarray(y, dtype=np.float64)
    mask = np.isfinite(ax) & np.isfinite(ay)
    ax, ay = ax[mask], ay[mask]
    n = int(len(ax))
    if n < 3:
        raise ValueError("Winsorized correlation requires at least 3 complete observations.")
    g = int(math.floor(tr * n))
    h = n - 2 * g
    if h < 3:
        raise ValueError("Too few observations remain after Winsorizing for correlation test.")
    wx = winval(ax, tr)
    wy = winval(ay, tr)
    sx = js.safe_std(wx, ddof=1)
    sy = js.safe_std(wy, ddof=1)
    if not (math.isfinite(sx) and math.isfinite(sy)) or sx <= 0.0 or sy <= 0.0:
        raise ValueError("Zero Winsorized variance in at least one variable.")
    r = max(-1.0, min(1.0, js.safe_corrcoef_pair(wx, wy)))
    if abs(r) >= 1.0:
        t_stat = math.copysign(float("inf"), r)
        p_val = 0.0
    else:
        t_stat = r * math.sqrt((n - 2.0) / (1.0 - r * r))
        p_val = float(2.0 * stats.t.sf(abs(t_stat), df=h - 2))
    return {"cor": r, "test": t_stat, "p_value": p_val, "n": n}
