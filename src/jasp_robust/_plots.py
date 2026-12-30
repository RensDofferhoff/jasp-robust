"""Theme-free Vega-Lite v6 plots for `jasp-robust` built on `jasp_graphs` and Altair."""

from __future__ import annotations

import math
from typing import Any, Sequence

import altair as alt
import numpy as np
import polars as pl

import jasp_graphs as jg
import jasp_stats as js


def compute_interval_stats(
    values: np.ndarray,
    *,
    error_bar_type: str = "ci",
    ci_level: float = 0.95,
    morey_factor: float = 1.0,
) -> tuple[float, float, float]:
    """Compute `(mean, lower, upper)` matching `jaspTTests::.summarySE`."""
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    n = len(arr)
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    mean, sd = js.safe_mean_and_std(arr, ddof=1)
    if n < 2:
        return mean, mean, mean
    se = sd / math.sqrt(n) * morey_factor
    if error_bar_type == "se":
        return mean, mean - se, mean + se
    lo, hi = js.t_ci(mean, se, df=float(n - 1), ci_level=ci_level)
    return mean, (float("nan") if lo is None else lo), (float("nan") if hi is None else hi)


def build_descriptives_interval_plot(
    x_vals: Sequence[str],
    y_vals: np.ndarray,
    *,
    x_order: Sequence[str],
    x_label: str,
    y_label: str,
    series_vals: Sequence[str] | None = None,
    series_order: Sequence[str] | None = None,
    series_label: str = "Group",
    show_error_bars: bool = True,
    error_bar_type: str = "ci",
    ci_level: float = 0.95,
    norm_y_vals: np.ndarray | None = None,
    morey_factor: float = 1.0,
) -> alt.LayerChart | alt.Chart:
    """Build single-series or multi-series Descriptives Plot with exact factor ordering."""
    interval_label = (
        f"{round(ci_level * 100)}% CI" if error_bar_type == "ci" else "SE"
    ) if show_error_bars else ""
    x_arr = np.asarray([str(v) for v in x_vals], dtype=object)
    y_arr = np.asarray(y_vals, dtype=np.float64)
    err_arr = np.asarray(norm_y_vals, dtype=np.float64) if norm_y_vals is not None else y_arr

    if series_vals is None:
        groups: list[str] = []
        means: list[float] = []
        lows: list[float] = []
        highs: list[float] = []
        for lv in x_order:
            mask = x_arr == lv
            sub_y = y_arr[mask]
            sub_y = sub_y[np.isfinite(sub_y)]
            if len(sub_y) == 0:
                continue
            mean = float(np.mean(sub_y))
            if show_error_bars:
                _, lo, hi = compute_interval_stats(
                    err_arr[mask],
                    error_bar_type=error_bar_type,
                    ci_level=ci_level,
                    morey_factor=morey_factor,
                )
                # Center normalized error bar width on raw cell mean
                half = 0.5 * (hi - lo)
                lo, hi = mean - half, mean + half
            else:
                lo, hi = mean, mean
            groups.append(lv)
            means.append(mean)
            lows.append(lo)
            highs.append(hi)

        if not show_error_bars:
            df = pl.DataFrame({"group": groups, "estimate": means})
            x_enc = alt.X("group:N", sort=list(x_order), title=jg.decode_label(x_label))
            y_enc = alt.Y("estimate:Q", title=jg.decode_label(y_label), scale=alt.Scale(zero=False))
            line = alt.Chart(df).mark_line(clip=True).encode(x=x_enc, y=y_enc)
            pts = (
                alt.Chart(df)
                .mark_point(filled=True, size=64, clip=True)
                .encode(
                    x=x_enc,
                    y=y_enc,
                    tooltip=[
                        alt.Tooltip("group:N", title=jg.decode_label(x_label)),
                        alt.Tooltip("estimate:Q", format=".3f", title=jg.decode_label(y_label)),
                    ],
                )
            )
            return alt.layer(line, pts).properties(width=440, height=300)

        return jg.descriptives_interval(
            groups=groups,
            estimates=means,
            ci_lower=lows,
            ci_upper=highs,
            group_order=list(x_order),
            group_label=jg.decode_label(x_label),
            value_label=jg.decode_label(y_label),
            interval_label=interval_label,
            connect_groups=True,
            width=440,
            height=300,
        )

    s_arr = np.asarray([str(v) for v in series_vals], dtype=object)
    s_ord = list(series_order) if series_order is not None else sorted(set(s_arr.tolist()))
    xs_out: list[str] = []
    ss_out: list[str] = []
    means_out: list[float] = []
    lows_out: list[float] = []
    highs_out: list[float] = []
    for slv in s_ord:
        for xlv in x_order:
            mask = (x_arr == xlv) & (s_arr == slv)
            sub_y = y_arr[mask]
            sub_y = sub_y[np.isfinite(sub_y)]
            if len(sub_y) == 0:
                continue
            mean = float(np.mean(sub_y))
            if show_error_bars:
                _, lo, hi = compute_interval_stats(
                    err_arr[mask],
                    error_bar_type=error_bar_type,
                    ci_level=ci_level,
                    morey_factor=morey_factor,
                )
                half = 0.5 * (hi - lo)
                lo, hi = mean - half, mean + half
            else:
                lo, hi = mean, mean
            xs_out.append(xlv)
            ss_out.append(slv)
            means_out.append(mean)
            lows_out.append(lo)
            highs_out.append(hi)

    return jg.multi_series_interval(
        x=xs_out,
        estimates=means_out,
        series=ss_out,
        ci_lower=lows_out if show_error_bars else None,
        ci_upper=highs_out if show_error_bars else None,
        x_order=list(x_order),
        series_order=s_ord,
        x_label=jg.decode_label(x_label),
        value_label=jg.decode_label(y_label),
        series_label=jg.decode_label(series_label),
        interval_label=interval_label,
        connect=True,
        width=460,
        height=320,
    )


def build_raincloud_plot(
    groups: Sequence[str],
    values: np.ndarray,
    *,
    row_ids: Sequence[int] | None,
    group_order: Sequence[str],
    group_label: str,
    value_label: str,
    horizontal: bool = False,
) -> alt.LayerChart:
    """Build JASP Raincloud Plot preserving exact factor level order and `_row_id` selection."""
    return jg.raincloud(
        groups=[str(g) for g in groups],
        values=np.asarray(values, dtype=np.float64),
        row_ids=list(row_ids) if row_ids is not None else None,
        group_order=list(group_order),
        group_label=jg.decode_label(group_label),
        value_label=jg.decode_label(value_label),
        horizontal=bool(horizontal),
        selectable=True,
        width=480,
        height=320,
    )


def build_ancova_scatter_plot(
    x: np.ndarray,
    y: np.ndarray,
    *,
    row_ids: Sequence[int] | None,
    x_label: str,
    y_label: str,
    groups: Sequence[str] | None = None,
    group_order: Sequence[str] | None = None,
    group_label: str = "Group",
    show_ci: bool = False,
    ci_level: float = 0.95,
) -> alt.Chart | alt.LayerChart | alt.VConcatChart | alt.HConcatChart:
    """Build ANCOVA covariate-vs-dependent scatter plot with regression lines & optional CI."""
    return jg.scatter(
        x=np.asarray(x, dtype=np.float64),
        y=np.asarray(y, dtype=np.float64),
        row_ids=list(row_ids) if row_ids is not None else None,
        groups=[str(g) for g in groups] if groups is not None else None,
        group_order=list(group_order) if group_order is not None else None,
        x_label=jg.decode_label(x_label),
        y_label=jg.decode_label(y_label),
        group_label=jg.decode_label(group_label),
        add_regression=True,
        regression_type="linear",
        show_ci=bool(show_ci),
        ci_level=float(ci_level),
        show_legend=groups is not None,
        plot_above="none",
        plot_right="none",
        selectable=True,
        width=460,
        height=340,
    )


def build_correlation_scatter_plot(
    x: np.ndarray,
    y: np.ndarray,
    *,
    row_ids: Sequence[int] | None,
    x_label: str,
    y_label: str,
) -> alt.Chart | alt.LayerChart | alt.VConcatChart | alt.HConcatChart:
    """Build pairwise robust correlation scatter plot with marginal densities & linear fit."""
    return jg.scatter(
        x=np.asarray(x, dtype=np.float64),
        y=np.asarray(y, dtype=np.float64),
        row_ids=list(row_ids) if row_ids is not None else None,
        x_label=jg.decode_label(x_label),
        y_label=jg.decode_label(y_label),
        add_regression=True,
        regression_type="linear",
        show_ci=False,
        plot_above="density",
        plot_right="density",
        selectable=True,
        width=440,
        height=340,
    )


def build_residuals_vs_fitted_plot(
    fitted: Sequence[float],
    residuals: Sequence[float],
    *,
    row_ids: Sequence[int] | None,
) -> alt.LayerChart | alt.Chart:
    """Build robust regression Residuals vs. Fitted plot with smooth & zero reference line."""
    return jg.residuals_plot(
        fitted=np.asarray(fitted, dtype=np.float64),
        residuals=np.asarray(residuals, dtype=np.float64),
        row_ids=list(row_ids) if row_ids is not None else None,
        x_label="Fitted values",
        y_label="Residuals",
        add_smooth=True,
        zero_line=True,
        selectable=True,
        width=480,
        height=320,
    )


def build_residual_qq_plot(
    std_residuals: Sequence[float],
    *,
    row_ids: Sequence[int] | None,
) -> alt.LayerChart:
    """Build normal Q-Q plot of standardized robust residuals (`residuals / scale`)."""
    return jg.qq_plot(
        residuals=np.asarray(std_residuals, dtype=np.float64),
        row_ids=list(row_ids) if row_ids is not None else None,
        x_label="Theoretical Quantiles",
        y_label="Standardized Residuals",
        standardize=False,
        selectable=True,
        width=420,
        height=360,
    )


def build_weights_plot(
    weights: Sequence[float],
    *,
    row_ids: Sequence[int] | None,
) -> alt.LayerChart:
    """Build theme-free Robust Weights diagnostic plot with `_row_id` selection & `y = 1` rule."""
    w_arr = np.asarray(weights, dtype=np.float64)
    n = len(w_arr)
    obs = list(range(1, n + 1))
    rids = list(row_ids) if row_ids is not None else list(range(n))
    status = ["Downweighted" if w < 1.0 else "Full weight" for w in w_arr.tolist()]
    status_order = ["Full weight", "Downweighted"]

    pt_df = pl.DataFrame(
        {
            "observation": obs,
            "weight": w_arr.tolist(),
            "status": status,
            "_row_id": [int(r) for r in rids],
        }
    )
    rule_df = pl.DataFrame({"y": [1.0]})

    select = alt.selection_point(name="jasp_select", fields=["_row_id"], toggle="event.shiftKey")
    x_enc = alt.X("observation:Q", title="Observation", scale=alt.Scale(zero=False))
    y_enc = alt.Y("weight:Q", title="Weight", scale=alt.Scale(domain=[0.0, 1.05]))
    color_enc = alt.Color(
        "status:N",
        title="Weight status",
        sort=status_order,
        legend=alt.Legend(title="Weight status"),
    )

    ref_rule = (
        alt.Chart(rule_df)
        .mark_rule(strokeDash=[4, 4], opacity=0.6, clip=True)
        .encode(y=alt.Y("y:Q", title="Weight", scale=alt.Scale(domain=[0.0, 1.05])))
    )
    points = (
        alt.Chart(pt_df)
        .mark_point(filled=True, size=55, clip=True)
        .encode(
            x=x_enc,
            y=y_enc,
            color=color_enc,
            opacity=alt.condition(select, alt.value(0.95), alt.value(0.25)),
            tooltip=[
                alt.Tooltip("_row_id:Q", title="Row"),
                alt.Tooltip("observation:Q", title="Observation"),
                alt.Tooltip("weight:Q", format=".4f", title="Weight"),
                alt.Tooltip("status:N", title="Status"),
            ],
        )
        .add_params(select)
    )
    return (
        alt.layer(ref_rule, points)
        .resolve_scale(color="shared")
        .resolve_legend(color="shared")
        .properties(width=480, height=320)
    )
