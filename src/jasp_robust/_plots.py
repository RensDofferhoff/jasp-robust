"""Theme-free Vega-Lite v6 plots for `jasp-robust` built on `jasp_graphs` and Altair."""

from __future__ import annotations

import json
import math
from typing import Any, Sequence

import altair as alt
import numpy as np
import polars as pl
from scipy import stats as sp_stats

import jasp_graphs as jg
import jasp_stats as js
from jasp_stats.timeseries import fit_smoother_1d


def _nice_breaks(lo: float, hi: float, target_n: int = 6) -> list[float]:
    """Compute clean R-`pretty`-style axis breaks covering `[lo, hi]` with ~5-8 ticks."""
    if not (math.isfinite(lo) and math.isfinite(hi)):
        return [0.0, 1.0]
    if hi <= lo:
        pad = abs(lo) * 0.1 if lo != 0.0 else 1.0
        lo, hi = lo - pad, hi + pad
    raw_step = (hi - lo) / max(1, target_n)
    mag = 10.0 ** math.floor(math.log10(raw_step))
    norm = raw_step / mag
    if norm <= 1.0:
        step = 1.0 * mag
    elif norm <= 2.0:
        step = 2.0 * mag
    elif norm <= 5.0:
        step = 5.0 * mag
    else:
        step = 10.0 * mag
    b_lo = math.floor(lo / step + 1e-12) * step
    b_hi = math.ceil(hi / step - 1e-12) * step
    n_steps = max(1, int(round((b_hi - b_lo) / step)))
    out = [round(b_lo + i * step, 10) for i in range(n_steps + 1)]
    return [0.0 if abs(v) < 1e-12 else v for v in out]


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


def _cat_label_angle(labels: Sequence[str]) -> tuple[int, str | None]:
    """Keep short category labels horizontal (0 deg); tilt only when long or crowded."""
    max_len = max((len(str(s)) for s in labels), default=0)
    if max_len <= 12 and len(labels) <= 6:
        return 0, None
    return -35, "right"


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
    """Build single-series or multi-series Descriptives Plot with dodging & crisp horizontal labels."""
    x_lbl = jg.decode_label(x_label)
    y_lbl = jg.decode_label(y_label)
    s_lbl = jg.decode_label(series_label)
    interval_label = (
        f"{round(ci_level * 100)}% CI" if error_bar_type == "ci" else "SE"
    ) if show_error_bars else ""
    y_title = f"{y_lbl} ({interval_label})" if (show_error_bars and interval_label) else y_lbl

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
                half = 0.5 * (hi - lo)
                lo, hi = mean - half, mean + half
            else:
                lo, hi = mean, mean
            groups.append(str(lv))
            means.append(mean)
            lows.append(lo)
            highs.append(hi)

        angle, align = _cat_label_angle(groups)
        ax_kw: dict[str, Any] = {"labelAngle": angle}
        if align is not None:
            ax_kw["labelAlign"] = align
        x_enc = alt.X("group:N", sort=groups, title=x_lbl, axis=alt.Axis(**ax_kw))
        y_scale = alt.Scale(zero=False)
        df = pl.DataFrame({"group": groups, "estimate": means, "ci_lo": lows, "ci_hi": highs})

        layers: list[alt.Chart] = []
        if show_error_bars:
            layers.append(
                alt.Chart(df)
                .mark_rule(strokeWidth=1.5, clip=True)
                .encode(
                    x=x_enc,
                    y=alt.Y("ci_lo:Q", title=y_title, scale=y_scale),
                    y2="ci_hi:Q",
                )
            )
            cap_rows = [
                {"group": g, "cap_y": v}
                for g, lo_v, hi_v in zip(groups, lows, highs)
                for v in (lo_v, hi_v)
                if math.isfinite(v)
            ]
            if cap_rows:
                layers.append(
                    alt.Chart(pl.DataFrame(cap_rows))
                    .mark_tick(orient="horizontal", size=12, thickness=1.5, clip=True)
                    .encode(x=x_enc, y=alt.Y("cap_y:Q", title=y_title, scale=y_scale))
                )
        if len(groups) >= 2:
            layers.append(
                alt.Chart(df)
                .mark_line(strokeWidth=1.8, clip=True)
                .encode(x=x_enc, y=alt.Y("estimate:Q", title=y_title, scale=y_scale))
            )
        tt: list[alt.Tooltip] = [
            alt.Tooltip("group:N", title=x_lbl),
            alt.Tooltip("estimate:Q", format=".3f", title="Estimate"),
        ]
        if show_error_bars:
            tt.extend(
                [
                    alt.Tooltip("ci_lo:Q", format=".3f", title="Lower"),
                    alt.Tooltip("ci_hi:Q", format=".3f", title="Upper"),
                ]
            )
        layers.append(
            alt.Chart(df)
            .mark_point(filled=True, size=80, clip=True)
            .encode(x=x_enc, y=alt.Y("estimate:Q", title=y_title, scale=y_scale), tooltip=tt)
        )
        return alt.layer(*layers).properties(width=440, height=300)

    s_arr = np.asarray([str(v) for v in series_vals], dtype=object)
    s_ord = [str(v) for v in (series_order if series_order is not None else sorted(set(s_arr.tolist())))]
    obs_x_set = set(x_arr.tolist())
    x_ord = [str(lv) for lv in x_order if str(lv) in obs_x_set]
    if not x_ord:
        x_ord = [str(lv) for lv in x_order]

    obs_s_set = set(s_arr.tolist())
    s_ord = [lv for lv in s_ord if lv in obs_s_set] or s_ord
    n_s = len(s_ord)
    dodge_step = min(0.14, 0.34 / max(n_s - 1, 1)) if n_s > 1 else 0.0

    rows_out: list[dict[str, Any]] = []
    cap_rows_out: list[dict[str, Any]] = []
    for s_idx, slv in enumerate(s_ord):
        offset = (s_idx - 0.5 * (n_s - 1)) * dodge_step
        for x_idx, xlv in enumerate(x_ord):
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
            x_pos = float(x_idx) + offset
            rows_out.append(
                {
                    "x": xlv,
                    "x_pos": x_pos,
                    "series": slv,
                    "estimate": mean,
                    "ci_lo": lo,
                    "ci_hi": hi,
                }
            )
            if show_error_bars and math.isfinite(lo) and math.isfinite(hi):
                cap_rows_out.append({"x_pos": x_pos, "series": slv, "cap_y": lo})
                cap_rows_out.append({"x_pos": x_pos, "series": slv, "cap_y": hi})

    df_m = pl.DataFrame(rows_out)
    tick_vals = list(range(len(x_ord)))
    label_expr = " || ".join(
        f"(datum.value == {i} ? {json.dumps(g)} : '')" for i, g in enumerate(x_ord)
    )
    angle, align = _cat_label_angle(x_ord)
    ax_kw_m: dict[str, Any] = {
        "values": tick_vals,
        "labelExpr": label_expr,
        "grid": False,
        "labelAngle": angle,
        "title": x_lbl,
    }
    if align is not None:
        ax_kw_m["labelAlign"] = align
    x_enc_m = alt.X(
        "x_pos:Q",
        title=x_lbl,
        scale=alt.Scale(domain=[-0.5, len(x_ord) - 0.5], nice=False),
        axis=alt.Axis(**ax_kw_m),
    )
    y_scale_m = alt.Scale(zero=False)
    c_enc_m = alt.Color(
        "series:N",
        title=s_lbl,
        sort=s_ord,
        legend=alt.Legend(title=s_lbl),
    )

    layers_m: list[alt.Chart] = []
    if show_error_bars:
        layers_m.append(
            alt.Chart(df_m)
            .mark_rule(strokeWidth=1.5, clip=True)
            .encode(
                x=x_enc_m,
                y=alt.Y("ci_lo:Q", title=y_title, scale=y_scale_m),
                y2="ci_hi:Q",
                color=c_enc_m,
            )
        )
        if cap_rows_out:
            layers_m.append(
                alt.Chart(pl.DataFrame(cap_rows_out))
                .mark_tick(orient="horizontal", size=10, thickness=1.5, clip=True)
                .encode(
                    x=x_enc_m,
                    y=alt.Y("cap_y:Q", title=y_title, scale=y_scale_m),
                    color=c_enc_m,
                )
            )
    layers_m.append(
        alt.Chart(df_m)
        .mark_line(strokeWidth=1.8, clip=True)
        .encode(
            x=x_enc_m,
            y=alt.Y("estimate:Q", title=y_title, scale=y_scale_m),
            color=c_enc_m,
        )
    )
    tt_m: list[alt.Tooltip] = [
        alt.Tooltip("series:N", title=s_lbl),
        alt.Tooltip("x:N", title=x_lbl),
        alt.Tooltip("estimate:Q", format=".3f", title="Estimate"),
    ]
    if show_error_bars:
        tt_m.extend(
            [
                alt.Tooltip("ci_lo:Q", format=".3f", title="Lower"),
                alt.Tooltip("ci_hi:Q", format=".3f", title="Upper"),
            ]
        )
    layers_m.append(
        alt.Chart(df_m)
        .mark_point(filled=True, size=75, clip=True)
        .encode(
            x=x_enc_m,
            y=alt.Y("estimate:Q", title=y_title, scale=y_scale_m),
            color=c_enc_m,
            tooltip=tt_m,
        )
    )
    return (
        alt.layer(*layers_m)
        .resolve_scale(color="shared")
        .resolve_legend(color="shared")
        .properties(width=460, height=320)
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
    """Build JASP Raincloud Plot with smooth untrimmed KDE tails, full-span pretty axis, and `_row_id` selection."""
    g_label = jg.decode_label(group_label)
    v_label = jg.decode_label(value_label)

    val_arr = np.asarray(values, dtype=np.float64)
    grp_list = [str(g) for g in groups]
    rid_list = [int(r) for r in row_ids] if row_ids is not None else list(range(len(val_arr)))

    mask = np.isfinite(val_arr)
    val_arr = val_arr[mask]
    grp_list = [g for g, ok in zip(grp_list, mask.tolist()) if ok]
    rid_list = [r for r, ok in zip(rid_list, mask.tolist()) if ok]
    if len(val_arr) == 0:
        raise ValueError("build_raincloud_plot requires at least one finite observation")

    obs_set = set(grp_list)
    unique_groups: list[str] = []
    for g in group_order:
        gs = str(g)
        if gs in obs_set and gs not in unique_groups:
            unique_groups.append(gs)
    for g in grp_list:
        if g not in unique_groups:
            unique_groups.append(g)

    rng = np.random.default_rng(42)
    kde_rows: list[dict[str, Any]] = []
    box_rows: list[dict[str, Any]] = []
    pt_rows: list[dict[str, Any]] = []
    all_vals: list[float] = [float(v) for v in val_arr.tolist()]

    for g_idx, g_name in enumerate(unique_groups):
        g_pairs = [(v, r) for g, v, r in zip(grp_list, val_arr.tolist(), rid_list) if g == g_name]
        if not g_pairs:
            continue
        g_vals = np.array([v for v, _ in g_pairs], dtype=np.float64)
        g_rids = [r for _, r in g_pairs]

        # 1. Half-violin KDE over full 3*bw support so tails taper smoothly to 0 without cliffs
        if len(g_vals) >= 2 and float(np.ptp(g_vals)) > 0.0:
            x_grid, dens, _ = jg.fft_gaussian_kde(g_vals, n_grid=128)
            peak = float(np.max(dens)) if float(np.max(dens)) > 0.0 else 1.0
            scaled = (dens / peak) * 0.34
            all_vals.extend([float(x_grid[0]), float(x_grid[-1])])
            for xv, dv in zip(x_grid.tolist(), scaled.tolist()):
                kde_rows.append(
                    {
                        "group": g_name,
                        "value": float(xv),
                        "pos_base": float(g_idx) + 0.06,
                        "pos_top": float(g_idx) + 0.06 + float(dv),
                    }
                )

        # 2. Compact boxplot centered at g_idx
        box_half_w = 0.045
        q1, med, q3 = [float(x) for x in np.percentile(g_vals, [25, 50, 75])]
        iqr = q3 - q1
        inliers_lo = g_vals[g_vals >= q1 - 1.5 * iqr]
        inliers_hi = g_vals[g_vals <= q3 + 1.5 * iqr]
        w_lo = min(q1, float(inliers_lo.min())) if len(inliers_lo) else q1
        w_hi = max(q3, float(inliers_hi.max())) if len(inliers_hi) else q3
        box_rows.append(
            {
                "group": g_name,
                "pos": float(g_idx),
                "pos_lo": float(g_idx) - box_half_w,
                "pos_hi": float(g_idx) + box_half_w,
                "w_lo": w_lo,
                "q1": q1,
                "median": med,
                "q3": q3,
                "w_hi": w_hi,
            }
        )

        # 3. Deterministic jittered observations
        jitters = rng.uniform(-0.34, -0.10, size=len(g_vals))
        for xv, jv, rid in zip(g_vals.tolist(), jitters.tolist(), g_rids):
            pt_rows.append(
                {
                    "_row_id": int(rid),
                    "group": g_name,
                    "value": float(xv),
                    "pos": float(g_idx) + float(jv),
                }
            )

    val_breaks = _nice_breaks(min(all_vals), max(all_vals), target_n=6)
    val_scale = alt.Scale(domain=[val_breaks[0], val_breaks[-1]], nice=False)
    val_axis = alt.Axis(values=val_breaks)

    tick_values = list(range(len(unique_groups)))
    label_expr = " || ".join(f"(datum.value == {i} ? {json.dumps(g)} : '')" for i, g in enumerate(unique_groups))
    grp_axis = alt.Axis(values=tick_values, labelExpr=label_expr, grid=False, title=g_label)
    grp_scale = alt.Scale(domain=[-0.5, len(unique_groups) - 0.5])

    grp_color = alt.Color("group:N", legend=None, sort=unique_groups, title=g_label)
    grp_color_no_t = alt.Color("group:N", legend=None, sort=unique_groups)

    layers: list[alt.Chart] = []
    sel = alt.selection_point(name="jasp_select", fields=["_row_id"], toggle=True)

    if horizontal:
        v_x = alt.X("value:Q", title=v_label, scale=val_scale, axis=val_axis)
        g_y = alt.Y("pos:Q", title=g_label, scale=grp_scale, axis=grp_axis)
        if kde_rows:
            layers.append(
                alt.Chart(pl.DataFrame(kde_rows))
                .mark_area(opacity=0.45, interpolate="monotone", clip=True)
                .encode(
                    x=v_x,
                    y=alt.Y("pos_base:Q", title=g_label, scale=grp_scale, axis=grp_axis),
                    y2="pos_top:Q",
                    color=grp_color,
                    detail="group:N",
                )
            )
        bdf = pl.DataFrame(box_rows)
        layers.extend(
            [
                alt.Chart(bdf)
                .mark_rule(strokeWidth=1.4, clip=True)
                .encode(
                    x=alt.X("w_lo:Q", title=v_label, scale=val_scale, axis=val_axis),
                    x2="w_hi:Q",
                    y=g_y,
                    color=grp_color_no_t,
                ),
                alt.Chart(bdf)
                .mark_rect(opacity=0.75, clip=True)
                .encode(
                    x=alt.X("q1:Q", title=v_label, scale=val_scale, axis=val_axis),
                    x2="q3:Q",
                    y=alt.Y("pos_lo:Q", title=g_label, scale=grp_scale, axis=grp_axis),
                    y2="pos_hi:Q",
                    color=grp_color_no_t,
                    tooltip=[
                        alt.Tooltip("group:N", title=g_label),
                        alt.Tooltip("q1:Q", format=".3f", title="Q1"),
                        alt.Tooltip("median:Q", format=".3f", title="Median"),
                        alt.Tooltip("q3:Q", format=".3f", title="Q3"),
                    ],
                ),
                alt.Chart(bdf)
                .mark_rule(strokeWidth=2.2, clip=True)
                .encode(
                    x=alt.X("median:Q", title=v_label, scale=val_scale, axis=val_axis),
                    y=alt.Y("pos_lo:Q", title=g_label, scale=grp_scale, axis=grp_axis),
                    y2="pos_hi:Q",
                ),
            ]
        )
        layers.append(
            alt.Chart(pl.DataFrame(pt_rows))
            .mark_circle(clip=True)
            .encode(
                x=v_x,
                y=g_y,
                color=grp_color_no_t,
                opacity=alt.when(sel).then(alt.value(0.9)).otherwise(alt.value(0.25)),
                size=alt.when(sel).then(alt.value(52)).otherwise(alt.value(28)),
                tooltip=[
                    alt.Tooltip("_row_id:Q", title="Row"),
                    alt.Tooltip("group:N", title=g_label),
                    alt.Tooltip("value:Q", format=".3f", title=v_label),
                ],
            )
            .add_params(sel)
        )
    else:
        g_x = alt.X("pos:Q", title=g_label, scale=grp_scale, axis=grp_axis)
        v_y = alt.Y("value:Q", title=v_label, scale=val_scale, axis=val_axis)
        if kde_rows:
            layers.append(
                alt.Chart(pl.DataFrame(kde_rows))
                .mark_area(orient="horizontal", opacity=0.45, interpolate="monotone", clip=True)
                .encode(
                    x=alt.X("pos_base:Q", title=g_label, scale=grp_scale, axis=grp_axis),
                    x2="pos_top:Q",
                    y=v_y,
                    color=grp_color,
                    detail="group:N",
                )
            )
        bdf = pl.DataFrame(box_rows)
        layers.extend(
            [
                alt.Chart(bdf)
                .mark_rule(strokeWidth=1.4, clip=True)
                .encode(
                    x=g_x,
                    y=alt.Y("w_lo:Q", title=v_label, scale=val_scale, axis=val_axis),
                    y2="w_hi:Q",
                    color=grp_color_no_t,
                ),
                alt.Chart(bdf)
                .mark_rect(opacity=0.75, clip=True)
                .encode(
                    x=alt.X("pos_lo:Q", title=g_label, scale=grp_scale, axis=grp_axis),
                    x2="pos_hi:Q",
                    y=alt.Y("q1:Q", title=v_label, scale=val_scale, axis=val_axis),
                    y2="q3:Q",
                    color=grp_color_no_t,
                    tooltip=[
                        alt.Tooltip("group:N", title=g_label),
                        alt.Tooltip("q1:Q", format=".3f", title="Q1"),
                        alt.Tooltip("median:Q", format=".3f", title="Median"),
                        alt.Tooltip("q3:Q", format=".3f", title="Q3"),
                    ],
                ),
                alt.Chart(bdf)
                .mark_rule(strokeWidth=2.2, clip=True)
                .encode(
                    x=alt.X("pos_lo:Q", title=g_label, scale=grp_scale, axis=grp_axis),
                    x2="pos_hi:Q",
                    y=alt.Y("median:Q", title=v_label, scale=val_scale, axis=val_axis),
                ),
            ]
        )
        layers.append(
            alt.Chart(pl.DataFrame(pt_rows))
            .mark_circle(clip=True)
            .encode(
                x=g_x,
                y=v_y,
                color=grp_color_no_t,
                opacity=alt.when(sel).then(alt.value(0.9)).otherwise(alt.value(0.25)),
                size=alt.when(sel).then(alt.value(52)).otherwise(alt.value(28)),
                tooltip=[
                    alt.Tooltip("_row_id:Q", title="Row"),
                    alt.Tooltip("group:N", title=g_label),
                    alt.Tooltip("value:Q", format=".3f", title=v_label),
                ],
            )
            .add_params(sel)
        )

    return alt.layer(*layers).properties(width=480, height=320)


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
    x_label: str = "Fitted values",
    y_label: str = "Residuals",
    zero_line: bool = True,
) -> alt.LayerChart | alt.Chart:
    """Build robust regression Residuals vs. Fitted plot with LOESS smooth, padded axes, and `_row_id` selection."""
    x_arr = np.asarray(fitted, dtype=np.float64)
    y_arr = np.asarray(residuals, dtype=np.float64)
    rids = [int(r) for r in row_ids] if row_ids is not None else list(range(len(x_arr)))
    mask = np.isfinite(x_arr) & np.isfinite(y_arr)
    xc = x_arr[mask]
    yc = y_arr[mask]
    rids_c = [r for r, ok in zip(rids, mask.tolist()) if ok]

    pt_df = pl.DataFrame({"_row_id": rids_c, "fitted": xc.tolist(), "residual": yc.tolist()})
    x_enc = alt.X("fitted:Q", title=x_label, scale=alt.Scale(zero=False, padding=12))
    y_enc = alt.Y("residual:Q", title=y_label, scale=alt.Scale(zero=False, padding=8))

    sel = alt.selection_point(name="jasp_select", fields=["_row_id"], toggle=True)
    pts = (
        alt.Chart(pt_df)
        .mark_circle(clip=True)
        .encode(
            x=x_enc,
            y=y_enc,
            opacity=alt.when(sel).then(alt.value(0.9)).otherwise(alt.value(0.25)),
            size=alt.when(sel).then(alt.value(65)).otherwise(alt.value(36)),
            tooltip=[
                alt.Tooltip("_row_id:Q", title="Row"),
                alt.Tooltip("fitted:Q", format=".3f", title=x_label),
                alt.Tooltip("residual:Q", format=".3f", title=y_label),
            ],
        )
        .add_params(sel)
    )

    layers: list[alt.Chart] = []
    if zero_line:
        layers.append(
            alt.Chart(pl.DataFrame({"y": [0.0]}))
            .mark_rule(strokeDash=[5, 4], opacity=0.65, strokeWidth=1.2, clip=True)
            .encode(y=alt.Y("y:Q", title=y_label, scale=alt.Scale(zero=False, padding=8)))
        )
    layers.append(pts)

    if len(xc) >= 4 and float(np.ptp(xc)) > 0.0:
        sm = fit_smoother_1d(xc, yc, method="loess", span=0.75, n_grid=80)
        if sm is not None:
            sx, sy, _, _ = sm
            fin_sm = np.isfinite(sx) & np.isfinite(sy)
            if int(np.sum(fin_sm)) >= 2:
                sm_df = pl.DataFrame({"fitted": sx[fin_sm].tolist(), "residual": sy[fin_sm].tolist()})
                layers.append(
                    alt.Chart(sm_df)
                    .mark_line(strokeWidth=2.0, clip=True)
                    .encode(x=x_enc, y=y_enc)
                )

    return alt.layer(*layers).properties(width=480, height=320)


def build_residual_qq_plot(
    std_residuals: Sequence[float],
    *,
    row_ids: Sequence[int] | None,
) -> alt.LayerChart:
    """Build normal Q-Q plot of standardized robust residuals with diagonal constrained to theoretical quantiles."""
    r_arr = np.asarray(std_residuals, dtype=np.float64)
    rids = [int(r) for r in row_ids] if row_ids is not None else list(range(len(r_arr)))
    mask = np.isfinite(r_arr)
    rc = r_arr[mask]
    rids_c = [r for r, ok in zip(rids, mask.tolist()) if ok]
    n = len(rc)
    if n == 0:
        raise ValueError("build_residual_qq_plot requires at least one finite residual")

    order = np.argsort(rc, kind="mergesort")
    sample_q = rc[order]
    rids_ord = [rids_c[i] for i in order.tolist()]
    a_off = 0.375 if n <= 10 else 0.5
    probs = (np.arange(1, n + 1, dtype=np.float64) - a_off) / (n + 1.0 - 2.0 * a_off)
    theo_q = sp_stats.norm.ppf(probs)

    th_lo = float(theo_q[0])
    th_hi = float(theo_q[-1])
    diag_df = pl.DataFrame({"x": [th_lo, th_hi], "y": [th_lo, th_hi]})
    pt_df = pl.DataFrame(
        {
            "_row_id": rids_ord,
            "theoretical": theo_q.tolist(),
            "sample": sample_q.tolist(),
        }
    )

    x_scale = alt.Scale(zero=False, padding=10)
    y_scale = alt.Scale(zero=False, padding=10)
    sel = alt.selection_point(name="jasp_select", fields=["_row_id"], toggle=True)

    diag = (
        alt.Chart(diag_df)
        .mark_line(strokeDash=[5, 4], opacity=0.75, strokeWidth=1.5, clip=True)
        .encode(
            x=alt.X("x:Q", title="Theoretical Quantiles", scale=x_scale),
            y=alt.Y("y:Q", title="Standardized Residuals", scale=y_scale),
        )
    )
    pts = (
        alt.Chart(pt_df)
        .mark_circle(clip=True)
        .encode(
            x=alt.X("theoretical:Q", title="Theoretical Quantiles", scale=x_scale),
            y=alt.Y("sample:Q", title="Standardized Residuals", scale=y_scale),
            opacity=alt.when(sel).then(alt.value(0.92)).otherwise(alt.value(0.25)),
            size=alt.when(sel).then(alt.value(65)).otherwise(alt.value(36)),
            tooltip=[
                alt.Tooltip("_row_id:Q", title="Row"),
                alt.Tooltip("theoretical:Q", format=".3f", title="Theoretical Quantiles"),
                alt.Tooltip("sample:Q", format=".3f", title="Standardized Residuals"),
            ],
        )
        .add_params(sel)
    )

    return alt.layer(diag, pts).properties(width=420, height=360)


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
