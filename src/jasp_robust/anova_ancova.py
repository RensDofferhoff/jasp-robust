"""Robust ANOVA (`AnovaRobust`) and Robust ANCOVA (`AncovaRobust`) NEO Python analyses."""

from __future__ import annotations

import itertools
import math
from typing import Any

import numpy as np
import polars as pl
from pydantic import BaseModel, ConfigDict, Field, model_validator

import jasp
import jasp_stats as js

from ._common import (
    INTERACTION_SEP,
    WILCOX_CITATION,
    build_display_map,
    coerce_single_str,
    coerce_str_list,
    coerce_term_list,
    display_of,
    get_row_ids,
    has_infinity,
    make_footnotes,
    normalize_ci_level,
    normalize_trim,
    robust_desc_columns,
    robust_desc_footnote,
    safe_slug,
    sanitize_row,
    sig_stars,
    unwrap_qml,
)
from ._plots import (
    build_ancova_scatter_plot,
    build_descriptives_interval_plot,
    build_raincloud_plot,
)
from ._wrs2 import (
    akp_effect,
    ancboot,
    ancova,
    lincon,
    mcppb20,
    med1way,
    med2way,
    robust_summary,
    t1way,
    t1waybt,
    t2way,
    t3way,
)


# ── Options Models ───────────────────────────────────────────────────────────


class _BaseAnovaAncovaOptions(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    dependent: str = ""
    fixed_factors: list[str] = jasp.Vars(alias="fixedFactors", min_levels=2)
    robust_method: str = Field(default="trimmedMeans", alias="robustMethod")
    trim_proportion: float = Field(default=0.2, alias="trimProportion")
    bootstrap_samples: int = Field(default=599, alias="bootstrapSamples")
    descriptives_table: bool = Field(default=False, alias="descriptivesTable")
    descriptive_plot_horizontal_axis: str = Field(default="", alias="descriptivePlotHorizontalAxis")
    descriptive_plot_separate_lines: str = Field(default="", alias="descriptivePlotSeparateLines")
    descriptive_plot_separate_plot: str = Field(default="", alias="descriptivePlotSeparatePlot")
    descriptive_plot_error_bar: bool = Field(default=True, alias="descriptivePlotErrorBar")
    descriptive_plot_error_bar_type: str = Field(default="ci", alias="descriptivePlotErrorBarType")
    descriptive_plot_ci_level: float = Field(default=0.95, alias="descriptivePlotCiLevel")
    normalize_error_bars_descriptives: bool = Field(
        default=True, alias="normalizeErrorBarsDescriptives"
    )
    rain_cloud_horizontal_axis: str = Field(default="", alias="rainCloudHorizontalAxis")
    rain_cloud_separate_plots: str = Field(default="", alias="rainCloudSeparatePlots")
    rain_cloud_horizontal_display: bool = Field(default=False, alias="rainCloudHorizontalDisplay")
    rain_cloud_y_axis_label: str = Field(default="", alias="rainCloudYAxisLabel")

    @model_validator(mode="before")
    @classmethod
    def _coerce_wire(cls, raw: Any) -> Any:
        if not isinstance(raw, dict):
            return raw
        d = dict(raw)
        for key in (
            "dependent",
            "robustMethod",
            "robust_method",
            "descriptivePlotHorizontalAxis",
            "descriptive_plot_horizontal_axis",
            "descriptivePlotSeparateLines",
            "descriptive_plot_separate_lines",
            "descriptivePlotSeparatePlot",
            "descriptive_plot_separate_plot",
            "descriptivePlotErrorBarType",
            "descriptive_plot_error_bar_type",
            "rainCloudHorizontalAxis",
            "rain_cloud_horizontal_axis",
            "rainCloudSeparatePlots",
            "rain_cloud_separate_plots",
            "rainCloudYAxisLabel",
            "rain_cloud_y_axis_label",
        ):
            if key in d:
                d[key] = coerce_single_str(d[key])
        for key in ("fixedFactors", "fixed_factors", "covariates"):
            if key in d:
                d[key] = coerce_str_list(d[key])
        for key in ("postHocTerms", "post_hoc_terms"):
            if key in d:
                d[key] = coerce_term_list(d[key])
        for key in ("trimProportion", "trim_proportion"):
            if key in d:
                d[key] = normalize_trim(d[key])
        for key in (
            "postHocCiLevel",
            "post_hoc_ci_level",
            "descriptivePlotCiLevel",
            "descriptive_plot_ci_level",
        ):
            if key in d:
                d[key] = normalize_ci_level(d[key])
        for key in ("bootstrapSamples", "bootstrap_samples"):
            if key in d:
                v = unwrap_qml(d[key])
                d[key] = int(v) if v is not None else 599
        return d


class AnovaRobustOptions(_BaseAnovaAncovaOptions):
    effect_size_table: bool = Field(default=False, alias="effectSizeTable")
    post_hoc_terms: list[list[str]] = Field(default_factory=list, alias="postHocTerms")
    post_hoc_correction_hochberg: bool = Field(default=True, alias="postHocCorrectionHochberg")
    post_hoc_correction_bonferroni: bool = Field(default=False, alias="postHocCorrectionBonferroni")
    post_hoc_correction_holm: bool = Field(default=False, alias="postHocCorrectionHolm")
    post_hoc_ci: bool = Field(default=False, alias="postHocCi")
    post_hoc_ci_level: float = Field(default=0.95, alias="postHocCiLevel")
    post_hoc_significance_flag: bool = Field(default=False, alias="postHocSignificanceFlag")


class AncovaRobustOptions(_BaseAnovaAncovaOptions):
    fixed_factors: list[str] = jasp.Vars(alias="fixedFactors", min_levels=2, max_levels=2)
    covariates: list[str] = jasp.Vars(min_numeric_levels=2)


# ── Complete-Case Extraction Helper ──────────────────────────────────────────


def _extract_complete_df(
    data: jasp.Dataset,
    numeric_cols: list[str],
    factor_cols: list[str],
) -> tuple[pl.DataFrame, list[int], dict[str, list[str]]]:
    cols = list(dict.fromkeys([*numeric_cols, *factor_cols]))
    sub = data.select(cols)
    df = sub.to_polars()
    rids = get_row_ids(sub, df.height)

    # Preserve canonical JASP factor level order before filtering
    level_map: dict[str, list[str]] = {}
    for f in factor_cols:
        level_map[f] = jasp.factor_levels(df[f], observed_only=True)

    # Check infinity on numeric columns before dropping NaNs
    for nc in numeric_cols:
        arr = df[nc].cast(pl.Float64).to_numpy()
        if has_infinity(arr):
            raise ValueError(f"Variable contains infinite values.")

    # Complete cases (non-null and finite for numeric; non-null for factors)
    mask = np.ones(df.height, dtype=bool)
    for nc in numeric_cols:
        s = df[nc].cast(pl.Float64)
        mask &= s.is_not_null().to_numpy() & np.isfinite(s.fill_null(float("nan")).to_numpy())
    for fc in factor_cols:
        mask &= df[fc].is_not_null().to_numpy()

    idx = np.where(mask)[0].tolist()
    df_clean = df[idx]
    rids_clean = [rids[i] for i in idx]
    # Re-drop unobserved factor levels after complete-case filtering while keeping order
    for f in factor_cols:
        obs = set(df_clean[f].cast(pl.String).unique().to_list())
        level_map[f] = [lv for lv in level_map[f] if lv in obs]
    return df_clean, rids_clean, level_map


# ── Cached Computation Steps (@jasp.step) ────────────────────────────────────


@jasp.step(cache="auto")
def _step_anova_fit(
    sub_data: jasp.Dataset,
    dep: str,
    factors: tuple[str, ...],
    method: str,
    tr: float,
    nboot: int,
) -> dict[str, Any]:
    df, _, level_map = _extract_complete_df(sub_data, [dep], list(factors))
    y_all = df[dep].cast(pl.Float64).to_numpy()
    n_fac = len(factors)

    if n_fac == 1:
        f0 = factors[0]
        lvls = level_map[f0]
        f_str = df[f0].cast(pl.String).to_numpy()
        groups = [y_all[f_str == lv] for lv in lvls]
        if method == "trimmedMeans":
            res = t1way(groups, tr=tr, seed=1)
        elif method == "trimmedMeansBootstrap":
            res = t1waybt(groups, tr=tr, nboot=nboot, seed=1)
        elif method == "medians":
            res = med1way(groups, niter=1000, seed=123)
        else:
            raise ValueError(f"Unknown robust method: {method}")
        return {"n_factors": 1, "method": method, "result": res}

    if n_fac == 2:
        f0, f1 = factors[0], factors[1]
        lv0, lv1 = level_map[f0], level_map[f1]
        s0 = df[f0].cast(pl.String).to_numpy()
        s1 = df[f1].cast(pl.String).to_numpy()
        cells = [y_all[(s0 == a) & (s1 == b)] for a in lv0 for b in lv1]
        if any(len(c) == 0 for c in cells):
            raise ValueError("Empty cells are not supported in two-way robust ANOVA.")
        if method == "trimmedMeans":
            res = t2way(cells, len(lv0), len(lv1), tr=tr)
        elif method == "medians":
            res = med2way(cells, len(lv0), len(lv1))
        else:
            raise ValueError("Bootstrap robust ANOVA is currently only supported for one-way designs.")
        return {"n_factors": 2, "method": method, "result": res}

    if n_fac == 3:
        if method != "trimmedMeans":
            raise ValueError(
                "Robust ANOVA with medians supports at most 2 factors."
                if method == "medians"
                else "Bootstrap robust ANOVA is currently only supported for one-way designs."
            )
        f0, f1, f2 = factors
        lv0, lv1, lv2 = level_map[f0], level_map[f1], level_map[f2]
        s0 = df[f0].cast(pl.String).to_numpy()
        s1 = df[f1].cast(pl.String).to_numpy()
        s2 = df[f2].cast(pl.String).to_numpy()
        cells = [y_all[(s0 == a) & (s1 == b) & (s2 == c)] for a in lv0 for b in lv1 for c in lv2]
        if any(len(c) == 0 for c in cells):
            raise ValueError("Empty cells are not supported in three-way robust ANOVA.")
        res = t3way(cells, len(lv0), len(lv1), len(lv2), tr=tr)
        return {"n_factors": 3, "method": method, "result": res}

    raise ValueError("Robust ANOVA with trimmed means supports at most 3 factors.")


@jasp.step(cache="auto")
def _step_ancova_fit(
    sub_data: jasp.Dataset,
    dep: str,
    factor: str,
    cov: str,
    method: str,
    tr: float,
    nboot: int,
) -> dict[str, Any]:
    df, _, level_map = _extract_complete_df(sub_data, [dep, cov], [factor])
    lvls = level_map[factor]
    if len(lvls) != 2:
        raise ValueError(
            f"Robust ANCOVA requires a factor with exactly 2 levels, but found {len(lvls)} levels."
        )
    f_str = df[factor].cast(pl.String).to_numpy()
    x_all = df[cov].cast(pl.Float64).to_numpy()
    y_all = df[dep].cast(pl.Float64).to_numpy()
    m1 = f_str == lvls[0]
    m2 = f_str == lvls[1]
    if method == "trimmedMeansBootstrap":
        rows = ancboot(x_all[m1], y_all[m1], x_all[m2], y_all[m2], tr=tr, nboot=nboot, seed=1)
    else:
        rows = ancova(x_all[m1], y_all[m1], x_all[m2], y_all[m2], tr=tr)
    return {"levels": lvls, "method": method, "rows": rows}


@jasp.step(cache="auto")
def _step_posthoc_term(
    sub_data: jasp.Dataset,
    dep: str,
    factor: str,
    method: str,
    tr: float,
    nboot: int,
    ci_level: float,
) -> dict[str, Any]:
    df, _, level_map = _extract_complete_df(sub_data, [dep], [factor])
    lvls = level_map[factor]
    f_str = df[factor].cast(pl.String).to_numpy()
    y_all = df[dep].cast(pl.Float64).to_numpy()
    groups = [y_all[f_str == lv] for lv in lvls]
    alpha = 1.0 - ci_level
    if method == "trimmedMeans":
        comps = lincon(groups, tr=tr, alpha=alpha)
    elif method == "trimmedMeansBootstrap":
        comps = mcppb20(groups, tr=tr, nboot=nboot, alpha=alpha, seed=1)
    else:
        raise ValueError("Post hoc comparisons are not available for the medians method.")
    return {"levels": lvls, "comps": comps, "method": method}


@jasp.step(cache="auto")
def _step_akp_pair(
    sub_data: jasp.Dataset,
    dep: str,
    factor: str,
    level1: str,
    level2: str,
    tr: float,
) -> dict[str, Any]:
    df, _, _ = _extract_complete_df(sub_data, [dep], [factor])
    f_str = df[factor].cast(pl.String).to_numpy()
    y_all = df[dep].cast(pl.Float64).to_numpy()
    x1 = y_all[f_str == level1]
    x2 = y_all[f_str == level2]
    return akp_effect(x1, x2, tr=tr, eqvar=False, nboot=200, seed=1)


@jasp.step(cache="auto")
def _step_cell_descriptives(
    sub_data: jasp.Dataset,
    numeric_cols: tuple[str, ...],
    target_var: str,
    factors: tuple[str, ...],
    cell_levels: tuple[str, ...],
    tr: float,
) -> dict[str, Any]:
    df, _, _ = _extract_complete_df(sub_data, list(numeric_cols), list(factors))
    mask = np.ones(df.height, dtype=bool)
    for f, lv in zip(factors, cell_levels):
        mask &= df[f].cast(pl.String).to_numpy() == lv
    vals = df[target_var].cast(pl.Float64).to_numpy()[mask]
    return robust_summary(vals, tr=tr)


# ── Shared Output Builders ───────────────────────────────────────────────────


def _emit_descriptives_table(
    report: jasp.Report,
    data: jasp.Dataset,
    dep: str,
    factors: list[str],
    covariates: list[str],
    dmap: dict[str, str],
    *,
    is_median: bool,
    tr: float,
    ready: bool,
) -> None:
    cols: list[jasp.TableColumn] = []
    for idx, f in enumerate(factors):
        cols.append(
            jasp.TableColumn(
                key=f"factor_{idx}",
                label=display_of(f, dmap),
                type="string",
                combineAbove=True,
            )
        )
    if covariates:
        cols.append(jasp.TableColumn(key="variable", label="Variable", type="string"))
    cols.extend(robust_desc_columns())

    eff_tr = 0.0 if is_median else tr
    footnotes = make_footnotes("desc", [robust_desc_footnote(eff_tr, is_median_method=is_median)])

    if not ready:
        report.table("descriptivesTable", "Descriptives", columns=cols, rows=[], footnotes=footnotes)
        return

    numeric_vars = [dep, *covariates]
    sub_desc = data.select([*numeric_vars, *factors])
    df_clean, _, level_map = _extract_complete_df(sub_desc, numeric_vars, factors)

    # Order cells matching R `interaction(f1, f2, ..., drop=TRUE)` (first factor varies fastest in R?
    # Check classic two-way descriptives snapshot:
    # row1: (f, control), row2: (m, control), row3: (f, experimental), row4: (m, experimental)
    # Yes! R interaction(f1, f2) varies f1 fastest inside f2, OR reverse product!)
    rev_levels = [level_map[f] for f in reversed(factors)]
    rows: list[dict[str, Any]] = []
    fac_arrays = [df_clean[f].cast(pl.String).to_numpy() for f in factors]

    for rev_comb in itertools.product(*rev_levels):
        cell_lvls = tuple(reversed(rev_comb))
        mask = np.ones(df_clean.height, dtype=bool)
        for arr, lv in zip(fac_arrays, cell_lvls):
            mask &= arr == lv
        if not np.any(mask):
            continue
        for var in numeric_vars:
            stats_dict = _step_cell_descriptives(
                sub_desc, tuple(numeric_vars), var, tuple(factors), cell_lvls, eff_tr
            )
            row: dict[str, Any] = {f"factor_{idx}": lv for idx, lv in enumerate(cell_lvls)}
            if covariates:
                row["variable"] = display_of(var, dmap)
            row.update(stats_dict)
            rows.append(sanitize_row(row))

    report.table("descriptivesTable", "Descriptives", columns=cols, rows=rows, footnotes=footnotes)


def _emit_descriptive_and_raincloud_plots(
    report: jasp.Report,
    data: jasp.Dataset,
    opts: _BaseAnovaAncovaOptions,
    dep: str,
    factors: list[str],
    covariates: list[str],
    dmap: dict[str, str],
) -> None:
    # 1. Descriptives Plots
    h_axis = opts.descriptive_plot_horizontal_axis
    if h_axis and (h_axis in factors or h_axis in covariates):
        sep_lines = opts.descriptive_plot_separate_lines
        if sep_lines not in factors:
            sep_lines = ""
        sep_plot = opts.descriptive_plot_separate_plot
        if sep_plot not in factors:
            sep_plot = ""

        plot_facs = [f for f in dict.fromkeys([h_axis, sep_lines, sep_plot]) if f in factors]
        plot_nums = [dep] + ([h_axis] if h_axis in covariates else [])
        sub_p = data.select([*plot_nums, *plot_facs])
        df_p, rids_p, lvl_map = _extract_complete_df(sub_p, plot_nums, plot_facs)

        plot_lvls: list[str | None] = lvl_map[sep_plot] if sep_plot else [None]
        plot_nodes: list[jasp.ResultNode] = []

        for idx, plv in enumerate(plot_lvls):
            if plv is not None:
                m = df_p[sep_plot].cast(pl.String).to_numpy() == plv
                idx_m = np.where(m)[0].tolist()
                df_sub = df_p[idx_m]
                rids_sub = [rids_p[k] for k in idx_m]
                title = f"{display_of(sep_plot, dmap)}: {plv}"
                pid = f"descriptives_plot_{idx}_{safe_slug(plv)}"
            else:
                df_sub = df_p
                rids_sub = rids_p
                title = f"{display_of(h_axis, dmap)} - {display_of(dep, dmap)}"
                pid = "descriptives_plot"

            if df_sub.height == 0:
                continue

            if h_axis in covariates:
                x_arr = df_sub[h_axis].cast(pl.Float64).to_numpy()
                y_arr = df_sub[dep].cast(pl.Float64).to_numpy()
                grp_vals = df_sub[sep_lines].cast(pl.String).to_list() if sep_lines else None
                grp_ord = lvl_map[sep_lines] if sep_lines else None
                chart = build_ancova_scatter_plot(
                    x_arr,
                    y_arr,
                    row_ids=rids_sub,
                    x_label=display_of(h_axis, dmap),
                    y_label=display_of(dep, dmap),
                    groups=grp_vals,
                    group_order=grp_ord,
                    group_label=display_of(sep_lines, dmap) if sep_lines else "Group",
                    show_ci=opts.descriptive_plot_error_bar,
                    ci_level=opts.descriptive_plot_ci_level,
                )
            else:
                x_vals = df_sub[h_axis].cast(pl.String).to_list()
                y_arr = df_sub[dep].cast(pl.Float64).to_numpy()
                s_vals = df_sub[sep_lines].cast(pl.String).to_list() if sep_lines else None
                s_ord = lvl_map[sep_lines] if sep_lines else None
                chart = build_descriptives_interval_plot(
                    x_vals,
                    y_arr,
                    x_order=lvl_map[h_axis],
                    x_label=display_of(h_axis, dmap),
                    y_label=display_of(dep, dmap),
                    series_vals=s_vals,
                    series_order=s_ord,
                    series_label=display_of(sep_lines, dmap) if sep_lines else "Group",
                    show_error_bars=opts.descriptive_plot_error_bar,
                    error_bar_type=opts.descriptive_plot_error_bar_type,
                    ci_level=opts.descriptive_plot_ci_level,
                )
            plot_nodes.append(
                jasp.VegaLitePlotNode(id=pid, title=title, spec=chart.to_dict())
            )

        if plot_nodes:
            report.section("descriptivesPlotContainer", "Descriptives Plots", plot_nodes)

    # 2. Raincloud Plots
    rc_axis = opts.rain_cloud_horizontal_axis
    if rc_axis and rc_axis in factors:
        rc_sep = opts.rain_cloud_separate_plots
        if rc_sep not in factors:
            rc_sep = ""
        rc_facs = list(dict.fromkeys([f for f in (rc_axis, rc_sep) if f]))
        sub_rc = data.select([dep, *rc_facs])
        df_rc, rids_rc, lvl_map = _extract_complete_df(sub_rc, [dep], rc_facs)

        rc_lvls: list[str | None] = lvl_map[rc_sep] if rc_sep else [None]
        rc_nodes: list[jasp.ResultNode] = []
        y_lbl = opts.rain_cloud_y_axis_label.strip() or display_of(dep, dmap)

        for idx, plv in enumerate(rc_lvls):
            if plv is not None:
                m = df_rc[rc_sep].cast(pl.String).to_numpy() == plv
                idx_m = np.where(m)[0].tolist()
                df_sub = df_rc[idx_m]
                rids_sub = [rids_rc[k] for k in idx_m]
                title = f"{display_of(rc_sep, dmap)}: {plv}"
                pid = f"raincloud_{idx}_{safe_slug(plv)}"
            else:
                df_sub = df_rc
                rids_sub = rids_rc
                title = f"{display_of(rc_axis, dmap)}"
                pid = "raincloud_plot"

            if df_sub.height < 2:
                continue
            chart = build_raincloud_plot(
                groups=df_sub[rc_axis].cast(pl.String).to_list(),
                values=df_sub[dep].cast(pl.Float64).to_numpy(),
                row_ids=rids_sub,
                group_order=lvl_map[rc_axis],
                group_label=display_of(rc_axis, dmap),
                value_label=y_lbl,
                horizontal=opts.rain_cloud_horizontal_display,
            )
            rc_nodes.append(jasp.VegaLitePlotNode(id=pid, title=title, spec=chart.to_dict()))

        if rc_nodes:
            report.section("rainCloudContainer", "Raincloud Plots", rc_nodes)


def _run_anova_impl(
    report: jasp.Report,
    data: jasp.Dataset,
    opts: AnovaRobustOptions | AncovaRobustOptions,
    dmap: dict[str, str],
) -> None:
    dep = opts.dependent
    factors = opts.fixed_factors
    method = opts.robust_method
    tr = opts.trim_proportion
    nboot = opts.bootstrap_samples
    n_fac = len(factors)
    ready = bool(dep) and n_fac >= 1

    # Main Robust ANOVA table schema
    if method in ("trimmedMeans", "trimmedMeansBootstrap") and n_fac <= 1:
        cols = [jasp.TableColumn(key="test", label="Test Statistic", type="number")]
        if method == "trimmedMeans":
            cols.append(jasp.TableColumn(key="df1", label="df1", type="number"))
            cols.append(jasp.TableColumn(key="df2", label="df2", type="number"))
        cols.append(jasp.TableColumn(key="p", label="p", type="pvalue"))
        cols.append(jasp.TableColumn(key="effsize", label="ξ", type="number"))
        if method == "trimmedMeansBootstrap":
            cols.append(jasp.TableColumn(key="varExplained", label="Var. Explained", type="number"))
    elif n_fac >= 2:
        cols = [
            jasp.TableColumn(key="effect", label="Effect", type="string"),
            jasp.TableColumn(key="test", label="Test Statistic", type="number"),
            jasp.TableColumn(key="p", label="p", type="pvalue"),
        ]
    else:
        cols = [
            jasp.TableColumn(key="test", label="Test Statistic", type="number"),
            jasp.TableColumn(key="critVal", label="Critical Value", type="number"),
            jasp.TableColumn(key="p", label="p", type="pvalue"),
        ]

    if not ready:
        report.table("anovaRobustTable", "Robust ANOVA", columns=cols, rows=[])
        if opts.descriptives_table:
            _emit_descriptives_table(
                report, data, dep, factors, [], dmap, is_median=(method == "medians"), tr=tr, ready=False
            )
        return

    # Validation before computation
    if method == "trimmedMeans" and n_fac > 3:
        report.callout("anova_error", "Robust ANOVA with trimmed means supports at most 3 factors.", level="error")
        return
    if method == "trimmedMeansBootstrap" and n_fac > 1:
        report.callout(
            "anova_error",
            "Bootstrap robust ANOVA is currently only supported for one-way designs.",
            level="error",
        )
        return
    if method == "medians" and n_fac > 2:
        report.callout("anova_error", "Robust ANOVA with medians supports at most 2 factors.", level="error")
        return

    try:
        sub_main = data.select([dep, *factors])
        fit = _step_anova_fit(sub_main, dep, tuple(factors), method, tr, nboot)
    except jasp.CancelledError:
        raise
    except Exception as exc:
        report.callout("anova_error", f"Robust ANOVA failed: {exc}", level="error")
        return

    res = fit["result"]
    rows: list[dict[str, Any]] = []
    fn_texts: list[str] = []

    if method == "trimmedMeans" and n_fac == 1:
        rows.append(
            sanitize_row(
                {
                    "test": res["test"],
                    "df1": res["df1"],
                    "df2": res["df2"],
                    "p": res["p_value"],
                    "effsize": res["effsize"],
                }
            )
        )
        fn_texts.append(f"Heteroscedastic one-way ANOVA for trimmed means ({tr * 100:.0f}% trimming).")
        fn_texts.append("ξ denotes the explanatory measure of effect size.")
    elif method == "trimmedMeansBootstrap" and n_fac == 1:
        rows.append(
            sanitize_row(
                {
                    "test": res["test"],
                    "p": res["p_value"],
                    "effsize": res["effsize"],
                    "varExplained": res["var_explained"],
                }
            )
        )
        fn_texts.append(
            f"Percentile t-bootstrap one-way ANOVA for trimmed means ({tr * 100:.0f}% trimming, {nboot} bootstrap samples)."
        )
        fn_texts.append("ξ denotes the explanatory measure of effect size.")
    elif method == "medians" and n_fac == 1:
        rows.append(
            sanitize_row(
                {"test": res["test"], "critVal": res["crit_val"], "p": res["p_value"]}
            )
        )
        fn_texts.append("Heteroscedastic one-way ANOVA for medians.")
    elif n_fac == 2:
        f0, f1 = display_of(factors[0], dmap), display_of(factors[1], dmap)
        rows.extend(
            [
                sanitize_row({"effect": f0, "test": res["Qa"], "p": res["A_p_value"]}),
                sanitize_row({"effect": f1, "test": res["Qb"], "p": res["B_p_value"]}),
                sanitize_row(
                    {"effect": f"{f0}{INTERACTION_SEP}{f1}", "test": res["Qab"], "p": res["AB_p_value"]}
                ),
            ]
        )
        fn_texts.append(
            f"Two-way ANOVA for trimmed means ({tr * 100:.0f}% trimming)."
            if method == "trimmedMeans"
            else "Two-way ANOVA for medians."
        )
    elif n_fac == 3:
        f0, f1, f2 = (display_of(f, dmap) for f in factors)
        rows.extend(
            [
                sanitize_row({"effect": f0, "test": res["Qa"], "p": res["A_p_value"]}),
                sanitize_row({"effect": f1, "test": res["Qb"], "p": res["B_p_value"]}),
                sanitize_row({"effect": f2, "test": res["Qc"], "p": res["C_p_value"]}),
                sanitize_row({"effect": f"{f0}{INTERACTION_SEP}{f1}", "test": res["Qab"], "p": res["AB_p_value"]}),
                sanitize_row({"effect": f"{f0}{INTERACTION_SEP}{f2}", "test": res["Qac"], "p": res["AC_p_value"]}),
                sanitize_row({"effect": f"{f1}{INTERACTION_SEP}{f2}", "test": res["Qbc"], "p": res["BC_p_value"]}),
                sanitize_row(
                    {
                        "effect": f"{f0}{INTERACTION_SEP}{f1}{INTERACTION_SEP}{f2}",
                        "test": res["Qabc"],
                        "p": res["ABC_p_value"],
                    }
                ),
            ]
        )
        fn_texts.append(f"Three-way ANOVA for trimmed means ({tr * 100:.0f}% trimming).")

    fn_texts.append(WILCOX_CITATION)
    report.table(
        "anovaRobustTable",
        "Robust ANOVA",
        columns=cols,
        rows=rows,
        footnotes=make_footnotes("anova", fn_texts),
    )

    # Descriptives table
    if opts.descriptives_table:
        _emit_descriptives_table(
            report, data, dep, factors, [], dmap, is_median=(method == "medians"), tr=tr, ready=True
        )

    # Effect Size Table (ANOVA only)
    if isinstance(opts, AnovaRobustOptions) and opts.effect_size_table:
        es_cols = [
            jasp.TableColumn(key="level1", label=" ", type="string", combineAbove=True),
            jasp.TableColumn(key="level2", label=" ", type="string"),
            jasp.TableColumn(key="xi", label="ξ", type="number"),
            jasp.TableColumn(key="ciLower", label="Lower", type="number", overtitle="95% CI"),
            jasp.TableColumn(key="ciUpper", label="Upper", type="number", overtitle="95% CI"),
        ]
        es_fns = make_footnotes(
            "es",
            ["ξ is the Algina-Keselman-Penfield robust standardised mean difference (WRS2::akp.effect)."],
        )
        if n_fac != 1:
            report.callout(
                "effect_size_error",
                "Robust effect sizes are only computed for one-way designs.",
                level="warning",
            )
        else:
            f0 = factors[0]
            sub_es = data.select([dep, f0])
            _, _, lvl_map = _extract_complete_df(sub_es, [dep], [f0])
            lvls = lvl_map[f0]
            es_rows: list[dict[str, Any]] = []
            for l1, l2 in itertools.combinations(lvls, 2):
                es = _step_akp_pair(sub_es, dep, f0, l1, l2, tr)
                es_rows.append(
                    sanitize_row(
                        {
                            "level1": l1,
                            "level2": l2,
                            "xi": es["xi"],
                            "ciLower": es["ci_lower"],
                            "ciUpper": es["ci_upper"],
                        }
                    )
                )
            report.table(
                "effectSizeTable",
                "Robust Effect Sizes",
                columns=es_cols,
                rows=es_rows,
                footnotes=es_fns,
            )

    # Post Hoc Comparisons (ANOVA only)
    if isinstance(opts, AnovaRobustOptions) and opts.post_hoc_terms:
        ph_nodes: list[jasp.ResultNode] = []
        corr_specs: list[tuple[str, str, str]] = []
        if opts.post_hoc_correction_hochberg:
            corr_specs.append(("p_hochberg", "hochberg", "p_Hochberg"))
        if opts.post_hoc_correction_bonferroni:
            corr_specs.append(("p_bonferroni", "bonferroni", "p_Bonf"))
        if opts.post_hoc_correction_holm:
            corr_specs.append(("p_holm", "holm", "p_Holm"))

        for term_idx, comps_term in enumerate(opts.post_hoc_terms):
            if not comps_term:
                continue
            term_col = comps_term[0]
            term_disp = INTERACTION_SEP.join(display_of(c, dmap) for c in comps_term)
            tid = f"posthoc_{term_idx}_{safe_slug(term_disp)}"
            t_title = f"Post Hoc Comparisons - {term_disp}"

            if method == "medians":
                ph_nodes.append(
                    jasp.CalloutNode(
                        id=f"{tid}_err",
                        title=t_title,
                        content="Post hoc comparisons are not available for the medians method.",
                        level="warning",
                    )
                )
                continue

            if len(comps_term) != 1 or term_col not in factors:
                ph_nodes.append(
                    jasp.CalloutNode(
                        id=f"{tid}_err",
                        title=t_title,
                        content=f"Could not compute post hoc comparisons for {term_disp}.",
                        level="warning",
                    )
                )
                continue

            ph_cols: list[jasp.TableColumn] = [
                jasp.TableColumn(key="contrast_A", label=" ", type="string", combineAbove=True),
                jasp.TableColumn(key="contrast_B", label=" ", type="string"),
                jasp.TableColumn(key="estimate", label="Difference", type="number"),
            ]
            if opts.post_hoc_ci:
                ci_title = f"{round(opts.post_hoc_ci_level * 100)}% CI"
                ph_cols.append(
                    jasp.TableColumn(key="ciLower", label="Lower", type="number", overtitle=ci_title)
                )
                ph_cols.append(
                    jasp.TableColumn(key="ciUpper", label="Upper", type="number", overtitle=ci_title)
                )
            for col_key, _, col_lbl in corr_specs:
                ph_cols.append(jasp.TableColumn(key=col_key, label=col_lbl, type="pvalue"))
            if opts.post_hoc_significance_flag:
                ph_cols.append(jasp.TableColumn(key="sig", label=" ", type="string"))

            try:
                sub_ph = data.select([dep, term_col])
                ph_res = _step_posthoc_term(
                    sub_ph, dep, term_col, method, tr, nboot, opts.post_hoc_ci_level
                )
            except jasp.CancelledError:
                raise
            except Exception as exc:
                ph_nodes.append(
                    jasp.CalloutNode(
                        id=f"{tid}_err",
                        title=t_title,
                        content=f"Could not compute post hoc comparisons for {term_disp}: {exc}",
                        level="error",
                    )
                )
                continue

            lvls = ph_res["levels"]
            comp_list = ph_res["comps"]
            raw_ps = np.array([c["p_raw"] for c in comp_list], dtype=np.float64)
            adj_map: dict[str, np.ndarray] = {}
            for col_key, adj_m, _ in corr_specs:
                # For mcppb20, WRS2 reports the bootstrap p-value directly across columns (matching Classic R)
                if method == "trimmedMeansBootstrap":
                    adj_map[col_key] = raw_ps
                else:
                    adj_map[col_key] = js.p_adjust(raw_ps, method=adj_m)

            primary_p = (
                adj_map[corr_specs[0][0]]
                if corr_specs
                else (raw_ps if method == "trimmedMeansBootstrap" else js.p_adjust(raw_ps, method="hochberg"))
            )

            ph_rows: list[dict[str, Any]] = []
            for row_i, comp in enumerate(comp_list):
                row: dict[str, Any] = {
                    "contrast_A": lvls[comp["i"]],
                    "contrast_B": lvls[comp["j"]],
                    "estimate": comp["psihat"],
                }
                if opts.post_hoc_ci:
                    row["ciLower"] = comp["ci_lower"]
                    row["ciUpper"] = comp["ci_upper"]
                for col_key, _, _ in corr_specs:
                    row[col_key] = float(adj_map[col_key][row_i])
                if opts.post_hoc_significance_flag:
                    row["sig"] = sig_stars(float(primary_p[row_i]))
                ph_rows.append(sanitize_row(row))

            ph_nodes.append(
                jasp.TableNode(id=tid, title=t_title, columns=ph_cols, rows=ph_rows)
            )

        if ph_nodes:
            report.section("postHocContainer", "Post Hoc Tests", ph_nodes)

    _emit_descriptive_and_raincloud_plots(report, data, opts, dep, factors, [], dmap)


# ── Registered Analysis Entry Points ─────────────────────────────────────────


@jasp.analysis("AnovaRobust", options_model=AnovaRobustOptions)
def anova_robust(data: jasp.Dataset, opts: AnovaRobustOptions) -> jasp.Report:
    """NEO Python implementation of Classic JASP `AnovaRobust`."""
    report = jasp.Report()
    all_cols = list(dict.fromkeys([c for c in [opts.dependent, *opts.fixed_factors] if c]))
    dmap = build_display_map(data, all_cols)
    _run_anova_impl(report, data, opts, dmap)
    return report


@jasp.analysis("AncovaRobust", options_model=AncovaRobustOptions)
def ancova_robust(data: jasp.Dataset, opts: AncovaRobustOptions) -> jasp.Report:
    """NEO Python implementation of Classic JASP `AncovaRobust`."""
    report = jasp.Report()
    dep = opts.dependent
    factors = opts.fixed_factors
    covariates = opts.covariates
    all_cols = list(dict.fromkeys([c for c in [dep, *factors, *covariates] if c]))
    dmap = build_display_map(data, all_cols)

    # Without a covariate, Classic JASP delegates AncovaRobust directly to Robust ANOVA
    if not covariates:
        _run_anova_impl(report, data, opts, dmap)
        return report

    ready = bool(dep) and len(factors) >= 1
    anc_cols = [
        jasp.TableColumn(key="covariate", label="Covariate Value", type="number"),
        jasp.TableColumn(key="n1", label="n (Group 1)", type="int"),
        jasp.TableColumn(key="n2", label="n (Group 2)", type="int"),
        jasp.TableColumn(key="trDiff", label="Δ Trimmed Mean", type="number"),
        jasp.TableColumn(key="se", label="SE", type="number"),
        jasp.TableColumn(key="ciLower", label="Lower", type="number", overtitle="95% CI"),
        jasp.TableColumn(key="ciUpper", label="Upper", type="number", overtitle="95% CI"),
        jasp.TableColumn(key="test", label="Test Statistic", type="number"),
        jasp.TableColumn(key="p", label="p", type="pvalue"),
    ]

    if not ready:
        report.table("ancovaRobustTable", "Robust ANCOVA", columns=anc_cols, rows=[])
        if opts.descriptives_table:
            _emit_descriptives_table(
                report, data, dep, factors, covariates, dmap, is_median=False, tr=opts.trim_proportion, ready=False
            )
        return report

    fac0 = factors[0]
    cov0 = covariates[0]
    try:
        sub_anc = data.select([dep, fac0, cov0])
        fit = _step_ancova_fit(
            sub_anc, dep, fac0, cov0, opts.robust_method, opts.trim_proportion, opts.bootstrap_samples
        )
    except jasp.CancelledError:
        raise
    except Exception as exc:
        report.callout("ancova_error", f"Robust ANCOVA failed: {exc}", level="error")
        return report

    lvls = fit["levels"]
    rows = [sanitize_row(r) for r in fit["rows"]]
    fn_texts = [f"Group 1: {lvls[0]}; Group 2: {lvls[1]}"]
    if opts.robust_method == "trimmedMeansBootstrap":
        fn_texts.append(
            f"Bootstrap ANCOVA with trimmed means ({opts.trim_proportion * 100:.0f}% trimming, {opts.bootstrap_samples} bootstrap samples)."
        )
    else:
        fn_texts.append(f"Trimmed means compared using {opts.trim_proportion * 100:.0f}% trimming.")
    fn_texts.append(WILCOX_CITATION)

    report.table(
        "ancovaRobustTable",
        "Robust ANCOVA",
        columns=anc_cols,
        rows=rows,
        footnotes=make_footnotes("ancova", fn_texts),
    )

    if opts.descriptives_table:
        _emit_descriptives_table(
            report, data, dep, factors, covariates, dmap, is_median=False, tr=opts.trim_proportion, ready=True
        )

    _emit_descriptive_and_raincloud_plots(report, data, opts, dep, factors, covariates, dmap)
    return report
