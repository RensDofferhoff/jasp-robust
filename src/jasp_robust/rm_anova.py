"""Robust Repeated Measures & Mixed ANOVA (`AnovaRepeatedMeasuresRobust`) NEO Python analysis."""

from __future__ import annotations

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
    RMFactorSpec,
    build_display_map,
    coerce_rm_cells,
    coerce_rm_factors,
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
from ._plots import build_descriptives_interval_plot, build_raincloud_plot
from ._wrs2 import (
    bwtrim,
    pairdepb,
    rmanova,
    rmanovab,
    rmmcp,
    robust_summary,
    sppba_sppbb_sppbi,
)


class AnovaRepeatedMeasuresRobustOptions(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    repeated_measures_factors: list[RMFactorSpec] = Field(
        default_factory=list, alias="repeatedMeasuresFactors"
    )
    repeated_measures_cells: list[str] = Field(
        default_factory=list, alias="repeatedMeasuresCells"
    )
    between_subject_factors: list[str] = Field(
        default_factory=list, alias="betweenSubjectFactors"
    )
    robust_method: str = Field(default="trimmedMeans", alias="robustMethod")
    trim_proportion: float = Field(default=0.2, alias="trimProportion")
    bootstrap_samples: int = Field(default=599, alias="bootstrapSamples")
    descriptives_table: bool = Field(default=False, alias="descriptivesTable")
    post_hoc_terms: list[list[str]] = Field(default_factory=list, alias="postHocTerms")
    post_hoc_correction_hochberg: bool = Field(default=True, alias="postHocCorrectionHochberg")
    post_hoc_correction_bonferroni: bool = Field(default=False, alias="postHocCorrectionBonferroni")
    post_hoc_correction_holm: bool = Field(default=False, alias="postHocCorrectionHolm")
    post_hoc_ci: bool = Field(default=False, alias="postHocCi")
    post_hoc_ci_level: float = Field(default=0.95, alias="postHocCiLevel")
    post_hoc_significance_flag: bool = Field(default=False, alias="postHocSignificanceFlag")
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
        for key in ("repeatedMeasuresFactors", "repeated_measures_factors"):
            if key in d:
                d[key] = coerce_rm_factors(d[key])
        for key in ("repeatedMeasuresCells", "repeated_measures_cells"):
            if key in d:
                d[key] = coerce_rm_cells(d[key])
        for key in ("betweenSubjectFactors", "between_subject_factors"):
            if key in d:
                d[key] = coerce_str_list(d[key])
        for key in ("postHocTerms", "post_hoc_terms"):
            if key in d:
                d[key] = coerce_term_list(d[key])
        for key in (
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


# ── Complete-Case Wide Matrix Extractor ──────────────────────────────────────


def _extract_rm_matrix(
    data: jasp.Dataset,
    rm_cells: list[str],
    bs_factor: str | None,
) -> tuple[np.ndarray, np.ndarray | None, list[str], list[int]]:
    cols = list(dict.fromkeys([*rm_cells, *([bs_factor] if bs_factor else [])]))
    sub = data.select(cols)
    df = sub.to_polars()
    rids = get_row_ids(sub, df.height)

    bs_levels: list[str] = (
        jasp.factor_levels(df[bs_factor], observed_only=True) if bs_factor else []
    )
    mask = np.ones(df.height, dtype=bool)
    num_cols: list[np.ndarray] = []
    for c in rm_cells:
        s = df[c].cast(pl.Float64)
        arr = s.fill_null(float("nan")).to_numpy()
        if has_infinity(arr):
            raise ValueError("Repeated measures variable contains infinite values.")
        mask &= s.is_not_null().to_numpy() & np.isfinite(arr)
        num_cols.append(arr)
    if bs_factor:
        mask &= df[bs_factor].is_not_null().to_numpy()

    idx = np.where(mask)[0].tolist()
    x_mat = np.column_stack([a[idx] for a in num_cols]).astype(np.float64)
    rids_clean = [rids[i] for i in idx]
    if bs_factor:
        bs_arr = df[bs_factor].cast(pl.String).to_numpy()[idx]
        obs = set(bs_arr.tolist())
        bs_levels = [lv for lv in bs_levels if lv in obs]
    else:
        bs_arr = None
    return x_mat, bs_arr, bs_levels, rids_clean


# ── Cached Computation Steps (@jasp.step) ────────────────────────────────────


@jasp.step(cache="auto")
def _step_rm_within(
    sub_data: jasp.Dataset,
    rm_cells: tuple[str, ...],
    method: str,
    tr: float,
    nboot: int,
) -> dict[str, Any]:
    x_mat, _, _, _ = _extract_rm_matrix(sub_data, list(rm_cells), None)
    if method == "trimmedMeansBootstrap":
        return rmanovab(x_mat, tr=tr, nboot=nboot, seed=1)
    return rmanova(x_mat, tr=tr)


@jasp.step(cache="auto")
def _step_rm_mixed(
    sub_data: jasp.Dataset,
    rm_cells: tuple[str, ...],
    bs_factor: str,
    method: str,
    tr: float,
    nboot: int,
) -> dict[str, Any]:
    x_mat, bs_arr, bs_levels, _ = _extract_rm_matrix(sub_data, list(rm_cells), bs_factor)
    assert bs_arr is not None
    if len(bs_levels) < 2:
        raise ValueError("Between-subjects factor must have at least 2 observed levels.")
    groups_x = [x_mat[bs_arr == lv, :] for lv in bs_levels]
    if method == "trimmedMeansBootstrap":
        return sppba_sppbb_sppbi(groups_x, nboot=nboot, seed=1)
    return bwtrim(groups_x, tr=tr)


@jasp.step(cache="auto")
def _step_rm_posthoc(
    sub_data: jasp.Dataset,
    rm_cells: tuple[str, ...],
    bs_factor: str | None,
    method: str,
    tr: float,
    nboot: int,
    ci_level: float,
) -> list[dict[str, Any]]:
    # Note: listwise deletion matches the main RM model (including bs_factor if present)
    x_mat, _, _, _ = _extract_rm_matrix(sub_data, list(rm_cells), bs_factor)
    alpha = 1.0 - ci_level
    if method == "trimmedMeansBootstrap":
        return pairdepb(x_mat, tr=tr, nboot=nboot, alpha=alpha, seed=1)
    return rmmcp(x_mat, tr=tr, alpha=alpha)


@jasp.step(cache="auto")
def _step_rm_cell_desc(
    sub_data: jasp.Dataset,
    rm_cells: tuple[str, ...],
    cell_idx: int,
    bs_factor: str | None,
    bs_level: str | None,
    tr: float,
) -> dict[str, Any]:
    x_mat, bs_arr, _, _ = _extract_rm_matrix(sub_data, list(rm_cells), bs_factor)
    col = x_mat[:, cell_idx]
    if bs_factor is not None and bs_arr is not None and bs_level is not None:
        col = col[bs_arr == bs_level]
    return robust_summary(col, tr=tr)


# ── Main Analysis Entry Point ────────────────────────────────────────────────


@jasp.analysis("AnovaRepeatedMeasuresRobust", options_model=AnovaRepeatedMeasuresRobustOptions)
def anova_repeated_measures_robust(
    data: jasp.Dataset,
    opts: AnovaRepeatedMeasuresRobustOptions,
) -> jasp.Report:
    """NEO Python implementation of Classic JASP `AnovaRepeatedMeasuresRobust`."""
    report = jasp.Report()
    rm_factors = opts.repeated_measures_factors
    rm_cells = opts.repeated_measures_cells
    bs_factors = opts.between_subject_factors
    method = opts.robust_method
    tr = opts.trim_proportion
    nboot = opts.bootstrap_samples

    all_cols = list(dict.fromkeys([c for c in [*rm_cells, *bs_factors] if c]))
    dmap = build_display_map(data, all_cols)

    show_df = method == "trimmedMeans"
    main_cols: list[jasp.TableColumn] = [
        jasp.TableColumn(key="effect", label="Effect", type="string"),
        jasp.TableColumn(key="test", label="Test Statistic", type="number"),
    ]
    if show_df:
        main_cols.append(jasp.TableColumn(key="df1", label="df1", type="number"))
        main_cols.append(jasp.TableColumn(key="df2", label="df2", type="number"))
    main_cols.append(jasp.TableColumn(key="p", label="p", type="pvalue"))

    ready = (
        len(rm_factors) >= 1
        and len(rm_cells) >= 2
        and all(bool(c) for c in rm_cells)
        and len(rm_cells) == len(rm_factors[0].levels)
    )

    if not ready:
        report.table("rmRobustTable", "Robust Repeated Measures ANOVA", columns=main_cols, rows=[])
        return report

    if len(rm_factors) > 1:
        report.callout(
            "rm_error",
            "Robust repeated measures ANOVA currently supports only one within-subjects factor.",
            level="error",
        )
        return report
    if len(bs_factors) > 1:
        report.callout(
            "rm_error",
            "Robust repeated measures ANOVA currently supports at most one between-subjects factor.",
            level="error",
        )
        return report
    if method == "medians":
        report.callout(
            "rm_error",
            "Median-based robust analysis is not currently supported for repeated measures designs. "
            "Please select Trimmed Means or Trimmed Means + Bootstrap.",
            level="error",
        )
        return report

    rm_factor = rm_factors[0]
    rm_name = rm_factor.name
    rm_levels = rm_factor.levels
    bs_factor = bs_factors[0] if bs_factors else None
    bs_disp = display_of(bs_factor, dmap) if bs_factor else ""

    sub_cols = [*rm_cells, *([bs_factor] if bs_factor else [])]
    sub_main = data.select(sub_cols)

    try:
        if bs_factor:
            res = _step_rm_mixed(sub_main, tuple(rm_cells), bs_factor, method, tr, nboot)
        else:
            res = _step_rm_within(sub_main, tuple(rm_cells), method, tr, nboot)
    except jasp.CancelledError:
        raise
    except Exception as exc:
        report.callout("rm_error", f"Robust RM ANOVA failed: {exc}", level="error")
        return report

    rows: list[dict[str, Any]] = []
    fn_texts: list[str] = []

    if not bs_factor:
        row: dict[str, Any] = {"effect": rm_name, "test": res["test"], "p": res["p_value"]}
        if show_df:
            row["df1"] = res["df1"]
            row["df2"] = res["df2"]
        rows.append(sanitize_row(row))
    else:
        int_name = f"{bs_disp}{INTERACTION_SEP}{rm_name}"
        if method == "trimmedMeansBootstrap":
            rows.append(
                sanitize_row(
                    {"effect": bs_disp, "test": res["between"]["test"], "p": res["between"]["p_value"]}
                )
            )
            rows.append(
                sanitize_row(
                    {"effect": rm_name, "test": res["within"]["test"], "p": res["within"]["p_value"]}
                )
            )
            rows.append(
                sanitize_row(
                    {
                        "effect": int_name,
                        "test": res["interaction"]["test"],
                        "p": res["interaction"]["p_value"],
                    }
                )
            )
        else:
            adf1, adf2 = res["A_df"]
            bdf1, bdf2 = res["B_df"]
            abdf1, abdf2 = res["AB_df"]
            rows.extend(
                [
                    sanitize_row(
                        {"effect": bs_disp, "test": res["Qa"], "df1": adf1, "df2": adf2, "p": res["A_p_value"]}
                    ),
                    sanitize_row(
                        {"effect": rm_name, "test": res["Qb"], "df1": bdf1, "df2": bdf2, "p": res["B_p_value"]}
                    ),
                    sanitize_row(
                        {
                            "effect": int_name,
                            "test": res["Qab"],
                            "df1": abdf1,
                            "df2": abdf2,
                            "p": res["AB_p_value"],
                        }
                    ),
                ]
            )

    if method == "trimmedMeansBootstrap":
        fn_texts.append(
            f"Bootstrap with trimmed means ({tr * 100:.0f}% trimming, {nboot} bootstrap samples)."
        )
        if not bs_factor and res.get("crit") is not None and math.isfinite(float(res["crit"])):
            fn_texts.append(
                f"Reject H₀ if the test statistic exceeds the critical value {float(res['crit']):.3f} "
                "(α = .05); no p-value is reported by this bootstrap procedure."
            )
    else:
        fn_texts.append(f"Trimmed means ({tr * 100:.0f}% trimming).")
    fn_texts.append(WILCOX_CITATION)

    report.table(
        "rmRobustTable",
        "Robust Repeated Measures ANOVA",
        columns=main_cols,
        rows=rows,
        footnotes=make_footnotes("rm", fn_texts),
    )

    # ── Descriptives Table ───────────────────────────────────────────────────
    if opts.descriptives_table:
        desc_cols: list[jasp.TableColumn] = [
            jasp.TableColumn(key="rm_factor", label=rm_name, type="string", combineAbove=True),
        ]
        if bs_factor:
            desc_cols.append(
                jasp.TableColumn(key="bs_factor", label=bs_disp, type="string", combineAbove=True)
            )
        desc_cols.extend(robust_desc_columns())

        _, _, bs_levels, _ = _extract_rm_matrix(sub_main, rm_cells, bs_factor)
        desc_rows: list[dict[str, Any]] = []
        if bs_factor:
            # Match Classic R interaction(rmFactor, bsFactor): rm varies fastest inside bs
            for blv in bs_levels:
                for c_idx, rlv in enumerate(rm_levels):
                    st = _step_rm_cell_desc(sub_main, tuple(rm_cells), c_idx, bs_factor, blv, tr)
                    row_d = {"rm_factor": rlv, "bs_factor": blv, **st}
                    desc_rows.append(sanitize_row(row_d))
        else:
            for c_idx, rlv in enumerate(rm_levels):
                st = _step_rm_cell_desc(sub_main, tuple(rm_cells), c_idx, None, None, tr)
                row_d = {"rm_factor": rlv, **st}
                desc_rows.append(sanitize_row(row_d))

        report.table(
            "descriptivesTable",
            "Descriptives",
            columns=desc_cols,
            rows=desc_rows,
            footnotes=make_footnotes("rm_desc", [robust_desc_footnote(tr)]),
        )

    # ── Post Hoc Comparisons ─────────────────────────────────────────────────
    if opts.post_hoc_terms:
        ph_nodes: list[jasp.ResultNode] = []
        corr_specs: list[tuple[str, str, str]] = []
        if opts.post_hoc_correction_hochberg:
            corr_specs.append(("p_hochberg", "hochberg", "p_Hochberg"))
        if opts.post_hoc_correction_bonferroni:
            corr_specs.append(("p_bonferroni", "bonferroni", "p_Bonf"))
        if opts.post_hoc_correction_holm:
            corr_specs.append(("p_holm", "holm", "p_Holm"))

        ci_title = f"{round(opts.post_hoc_ci_level * 100)}% CI"

        for idx, comps_term in enumerate(opts.post_hoc_terms):
            if not comps_term:
                continue
            term_disp = INTERACTION_SEP.join(
                rm_name if c == rm_name else display_of(c, dmap) for c in comps_term
            )
            tid = f"rm_posthoc_{idx}_{safe_slug(term_disp)}"
            t_title = f"Post Hoc Comparisons - {term_disp}"

            is_within = len(comps_term) == 1 and comps_term[0] == rm_name
            ph_cols: list[jasp.TableColumn] = [
                jasp.TableColumn(key="contrast_A", label=" ", type="string", combineAbove=True),
                jasp.TableColumn(key="contrast_B", label=" ", type="string"),
                jasp.TableColumn(key="psihat", label="Δ Trimmed Mean", type="number"),
                jasp.TableColumn(key="ciLower", label="Lower", type="number", overtitle=ci_title),
                jasp.TableColumn(key="ciUpper", label="Upper", type="number", overtitle=ci_title),
                jasp.TableColumn(key="p", label="p", type="pvalue"),
            ]
            for col_key, _, col_lbl in corr_specs:
                ph_cols.append(jasp.TableColumn(key=col_key, label=col_lbl, type="pvalue"))
            if opts.post_hoc_significance_flag:
                ph_cols.append(jasp.TableColumn(key="sig", label=" ", type="string"))

            if not is_within:
                ph_nodes.append(
                    jasp.TableNode(
                        id=tid,
                        title=t_title,
                        columns=ph_cols,
                        rows=[],
                        footnotes=make_footnotes(
                            tid,
                            ["Robust post hoc tests are only available for within-subjects factors."],
                        ),
                    )
                )
                continue

            try:
                comp_list = _step_rm_posthoc(
                    sub_main, tuple(rm_cells), bs_factor, method, tr, nboot, opts.post_hoc_ci_level
                )
            except jasp.CancelledError:
                raise
            except Exception as exc:
                ph_nodes.append(
                    jasp.CalloutNode(
                        id=f"{tid}_err",
                        title=t_title,
                        content=f"Post hoc tests failed: {exc}",
                        level="error",
                    )
                )
                continue

            raw_ps = np.array([c["p_raw"] for c in comp_list], dtype=np.float64)
            adj_map = {col_key: js.p_adjust(raw_ps, method=adj_m) for col_key, adj_m, _ in corr_specs}
            primary_p = adj_map[corr_specs[0][0]] if corr_specs else raw_ps

            ph_rows: list[dict[str, Any]] = []
            for row_i, comp in enumerate(comp_list):
                r_out: dict[str, Any] = {
                    "contrast_A": rm_levels[comp["i"]],
                    "contrast_B": rm_levels[comp["j"]],
                    "psihat": comp["psihat"],
                    "ciLower": comp["ci_lower"],
                    "ciUpper": comp["ci_upper"],
                    "p": comp["p_raw"],
                }
                for col_key, _, _ in corr_specs:
                    r_out[col_key] = float(adj_map[col_key][row_i])
                if opts.post_hoc_significance_flag:
                    r_out["sig"] = sig_stars(float(primary_p[row_i]))
                ph_rows.append(sanitize_row(r_out))

            ph_nodes.append(jasp.TableNode(id=tid, title=t_title, columns=ph_cols, rows=ph_rows))

        if ph_nodes:
            report.section("rmRobustPostHocContainer", "Post Hoc Tests", ph_nodes)

    # ── Plots (Descriptives + Raincloud) ─────────────────────────────────────
    h_axis = opts.descriptive_plot_horizontal_axis
    rc_axis = opts.rain_cloud_horizontal_axis
    valid_factors = {rm_name} | ({bs_factor} if bs_factor else set())

    if (h_axis and h_axis in valid_factors) or (rc_axis and rc_axis in valid_factors):
        x_mat, bs_arr, bs_levels, rids = _extract_rm_matrix(sub_main, rm_cells, bs_factor)
        n_subj, k_cnt = x_mat.shape

        # Compute Morey-Cousineau subject-normalized values for within-subjects error bars
        subj_means = np.mean(x_mat, axis=1, keepdims=True)
        if bs_factor and bs_arr is not None:
            norm_mat = np.empty_like(x_mat)
            for blv in bs_levels:
                bm = bs_arr == blv
                gmean = float(np.mean(x_mat[bm, :]))
                norm_mat[bm, :] = x_mat[bm, :] - subj_means[bm, :] + gmean
        else:
            norm_mat = x_mat - subj_means + float(np.mean(x_mat))
        morey = math.sqrt(k_cnt / (k_cnt - 1.0)) if k_cnt > 1 else 1.0

        # Melt wide -> long
        long_y = x_mat.reshape(-1)
        long_norm_y = norm_mat.reshape(-1)
        long_rm = np.tile(np.asarray(rm_levels, dtype=object), n_subj)
        long_rids = np.repeat(np.asarray(rids, dtype=np.int64), k_cnt).tolist()
        long_bs = (
            np.repeat(bs_arr, k_cnt) if (bs_factor and bs_arr is not None) else None
        )

        def _get_col(name: str) -> tuple[np.ndarray, list[str], str]:
            if name == rm_name:
                return long_rm, list(rm_levels), rm_name
            assert bs_factor is not None and long_bs is not None
            return long_bs, list(bs_levels), bs_disp

        if h_axis and h_axis in valid_factors:
            sep_lines = opts.descriptive_plot_separate_lines
            if sep_lines not in valid_factors or sep_lines == h_axis:
                sep_lines = ""
            sep_plot = opts.descriptive_plot_separate_plot
            if sep_plot not in valid_factors or sep_plot in (h_axis, sep_lines):
                sep_plot = ""

            x_col, x_ord, x_lbl = _get_col(h_axis)
            s_col, s_ord, s_lbl = _get_col(sep_lines) if sep_lines else (None, None, "Group")
            p_col, p_ord, p_lbl = _get_col(sep_plot) if sep_plot else (None, [None], "")

            use_norm = opts.normalize_error_bars_descriptives and (h_axis == rm_name or sep_lines == rm_name)
            plot_nodes: list[jasp.ResultNode] = []

            for idx, plv in enumerate(p_ord):
                if plv is not None and p_col is not None:
                    m = p_col == plv
                    title = f"{p_lbl}: {plv}"
                    pid = f"rm_descriptives_plot_{idx}_{safe_slug(str(plv))}"
                else:
                    m = np.ones(len(long_y), dtype=bool)
                    title = f"{x_lbl}"
                    pid = "rm_descriptives_plot"

                chart = build_descriptives_interval_plot(
                    x_col[m].tolist(),
                    long_y[m],
                    x_order=x_ord,
                    x_label=x_lbl,
                    y_label="Dependent",
                    series_vals=s_col[m].tolist() if s_col is not None else None,
                    series_order=s_ord,
                    series_label=s_lbl,
                    show_error_bars=opts.descriptive_plot_error_bar,
                    error_bar_type=opts.descriptive_plot_error_bar_type,
                    ci_level=opts.descriptive_plot_ci_level,
                    norm_y_vals=long_norm_y[m] if use_norm else None,
                    morey_factor=morey if use_norm else 1.0,
                )
                plot_nodes.append(jasp.VegaLitePlotNode(id=pid, title=title, spec=chart.to_dict()))

            if plot_nodes:
                report.section("rmRobustDescriptivesPlotContainer", "Descriptives Plots", plot_nodes)

        if rc_axis and rc_axis in valid_factors:
            rc_sep = opts.rain_cloud_separate_plots
            if rc_sep not in valid_factors or rc_sep == rc_axis:
                rc_sep = ""
            x_col, x_ord, x_lbl = _get_col(rc_axis)
            p_col, p_ord, p_lbl = _get_col(rc_sep) if rc_sep else (None, [None], "")
            y_lbl = opts.rain_cloud_y_axis_label.strip() or "Dependent"

            rc_nodes: list[jasp.ResultNode] = []
            for idx, plv in enumerate(p_ord):
                if plv is not None and p_col is not None:
                    m = p_col == plv
                    title = f"{p_lbl}: {plv}"
                    pid = f"rm_raincloud_{idx}_{safe_slug(str(plv))}"
                else:
                    m = np.ones(len(long_y), dtype=bool)
                    title = f"{x_lbl}"
                    pid = "rm_raincloud_plot"

                rids_sub = [r for r, keep in zip(long_rids, m.tolist()) if keep]
                chart = build_raincloud_plot(
                    groups=x_col[m].tolist(),
                    values=long_y[m],
                    row_ids=rids_sub,
                    group_order=x_ord,
                    group_label=x_lbl,
                    value_label=y_lbl,
                    horizontal=opts.rain_cloud_horizontal_display,
                )
                rc_nodes.append(jasp.VegaLitePlotNode(id=pid, title=title, spec=chart.to_dict()))

            if rc_nodes:
                report.section("rmRobustRainCloudContainer", "Raincloud Plots", rc_nodes)

    return report
