"""Robust Correlation (`CorrelationRobust`) NEO Python analysis (`WRS2::pbcor` & `wincor`)."""

from __future__ import annotations

import itertools
import math
from typing import Any

import numpy as np
import polars as pl

import jasp
import jasp_stats as js

from ._common import (
    QmlTrim,
    build_display_map,
    display_of,
    get_row_ids,
    has_infinity,
    robust_desc_columns,
    robust_desc_footnote,
    sanitize_row,
    sig_stars,
)
from ._plots import build_correlation_scatter_plot
from ._wrs2 import pbcor, robust_summary, wincor


class CorrelationRobustOptions(jasp.OptionsModel):
    variables: jasp.QmlVars = jasp.Vars(min_numeric_levels=2)
    correlation_method: jasp.QmlStr = "percentageBend"
    trim_proportion: QmlTrim = 0.2
    sample_size: jasp.QmlBool = False
    significance_flagged: jasp.QmlBool = False
    descriptives_table: jasp.QmlBool = False
    alternative: jasp.QmlStr = "twoSided"
    scatter_plot: jasp.QmlBool = False


# ── Granular Per-Pair & Per-Variable Cached Steps ────────────────────────────


@jasp.step(cache="auto")
def _step_corr_pair(
    sub_data: jasp.Dataset,
    v1: str,
    v2: str,
    method: str,
    trim: float,
) -> dict[str, Any]:
    df = sub_data.to_polars()
    x = jasp.series_to_numeric(df[v1]).fill_null(float("nan")).to_numpy()
    y = jasp.series_to_numeric(df[v2]).fill_null(float("nan")).to_numpy()
    mask = np.isfinite(x) & np.isfinite(y)
    xc, yc = x[mask], y[mask]
    try:
        if method == "winsorized":
            res = wincor(xc, yc, tr=trim)
        else:
            res = pbcor(xc, yc, beta=trim)
        return {
            "cor": float(res["cor"]),
            "stat": float(res["test"]),
            "p_two": float(res["p_value"]),
            "n": int(res["n"]),
            "error": None,
        }
    except jasp.CancelledError:
        raise
    except Exception as exc:
        return {
            "cor": float("nan"),
            "stat": float("nan"),
            "p_two": float("nan"),
            "n": int(len(xc)),
            "error": str(exc),
        }


@jasp.step(cache="auto")
def _step_corr_var_desc(
    sub_data: jasp.Dataset,
    var: str,
    trim: float,
) -> dict[str, Any]:
    df = sub_data.to_polars()
    vals = jasp.series_to_numeric(df[var]).fill_null(float("nan")).to_numpy()
    return robust_summary(vals, tr=trim)


def _adjust_alternative_p(p_two: float, t_stat: float, alternative: str) -> float:
    if not math.isfinite(p_two) or not math.isfinite(t_stat):
        return p_two
    if alternative == "greater":
        return p_two / 2.0 if t_stat > 0.0 else 1.0 - p_two / 2.0
    if alternative == "less":
        return p_two / 2.0 if t_stat < 0.0 else 1.0 - p_two / 2.0
    return p_two


# ── Registered Analysis Entry Point ──────────────────────────────────────────


@jasp.analysis("CorrelationRobust", options_model=CorrelationRobustOptions)
def correlation_robust(
    data: jasp.Dataset,
    opts: CorrelationRobustOptions,
) -> jasp.Report:
    """NEO Python implementation of Classic JASP `CorrelationRobust`."""
    report = jasp.Report()
    vars_list = list(dict.fromkeys([v for v in opts.variables if v]))
    dmap = build_display_map(data, vars_list)
    method = opts.correlation_method
    trim = opts.trim_proportion
    alt = opts.alternative

    method_label = "Winsorized" if method == "winsorized" else "Percentage Bend"
    table_title = f"{method_label} Correlation"
    cor_col_type = "string" if opts.significance_flagged else "number"

    cols: list[jasp.TableColumn] = [
        jasp.TableColumn(key="var1", label="", type="string"),
        jasp.TableColumn(key="var2", label="", type="string"),
        jasp.TableColumn(key="cor", label="r", type=cor_col_type),
        jasp.TableColumn(key="stat", label="t", type="number"),
        jasp.TableColumn(key="pval", label="p", type="pvalue"),
    ]
    if opts.sample_size:
        cols.append(jasp.TableColumn(key="n", label="n", type="int"))

    alt_labels = {"twoSided": "two-sided", "greater": "greater", "less": "less"}
    fn_texts = [f"Alternative hypothesis: {alt_labels.get(alt, 'two-sided')}."]

    if len(vars_list) < 2:
        report.table(
            "correlationTable",
            table_title,
            columns=cols,
            rows=[],
            footnotes=fn_texts,
        )
        return report

    # Input validation matching Classic .correlationRobustCheckErrors
    sub_all = data.select(vars_list)
    df_all = sub_all.to_polars()
    for v in vars_list:
        s = jasp.series_to_numeric(df_all[v])
        arr = s.fill_null(float("nan")).to_numpy()
        if has_infinity(arr):
            report.callout(
                "corr_error",
                f"Variable '{display_of(v, dmap)}' contains infinite values.",
                level="error",
            )
            return report
        finite = arr[np.isfinite(arr)]
        if len(finite) < 3:
            report.callout(
                "corr_error",
                f"Variable '{display_of(v, dmap)}' has fewer than 3 valid observations.",
                level="error",
            )
            return report
        if js.safe_std(finite, ddof=1) == 0.0:
            report.callout(
                "corr_error",
                f"Variable '{display_of(v, dmap)}' has zero variance.",
                level="error",
            )
            return report

    # ── Descriptives Table (looped per variable OUTSIDE step) ────────────────
    if opts.descriptives_table:
        desc_cols = [
            jasp.TableColumn(key="variable", label="Variable", type="string"),
            *robust_desc_columns(),
        ]
        desc_rows: list[dict[str, Any]] = []
        for v in vars_list:
            st = _step_corr_var_desc(data.select([v]), v, trim)
            desc_rows.append(sanitize_row({"variable": display_of(v, dmap), **st}))
        report.table(
            "descriptivesTable",
            "Descriptives",
            columns=desc_cols,
            rows=desc_rows,
            footnotes=[robust_desc_footnote(trim)],
        )

    # ── Pairwise Correlations (looped per pair OUTSIDE step!) ────────────────
    pairs = list(itertools.combinations(vars_list, 2))
    corr_rows: list[dict[str, Any]] = []

    for v1, v2 in pairs:
        r = _step_corr_pair(data.select([v1, v2]), v1, v2, method, trim)
        d1, d2 = display_of(v1, dmap), display_of(v2, dmap)
        if r["error"] is not None:
            corr_rows.append({"var1": d1, "var2": d2})
            fn_texts.append(f"Computation failed for {d1} - {d2}: {r['error']}")
            continue

        pval = _adjust_alternative_p(r["p_two"], r["stat"], alt)
        cor_val: Any = r["cor"]
        if opts.significance_flagged and math.isfinite(pval):
            stars = sig_stars(pval)
            cor_val = f"{r['cor']:.3f} {stars}" if stars else f"{r['cor']:.3f}"

        row: dict[str, Any] = {
            "var1": d1,
            "var2": d2,
            "cor": cor_val,
            "stat": r["stat"],
            "pval": pval,
        }
        if opts.sample_size:
            row["n"] = r["n"]
        corr_rows.append(sanitize_row(row))

    if opts.significance_flagged:
        fn_texts.append("* p < .05, ** p < .01, *** p < .001")

    report.table(
        "correlationTable",
        table_title,
        columns=cols,
        rows=corr_rows,
        footnotes=fn_texts,
    )

    # ── Scatter Plots ────────────────────────────────────────────────────────
    if opts.scatter_plot:
        scatter_nodes: list[jasp.ResultNode] = []
        for idx, (v1, v2) in enumerate(pairs):
            d1, d2 = display_of(v1, dmap), display_of(v2, dmap)
            sub_p = data.select([v1, v2])
            df_p = sub_p.to_polars()
            rids_p = get_row_ids(sub_p, df_p.height)
            x = jasp.series_to_numeric(df_p[v1]).fill_null(float("nan")).to_numpy()
            y = jasp.series_to_numeric(df_p[v2]).fill_null(float("nan")).to_numpy()
            mask = np.isfinite(x) & np.isfinite(y)
            xc, yc = x[mask], y[mask]
            rids_c = [r for r, ok in zip(rids_p, mask.tolist()) if ok]
            if len(xc) < 2:
                continue
            chart = build_correlation_scatter_plot(
                xc, yc, row_ids=rids_c, x_label=d1, y_label=d2
            )
            pid = jasp.safe_slug_id("scatter", f"{d1}_{d2}", idx)
            scatter_nodes.append(
                jasp.VegaLitePlotNode(id=pid, title=f"{d1} - {d2}", spec=chart.to_dict())
            )
        if scatter_nodes:
            report.section("scatterPlotContainer", "Scatter Plots", scatter_nodes)

    return report
