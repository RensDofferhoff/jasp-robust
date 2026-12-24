"""Robust Linear Regression (`RegressionLinearRobust`) NEO Python analysis (`MASS::rlm`)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import polars as pl
from pydantic import BaseModel, ConfigDict, Field, model_validator
from scipy import stats

import jasp

from ._common import (
    build_display_map,
    coerce_single_str,
    coerce_str_list,
    display_of,
    get_row_ids,
    has_infinity,
    make_footnotes,
    normalize_ci_level,
    normalize_trim,
    robust_desc_columns,
    robust_desc_footnote,
    sanitize_row,
)
from ._plots import (
    build_residual_qq_plot,
    build_residuals_vs_fitted_plot,
    build_weights_plot,
)
from ._rlm import fit_rlm
from ._wrs2 import robust_summary


class RegressionLinearRobustOptions(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    dependent: str = ""
    covariates: list[str] = jasp.Vars(min_numeric_levels=2)
    factors: list[str] = jasp.Vars(min_levels=2)
    estimation_method: str = Field(default="huber", alias="estimationMethod")
    coefficient_estimate: bool = Field(default=True, alias="coefficientEstimate")
    coefficient_ci: bool = Field(default=False, alias="coefficientCi")
    coefficient_ci_level: float = Field(default=0.95, alias="coefficientCiLevel")
    descriptives_table: bool = Field(default=False, alias="descriptivesTable")
    descriptives_trim_proportion: float = Field(default=0.2, alias="descriptivesTrimProportion")
    residual_vs_fitted_plot: bool = Field(default=False, alias="residualVsFittedPlot")
    residual_qq_plot: bool = Field(default=False, alias="residualQqPlot")
    weights_plot: bool = Field(default=False, alias="weightsPlot")

    @model_validator(mode="before")
    @classmethod
    def _coerce_wire(cls, raw: Any) -> Any:
        if not isinstance(raw, dict):
            return raw
        d = dict(raw)
        for key in ("dependent", "estimationMethod", "estimation_method"):
            if key in d:
                d[key] = coerce_single_str(d[key])
        for key in ("covariates", "factors"):
            if key in d:
                d[key] = coerce_str_list(d[key])
        for key in ("coefficientCiLevel", "coefficient_ci_level"):
            if key in d:
                d[key] = normalize_ci_level(d[key])
        for key in ("descriptivesTrimProportion", "descriptives_trim_proportion"):
            if key in d:
                d[key] = normalize_trim(d[key])
        return d


# ── Complete-Case Design Builder ─────────────────────────────────────────────


def _extract_regression_data(
    data: jasp.Dataset,
    dep: str,
    covariates: list[str],
    factors: list[str],
) -> tuple[pl.DataFrame, list[int], dict[str, list[str]]]:
    numeric_cols = [dep, *covariates]
    all_cols = list(dict.fromkeys([*numeric_cols, *factors]))
    sub = data.select(all_cols)
    df = sub.to_polars()
    rids = get_row_ids(sub, df.height)

    level_map = {f: jasp.factor_levels(df[f], observed_only=True) for f in factors}

    mask = np.ones(df.height, dtype=bool)
    for nc in numeric_cols:
        s = df[nc].cast(pl.Float64)
        arr = s.fill_null(float("nan")).to_numpy()
        if has_infinity(arr):
            raise ValueError("Numeric variable contains infinite values.")
        mask &= s.is_not_null().to_numpy() & np.isfinite(arr)
    for fc in factors:
        mask &= df[fc].is_not_null().to_numpy()

    idx = np.where(mask)[0].tolist()
    df_clean = df[idx]
    rids_clean = [rids[i] for i in idx]
    if df_clean.height < 3:
        raise ValueError("At least 3 complete observations are required for robust regression.")
    for nc in numeric_cols:
        arr = df_clean[nc].cast(pl.Float64).to_numpy()
        if float(np.std(arr, ddof=1)) == 0.0:
            raise ValueError("A numeric variable has zero variance.")
    for fc in factors:
        obs = set(df_clean[fc].cast(pl.String).unique().to_list())
        level_map[fc] = [lv for lv in level_map[fc] if lv in obs]
    return df_clean, rids_clean, level_map


# ── Cached Computation Steps (@jasp.step) ────────────────────────────────────


@jasp.step(cache="auto")
def _step_rlm_fit(
    sub_data: jasp.Dataset,
    dep: str,
    covariates: tuple[str, ...],
    factors: tuple[str, ...],
    estimation_method: str,
) -> dict[str, Any]:
    df, rids, level_map = _extract_regression_data(sub_data, dep, list(covariates), list(factors))
    n = df.height
    y = df[dep].cast(pl.Float64).to_numpy()

    x_cols: list[np.ndarray] = [np.ones(n, dtype=np.float64)]
    # Store structured term descriptors (decoded cleanly outside the step)
    term_specs: list[tuple[str, str | None]] = [("(Intercept)", None)]

    for cov in covariates:
        x_cols.append(df[cov].cast(pl.Float64).to_numpy())
        term_specs.append((cov, None))

    for fac in factors:
        lvls = level_map[fac]
        if len(lvls) < 2:
            raise ValueError("Factor predictor must have at least 2 observed levels.")
        f_str = df[fac].cast(pl.String).to_numpy()
        for lv in lvls[1:]:
            x_cols.append((f_str == lv).astype(np.float64))
            term_specs.append((fac, lv))

    x_mat = np.column_stack(x_cols)
    fit = fit_rlm(x_mat, y, method=estimation_method, maxit=20, acc=1e-4, seed=1)
    fit["term_specs"] = term_specs
    fit["row_ids"] = rids
    return fit


@jasp.step(cache="auto")
def _step_reg_var_desc(
    sub_data: jasp.Dataset,
    dep: str,
    covariates: tuple[str, ...],
    factors: tuple[str, ...],
    target_var: str,
    tr: float,
) -> dict[str, Any]:
    df, _, _ = _extract_regression_data(sub_data, dep, list(covariates), list(factors))
    vals = df[target_var].cast(pl.Float64).to_numpy()
    return robust_summary(vals, tr=tr)


# ── Registered Analysis Entry Point ──────────────────────────────────────────


@jasp.analysis("RegressionLinearRobust", options_model=RegressionLinearRobustOptions)
def regression_linear_robust(
    data: jasp.Dataset,
    opts: RegressionLinearRobustOptions,
) -> jasp.Report:
    """NEO Python implementation of Classic JASP `RegressionLinearRobust`."""
    report = jasp.Report()
    dep = opts.dependent
    covariates = opts.covariates
    factors = opts.factors
    method = opts.estimation_method
    predictors = [*covariates, *factors]
    ready = bool(dep) and len(predictors) >= 1

    all_cols = list(dict.fromkeys([c for c in [dep, *covariates, *factors] if c]))
    dmap = build_display_map(data, all_cols)

    method_labels = {
        "huber": "Huber M-estimation",
        "bisquare": "Bisquare M-estimation",
        "mm": "MM-estimation",
    }
    method_label = method_labels.get(method, "M-estimation")

    coef_cols: list[jasp.TableColumn] = [
        jasp.TableColumn(key="term", label="Term", type="string"),
        jasp.TableColumn(key="estimate", label="Estimate", type="number"),
        jasp.TableColumn(key="se", label="Std. Error", type="number"),
        jasp.TableColumn(key="tval", label="t", type="number"),
        jasp.TableColumn(key="pval", label="p", type="pvalue"),
    ]
    if opts.coefficient_ci:
        ci_title = f"{round(opts.coefficient_ci_level * 100)}% CI"
        coef_cols.append(jasp.TableColumn(key="ciLower", label="Lower", type="number", overtitle=ci_title))
        coef_cols.append(jasp.TableColumn(key="ciUpper", label="Upper", type="number", overtitle=ci_title))

    summary_cols = [
        jasp.TableColumn(key="nObs", label="n", type="int"),
        jasp.TableColumn(key="scale", label="Residual Scale", type="number"),
        jasp.TableColumn(key="nDownweight", label="Downweighted Obs.", type="int"),
        jasp.TableColumn(key="converged", label="Converged", type="string"),
    ]

    coef_fns = make_footnotes("coef", [f"Method: {method_label}. P-values computed via Wald test."])

    if not ready:
        if opts.coefficient_estimate:
            report.table(
                "coefficientTable",
                "Robust Regression Coefficients",
                columns=coef_cols,
                rows=[],
                footnotes=coef_fns,
            )
        report.table("modelSummaryTable", "Model Summary", columns=summary_cols, rows=[])
        return report

    sub_main = data.select([dep, *covariates, *factors])
    try:
        fit = _step_rlm_fit(sub_main, dep, tuple(covariates), tuple(factors), method)
    except jasp.CancelledError:
        raise
    except Exception as exc:
        report.callout("regression_error", f"Robust regression failed: {exc}", level="error")
        return report

    # ── Descriptives Table (uses complete cases matching the model) ──────────
    if opts.descriptives_table:
        desc_cols = [
            jasp.TableColumn(key="variable", label="Variable", type="string"),
            *robust_desc_columns(),
        ]
        tr_desc = opts.descriptives_trim_proportion
        desc_rows: list[dict[str, Any]] = []
        for var in [dep, *covariates]:
            st = _step_reg_var_desc(sub_main, dep, tuple(covariates), tuple(factors), var, tr_desc)
            desc_rows.append(sanitize_row({"variable": display_of(var, dmap), **st}))
        report.table(
            "descriptivesTable",
            "Descriptives",
            columns=desc_cols,
            rows=desc_rows,
            footnotes=make_footnotes("reg_desc", [robust_desc_footnote(tr_desc)]),
        )

    # ── Coefficient Table ────────────────────────────────────────────────────
    if opts.coefficient_estimate:
        z_crit = float(stats.norm.ppf(0.5 + opts.coefficient_ci_level / 2.0))
        coef_rows: list[dict[str, Any]] = []
        for (col_or_int, lvl), est, se, tv, pv in zip(
            fit["term_specs"],
            fit["coefficients"],
            fit["se"],
            fit["tval"],
            fit["pval"],
        ):
            if col_or_int == "(Intercept)":
                term_label = "(Intercept)"
            elif lvl is None:
                term_label = display_of(col_or_int, dmap)
            else:
                term_label = f"{display_of(col_or_int, dmap)} ({lvl})"

            row: dict[str, Any] = {
                "term": term_label,
                "estimate": est,
                "se": se,
                "tval": tv,
                "pval": pv,
            }
            if opts.coefficient_ci:
                if math.isfinite(est) and math.isfinite(se):
                    row["ciLower"] = est - z_crit * se
                    row["ciUpper"] = est + z_crit * se
                else:
                    row["ciLower"] = float("nan")
                    row["ciUpper"] = float("nan")
            coef_rows.append(sanitize_row(row))

        report.table(
            "coefficientTable",
            "Robust Regression Coefficients",
            columns=coef_cols,
            rows=coef_rows,
            footnotes=coef_fns,
        )

    # ── Model Summary Table ──────────────────────────────────────────────────
    report.table(
        "modelSummaryTable",
        "Model Summary",
        columns=summary_cols,
        rows=[
            sanitize_row(
                {
                    "nObs": fit["n_obs"],
                    "scale": fit["scale"],
                    "nDownweight": fit["n_downweight"],
                    "converged": "✓" if fit["converged"] else "✗",
                }
            )
        ],
    )

    # ── Diagnostic Plots ─────────────────────────────────────────────────────
    rids = fit["row_ids"]
    if opts.residual_vs_fitted_plot:
        chart = build_residuals_vs_fitted_plot(fit["fitted"], fit["residuals"], row_ids=rids)
        report.plot("residualVsFittedPlot", "Residuals vs. Fitted", chart, width=480, height=320)

    if opts.residual_qq_plot:
        scale = float(fit["scale"])
        res_arr = np.asarray(fit["residuals"], dtype=np.float64)
        sres = res_arr / scale if scale > 0.0 else res_arr
        chart = build_residual_qq_plot(sres.tolist(), row_ids=rids)
        report.plot("residualQqPlot", "Q-Q Plot of Residuals", chart, width=420, height=360)

    if opts.weights_plot:
        chart = build_weights_plot(fit["weights"], row_ids=rids)
        report.plot("weightsPlot", "Robust Weights", chart, width=480, height=320)

    return report
