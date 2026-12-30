"""Shared domain coercers, D11 display-name helpers, and robust descriptives."""

from __future__ import annotations

import math
from typing import Annotated, Any

import numpy as np
from pydantic import BeforeValidator, Field

import jasp
import jasp_graphs as jg

INTERACTION_SEP = " ✻ "
WILCOX_CITATION = (
    "Wilcox, R. (2012). Introduction to Robust Estimation and Hypothesis Testing "
    "(3rd ed.). Elsevier."
)


# ── Domain-Specific QML Field Coercers ───────────────────────────────────────


def coerce_term_list(raw: Any) -> list[list[str]]:
    val = jasp.qml.unwrap_qml(raw)
    if not val:
        return []
    if isinstance(val, str):
        return [[val]] if val else []
    out: list[list[str]] = []
    if isinstance(val, list):
        for el in val:
            u = jasp.qml.unwrap_qml(el)
            if isinstance(u, dict):
                comps = jasp.qml.coerce_str_list(
                    u.get("components") if "components" in u else u.get("variable")
                )
            else:
                comps = jasp.qml.coerce_str_list(u)
            if comps:
                out.append(comps)
    return out


class RMFactorSpec(jasp.OptionsModel):
    name: jasp.QmlStr = ""
    levels: jasp.QmlVars = Field(default_factory=list)


def coerce_rm_factors(raw: Any) -> list[dict[str, Any]]:
    val = jasp.qml.unwrap_qml(raw)
    if not isinstance(val, list):
        return []
    out: list[dict[str, Any]] = []
    for el in val:
        u = jasp.qml.unwrap_qml(el)
        if isinstance(u, RMFactorSpec):
            out.append({"name": u.name, "levels": list(u.levels)})
            continue
        if not isinstance(u, dict):
            continue
        name = str(u.get("name") or "")
        lvls = [str(jasp.qml.unwrap_qml(x)) for x in (u.get("levels") or []) if str(jasp.qml.unwrap_qml(x))]
        if name:
            out.append({"name": name, "levels": lvls})
    return out


def coerce_rm_cells(raw: Any) -> list[str]:
    val = jasp.qml.unwrap_qml(raw)
    if val is None:
        return []
    if isinstance(val, str):
        return [val]
    if isinstance(val, list):
        return [str(jasp.qml.unwrap_qml(x) or "") for x in val]
    return []


def normalize_trim(val: Any) -> float:
    f = jasp.qml.coerce_optional_float(val, allow_inf=False)
    if f is None:
        return 0.2
    if 1.0 < f <= 50.0:
        f = f / 100.0
    return max(0.0, min(0.4999, f))


QmlTrim = Annotated[float, BeforeValidator(normalize_trim)]
QmlTerms = Annotated[list[list[str]], BeforeValidator(coerce_term_list)]
QmlRMFactors = Annotated[list[RMFactorSpec], BeforeValidator(coerce_rm_factors)]
QmlRMCells = Annotated[list[str], BeforeValidator(coerce_rm_cells)]


# ── Display Names & Table Cell Sanitization ──────────────────────────────────


def build_display_map(data: jasp.Dataset, cols: list[str]) -> dict[str, str]:
    out: dict[str, str] = {}
    for c in cols:
        if not c:
            continue
        try:
            out[c] = data.display_name(c)
        except Exception:
            out[c] = jg.decode_label(c)
    return out


def display_of(col: str, dmap: dict[str, str]) -> str:
    return dmap.get(col) or jg.decode_label(col)


def sanitize_num(val: Any) -> Any:
    if val is None:
        return None
    if isinstance(val, (bool, str, int)):
        return val
    try:
        f = float(val)
    except (TypeError, ValueError):
        return val
    if math.isnan(f):
        return "NaN"
    if math.isinf(f):
        return "Inf" if f > 0 else "-Inf"
    return f


def sanitize_row(row: dict[str, Any]) -> dict[str, Any]:
    return {k: sanitize_num(v) for k, v in row.items()}


def sig_stars(pval: float | None) -> str:
    if pval is None or not isinstance(pval, (int, float)) or not math.isfinite(pval):
        return ""
    if pval < 0.001:
        return "***"
    if pval < 0.01:
        return "**"
    if pval < 0.05:
        return "*"
    return ""


def robust_desc_columns() -> list[jasp.TableColumn]:
    return [
        jasp.TableColumn(key="n", label="n", type="int"),
        jasp.TableColumn(key="mean", label="Trimmed Mean", type="number"),
        jasp.TableColumn(key="median", label="Median", type="number"),
        jasp.TableColumn(key="winsorSd", label="Winsorized SD", type="number"),
        jasp.TableColumn(key="mad", label="MAD", type="number"),
    ]


def robust_desc_footnote(tr: float, *, is_median_method: bool = False) -> str:
    if is_median_method:
        return "Trimmed Mean shown without trimming because the medians method is selected."
    return f"Trimmed Mean and Winsorized SD use {tr * 100:.0f}% trimming."


def has_infinity(arr: np.ndarray) -> bool:
    return bool(np.any(np.isinf(arr)))


def get_row_ids(view: Any, n_rows: int) -> list[int]:
    """Return 0-based original dataset row indices, falling back to `0..n_rows-1`."""
    raw = view.base_row_ids()
    return [int(r) for r in raw] if raw is not None else list(range(n_rows))
