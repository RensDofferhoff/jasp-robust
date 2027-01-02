"""Comprehensive Layer 0–3 + Classic Oracle + Vega-Lite v6 verification for `jasp-robust`."""

from __future__ import annotations

import json
import math
import os
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest

import jasp
from jasp.cache import LocalDiskCas
from jasp.testing import (
    assert_no_leaked_tokens,
    assert_valid_document,
    assert_valid_module,
    make_dataset,
    make_encoded_dataset,
    run_analysis,
)

from jasp_robust import MODULE

REPO_ROOT = Path(__file__).resolve().parents[4]
DEBUG_CSV = REPO_ROOT / "Resources" / "Data Sets" / "debug.csv"
FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"
ORACLE_PATH = FIXTURES_DIR / "classic_robust_oracle.json"


# ── Helpers & Fixtures ───────────────────────────────────────────────────────


@pytest.fixture(scope="module")
def oracle() -> dict[str, Any]:
    return json.loads(ORACLE_PATH.read_text(encoding="utf-8"))


def _load_csv_ds(tmp_path_factory: pytest.TempPathFactory, csv_path: Path, name: str) -> jasp.Dataset:
    df = pl.read_csv(csv_path, null_values=["", "NA", "NaN"])
    dest = tmp_path_factory.mktemp(name) / f"{name}.arrow"
    return make_dataset(df, dest)


@pytest.fixture(scope="module")
def debug_ds(tmp_path_factory: pytest.TempPathFactory) -> jasp.Dataset:
    return _load_csv_ds(tmp_path_factory, DEBUG_CSV, "debug")


@pytest.fixture(scope="module")
def anorexia_ds(tmp_path_factory: pytest.TempPathFactory) -> jasp.Dataset:
    return _load_csv_ds(tmp_path_factory, FIXTURES_DIR / "anorexia.csv", "anorexia")


@pytest.fixture(scope="module")
def goggles_ds(tmp_path_factory: pytest.TempPathFactory) -> jasp.Dataset:
    return _load_csv_ds(tmp_path_factory, FIXTURES_DIR / "goggles.csv", "goggles")


@pytest.fixture(scope="module")
def electric_ds(tmp_path_factory: pytest.TempPathFactory) -> jasp.Dataset:
    return _load_csv_ds(tmp_path_factory, FIXTURES_DIR / "electric.csv", "electric")


@pytest.fixture(scope="module")
def stackloss_ds(tmp_path_factory: pytest.TempPathFactory) -> jasp.Dataset:
    return _load_csv_ds(tmp_path_factory, FIXTURES_DIR / "stackloss.csv", "stackloss")


@pytest.fixture(scope="module")
def hangover_control_ds(tmp_path_factory: pytest.TempPathFactory) -> jasp.Dataset:
    return _load_csv_ds(tmp_path_factory, FIXTURES_DIR / "hangover_wide_control.csv", "hang_ctrl")


@pytest.fixture(scope="module")
def hangover_alcoholic_ds(tmp_path_factory: pytest.TempPathFactory) -> jasp.Dataset:
    return _load_csv_ds(tmp_path_factory, FIXTURES_DIR / "hangover_wide_alcoholic.csv", "hang_alc")


@pytest.fixture(scope="module")
def hangover_wide_ds(tmp_path_factory: pytest.TempPathFactory) -> jasp.Dataset:
    return _load_csv_ds(tmp_path_factory, FIXTURES_DIR / "hangover_wide.csv", "hang_wide")


def _run(analysis_name: str, ds: jasp.Dataset, opts: dict[str, Any], **kwargs: Any) -> Any:
    return run_analysis(MODULE.analyses[analysis_name], ds, opts, **kwargs)


def _find_node(doc: Any, node_id: str) -> Any:
    def _walk(nodes: list[Any]) -> Any:
        for n in nodes:
            if getattr(n, "id", None) == node_id:
                return n
            children = getattr(n, "children", None)
            if children:
                found = _walk(children)
                if found is not None:
                    return found
        return None

    node = _walk(doc.nodes)
    assert node is not None, f"Node '{node_id}' not found in document: {[n.id for n in doc.nodes]}"
    return node


def _collect_vl_specs(doc: Any) -> list[tuple[str, dict[str, Any]]]:
    specs: list[tuple[str, dict[str, Any]]] = []

    def _walk(nodes: list[Any]) -> None:
        for n in nodes:
            if getattr(n, "type", None) == "plot" and getattr(n, "kind", None) == "vega_lite":
                specs.append((n.id, n.spec))
            children = getattr(n, "children", None)
            if children:
                _walk(children)

    _walk(doc.nodes)
    return specs


def _assert_close(actual: float, expected: float, *, rtol: float = 1e-7, atol: float = 1e-8) -> None:
    assert math.isfinite(float(actual)), f"Expected finite number, got {actual!r}"
    np.testing.assert_allclose(float(actual), float(expected), rtol=rtol, atol=atol)


# ── Layer 0: Module Validation, Empty States & Error Handling ────────────────


def test_layer0_valid_module_manifest_and_qml():
    issues = assert_valid_module(MODULE, check_qml_options=True)
    assert issues == [], f"Module validation warnings: {issues}"
    assert set(MODULE.analyses.keys()) == {
        "AnovaRobust",
        "AnovaRepeatedMeasuresRobust",
        "AncovaRobust",
        "RegressionLinearRobust",
        "CorrelationRobust",
    }


@pytest.mark.parametrize(
    "analysis_name",
    [
        "AnovaRobust",
        "AnovaRepeatedMeasuresRobust",
        "AncovaRobust",
        "RegressionLinearRobust",
        "CorrelationRobust",
    ],
)
def test_layer0_empty_options_valid_document(analysis_name: str, debug_ds: jasp.Dataset):
    res = _run(analysis_name, debug_ds, {})
    assert_valid_document(res.document)


def test_layer0_error_conditions(debug_ds: jasp.Dataset, tmp_path: Path):
    # Bootstrap ANOVA with > 1 factor -> error callout
    r1 = _run(
        "AnovaRobust",
        debug_ds,
        {
            "dependent": "contNormal",
            "fixedFactors": ["facGender", "facExperim"],
            "robustMethod": "trimmedMeansBootstrap",
        },
    )
    assert_valid_document(r1.document)
    assert _find_node(r1.document, "anova_error").level == "error"

    # Medians ANOVA with 3 factors -> error callout
    r2 = _run(
        "AnovaRobust",
        debug_ds,
        {
            "dependent": "contNormal",
            "fixedFactors": ["facGender", "facExperim", "contBinom"],
            "robustMethod": "medians",
        },
    )
    assert _find_node(r2.document, "anova_error").level == "error"

    # RM ANOVA with medians -> error callout
    r3 = _run(
        "AnovaRepeatedMeasuresRobust",
        debug_ds,
        {
            "repeatedMeasuresFactors": [{"name": "RM", "levels": ["L1", "L2"]}],
            "repeatedMeasuresCells": ["contNormal", "contcor1"],
            "robustMethod": "medians",
        },
    )
    assert _find_node(r3.document, "rm_error").level == "error"

    # ANCOVA with > 2-level factor -> declarative OptionValidationError
    with pytest.raises(jasp.OptionValidationError) as exc_ancova:
        _run(
            "AncovaRobust",
            debug_ds,
            {
                "dependent": "contNormal",
                "fixedFactors": ["facFive"],
                "covariates": ["contGamma"],
            },
        )
    assert exc_ancova.value.errors[0].option == "fixedFactors"
    assert exc_ancova.value.errors[0].code == "max_levels"

    # Correlation with zero-variance column -> declarative OptionValidationError
    df_const = pl.DataFrame({"a": [1.0, 1.0, 1.0, 1.0, 1.0], "b": [1.0, 2.0, 3.0, 4.0, 5.0]})
    ds_const = make_dataset(df_const, tmp_path / "const.arrow")
    with pytest.raises(jasp.OptionValidationError) as exc_corr:
        _run("CorrelationRobust", ds_const, {"variables": ["a", "b"]})
    assert exc_corr.value.errors[0].option == "variables"
    assert exc_corr.value.errors[0].code == "min_numeric_levels"

    # Regression with infinite value -> error callout
    df_inf = pl.DataFrame({"y": [1.0, float("inf"), 3.0, 4.0, 5.0], "x": [1.0, 2.0, 3.0, 4.0, 5.0]})
    ds_inf = make_dataset(df_inf, tmp_path / "inf.arrow")
    r6 = _run("RegressionLinearRobust", ds_inf, {"dependent": "y", "covariates": ["x"]})
    assert _find_node(r6.document, "regression_error").level == "error"


# ── Layer 1: Exact Numerical Parity vs. Classic JASP Oracles ─────────────────


def test_layer1_anova_verified_anorexia_t1way_lincon_med1way(
    anorexia_ds: jasp.Dataset, oracle: dict[str, Any]
):
    # t1way + lincon
    res = _run(
        "AnovaRobust",
        anorexia_ds,
        {
            "dependent": "Wdiff",
            "fixedFactors": ["Treat"],
            "robustMethod": "trimmedMeans",
            "trimProportion": 0.2,
            "postHocTerms": ["Treat"],
            "postHocCi": True,
            "postHocCorrectionHochberg": True,
        },
    )
    assert_valid_document(res.document)

    o_t1 = oracle["verified-anovarobust/t1way-matches-wrs2-vignette-anorexia-weight-change"]["data"][0]
    row = _find_node(res.document, "anovaRobustTable").rows[0]
    _assert_close(row["test"], o_t1["test"], rtol=1e-10)
    _assert_close(row["df1"], o_t1["df1"], rtol=1e-10)
    _assert_close(row["df2"], o_t1["df2"], rtol=1e-10)
    _assert_close(row["p"], o_t1["p"], rtol=1e-10)
    # Unequal group sizes subsample 100 times for xi; check tight agreement
    _assert_close(row["effsize"], o_t1["effsize"], atol=0.04, rtol=0.08)

    o_lc = oracle["verified-anovarobust/lincon-post-hoc-matches-wrs2-vignette-anorexia"]["data"]
    ph_sec = _find_node(res.document, "postHocContainer")
    ph_rows = ph_sec.children[0].rows
    assert len(ph_rows) == len(o_lc) == 3
    for got, exp in zip(ph_rows, o_lc):
        assert got["contrast_A"] == exp["contrast_A"]
        assert got["contrast_B"] == exp["contrast_B"]
        _assert_close(got["estimate"], exp["estimate"], rtol=1e-10)
        _assert_close(got["p_hochberg"], exp["p_hochberg"], rtol=1e-10)
        # Exact SMM integral vs WRS2 polynomial table agrees within ~0.03
        _assert_close(got["ciLower"], exp["ciLower"], atol=0.03, rtol=0.01)
        _assert_close(got["ciUpper"], exp["ciUpper"], atol=0.03, rtol=0.01)

    # med1way
    res_m = _run(
        "AnovaRobust",
        anorexia_ds,
        {"dependent": "Wdiff", "fixedFactors": ["Treat"], "robustMethod": "medians"},
    )
    o_m = oracle["verified-anovarobust/med1way-matches-wrs2-vignette-anorexia-seed-123"]["data"][0]
    m_row = _find_node(res_m.document, "anovaRobustTable").rows[0]
    _assert_close(m_row["test"], o_m["test"], rtol=1e-10)
    _assert_close(m_row["critVal"], o_m["critVal"], atol=0.45, rtol=0.15)
    assert 0.0 <= m_row["p"] <= 0.05


def test_layer1_anova_verified_goggles_t2way(goggles_ds: jasp.Dataset, oracle: dict[str, Any]):
    res = _run(
        "AnovaRobust",
        goggles_ds,
        {"dependent": "attractiveness", "fixedFactors": ["gender", "alcohol"]},
    )
    assert_valid_document(res.document)
    o_rows = oracle["verified-anovarobust/t2way-matches-wrs2-vignette-beer-goggles"]["data"]
    rows = _find_node(res.document, "anovaRobustTable").rows
    assert len(rows) == 3
    for got, exp in zip(rows, o_rows):
        assert got["effect"] == exp["effect"]
        _assert_close(got["test"], exp["test"], rtol=1e-10)
        _assert_close(got["p"], exp["p"], atol=1e-12)


def test_layer1_anova_debug_all_modes(debug_ds: jasp.Dataset, oracle: dict[str, Any]):
    # 1. One-way trimmed means + descriptives + AKP effect sizes + all 3 post-hoc corrections + sig
    res = _run(
        "AnovaRobust",
        debug_ds,
        {
            "dependent": "contNormal",
            "fixedFactors": ["facFive"],
            "robustMethod": "trimmedMeans",
            "trimProportion": 0.2,
            "descriptivesTable": True,
            "effectSizeTable": True,
            "postHocTerms": ["facFive"],
            "postHocCorrectionHochberg": True,
            "postHocCorrectionBonferroni": True,
            "postHocCorrectionHolm": True,
            "postHocCi": True,
            "postHocCiLevel": 0.95,
            "postHocSignificanceFlag": True,
        },
    )
    assert_valid_document(res.document)

    o_main = oracle["anovarobust/robust-anova-trimmed-means-one-way-main-anova-robust"]["data"][0]
    row = _find_node(res.document, "anovaRobustTable").rows[0]
    for k in ("test", "df1", "df2", "p"):
        _assert_close(row[k], o_main[k], rtol=1e-10)
    _assert_close(row["effsize"], o_main["effsize"], rtol=1e-6)

    o_desc = oracle["anovarobust/robust-anova-trimmed-means-one-way-main-descriptives"]["data"]
    d_rows = _find_node(res.document, "descriptivesTable").rows
    assert len(d_rows) == 5
    for got, exp in zip(d_rows, o_desc):
        assert got["factor_0"] == exp["facFive"]
        assert got["n"] == exp["n"]
        for k in ("mean", "median", "winsorSd", "mad"):
            _assert_close(got[k], exp[k], rtol=1e-10)

    o_es = oracle["anovarobust/robust-anova-trimmed-means-one-way-main-effect-size"]["data"]
    es_rows = _find_node(res.document, "effectSizeTable").rows
    assert len(es_rows) == 10
    for got, exp in zip(es_rows, o_es):
        assert got["level1"] == exp["level1"] and got["level2"] == exp["level2"]
        _assert_close(got["xi"], exp["xi"], rtol=1e-6)
        assert got["ciLower"] < got["xi"] < got["ciUpper"]

    o_ph = oracle["anovarobust/robust-anova-trimmed-means-one-way-main-fac-five"]["data"]
    ph_rows = _find_node(res.document, "postHocContainer").children[0].rows
    assert len(ph_rows) == 10
    for got, exp in zip(ph_rows, o_ph):
        assert got["contrast_A"] == exp["contrast_A"] and got["contrast_B"] == exp["contrast_B"]
        _assert_close(got["estimate"], exp["estimate"], rtol=1e-10)
        _assert_close(got["p_hochberg"], exp["p_hochberg"], rtol=1e-10)
        _assert_close(got["p_bonferroni"], exp["p_bonferroni"], rtol=1e-10)
        _assert_close(got["p_holm"], exp["p_holm"], rtol=1e-10)
        assert got["sig"] == exp["sig"]

    # 2. One-way bootstrap + mcppb20
    res_bt = _run(
        "AnovaRobust",
        debug_ds,
        {
            "dependent": "contNormal",
            "fixedFactors": ["facFive"],
            "robustMethod": "trimmedMeansBootstrap",
            "trimProportion": 0.2,
            "bootstrapSamples": 199,
            "postHocTerms": ["facFive"],
            "postHocCi": True,
        },
    )
    o_bt = oracle["anovarobust/robust-anova-bootstrap-one-way-main-anova-robust"]["data"][0]
    bt_row = _find_node(res_bt.document, "anovaRobustTable").rows[0]
    _assert_close(bt_row["test"], o_bt["test"], rtol=1e-10)
    _assert_close(bt_row["effsize"], o_bt["effsize"], rtol=1e-6)
    _assert_close(bt_row["varExplained"], o_bt["varExplained"], rtol=1e-6)
    assert 0.15 <= bt_row["p"] <= 0.75

    o_bt_ph = oracle["anovarobust/robust-anova-bootstrap-one-way-main-fac-five"]["data"]
    bt_ph_rows = _find_node(res_bt.document, "postHocContainer").children[0].rows
    assert len(bt_ph_rows) == 10
    for got, exp in zip(bt_ph_rows, o_bt_ph):
        _assert_close(got["estimate"], exp["estimate"], rtol=1e-10)
        assert got["ciLower"] < got["estimate"] < got["ciUpper"]

    # 3. Medians one-way + two-way
    res_med = _run(
        "AnovaRobust",
        debug_ds,
        {"dependent": "contNormal", "fixedFactors": ["facFive"], "robustMethod": "medians"},
    )
    o_med = oracle["anovarobust/robust-anova-medians-main"]["data"][0]
    _assert_close(_find_node(res_med.document, "anovaRobustTable").rows[0]["test"], o_med["test"], rtol=1e-10)

    res_med2 = _run(
        "AnovaRobust",
        debug_ds,
        {
            "dependent": "contNormal",
            "fixedFactors": ["facGender", "facExperim"],
            "robustMethod": "medians",
            "descriptivesTable": True,
        },
    )
    assert_valid_document(res_med2.document)
    assert len(_find_node(res_med2.document, "anovaRobustTable").rows) == 3

    # 4. Two-way trimmed means + descriptives
    res_2w = _run(
        "AnovaRobust",
        debug_ds,
        {
            "dependent": "contNormal",
            "fixedFactors": ["facGender", "facExperim"],
            "robustMethod": "trimmedMeans",
            "descriptivesTable": True,
        },
    )
    o_2w = oracle["anovarobust/robust-anova-two-way-trimmed-means-main-anova-robust"]["data"]
    for got, exp in zip(_find_node(res_2w.document, "anovaRobustTable").rows, o_2w):
        assert got["effect"] == exp["effect"]
        _assert_close(got["test"], exp["test"], rtol=1e-7)
        _assert_close(got["p"], exp["p"], atol=1e-12)

    o_2wd = oracle["anovarobust/robust-anova-two-way-trimmed-means-main-descriptives"]["data"]
    for got, exp in zip(_find_node(res_2w.document, "descriptivesTable").rows, o_2wd):
        assert got["factor_0"] == exp["facGender"] and got["factor_1"] == exp["facExperim"]
        assert got["n"] == exp["n"]
        for k in ("mean", "median", "winsorSd", "mad"):
            _assert_close(got[k], exp[k], rtol=1e-10)

    # 5. Three-way trimmed means
    res_3w = _run(
        "AnovaRobust",
        debug_ds,
        {
            "dependent": "contNormal",
            "fixedFactors": ["facGender", "facExperim", "contBinom"],
            "robustMethod": "trimmedMeans",
        },
    )
    assert_valid_document(res_3w.document)
    rows_3w = _find_node(res_3w.document, "anovaRobustTable").rows
    assert len(rows_3w) == 7
    assert all(math.isfinite(r["test"]) and 0.001 <= r["p"] <= 0.999 for r in rows_3w)


def test_layer1_rm_anova_verified_hangover(
    hangover_control_ds: jasp.Dataset,
    hangover_wide_ds: jasp.Dataset,
    oracle: dict[str, Any],
):
    # rmanova + rmmcp on hangover_control
    res = _run(
        "AnovaRepeatedMeasuresRobust",
        hangover_control_ds,
        {
            "repeatedMeasuresFactors": [{"name": "time", "levels": ["Time1", "Time2", "Time3"]}],
            "repeatedMeasuresCells": ["Time1", "Time2", "Time3"],
            "postHocTerms": ["time"],
            "postHocCorrectionHochberg": True,
        },
    )
    assert_valid_document(res.document)

    o_rm = oracle["verified-anovarepeatedmeasuresrobust/rmanova-matches-wrs2-vignette-hangover-control"]["data"][0]
    row = _find_node(res.document, "rmRobustTable").rows[0]
    assert row["effect"] == "time"
    for k in ("test", "df1", "df2", "p"):
        _assert_close(row[k], o_rm[k], rtol=1e-10)

    o_ph = oracle["verified-anovarepeatedmeasuresrobust/rmmcp-post-hoc-matches-wrs2-vignette-hangover-control"]["data"]
    ph_rows = _find_node(res.document, "rmRobustPostHocContainer").children[0].rows
    assert len(ph_rows) == 3
    for got, exp in zip(ph_rows, o_ph):
        assert got["contrast_A"] == exp["contrast_A"] and got["contrast_B"] == exp["contrast_B"]
        for k in ("psihat", "ciLower", "ciUpper", "p", "p_hochberg"):
            _assert_close(got[k], exp[k], rtol=1e-10)

    # bwtrim on hangover_wide
    res_bw = _run(
        "AnovaRepeatedMeasuresRobust",
        hangover_wide_ds,
        {
            "repeatedMeasuresFactors": [{"name": "time", "levels": ["Time1", "Time2", "Time3"]}],
            "repeatedMeasuresCells": ["Time1", "Time2", "Time3"],
            "betweenSubjectFactors": "group",
        },
    )
    assert_valid_document(res_bw.document)
    o_bw = oracle["verified-anovarepeatedmeasuresrobust/bwtrim-matches-wrs2-vignette-hangover-mixed-design"]["data"]
    bw_rows = _find_node(res_bw.document, "rmRobustTable").rows
    for got, exp in zip(bw_rows, o_bw):
        assert got["effect"] == exp["effect"]
        for k in ("test", "df1", "df2", "p"):
            _assert_close(got[k], exp[k], rtol=1e-10)


def test_layer1_rm_anova_debug_all_modes(debug_ds: jasp.Dataset, oracle: dict[str, Any]):
    # 1. Within trimmed means + descriptives + rmmcp (3 corrections)
    res = _run(
        "AnovaRepeatedMeasuresRobust",
        debug_ds,
        {
            "repeatedMeasuresFactors": [{"name": "RMfactor", "levels": ["L1", "L2", "L3"]}],
            "repeatedMeasuresCells": ["contNormal", "contcor1", "contcor2"],
            "descriptivesTable": True,
            "postHocTerms": ["RMfactor"],
            "postHocCorrectionHochberg": True,
            "postHocCorrectionBonferroni": True,
            "postHocCorrectionHolm": True,
            "postHocSignificanceFlag": True,
        },
    )
    o_rm = oracle["anovarepeatedmeasuresrobust/robust-rm-anova-within-only-trimmed-means-main-rm-robust"]["data"][0]
    row = _find_node(res.document, "rmRobustTable").rows[0]
    for k in ("test", "df1", "df2", "p"):
        _assert_close(row[k], o_rm[k], rtol=1e-10)

    o_desc = oracle["anovarepeatedmeasuresrobust/robust-rm-anova-within-only-trimmed-means-main-descriptives"]["data"]
    for got, exp in zip(_find_node(res.document, "descriptivesTable").rows, o_desc):
        assert got["rm_factor"] == exp["RMfactor"] and got["n"] == exp["n"]
        for k in ("mean", "median", "winsorSd", "mad"):
            _assert_close(got[k], exp[k], rtol=1e-10)

    o_ph = oracle["anovarepeatedmeasuresrobust/robust-rm-anova-within-only-trimmed-means-main-r-mfactor"]["data"]
    for got, exp in zip(_find_node(res.document, "rmRobustPostHocContainer").children[0].rows, o_ph):
        for k in ("psihat", "ciLower", "ciUpper", "p", "p_hochberg", "p_bonferroni", "p_holm"):
            _assert_close(got[k], exp[k], rtol=1e-10)

    # 2. Within bootstrap (rmanovab + pairdepb)
    res_bt = _run(
        "AnovaRepeatedMeasuresRobust",
        debug_ds,
        {
            "repeatedMeasuresFactors": [{"name": "RMfactor", "levels": ["L1", "L2", "L3"]}],
            "repeatedMeasuresCells": ["contNormal", "contcor1", "contcor2"],
            "robustMethod": "trimmedMeansBootstrap",
            "bootstrapSamples": 199,
            "postHocTerms": ["RMfactor"],
        },
    )
    o_rmb = oracle["anovarepeatedmeasuresrobust/robust-rm-anova-within-bootstrap-main"]["data"][0]
    tbl_bt = _find_node(res_bt.document, "rmRobustTable")
    _assert_close(tbl_bt.rows[0]["test"], o_rmb["test"], rtol=1e-10)
    assert tbl_bt.rows[0]["p"] is None
    assert any("critical value" in fn.text for fn in tbl_bt.footnotes)
    ph_bt_rows = _find_node(res_bt.document, "rmRobustPostHocContainer").children[0].rows
    assert len(ph_bt_rows) == 3
    for got, exp in zip(ph_bt_rows, o_ph):
        _assert_close(got["psihat"], exp["psihat"], rtol=1e-10)

    # 3. Mixed trimmed means + descriptives
    res_mix = _run(
        "AnovaRepeatedMeasuresRobust",
        debug_ds,
        {
            "repeatedMeasuresFactors": [{"name": "RMfactor", "levels": ["L1", "L2", "L3"]}],
            "repeatedMeasuresCells": ["contNormal", "contcor1", "contcor2"],
            "betweenSubjectFactors": "facGender",
            "descriptivesTable": True,
        },
    )
    o_mix = oracle["anovarepeatedmeasuresrobust/robust-rm-anova-mixed-trimmed-means-main-rm-robust"]["data"]
    for got, exp in zip(_find_node(res_mix.document, "rmRobustTable").rows, o_mix):
        assert got["effect"] == exp["effect"]
        for k in ("test", "df1", "df2", "p"):
            _assert_close(got[k], exp[k], rtol=1e-10)

    o_mix_d = oracle["anovarepeatedmeasuresrobust/robust-rm-anova-mixed-trimmed-means-main-descriptives"]["data"]
    for got, exp in zip(_find_node(res_mix.document, "descriptivesTable").rows, o_mix_d):
        assert got["rm_factor"] == exp["RMfactor"] and got["bs_factor"] == exp["facGender"]
        for k in ("mean", "median", "winsorSd", "mad"):
            _assert_close(got[k], exp[k], rtol=1e-10)

    # 4. Mixed bootstrap (sppba / sppbb / sppbi)
    res_mbt = _run(
        "AnovaRepeatedMeasuresRobust",
        debug_ds,
        {
            "repeatedMeasuresFactors": [{"name": "RMfactor", "levels": ["L1", "L2", "L3"]}],
            "repeatedMeasuresCells": ["contNormal", "contcor1", "contcor2"],
            "betweenSubjectFactors": "facGender",
            "robustMethod": "trimmedMeansBootstrap",
            "bootstrapSamples": 199,
        },
    )
    o_mbt = oracle["anovarepeatedmeasuresrobust/robust-rm-anova-mixed-bootstrap-main"]["data"]
    for got, exp in zip(_find_node(res_mbt.document, "rmRobustTable").rows, o_mbt):
        assert got["effect"] == exp["effect"]
        _assert_close(got["test"], exp["test"], rtol=1e-10)
        assert 0.0 <= got["p"] <= 1.0


def test_layer1_ancova_verified_electric_and_debug(
    electric_ds: jasp.Dataset,
    debug_ds: jasp.Dataset,
    oracle: dict[str, Any],
    tmp_path: Path,
):
    # 1. Verified Electric Company
    res_el = _run(
        "AncovaRobust",
        electric_ds,
        {"dependent": "Posttest", "fixedFactors": "Group", "covariates": "Pretest"},
    )
    assert_valid_document(res_el.document)
    o_el = oracle["verified-ancovarobust/ancova-matches-wrs2-vignette-electric-company-data-jasp-defaults"]["data"]
    rows_el = _find_node(res_el.document, "ancovaRobustTable").rows
    assert len(rows_el) == 5
    for got, exp in zip(rows_el, o_el):
        for k in ("covariate", "trDiff", "se", "test", "p"):
            _assert_close(got[k], exp[k], rtol=1e-10)
        assert got["n1"] == exp["n1"] and got["n2"] == exp["n2"]
        _assert_close(got["ciLower"], exp["ciLower"], atol=0.05, rtol=0.01)
        _assert_close(got["ciUpper"], exp["ciUpper"], atol=0.05, rtol=0.01)

    # 2. Debug ANCOVA trimmed means + descriptives
    res_db = _run(
        "AncovaRobust",
        debug_ds,
        {
            "dependent": "contNormal",
            "fixedFactors": "contBinom",
            "covariates": "contGamma",
            "descriptivesTable": True,
        },
    )
    o_db = oracle["ancovarobust/robust-ancova-trimmed-means-main-ancova-robust"]["data"]
    for got, exp in zip(_find_node(res_db.document, "ancovaRobustTable").rows, o_db):
        for k in ("covariate", "trDiff", "se", "test", "p"):
            _assert_close(got[k], exp[k], rtol=1e-10)
        assert got["n1"] == exp["n1"] and got["n2"] == exp["n2"]

    o_dbd = oracle["ancovarobust/robust-ancova-trimmed-means-main-descriptives"]["data"]
    for got, exp in zip(_find_node(res_db.document, "descriptivesTable").rows, o_dbd):
        assert got["factor_0"] == exp["contBinom"] and got["variable"] == exp["variable"]
        assert got["n"] == exp["n"]
        for k in ("mean", "median", "winsorSd", "mad"):
            _assert_close(got[k], exp[k], rtol=1e-10)

    # 3. Debug ANCOVA bootstrap
    res_bt = _run(
        "AncovaRobust",
        debug_ds,
        {
            "dependent": "contNormal",
            "fixedFactors": "contBinom",
            "covariates": "contGamma",
            "robustMethod": "trimmedMeansBootstrap",
            "bootstrapSamples": 199,
        },
    )
    o_bt = oracle["ancovarobust/robust-ancova-bootstrap-main"]["data"]
    for got, exp in zip(_find_node(res_bt.document, "ancovaRobustTable").rows, o_bt):
        for k in ("covariate", "trDiff", "test"):
            _assert_close(got[k], exp[k], rtol=1e-10)
        assert got["se"] is None
        assert got["n1"] == exp["n1"] and got["n2"] == exp["n2"]
        assert got["ciLower"] < got["trDiff"] < got["ciUpper"]

    # 4. Listwise missing-value handling matching Classic test-ancovarobust.R
    df_na = pl.DataFrame(
        {
            "y": [
                6.4, 8.1, 14.0, 7.9, 8.6, 15.0, 8.4, 7.4, 3.9, None, 7.8, 6.3, 6.5, 5.8, 8.6, 6.0, 6.0,
                7.1, 7.2, 7.8, 9.5, 7.9, 8.3, 7.4, 6.5, 5.9, 9.2, 6.2, 8.1, 6.4, 9.0, 7.7, 7.5,
            ],
            "x": [
                8.9, 11.1, None, 10.8, 8.8, None, 11.7, 10.5, 10.9, 9.5, 9.1, 8.3, 10.0, 7.4, 11.2, 8.5, 7.1,
                10.7, 9.1, 9.3, 13.1, 11.2, 11.0, 9.9, 8.8, 6.6, 9.5, 8.7, 9.8, 9.8, 10.2, 9.8, 8.1,
            ],
            "g": [
                "A", "B", "A", "A", "B", "B", "A", "B", "A", "B", "B", "A", "B", "A", "B", "A", "B",
                "A", "B", "A", "B", "A", "B", "A", "B", "A", "B", "A", "B", "A", "B", "A", "B",
            ],
        }
    )
    ds_na = make_dataset(df_na, tmp_path / "ancova_na.arrow")
    res_na = _run(
        "AncovaRobust",
        ds_na,
        {"dependent": "y", "fixedFactors": "g", "covariates": "x", "descriptivesTable": True},
    )
    o_na = oracle["ancovarobust/robust-ancova-descriptives-use-only-the-rows-the-model-uses"]["data"]
    for got, exp in zip(_find_node(res_na.document, "descriptivesTable").rows, o_na):
        assert got["factor_0"] == exp["g"] and got["variable"] == exp["variable"] and got["n"] == exp["n"]
        for k in ("mean", "median", "winsorSd", "mad"):
            _assert_close(got[k], exp[k], rtol=1e-10)

    # 5. Without covariates -> delegates cleanly to Robust ANOVA
    res_nocov = _run(
        "AncovaRobust",
        debug_ds,
        {"dependent": "contNormal", "fixedFactors": "contBinom", "covariates": ""},
    )
    assert_valid_document(res_nocov.document)
    assert _find_node(res_nocov.document, "anovaRobustTable").rows[0]["df1"] == 1.0


def test_layer1_regression_verified_stackloss_and_debug(
    stackloss_ds: jasp.Dataset,
    debug_ds: jasp.Dataset,
    oracle: dict[str, Any],
    tmp_path: Path,
):
    # 1. Brownlee's stackloss (Huber)
    res_sl = _run(
        "RegressionLinearRobust",
        stackloss_ds,
        {"dependent": "stack.loss", "covariates": ["Air.Flow", "Water.Temp", "Acid.Conc."]},
    )
    assert_valid_document(res_sl.document)
    o_sl_c = oracle["verified-regressionlinearrobust/rlm-huber-matches-mass-reference-brownlee-s-stackloss-data-coefficient"]["data"]
    for got, exp in zip(_find_node(res_sl.document, "coefficientTable").rows, o_sl_c):
        assert got["term"] == exp["term"]
        for k in ("estimate", "se", "tval", "pval"):
            _assert_close(got[k], exp[k], rtol=1e-10)

    o_sl_m = oracle["verified-regressionlinearrobust/rlm-huber-matches-mass-reference-brownlee-s-stackloss-data-model-summary"]["data"][0]
    got_m = _find_node(res_sl.document, "modelSummaryTable").rows[0]
    assert got_m["nObs"] == o_sl_m["nObs"] == 21
    assert got_m["nDownweight"] == o_sl_m["nDownweight"] == 3
    assert got_m["converged"] == "✓"
    _assert_close(got_m["scale"], o_sl_m["scale"], rtol=1e-10)

    # 2. Debug Huber + factor + CI + Descriptives
    res_h = _run(
        "RegressionLinearRobust",
        debug_ds,
        {
            "dependent": "contNormal",
            "covariates": ["contGamma", "contcor1"],
            "factors": ["facGender"],
            "estimationMethod": "huber",
            "coefficientCi": True,
            "coefficientCiLevel": 0.95,
            "descriptivesTable": True,
        },
    )
    o_hc = oracle["regressionlinearrobust/robust-regression-huber-coefficient"]["data"]
    for got, exp in zip(_find_node(res_h.document, "coefficientTable").rows, o_hc):
        for k in ("estimate", "se", "tval", "pval", "ciLower", "ciUpper"):
            _assert_close(got[k], exp[k], rtol=1e-10)
    o_hm = oracle["regressionlinearrobust/robust-regression-huber-coefficient-model-summary"]["data"][0]
    got_hm = _find_node(res_h.document, "modelSummaryTable").rows[0]
    assert got_hm["nObs"] == o_hm["nObs"] and got_hm["nDownweight"] == o_hm["nDownweight"]
    _assert_close(got_hm["scale"], o_hm["scale"], rtol=1e-10)

    o_hd = oracle["regressionlinearrobust/robust-regression-huber-coefficient-descriptives"]["data"]
    for got, exp in zip(_find_node(res_h.document, "descriptivesTable").rows, o_hd):
        assert got["variable"] == exp["variable"] and got["n"] == exp["n"]
        for k in ("mean", "median", "winsorSd", "mad"):
            _assert_close(got[k], exp[k], rtol=1e-10)

    # 3. Debug Bisquare + CI
    res_b = _run(
        "RegressionLinearRobust",
        debug_ds,
        {
            "dependent": "contNormal",
            "covariates": ["contGamma"],
            "estimationMethod": "bisquare",
            "coefficientCi": True,
            "coefficientCiLevel": 0.95,
        },
    )
    o_bc = oracle["regressionlinearrobust/robust-regression-bisquare-coefficient"]["data"]
    for got, exp in zip(_find_node(res_b.document, "coefficientTable").rows, o_bc):
        for k in ("estimate", "se", "tval", "pval", "ciLower", "ciUpper"):
            _assert_close(got[k], exp[k], rtol=1e-10)

    # 4. Debug MM + 99% CI
    res_mm = _run(
        "RegressionLinearRobust",
        debug_ds,
        {
            "dependent": "contNormal",
            "covariates": ["contGamma"],
            "estimationMethod": "mm",
            "coefficientCi": True,
            "coefficientCiLevel": 0.99,
        },
    )
    o_mmc = oracle["regressionlinearrobust/robust-regression-mm-coefficient"]["data"]
    for got, exp in zip(_find_node(res_mm.document, "coefficientTable").rows, o_mmc):
        for k in ("estimate", "se", "tval", "pval", "ciLower", "ciUpper"):
            _assert_close(got[k], exp[k], rtol=1e-4, atol=1e-4)
    o_mmm = oracle["regressionlinearrobust/robust-regression-mm-coefficient-model-summary"]["data"][0]
    got_mmm = _find_node(res_mm.document, "modelSummaryTable").rows[0]
    assert got_mmm["nObs"] == o_mmm["nObs"] and got_mmm["nDownweight"] == o_mmm["nDownweight"]
    _assert_close(got_mmm["scale"], o_mmm["scale"], rtol=1e-4, atol=1e-4)

    # 5. Missing values in numeric + factor predictors (30 rows & 27 rows)
    y_na = [
        6.4, 8.1, 14.0, 7.9, 8.6, 15.0, 8.4, 7.4, 3.9, None, 7.8, 6.3, 6.5, 5.8, 8.6, 6.0, 6.0,
        7.1, 7.2, 7.8, 9.5, 7.9, 8.3, 7.4, 6.5, 5.9, 9.2, 6.2, 8.1, 6.4, 9.0, 7.7, 7.5,
    ]
    x_na = [
        8.9, 11.1, None, 10.8, 8.8, None, 11.7, 10.5, 10.9, 9.5, 9.1, 8.3, 10.0, 7.4, 11.2, 8.5, 7.1,
        10.7, 9.1, 9.3, 13.1, 11.2, 11.0, 9.9, 8.8, 6.6, 9.5, 8.7, 9.8, 9.8, 10.2, 9.8, 8.1,
    ]
    g_na = [
        None, None, "A", None, "B", "B", "A", "B", "A", "B", "B", "A", "B", "A", "B", "A", "B",
        "A", "B", "A", "B", "A", "B", "A", "B", "A", "B", "A", "B", "A", "B", "A", "B",
    ]
    ds_na = make_dataset(pl.DataFrame({"y": y_na, "x": x_na, "g": g_na}), tmp_path / "reg_na.arrow")

    r_30 = _run("RegressionLinearRobust", ds_na, {"dependent": "y", "covariates": ["x"], "descriptivesTable": True})
    o_30 = oracle["regressionlinearrobust/robust-regression-descriptives-use-only-the-rows-the-model-uses"]["data"]
    for got, exp in zip(_find_node(r_30.document, "descriptivesTable").rows, o_30):
        assert got["n"] == exp["n"] == 30
        for k in ("mean", "median", "winsorSd", "mad"):
            _assert_close(got[k], exp[k], rtol=1e-10)

    r_27 = _run(
        "RegressionLinearRobust",
        ds_na,
        {"dependent": "y", "covariates": ["x"], "factors": ["g"], "descriptivesTable": True},
    )
    o_27 = oracle["regressionlinearrobust/robust-regression-descriptives-drop-rows-with-a-missing-factor-value"]["data"]
    for got, exp in zip(_find_node(r_27.document, "descriptivesTable").rows, o_27):
        assert got["n"] == exp["n"] == 27
        for k in ("mean", "median", "winsorSd", "mad"):
            _assert_close(got[k], exp[k], rtol=1e-10)


def test_layer1_correlation_verified_and_debug(
    hangover_alcoholic_ds: jasp.Dataset,
    debug_ds: jasp.Dataset,
    oracle: dict[str, Any],
):
    # 1. Verified WRS2 winall vignette
    res_alc = _run(
        "CorrelationRobust",
        hangover_alcoholic_ds,
        {"variables": ["Time1", "Time2", "Time3"], "correlationMethod": "winsorized"},
    )
    assert_valid_document(res_alc.document)
    o_alc = oracle["verified-correlationrobust/wincor-matches-wrs2-winall-vignette-hangover-alcoholic-time1-3"]["data"]
    for got, exp in zip(_find_node(res_alc.document, "correlationTable").rows, o_alc):
        assert got["var1"] == exp["var1"] and got["var2"] == exp["var2"]
        for k in ("cor", "stat", "pval"):
            _assert_close(got[k], exp[k], rtol=1e-10)

    # 2. Percentage bend + flags + sampleSize + descriptives on debug
    res_pb = _run(
        "CorrelationRobust",
        debug_ds,
        {
            "variables": ["contNormal", "contGamma", "contcor1", "contcor2"],
            "correlationMethod": "percentageBend",
            "trimProportion": 0.2,
            "alternative": "twoSided",
            "sampleSize": True,
            "significanceFlagged": True,
            "descriptivesTable": True,
        },
    )
    o_pb = oracle["correlationrobust/robust-correlation-percentage-bend-two-sided-main"]["data"]
    for got, exp in zip(_find_node(res_pb.document, "correlationTable").rows, o_pb):
        assert got["var1"] == exp["var1"] and got["var2"] == exp["var2"]
        assert got["cor"] == exp["cor"]
        assert got["n"] == exp["n"]
        _assert_close(got["stat"], exp["stat"], rtol=1e-10)
        _assert_close(got["pval"], exp["pval"], rtol=1e-10)

    o_pbd = oracle["correlationrobust/robust-correlation-percentage-bend-two-sided-main-descriptives"]["data"]
    for got, exp in zip(_find_node(res_pb.document, "descriptivesTable").rows, o_pbd):
        assert got["variable"] == exp["variable"] and got["n"] == exp["n"]
        for k in ("mean", "median", "winsorSd", "mad"):
            _assert_close(got[k], exp[k], rtol=1e-10)

    # 3. Winsorized one-sided greater + flags
    res_wg = _run(
        "CorrelationRobust",
        debug_ds,
        {
            "variables": ["contNormal", "contcor1", "contcor2"],
            "correlationMethod": "winsorized",
            "alternative": "greater",
            "sampleSize": True,
            "significanceFlagged": True,
        },
    )
    o_wg = oracle["correlationrobust/robust-correlation-winsorized-greater-main"]["data"]
    for got, exp in zip(_find_node(res_wg.document, "correlationTable").rows, o_wg):
        assert got["cor"] == exp["cor"] and got["n"] == exp["n"]
        _assert_close(got["stat"], exp["stat"], rtol=1e-10)
        _assert_close(got["pval"], exp["pval"], rtol=1e-10)

    # 4. Winsorized one-sided less with trim=0.1
    res_wl = _run(
        "CorrelationRobust",
        debug_ds,
        {
            "variables": ["contNormal", "contcor1"],
            "correlationMethod": "winsorized",
            "trimProportion": 0.1,
            "alternative": "less",
        },
    )
    o_wl = oracle["correlationrobust/robust-correlation-winsorized-less-trim-0-1-main"]["data"][0]
    got_wl = _find_node(res_wl.document, "correlationTable").rows[0]
    for k in ("cor", "stat", "pval"):
        _assert_close(got_wl[k], o_wl[k], rtol=1e-10)


# ── Layer 2: Step DAG & LocalDiskCas Warm-Cache Hits ─────────────────────────


def test_layer2_cas_warm_hits_all_analyses(debug_ds: jasp.Dataset, tmp_path: Path):
    cas = LocalDiskCas(tmp_path / "cas")

    # 1. AnovaRobust: toggle post-hoc corrections / sig / descriptives -> warm CAS hit on fit + posthoc
    base_anova = {
        "dependent": "contNormal",
        "fixedFactors": ["facFive"],
        "postHocTerms": ["facFive"],
        "postHocCorrectionHochberg": True,
    }
    r1 = _run("AnovaRobust", debug_ds, base_anova, cache=cas, cas_threshold_ms=0.0)
    assert r1.stats.misses_persisted >= 2
    r2 = _run(
        "AnovaRobust",
        debug_ds,
        {**base_anova, "postHocCorrectionBonferroni": True, "postHocCorrectionHolm": True, "postHocSignificanceFlag": True},
        cache=cas,
        cas_threshold_ms=0.0,
    )
    assert r2.stats.hits >= 2 and r2.stats.misses_persisted == 0

    # 2. AnovaRepeatedMeasuresRobust: toggle corrections -> warm CAS hit
    base_rm = {
        "repeatedMeasuresFactors": [{"name": "RM", "levels": ["L1", "L2", "L3"]}],
        "repeatedMeasuresCells": ["contNormal", "contcor1", "contcor2"],
        "postHocTerms": ["RM"],
    }
    rm1 = _run("AnovaRepeatedMeasuresRobust", debug_ds, base_rm, cache=cas, cas_threshold_ms=0.0)
    assert rm1.stats.misses_persisted >= 2
    rm2 = _run(
        "AnovaRepeatedMeasuresRobust",
        debug_ds,
        {**base_rm, "postHocCorrectionBonferroni": True, "postHocSignificanceFlag": True},
        cache=cas,
        cas_threshold_ms=0.0,
    )
    assert rm2.stats.hits >= 2 and rm2.stats.misses_persisted == 0

    # 3. AncovaRobust: toggle plots -> warm CAS hit on ANCOVA fit
    base_anc = {"dependent": "contNormal", "fixedFactors": "contBinom", "covariates": "contGamma"}
    a1 = _run("AncovaRobust", debug_ds, base_anc, cache=cas, cas_threshold_ms=0.0)
    assert a1.stats.misses_persisted >= 1
    a2 = _run(
        "AncovaRobust",
        debug_ds,
        {**base_anc, "descriptivePlotHorizontalAxis": "contGamma"},
        cache=cas,
        cas_threshold_ms=0.0,
    )
    assert a2.stats.hits >= 1 and a2.stats.misses_persisted == 0

    # 4. RegressionLinearRobust: toggle CI level & diagnostic plots -> warm CAS hit on RLM fit
    base_reg = {"dependent": "contNormal", "covariates": ["contGamma", "contcor1"], "estimationMethod": "huber"}
    g1 = _run("RegressionLinearRobust", debug_ds, base_reg, cache=cas, cas_threshold_ms=0.0)
    assert g1.stats.misses_persisted >= 1
    g2 = _run(
        "RegressionLinearRobust",
        debug_ds,
        {**base_reg, "coefficientCi": True, "coefficientCiLevel": 0.99, "residualVsFittedPlot": True, "weightsPlot": True},
        cache=cas,
        cas_threshold_ms=0.0,
    )
    assert g2.stats.hits >= 1 and g2.stats.misses_persisted == 0

    # 5. CorrelationRobust: toggle alternative/flags/plots AND add 3rd var -> per-pair CAS hit!
    c1 = _run("CorrelationRobust", debug_ds, {"variables": ["contNormal", "contcor1"]}, cache=cas, cas_threshold_ms=0.0)
    assert c1.stats.misses_persisted == 1
    c2 = _run(
        "CorrelationRobust",
        debug_ds,
        {
            "variables": ["contNormal", "contcor1"],
            "alternative": "greater",
            "significanceFlagged": True,
            "sampleSize": True,
            "scatterPlot": True,
        },
        cache=cas,
        cas_threshold_ms=0.0,
    )
    assert c2.stats.hits == 1 and c2.stats.misses_persisted == 0
    # Adding a 3rd variable hits the existing (contNormal, contcor1) pair and only computes the 2 new pairs!
    c3 = _run(
        "CorrelationRobust",
        debug_ds,
        {"variables": ["contNormal", "contcor1", "contcor2"]},
        cache=cas,
        cas_threshold_ms=0.0,
    )
    assert c3.stats.hits == 1 and c3.stats.misses_persisted == 2


def test_layer2_cancellation_honored_in_bootstrap(debug_ds: jasp.Dataset):
    import threading

    ev = threading.Event()
    ev.set()
    with pytest.raises(jasp.CancelledError):
        _run(
            "AnovaRobust",
            debug_ds,
            {
                "dependent": "contNormal",
                "fixedFactors": ["facFive"],
                "robustMethod": "trimmedMeansBootstrap",
                "bootstrapSamples": 599,
            },
            cancel_event=ev,
        )


# ── Layer 3: D11 Encoded Tokens, Factor Level Order, QML Envelopes & VL6 ─────


def test_layer3_d11_encoded_factor_order_and_qml_envelopes(tmp_path: Path):
    rng = np.random.default_rng(7)
    n = 90
    # Deliberately non-alphabetical Enum order: High < Low < Medium!
    grp3_enum = pl.Enum(["High", "Low", "Medium"])
    df = pl.DataFrame(
        {
            "Score (A+B)": rng.normal(loc=10.0, scale=2.0, size=n).tolist(),
            "국어 점수": rng.normal(loc=12.0, scale=2.5, size=n).tolist(),
            "Cov [x/y]": rng.gamma(shape=2.0, scale=1.5, size=n).tolist(),
            "Grp (α/β)": pl.Series("Grp (α/β)", (["High"] * 30 + ["Low"] * 30 + ["Medium"] * 30), dtype=grp3_enum),
            "contBinom": ([0, 1] * (n // 2)),
            "Time (t₁)": rng.normal(5.0, 1.5, size=n).tolist(),
            "Time (t₂)": rng.normal(6.5, 1.5, size=n).tolist(),
        }
    )
    enc_ds, col_map = make_encoded_dataset(df, tmp_path / "d11.arrow")
    score_tok = col_map["Score (A+B)"]
    kor_tok = col_map["국어 점수"]
    cov_tok = col_map["Cov [x/y]"]
    grp3_tok = col_map["Grp (α/β)"]
    bin_tok = col_map["contBinom"]
    t1_tok = col_map["Time (t₁)"]
    t2_tok = col_map["Time (t₂)"]

    all_specs: list[tuple[str, dict[str, Any]]] = []

    # 1. AnovaRobust with QML envelopes, CI percent (95 -> 0.95), non-alphabetical Enum order, all plots
    r_an = _run(
        "AnovaRobust",
        enc_ds,
        {
            "dependent": {"value": [score_tok], "types": ["scale"]},
            "fixedFactors": {"value": [grp3_tok, bin_tok], "types": ["nominal", "nominal"]},
            "robustMethod": {"value": "trimmedMeans", "optionKey": "method"},
            "trimProportion": {"$jaspFloat": 0.2},
            "descriptivesTable": True,
            "postHocTerms": [{"components": [grp3_tok]}],
            "postHocCi": True,
            "postHocCiLevel": 95,
            "postHocSignificanceFlag": True,
            "descriptivePlotHorizontalAxis": {"value": [grp3_tok], "types": ["nominal"]},
            "descriptivePlotSeparateLines": {"value": [bin_tok], "types": ["nominal"]},
            "descriptivePlotErrorBar": True,
            "descriptivePlotErrorBarType": "ci",
            "descriptivePlotCiLevel": 95,
            "rainCloudHorizontalAxis": {"value": [grp3_tok], "types": ["nominal"]},
            "rainCloudSeparatePlots": {"value": [bin_tok], "types": ["nominal"]},
            "rainCloudHorizontalDisplay": True,
        },
    )
    assert_valid_document(r_an.document)
    assert_no_leaked_tokens(r_an.document, check_ids=True)
    # Verify non-alphabetical Enum order preserved in post-hoc contrasts: (High, Low), (High, Medium), (Low, Medium)
    ph_rows = _find_node(r_an.document, "postHocContainer").children[0].rows
    assert [(r["contrast_A"], r["contrast_B"]) for r in ph_rows] == [
        ("High", "Low"),
        ("High", "Medium"),
        ("Low", "Medium"),
    ]
    all_specs.extend(_collect_vl_specs(r_an.document))

    # 1b. One-way AnovaRobust with single-series plot (no error bars & SE) + vertical raincloud + AKP effect size
    r_an1 = _run(
        "AnovaRobust",
        enc_ds,
        {
            "dependent": score_tok,
            "fixedFactors": [grp3_tok],
            "effectSizeTable": True,
            "descriptivePlotHorizontalAxis": grp3_tok,
            "descriptivePlotErrorBar": True,
            "descriptivePlotErrorBarType": "se",
            "rainCloudHorizontalAxis": grp3_tok,
            "rainCloudHorizontalDisplay": False,
        },
    )
    assert_valid_document(r_an1.document)
    assert_no_leaked_tokens(r_an1.document, check_ids=True)
    es_rows = _find_node(r_an1.document, "effectSizeTable").rows
    assert [(r["level1"], r["level2"]) for r in es_rows] == [("High", "Low"), ("High", "Medium"), ("Low", "Medium")]
    all_specs.extend(_collect_vl_specs(r_an1.document))

    r_an1_noeb = _run(
        "AnovaRobust",
        enc_ds,
        {
            "dependent": score_tok,
            "fixedFactors": [grp3_tok],
            "descriptivePlotHorizontalAxis": grp3_tok,
            "descriptivePlotErrorBar": False,
        },
    )
    all_specs.extend(_collect_vl_specs(r_an1_noeb.document))

    # 2. AncovaRobust with D11 integer 0/1 factor + covariate scatter plot + raincloud
    r_anc = _run(
        "AncovaRobust",
        enc_ds,
        {
            "dependent": {"value": [score_tok], "types": ["scale"]},
            "fixedFactors": {"value": [bin_tok], "types": ["nominal"]},
            "covariates": {"value": [cov_tok], "types": ["scale"]},
            "descriptivesTable": True,
            "descriptivePlotHorizontalAxis": cov_tok,
            "descriptivePlotSeparateLines": bin_tok,
            "descriptivePlotErrorBar": True,
            "rainCloudHorizontalAxis": bin_tok,
        },
    )
    assert_valid_document(r_anc.document)
    assert_no_leaked_tokens(r_anc.document, check_ids=True)
    all_specs.extend(_collect_vl_specs(r_anc.document))

    # 3. AnovaRepeatedMeasuresRobust with D11 cells + between factor + plots (normalized & unnormalized + separatePlot)
    r_rm = _run(
        "AnovaRepeatedMeasuresRobust",
        enc_ds,
        {
            "repeatedMeasuresFactors": [{"name": "Time", "levels": ["Pre", "Post"]}],
            "repeatedMeasuresCells": {"value": [t1_tok, t2_tok], "types": ["scale", "scale"]},
            "betweenSubjectFactors": {"value": [bin_tok], "types": ["nominal"]},
            "descriptivesTable": True,
            "postHocTerms": [{"components": ["Time"]}, {"components": [bin_tok]}],
            "descriptivePlotHorizontalAxis": "Time",
            "descriptivePlotSeparateLines": bin_tok,
            "normalizeErrorBarsDescriptives": True,
            "rainCloudHorizontalAxis": "Time",
            "rainCloudSeparatePlots": bin_tok,
        },
    )
    assert_valid_document(r_rm.document)
    assert_no_leaked_tokens(r_rm.document, check_ids=True)
    all_specs.extend(_collect_vl_specs(r_rm.document))

    r_rm_sep = _run(
        "AnovaRepeatedMeasuresRobust",
        enc_ds,
        {
            "repeatedMeasuresFactors": [{"name": "Time", "levels": ["Pre", "Post"]}],
            "repeatedMeasuresCells": [t1_tok, t2_tok],
            "betweenSubjectFactors": [bin_tok],
            "descriptivePlotHorizontalAxis": "Time",
            "descriptivePlotSeparatePlot": bin_tok,
            "normalizeErrorBarsDescriptives": False,
            "rainCloudHorizontalAxis": "Time",
            "rainCloudHorizontalDisplay": True,
        },
    )
    assert_valid_document(r_rm_sep.document)
    assert_no_leaked_tokens(r_rm_sep.document, check_ids=True)
    all_specs.extend(_collect_vl_specs(r_rm_sep.document))

    # 2b. AncovaRobust with factor on horizontal axis + plain covariate scatter
    r_anc2 = _run(
        "AncovaRobust",
        enc_ds,
        {
            "dependent": score_tok,
            "fixedFactors": bin_tok,
            "covariates": cov_tok,
            "descriptivePlotHorizontalAxis": bin_tok,
            "descriptivePlotErrorBar": True,
            "descriptivePlotErrorBarType": "se",
        },
    )
    assert_valid_document(r_anc2.document)
    assert_no_leaked_tokens(r_anc2.document, check_ids=True)
    all_specs.extend(_collect_vl_specs(r_anc2.document))

    # 4. RegressionLinearRobust with D11 covs + non-alphabetical Enum factor + all 3 diagnostic plots
    r_reg = _run(
        "RegressionLinearRobust",
        enc_ds,
        {
            "dependent": score_tok,
            "covariates": [kor_tok, cov_tok],
            "factors": [grp3_tok, bin_tok],
            "estimationMethod": "huber",
            "coefficientCi": True,
            "coefficientCiLevel": 95,
            "descriptivesTable": True,
            "residualVsFittedPlot": True,
            "residualQqPlot": True,
            "weightsPlot": True,
        },
    )
    assert_valid_document(r_reg.document)
    assert_no_leaked_tokens(r_reg.document, check_ids=True)
    # Reference level of Grp (α/β) must be "High" (first in Enum), so dummies are (Low) and (Medium)
    terms = [r["term"] for r in _find_node(r_reg.document, "coefficientTable").rows]
    assert "Grp (α/β) (Low)" in terms and "Grp (α/β) (Medium)" in terms
    assert "Grp (α/β) (High)" not in terms
    all_specs.extend(_collect_vl_specs(r_reg.document))

    # 5. CorrelationRobust with D11 columns + scatter plots (with marginal densities)
    r_cor = _run(
        "CorrelationRobust",
        enc_ds,
        {
            "variables": {"value": [score_tok, kor_tok, cov_tok], "types": ["scale", "scale", "scale"]},
            "correlationMethod": "percentageBend",
            "sampleSize": True,
            "significanceFlagged": True,
            "descriptivesTable": True,
            "scatterPlot": True,
        },
    )
    assert_valid_document(r_cor.document)
    assert_no_leaked_tokens(r_cor.document, check_ids=True)
    all_specs.extend(_collect_vl_specs(r_cor.document))

    assert len(all_specs) >= 15, f"Expected >= 15 plot specs, got {len(all_specs)}"

    # Verify strict Vega-Lite v6 invariants & compile EVERY unique spec through Node vega-lite + vega.parse()
    for pid, spec in all_specs:
        raw = json.dumps(spec)
        assert "jasp_zoom" not in raw, f"Plot '{pid}' must never emit jasp_zoom"

    vl_dirs = list((REPO_ROOT / "web" / "node_modules").rglob("node_modules/vega-lite"))
    vega_dirs = list((REPO_ROOT / "web" / "node_modules").rglob("node_modules/vega"))
    assert vl_dirs and vega_dirs, "vega-lite / vega not found under web/node_modules"
    vl_entry = (vl_dirs[0] / "build" / "index.js").resolve().as_uri()
    vega_mod = vega_dirs[0] / "build" / "vega.module.js"
    vega_entry = (vega_mod if vega_mod.is_file() else (vega_dirs[0] / "build" / "index.js")).resolve().as_uri()

    payload = json.dumps([{"id": pid, "spec": sp} for pid, sp in all_specs])
    js_script = f"""
import * as vl from {json.dumps(vl_entry)};
import * as vega from {json.dumps(vega_entry)};
let input = "";
process.stdin.setEncoding("utf8");
process.stdin.on("data", chunk => input += chunk);
process.stdin.on("end", () => {{
  const items = JSON.parse(input);
  let errs = 0, warns = 0, checked = 0;
  const seen = new Set();
  for (const {{ id, spec }} of items) {{
    const sig = JSON.stringify(spec);
    if (seen.has(sig)) continue;
    seen.add(sig);
    checked++;
    const logger = {{
      level() {{ return vega.Warn; }},
      warn(...a) {{ warns++; console.error("VL WARN", id, ...a); }},
      error(...a) {{ errs++; console.error("VL ERR", id, ...a); }},
      info() {{}}, debug() {{}},
    }};
    try {{
      const compiled = vl.compile(spec, {{ logger }});
      vega.parse(compiled.spec);
    }} catch (e) {{
      errs++;
      console.error("EXCEPTION", id, e.message);
    }}
  }}
  console.log(JSON.stringify({{ checked, total: items.length, errs, warns }}));
  if (errs > 0 || warns > 0) process.exit(1);
}});
"""
    proc = subprocess.run(
        ["node", "--input-type=module", "-e", js_script],
        input=payload,
        text=True,
        capture_output=True,
        check=False,
    )
    assert proc.returncode == 0, f"Vega-Lite/Vega compile failed:\nstdout={proc.stdout}\nstderr={proc.stderr}"
    stats_out = json.loads(proc.stdout.strip().splitlines()[-1])
    assert stats_out["errs"] == 0 and stats_out["warns"] == 0 and stats_out["checked"] >= 15


def test_med2way_wrs2_exact_parity_goggles_and_3x2_d11(goggles_ds: jasp.Dataset, tmp_path: Path):
    """Regression for `anova_2way_medians_d11`: `med2way` must match `WRS2::med2way` (Welch-James main effects + Wilcox interaction)."""
    # 1. Beer goggles 2 x 3 design (`WRS2::med2way(attractiveness ~ gender * alcohol, data = goggles)`)
    res_g = _run(
        "AnovaRobust",
        goggles_ds,
        {
            "dependent": "attractiveness",
            "fixedFactors": ["gender", "alcohol"],
            "robustMethod": "medians",
        },
    )
    assert_valid_document(res_g.document)
    rows_g = _find_node(res_g.document, "anovaRobustTable").rows
    assert len(rows_g) == 3
    _assert_close(rows_g[0]["test"], 0.558728134823, rtol=1e-10)
    _assert_close(rows_g[0]["p"], 0.454773168293, rtol=1e-10)
    _assert_close(rows_g[1]["test"], 9.198347539920, rtol=1e-10)
    _assert_close(rows_g[1]["p"], 0.000101207360, rtol=1e-10)
    _assert_close(rows_g[2]["test"], 9.663976981166, rtol=1e-10)
    _assert_close(rows_g[2]["p"], 0.007970655923, rtol=1e-10)

    # 2. Exact `anova_2way_medians_d11` 3 x 2 non-alphabetical D11 dataset (if present in repo 3way fixtures)
    d11_arrow = REPO_ROOT / "Tests" / "3way" / "robust" / "datasets" / "robust_tricky_d11.arrow"
    if d11_arrow.is_file():
        df_d11 = pl.read_ipc(d11_arrow).with_columns(
            pl.col("Treatment (α/β)").cast(pl.String).cast(pl.Enum(["Zebra", "Middle", "Alpha"])),
            pl.col("Arm [0/1]").cast(pl.String).cast(pl.Enum(["Arm β", "Arm α"])),
        )
        ds_d11, t_map = make_encoded_dataset(df_d11, tmp_path / "rob_d11_med2way.arrow")
        res_d11 = _run(
            "AnovaRobust",
            ds_d11,
            {
                "dependent": t_map["Response (ms) — μ"],
                "fixedFactors": [t_map["Treatment (α/β)"], t_map["Arm [0/1]"]],
                "robustMethod": "medians",
            },
        )
        assert_valid_document(res_d11.document)
        assert_no_leaked_tokens(res_d11.document, check_ids=True)
        rows_d11 = _find_node(res_d11.document, "anovaRobustTable").rows
        # Direct `WRS2::med2way` oracle values (must NOT be old Qa=3.288/Qab=1.017/p=0.601!)
        _assert_close(rows_d11[0]["test"], 3.218770286033, rtol=1e-10)
        _assert_close(rows_d11[0]["p"], 0.040004263222, rtol=1e-10)
        _assert_close(rows_d11[1]["test"], 2.511559509839, rtol=1e-10)
        _assert_close(rows_d11[1]["p"], 0.113014074935, rtol=1e-10)
        _assert_close(rows_d11[2]["test"], 1.708561345617, rtol=1e-10)
        _assert_close(rows_d11[2]["p"], 0.425589218900, rtol=1e-10)

        # Verify invariance to factor level ordering (alphabetical vs non-alphabetical)
        df_alpha = df_d11.with_columns(
            pl.col("Treatment (α/β)").cast(pl.String).cast(pl.Enum(["Alpha", "Middle", "Zebra"])),
            pl.col("Arm [0/1]").cast(pl.String).cast(pl.Enum(["Arm α", "Arm β"])),
        )
        ds_alpha = make_dataset(df_alpha, tmp_path / "rob_alpha_med2way.arrow")
        res_alpha = _run(
            "AnovaRobust",
            ds_alpha,
            {
                "dependent": "Response (ms) — μ",
                "fixedFactors": ["Treatment (α/β)", "Arm [0/1]"],
                "robustMethod": "medians",
            },
        )
        rows_alpha = _find_node(res_alpha.document, "anovaRobustTable").rows
        for r_c, r_a in zip(rows_d11, rows_alpha):
            _assert_close(r_c["test"], r_a["test"], rtol=1e-12)
            _assert_close(r_c["p"], r_a["p"], rtol=1e-12)


def test_p1_visual_parity_raincloud_residuals_and_qq(tmp_path: Path):
    """Regression suite for Robust P1 plot fixes (raincloud tails/ticks, LOESS residuals, bounded Q-Q diagonal)."""
    rng = np.random.default_rng(2027)
    n = 60
    x = np.linspace(-2.0, 2.0, n)
    # Quadratic residual pattern + extreme outlier (+9.5) to test LOESS curvature and Q-Q diagonal bounds
    y = 2.0 + 1.5 * x + 0.6 * (x ** 2) + rng.normal(0.0, 0.5, n)
    y[0] += 9.5
    grp = pl.Series("grp", ["Zebra"] * 30 + ["Alpha"] * 30, dtype=pl.Enum(["Zebra", "Alpha"]))
    arm = pl.Series("arm", (["B"] * 15 + ["A"] * 15) * 2, dtype=pl.Enum(["B", "A"]))
    # Values near 0 (positive-shifted) to verify density tails stay inside axis domain
    val = np.concatenate([rng.normal(2.5, 1.5, 30), rng.normal(6.0, 1.8, 30)])
    df = pl.DataFrame({
        "val": val.tolist(),
        "cov": np.concatenate([rng.normal(25.0, 4.0, 30), rng.normal(25.0, 4.0, 30)]).tolist(),
        "x": x.tolist(),
        "y": y.tolist(),
        "grp": grp,
        "arm": arm,
    })
    ds = make_dataset(df, tmp_path / "robust_p1_plots.arrow")

    # 1. Vertical ANCOVA raincloud: y-scale covers full KDE tails with clean pretty ticks
    r_anc = _run(
        "AncovaRobust",
        ds,
        {
            "dependent": "val",
            "fixedFactors": "grp",
            "covariates": "cov",
            "rainCloudHorizontalAxis": "grp",
            "rainCloudHorizontalDisplay": False,
        },
    )
    assert_valid_document(r_anc.document)
    anc_spec = _find_node(r_anc.document, "raincloud_plot").spec
    anc_layers = anc_spec["layer"]
    area_ly = next(ly for ly in anc_layers if (ly["mark"]["type"] if isinstance(ly["mark"], dict) else ly["mark"]) == "area")
    y_dom = area_ly["encoding"]["y"]["scale"]["domain"]
    y_ticks = area_ly["encoding"]["y"]["axis"]["values"]
    area_rows = anc_spec["datasets"][area_ly["data"]["name"]]
    assert y_dom[0] <= min(r["value"] for r in area_rows) + 1e-9
    assert y_dom[1] >= max(r["value"] for r in area_rows) - 1e-9
    assert 4 <= len(y_ticks) <= 10 and y_ticks[0] == y_dom[0] and y_ticks[-1] == y_dom[1]

    # 2. Horizontal 2-way ANOVA raincloud: x-scale covers full KDE tails with clean pretty ticks
    r_ano = _run(
        "AnovaRobust",
        ds,
        {
            "dependent": "val",
            "fixedFactors": ["grp", "arm"],
            "robustMethod": "medians",
            "rainCloudHorizontalAxis": "grp",
            "rainCloudSeparatePlots": "arm",
            "rainCloudHorizontalDisplay": True,
        },
    )
    assert_valid_document(r_ano.document)
    rc_specs = [sp for pid, sp in _collect_vl_specs(r_ano.document) if pid.startswith("raincloud")]
    assert rc_specs
    rc_spec = rc_specs[0]
    rc_area = next(ly for ly in rc_spec["layer"] if (ly["mark"]["type"] if isinstance(ly["mark"], dict) else ly["mark"]) == "area")
    x_dom = rc_area["encoding"]["x"]["scale"]["domain"]
    x_ticks = rc_area["encoding"]["x"]["axis"]["values"]
    rc_area_rows = rc_spec["datasets"][rc_area["data"]["name"]]
    assert x_dom[0] <= min(r["value"] for r in rc_area_rows) + 1e-9
    assert x_dom[1] >= max(r["value"] for r in rc_area_rows) - 1e-9
    assert 4 <= len(x_ticks) <= 10

    # 3. Regression Residuals vs Fitted (LOESS + padding) & Q-Q plot (bounded diagonal)
    r_reg = _run(
        "RegressionLinearRobust",
        ds,
        {
            "dependent": "y",
            "covariates": ["x"],
            "estimationMethod": "huber",
            "residualVsFittedPlot": True,
            "residualQqPlot": True,
        },
    )
    assert_valid_document(r_reg.document)

    rvf_spec = _find_node(r_reg.document, "residualVsFittedPlot").spec
    pt_ly = next(ly for ly in rvf_spec["layer"] if (ly["mark"]["type"] if isinstance(ly["mark"], dict) else ly["mark"]) == "circle")
    assert pt_ly["encoding"]["x"]["scale"]["padding"] >= 8
    assert pt_ly["encoding"]["y"]["scale"]["padding"] >= 6
    smooth_ly = next(ly for ly in rvf_spec["layer"] if (ly["mark"]["type"] if isinstance(ly["mark"], dict) else ly["mark"]) == "line")
    smooth_rows = rvf_spec["datasets"][smooth_ly["data"]["name"]]
    smooth_ys = [r["residual"] for r in smooth_rows]
    # Quadratic residuals -> LOESS curve must show clear non-zero vertical curvature
    assert max(smooth_ys) - min(smooth_ys) > 0.3

    qq_spec = _find_node(r_reg.document, "residualQqPlot").spec
    qq_line = next(ly for ly in qq_spec["layer"] if (ly["mark"]["type"] if isinstance(ly["mark"], dict) else ly["mark"]) == "line")
    qq_line_rows = qq_spec["datasets"][qq_line["data"]["name"]]
    diag_xs = [r["x"] for r in qq_line_rows]
    # Diagonal endpoints must match theoretical normal quantiles (~[-2.3, 2.3]), NOT stretched to +9.5 outlier!
    assert min(diag_xs) > -4.0 and max(diag_xs) < 4.0
    assert qq_line["mark"].get("clip") is True
