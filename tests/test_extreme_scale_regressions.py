"""Regression tests for extreme-scale numeric inputs in `jasp_robust`."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import polars as pl

import jasp
import jasp.testing as jt
import jasp_robust as jr
from jasp_robust._wrs2 import lincon, med2way, rmanova


def test_ancova_robust_extreme_scales_no_overflow_or_zero_div(tmp_path: Path) -> None:
    """`AncovaRobust` must produce finite results on ~1e99 and ~1e-100 outcomes."""
    rng = np.random.default_rng(37)
    n = 100
    base = rng.normal(0.0, 1.0, size=n)
    cov = rng.normal(0.0, 1.0, size=n)
    grp = ["m" if i % 2 == 0 else "f" for i in range(n)]
    df = pl.DataFrame(
        {
            "normal": base,
            "wide": base * 5e99,
            "narrow": base * 5e-100,
            "cov": cov,
            "grp": grp,
        }
    )
    ds = jt.make_dataset(df, tmp_path / "rob_ext.arrow", column_types={"grp": "nominal"})

    ref_out = jt.run_analysis(
        jr.MODULE.analyses["AncovaRobust"],
        ds,
        {"dependent": "normal", "fixed_factors": ["grp"], "covariates": ["cov"], "bootstrap_samples": 25},
    )
    ref_tbl = next(n_node for n_node in ref_out.document.nodes if isinstance(n_node, jasp.TableNode))
    assert ref_tbl.rows

    for col in ("wide", "narrow"):
        out = jt.run_analysis(
            jr.MODULE.analyses["AncovaRobust"],
            ds,
            {"dependent": col, "fixed_factors": ["grp"], "covariates": ["cov"], "bootstrap_samples": 25},
        )
        jt.assert_valid_document(out.document)
        tbl = next(n_node for n_node in out.document.nodes if isinstance(n_node, jasp.TableNode))
        assert len(tbl.rows) == len(ref_tbl.rows)
        for r_ref, r_cur in zip(ref_tbl.rows, tbl.rows):
            assert math.isfinite(r_cur["test"])
            assert math.isclose(r_cur["test"], r_ref["test"], rel_tol=1e-10)
            assert math.isclose(r_cur["p"], r_ref["p"], rel_tol=1e-10, abs_tol=1e-12)


def test_lincon_and_rmanova_scale_invariance() -> None:
    """`lincon` post-hoc Welch df and `rmanova` GG epsilon must be invariant to 1e99 / 1e-100 scaling."""
    rng = np.random.default_rng(41)
    g1 = rng.normal(0.0, 1.0, size=25)
    g2 = rng.normal(0.5, 1.3, size=25)
    g3 = rng.normal(-0.3, 0.8, size=25)
    mat = np.column_stack([g1, g2, g3])

    ref_lc = lincon([g1, g2, g3])
    ref_rm = rmanova(mat)
    for mult in (5e99, 5e-100):
        cur_lc = lincon([g1 * mult, g2 * mult, g3 * mult])
        for a, b in zip(ref_lc, cur_lc):
            assert math.isclose(b["df"], a["df"], rel_tol=1e-12)
            assert math.isclose(b["t"], a["t"], rel_tol=1e-12)
        cur_rm = rmanova(mat * mult)
        assert math.isclose(cur_rm["df1"], ref_rm["df1"], rel_tol=1e-12)
        assert math.isclose(cur_rm["test"], ref_rm["test"], rel_tol=1e-12)


def test_med2way_scale_invariance() -> None:
    """`med2way` must remain invariant under 1e99 and 1e-100 scaling without overflow/underflow."""
    rng = np.random.default_rng(102)
    cells = [rng.normal(loc=10.0 + i * 2.0, scale=1.0 + 0.5 * (i % 3), size=12) for i in range(6)]
    ref = med2way(cells, 3, 2)
    for mult in (5e99, 5e-100):
        cur = med2way([c * mult for c in cells], 3, 2)
        for k in ("Qa", "A_p_value", "Qb", "B_p_value", "Qab", "AB_p_value"):
            assert math.isfinite(cur[k])
            assert math.isclose(cur[k], ref[k], rel_tol=1e-11, abs_tol=1e-12)
