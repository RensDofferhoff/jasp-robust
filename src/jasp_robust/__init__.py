"""NEO JASP Python Robust Statistics module (`jaspRobustNeo`)."""

from importlib.resources import files
from pathlib import Path

import jasp

from .anova_ancova import (
    AncovaRobustOptions,
    AnovaRobustOptions,
    ancova_robust,
    anova_robust,
)
from .correlation import CorrelationRobustOptions, correlation_robust
from .regression import RegressionLinearRobustOptions, regression_linear_robust
from .rm_anova import AnovaRepeatedMeasuresRobustOptions, anova_repeated_measures_robust

_UI_DIR = Path(str(files("jasp_robust") / "jaspRobustNeo"))

MODULE = jasp.JaspModule(
    name="jaspRobustNeo",
    version="0.1.0",
    analyses={
        "AnovaRobust": anova_robust,
        "AnovaRepeatedMeasuresRobust": anova_repeated_measures_robust,
        "AncovaRobust": ancova_robust,
        "RegressionLinearRobust": regression_linear_robust,
        "CorrelationRobust": correlation_robust,
    },
    isolation="shared",
    ui_dir=_UI_DIR if _UI_DIR.is_dir() else None,
)

__all__ = [
    "MODULE",
    "AncovaRobustOptions",
    "AnovaRepeatedMeasuresRobustOptions",
    "AnovaRobustOptions",
    "CorrelationRobustOptions",
    "RegressionLinearRobustOptions",
    "ancova_robust",
    "anova_repeated_measures_robust",
    "anova_robust",
    "correlation_robust",
    "regression_linear_robust",
]
