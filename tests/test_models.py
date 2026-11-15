"""Tests for workflow-selection and serialization helpers."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from gsgscales import models
from gsgscales.gsg_mix import SpatialModeLagSelection, geometry_summary


def _method_b_table() -> pd.DataFrame:
    return pd.DataFrame({
        "lag": [1.0, 2.0, 3.0, 4.0],
        "alpha": [1.5, 1.6, np.nan, 1.7],
        "sigmaG": [1.0, 1.1, np.nan, 1.2],
        "rhoG": [0.8, 0.7, np.nan, 0.5],
        "fit_success": [True, True, False, True],
        "fit_resnorm": [0.1, 0.2, np.nan, 0.4],
    })


def test_stable_lag_selection_accepts_all_successful_rows_in_closed_interval() -> None:
    selected, lower, upper = models._selected_lag_bounds(
        _method_b_table(),
        selected_lags=(1.0, 2.0, 4.0),
        label="GSG",
    )

    assert selected == (1.0, 2.0, 4.0)
    assert (lower, upper) == (1.0, 4.0)


def test_stable_lag_selection_rejects_omitted_successful_rows() -> None:
    with pytest.raises(ValueError, match=r"missing: \[2.0\]"):
        models._selected_lag_bounds(
            _method_b_table(),
            selected_lags=(1.0, 4.0),
            label="GSG",
        )


def test_stable_lag_selection_rejects_failed_or_nonfinite_rows() -> None:
    with pytest.raises(ValueError, match="not a successful finite"):
        models._selected_lag_bounds(
            _method_b_table(),
            selected_lags=(2.0, 3.0),
            label="GSG",
        )


def test_json_conversion_detaches_supported_numpy_and_path_values() -> None:
    source = {
        "integer": np.int64(3),
        "array": np.asarray([1.0, 2.0]),
        "path": Path("results"),
        "nested": (np.bool_(True), None),
    }

    converted = models._json_compatible(source)

    assert converted == {
        "integer": 3,
        "array": [1.0, 2.0],
        "path": "results",
        "nested": [True, None],
    }
    source["array"][0] = 99.0
    assert converted["array"] == [1.0, 2.0]


def test_json_conversion_rejects_nonfinite_values() -> None:
    with pytest.raises(ValueError, match="non-finite"):
        models._json_compatible({"invalid": np.nan})


def test_empty_geometry_summary_is_copyable_without_nan_failure() -> None:
    summary = geometry_summary(
        np.zeros((2, 2), dtype=bool),
        "convex_hull",
        spacing_x=1.0,
        spacing_y=1.0,
    )
    selection = SpatialModeLagSelection(
        spatial_layout="regular",
        full_lags=(1.0,),
        mode_1_lags=(1.0,),
        mode_2_lags=(1.0,),
        mode_1_summary=summary,
        mode_2_summary=summary,
        geometry_mask_1=np.zeros((2, 2), dtype=bool),
        geometry_mask_2=np.zeros((2, 2), dtype=bool),
    )

    copied = models._copy_mode_lag_selection(selection)

    assert copied.mode_1_summary["center_xy"] is None
    assert copied.mode_2_summary["length"] == 0.0
    assert copied.geometry_mask_1 is not selection.geometry_mask_1


def test_central_moment_table_uses_excess_kurtosis_only() -> None:
    moments = models._central_moment_table([
        ("component", np.asarray([0.0, 2.0])),
    ])

    assert "kurtosis" not in moments.columns
    assert moments.iloc[0]["excess_kurtosis"] == pytest.approx(-2.0)
