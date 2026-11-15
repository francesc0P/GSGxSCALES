"""Tests for PDF tables and their optional export metadata."""

import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from gsgscales import gsg, gsg_mix
from gsgscales.models import GSGAnalysisResult, GSGMIXAnalysisResult


def _gsg_result() -> GSGAnalysisResult:
    empty = pd.DataFrame()
    return GSGAnalysisResult(
        parameter_method="mom_a",
        final_parameters=pd.DataFrame({"alpha": [1.8], "sigmaG": [0.5]}),
        parameter_comparison=empty,
        mom_a_parameters=empty,
        mom_b_parameters=empty,
        mom_b_stable_summary=empty,
        moments_variable=empty,
        moments_increments=empty,
        lag_summary=pd.DataFrame({
            "lag": [1.0], "lag_mean": [1.1], "rhoG": [0.2],
        }),
        structure_functions=empty,
        raw_increments={1.0: np.array([-1.0, 0.0, 1.0])},
        prepared_data=pd.DataFrame({
            "x": [0.0, 1.0, 2.0], "y": [4.0, 5.0, 6.0],
        }),
        data_summary={"mean": 5.0},
        model_configuration={},
    )


def _mix_result(*, model_available: bool = True) -> GSGMIXAnalysisResult:
    empty = pd.DataFrame()
    mode_summary = pd.DataFrame({
        "lag": [1.0], "lag_mean": [1.1], "rhoG": [0.2],
    })
    return GSGMIXAnalysisResult(
        parameter_method="mom_a",
        final_parameters=pd.DataFrame({
            "p": [0.5], "mu1": [0.5], "alpha1": [1.8], "sigmaG1": [0.5],
            "mu2": [4.5], "alpha2": [1.8], "sigmaG2": [0.5],
        }),
        parameter_comparison=empty,
        mom_a_parameters=empty,
        mom_b_parameters=empty,
        mom_b_stable_summary=empty,
        moments_variable=empty,
        moments_increments={},
        mode_lag_summaries={
            "mode_1": mode_summary if model_available else empty,
            "mode_2": mode_summary if model_available else empty,
        },
        full_lag_summary=pd.DataFrame({
            "lag": [1.0], "lag_mean": [1.1],
            "model_available": [model_available],
        }),
        indicator_lag_summary=pd.DataFrame({
            "lag": [1.0], "variogram_indicator": [0.1],
        }),
        structure_functions=empty,
        raw_increments={
            "bimodal": {1.0: np.array([-2.0, -1.0, 1.0, 2.0])},
            "mode_1": {1.0: np.array([-1.0, 1.0])},
            "mode_2": {1.0: np.array([-1.0, 1.0])},
        },
        classifier_result=SimpleNamespace(
            indicator=np.array([True, True, False, False]),
            termination_status="converged",
            n_reps=1,
        ),
        lag_selection=None,
        prepared_data=pd.DataFrame({
            "x": [0.0, 1.0, 2.0, 3.0], "y": [0.0, 1.0, 4.0, 5.0],
        }),
        data_summary={},
        model_configuration={},
        initial_seed_counts={},
    )


def test_gsg_variable_pdf_uses_mean_removed_values() -> None:
    table = _gsg_result().variable_pdf_table(
        bins=3, grid_points=5, gh_points=8,
    )
    assert set(table["curve"]) == {"sample", "model", "gaussian"}
    assert table["component"].eq("full_series").all()
    assert table["model_available"].all()
    assert table.loc[table["curve"] == "sample", "count"].sum() == 3
    model = table.loc[table["curve"] == "model"]
    np.testing.assert_allclose(
        model["pdf"],
        gsg.gsg_marginal_pdf(model["x"].to_numpy(), 1.8, 0.5, gh_points=8),
    )


def test_gsg_increment_pdf_uses_retained_lag_and_rho_g() -> None:
    result = _gsg_result()
    table = result.increment_pdf_table(
        1.0, bins=3, grid_points=5, gh_points=8,
    )
    assert table["lag"].eq(1.0).all()
    assert table["lag_mean"].eq(1.1).all()
    model = table.loc[table["curve"] == "model"]
    np.testing.assert_allclose(
        model["pdf"],
        gsg.gsg_increment_pdf(
            model["x"].to_numpy(), 1.8, 0.5, 0.2, gh_points=8,
        ),
    )
    with pytest.raises(ValueError, match="plot_lags"):
        result.increment_pdf_table(2.0)


def test_mix_variable_pdf_supports_full_and_mode_components() -> None:
    result = _mix_result()
    full = result.variable_pdf_table(
        bins=4, grid_points=5, gh_points=8,
    )
    mode = result.variable_pdf_table(
        "mode_1", bins=2, grid_points=5, gh_points=8,
    )
    assert set(full["curve"]) == {"sample", "model"}
    assert set(mode["curve"]) == {"sample", "model", "gaussian"}
    assert mode.loc[mode["curve"] == "sample", "count"].sum() == 2
    model = full.loc[full["curve"] == "model"]
    np.testing.assert_allclose(
        model["pdf"],
        gsg_mix.gsg_mixture_pdf(
            model["x"].to_numpy(), 0.5, 0.5, 1.8, 0.5,
            4.5, 1.8, 0.5, gh_points=8,
        ),
    )


def test_mix_increment_pdf_omits_unavailable_model() -> None:
    table = _mix_result(model_available=False).increment_pdf_table(
        1.0, bins=4, grid_points=5, gh_points=8,
    )
    assert set(table["curve"]) == {"sample"}
    assert not table["model_available"].any()


def test_mix_increment_pdf_uses_full_model_and_mode_reference() -> None:
    result = _mix_result()
    full = result.increment_pdf_table(
        1.0, bins=4, grid_points=5, gh_points=8,
    )
    mode = result.increment_pdf_table(
        1.0, "mode_1", bins=2, grid_points=5, gh_points=8,
    )
    assert set(mode["curve"]) == {"sample", "model", "gaussian"}
    model = full.loc[full["curve"] == "model"]
    np.testing.assert_allclose(
        model["pdf"],
        gsg_mix.gsg_mixture_increment_pdf(
            model["x"].to_numpy(),
            0.5, 0.5, 1.8, 0.5, 0.2,
            4.5, 1.8, 0.5, 0.2,
            0.1, gh_points=8,
        ),
    )


@pytest.fixture(params=(_gsg_result, _mix_result), ids=("gsg", "gsg_mix"))
def pdf_metadata_case(request):
    result = request.param()
    components = (
        ("bimodal", "mode_1", "mode_2")
        if isinstance(result, GSGMIXAnalysisResult)
        else ("full_series",)
    )
    settings = {"variable": {}, "increments": {}}
    for index, component in enumerate(components):
        settings["variable"][component] = {
            "bins": np.int64(3 + index),
            "min_count": 1 + index,
            "grid_points": 5,
            "gh_points": 8,
        }
        settings["increments"][component] = [
            {
                "lag": lag,
                "bins": 4 + index + offset,
                "min_count": 1 + offset,
                "grid_points": 5 + offset,
                "gh_points": 8 + offset,
            }
            for offset, lag in enumerate((1.0, 2.0))
        ]
    return result, settings


@pytest.mark.parametrize(
    "options", ({}, {"pdf_settings": None}, {"pdf_settings": {}}),
)
def test_pdf_metadata_is_optional(pdf_metadata_case, tmp_path, options) -> None:
    result, _ = pdf_metadata_case
    expected = result.metadata()
    assert "pdf_settings" not in expected
    if options.get("pdf_settings") is not None:
        expected["pdf_settings"] = {}

    assert result.metadata(**options) == expected
    path = result.export_metadata(tmp_path / "analysis.json", **options)
    assert json.loads(path.read_text(encoding="utf-8")) == expected


def test_pdf_metadata_preserves_component_and_lag_settings(
    pdf_metadata_case, tmp_path,
) -> None:
    result, settings = pdf_metadata_case
    baseline = result.metadata(plot_lags=[])
    metadata = result.metadata(plot_lags=[], pdf_settings=settings)

    assert metadata == {**baseline, "pdf_settings": settings}
    for component in settings["variable"]:
        assert type(metadata["pdf_settings"]["variable"][component]["bins"]) is int
    path = result.export_metadata(
        tmp_path / "analysis.json", plot_lags=[], pdf_settings=settings,
    )
    assert json.loads(path.read_text(encoding="utf-8")) == metadata


def test_pdf_metadata_detaches_nested_settings(pdf_metadata_case) -> None:
    result, settings = pdf_metadata_case
    baseline = result.metadata()
    metadata = result.metadata(pdf_settings=settings)
    component = next(iter(settings["variable"]))
    recorded = metadata["pdf_settings"]

    settings["variable"][component]["bins"] = 99
    settings["increments"][component][0]["min_count"] = 99
    settings["increments"][component].append({"lag": 3.0})
    assert recorded["variable"][component]["bins"] == 3
    assert recorded["increments"][component][0]["min_count"] == 1
    assert len(recorded["increments"][component]) == 2

    recorded["increments"][component][1]["gh_points"] = 16
    assert settings["increments"][component][1]["gh_points"] == 9
    assert result.metadata() == baseline


@pytest.mark.parametrize("invalid", (np.nan, np.inf, -np.inf))
def test_pdf_metadata_rejects_nonfinite_settings_before_overwrite(
    pdf_metadata_case, tmp_path, invalid,
) -> None:
    result, settings = pdf_metadata_case
    component = next(iter(settings["increments"]))
    settings["increments"][component][0]["gh_points"] = invalid
    with pytest.raises(ValueError, match="non-finite"):
        result.metadata(pdf_settings=settings)

    output = tmp_path / "analysis.json"
    output.write_text("existing\n", encoding="utf-8")
    with pytest.raises(ValueError, match="non-finite"):
        result.export_metadata(output, pdf_settings=settings)
    assert output.read_text(encoding="utf-8") == "existing\n"
