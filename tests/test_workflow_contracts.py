"""Tests for optional MOM_B stable ranges and changes to model calibration settings."""

import json

import numpy as np
import pandas as pd
import pytest

from gsgscales import GSG, GSGMIX
from gsgscales import gsg_mix


def _observations(dimension=1):
    values = np.array([-4.0, -3.5, -3.0, -2.5, 2.5, 3.0, 3.5, 4.0])
    coordinates = (
        np.arange(values.size, dtype=float)
        if dimension == 1
        else np.column_stack((np.tile(np.arange(4.0), 2), np.repeat([0.0, 1.0], 4)))
    )
    seeds = {
        "mode_1_seed": np.arange(values.size) < 3,
        "mode_2_seed": np.arange(values.size) >= 5,
    }
    return coordinates, values, seeds


def _mix_model():
    return GSGMIX(
        n_lags=2, lag_step=1.0, lag_tolerance=0.1, plot_lags=(),
        structure_orders=(2.0,), max_reps=5, random_seed=91,
        classifier_gh_points=16, structure_gh_points=16,
    )


@pytest.fixture
def fitted_mix():
    coordinates, values, seeds = _observations()
    return _mix_model().fit(coordinates, values, **seeds)


def _set_mom_b_fits(analysis, *, successful):
    """Control optimizer outcomes independently of classification and moments."""
    for table in analysis.mom_b_parameters.values():
        table["fit_success"] = successful
        table["alpha"] = 1.8 if successful else np.nan
        table["sigmaG"] = 0.6 if successful else np.nan
        table["rhoG"] = 0.4 if successful else np.nan
        table["fit_resnorm"] = 0.01 if successful else np.nan


@pytest.mark.parametrize("n_lags", [1, 2])
def test_mix_mom_a_without_successful_mom_b_exports(fitted_mix, tmp_path, n_lags):
    fitted_mix.configure_lag_analysis(
        n_lags=n_lags, lag_step=1.0, lag_tolerance=0.1, plot_lags=(),
    )
    analysis = fitted_mix.analyze()
    _set_mom_b_fits(analysis, successful=False)

    result = analysis.finalize(parameter_method="mom_a")
    classifier = fitted_mix.classifier_result_.parameters.iloc[-1]
    for name in ("p", "mu1", "mu2", "alpha1", "alpha2", "sigmaG1", "sigmaG2"):
        assert result.final_parameters.iloc[0][name] == classifier[name]
    assert result.mom_b_stable_summary.empty
    roles = ["stable_interval", "selected_for_parameter_estimate", "selected_for_model"]
    assert not result.mom_b_parameters[roles].to_numpy().any()

    comparison = result.parameter_comparison
    missing = comparison.loc[comparison["method"] == "MOM_B"]
    assert missing[["alpha", "sigmaG2", "alpha_std", "sigmaG2_std"]].isna().all().all()
    assert not missing["selected"].any()
    metadata_path = result.export_metadata(tmp_path / "analysis.json")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    assert metadata["analysis"]["mode_1_stable_range"] is None
    assert metadata["analysis"]["mode_2_stable_range"] is None

    paths = result.export_tables(tmp_path / "tables")
    assert pd.read_csv(paths["mom_b_stable_summary"]).empty
    exported = pd.read_csv(paths["parameter_comparison"])
    assert exported.loc[exported["method"] == "MOM_B", "alpha"].isna().all()


@pytest.mark.parametrize("modes", [(1,), (2,), (1, 2)])
def test_mix_mom_a_accepts_optional_mode_comparisons(fitted_mix, modes):
    analysis = fitted_mix.analyze()
    _set_mom_b_fits(analysis, successful=True)
    ranges = {f"mode_{mode}_stable_lags": (1.0, 2.0) for mode in modes}
    result = analysis.finalize(parameter_method="mom_a", **ranges)

    assert set(result.mom_b_stable_summary["component"]) == {
        f"mode_{mode}" for mode in modes
    }
    for mode in (1, 2):
        comparison = result.parameter_comparison.loc[
            (result.parameter_comparison["component"] == f"mode_{mode}")
            & (result.parameter_comparison["method"] == "MOM_B")
        ]
        assert bool(comparison["alpha"].notna().all()) == (mode in modes)
        assert result.metadata()["analysis"][f"mode_{mode}_stable_range"] == (
            [1.0, 2.0] if mode in modes else None
        )
    assert not result.mom_b_parameters["selected_for_model"].any()


@pytest.mark.parametrize("ranges", [
    {}, {"mode_1_stable_lags": (1.0, 2.0)}, {"mode_2_stable_lags": (1.0, 2.0)},
])
def test_mix_mom_b_requires_both_ranges(fitted_mix, ranges):
    analysis = fitted_mix.analyze()
    with pytest.raises(ValueError, match="both mode stable ranges"):
        analysis.finalize(parameter_method="mom_b", **ranges)


def test_mix_mom_b_with_both_ranges_preserves_selection(fitted_mix):
    analysis = fitted_mix.analyze()
    _set_mom_b_fits(analysis, successful=True)
    result = analysis.finalize(
        parameter_method="mom_b",
        mode_1_stable_lags=(1.0, 2.0), mode_2_stable_lags=(1.0, 2.0),
    )
    assert len(result.mom_b_stable_summary) == 2
    assert result.mom_b_parameters["selected_for_parameter_estimate"].all()
    assert result.mom_b_parameters["selected_for_model"].all()
    np.testing.assert_allclose(result.final_parameters[["alpha1", "alpha2"]], 1.8)
    assert result.parameter_comparison["selected"].tolist() == [False, True, False, True]


@pytest.mark.parametrize("selected", [(), (1.0,), (99.0, 100.0)])
def test_mix_mom_a_rejects_invalid_explicit_range(fitted_mix, selected):
    analysis = fitted_mix.analyze()
    _set_mom_b_fits(analysis, successful=True)
    with pytest.raises(ValueError):
        analysis.finalize(parameter_method="mom_a", mode_1_stable_lags=selected)


def test_mix_mom_a_rejects_explicit_failed_fits(fitted_mix):
    analysis = fitted_mix.analyze()
    _set_mom_b_fits(analysis, successful=False)
    with pytest.raises(ValueError, match="not a successful finite"):
        analysis.finalize(parameter_method="mom_a", mode_1_stable_lags=(1.0, 2.0))


@pytest.mark.parametrize("field,value", [
    ("mom_b_alpha1", 1.8), ("mom_b_alpha1", np.inf),
    ("parameter_method", "mom_b"),
])
def test_comparison_rejects_incomplete_or_selected_missing_mom_b(fitted_mix, field, value):
    final = gsg_mix.select_final_gsg_mix_parameters(
        "mom_a", fitted_mix.classifier_result_.parameters.iloc[-1],
    )
    final.loc[0, field] = value
    with pytest.raises(ValueError):
        gsg_mix.build_gsg_mix_parameter_comparison(final)


@pytest.mark.parametrize("setting,value", [
    ("max_reps", 6), ("random_seed", 92), ("classifier_gh_points", 20),
])
@pytest.mark.parametrize("stage", ["select_lags", "analyze", "finalize"])
def test_mix_changed_fit_settings_require_refit(fitted_mix, setting, value, stage):
    fitted_mix.select_lags()
    analysis = fitted_mix.analyze() if stage == "finalize" else None
    snapshot = fitted_mix._fit_configuration_.copy()
    setattr(fitted_mix, setting, value)
    with pytest.raises(RuntimeError, match=rf"{setting}.*call fit\(\) again"):
        if analysis is not None:
            analysis.finalize(parameter_method="mom_a")
        else:
            getattr(fitted_mix, stage)()
    assert fitted_mix._fit_configuration_ == snapshot


@pytest.mark.parametrize("setting,value", [
    ("max_reps", 6), ("random_seed", 92), ("classifier_gh_points", 20),
])
def test_mix_refit_refreshes_settings_and_metadata(fitted_mix, setting, value):
    old_analysis = fitted_mix.analyze()
    setattr(fitted_mix, setting, value)
    coordinates, values, seeds = _observations()
    fitted_mix.fit(coordinates, values, **seeds)
    assert fitted_mix._fit_configuration_[setting] == value
    with pytest.raises(RuntimeError, match="no longer current"):
        old_analysis.finalize(parameter_method="mom_a")
    result = fitted_mix.analyze().finalize(parameter_method="mom_a")
    assert result.metadata()["configuration"][setting] == value


@pytest.mark.parametrize("model_type", [GSG, GSGMIX])
@pytest.mark.parametrize("stage", ["analyze", "finalize"])
def test_changed_2d_layout_requires_refit(model_type, stage):
    coordinates, values, seeds = _observations(2)
    if model_type is GSGMIX:
        model = _mix_model().fit(coordinates, values, **seeds)
    else:
        model = GSG(
            n_lags=1, lag_step=1.0, lag_tolerance=0.1, plot_lags=(),
            structure_orders=(2.0,), regular_sampling_rate=1.0,
        ).fit(coordinates, values)
    analysis = model.analyze() if stage == "finalize" else None
    model.spatial_layout = "irregular"
    with pytest.raises(RuntimeError, match=r"spatial_layout.*call fit\(\) again"):
        if analysis is not None:
            analysis.finalize(parameter_method="mom_a")
        else:
            model.analyze()
    if model_type is GSGMIX:
        with pytest.raises(RuntimeError, match="spatial_layout"):
            model.select_lags()
    model.fit(coordinates, values, **(seeds if model_type is GSGMIX else {}))
    result = model.analyze().finalize(parameter_method="mom_a")
    assert result.metadata()["data"]["spatial_layout"] == "irregular"


def test_mix_analysis_settings_change_without_refitting(fitted_mix):
    original_classifier = fitted_mix.classifier_result_
    original_snapshot = fitted_mix._fit_configuration_.copy()
    analysis = fitted_mix.analyze()
    fitted_mix.structure_gh_points = 20
    with pytest.raises(RuntimeError, match=r"call analyze\(\) again"):
        analysis.finalize(parameter_method="mom_a")
    fitted_mix.configure_lag_analysis(
        n_lags=1, lag_step=1.0, lag_tolerance=0.1, plot_lags=(),
    )
    fitted_mix.structure_orders = (1.0, 2.0)
    result = fitted_mix.analyze().finalize(parameter_method="mom_a")
    assert fitted_mix.classifier_result_ is original_classifier
    assert fitted_mix._fit_configuration_ == original_snapshot
    assert result.metadata()["configuration"]["n_lags"] == 1
    assert result.metadata()["configuration"]["structure_gh_points"] == 20


def test_gsg_sampling_settings_do_not_require_refit():
    coordinates, values, _ = _observations(2)
    model = GSG(
        n_lags=1, lag_step=1.0, lag_tolerance=0.1, plot_lags=(),
        structure_orders=(2.0,), regular_sampling_rate=1.0,
    ).fit(coordinates, values)
    snapshot = model._fit_configuration_.copy()
    model.random_seed = 91
    model.regular_sampling_rate = 0.5
    result = model.analyze().finalize(parameter_method="mom_a")
    assert model._fit_configuration_ == snapshot
    assert result.metadata()["configuration"]["random_seed"] == 91
    assert result.metadata()["configuration"]["regular_sampling_rate"] == 0.5


@pytest.mark.parametrize("model_type", (GSG, GSGMIX))
@pytest.mark.parametrize("key,value", (
    ("initial", (1.8, 0.5, 0.2)),
    ("initial_alpha_sigma", (1.8, 0.5)),
))
def test_changed_mom_b_initialization_is_rejected_before_increment_computation(
    model_type, key, value, monkeypatch,
):
    coordinates, values, seeds = _observations()
    if model_type is GSGMIX:
        model = _mix_model().fit(coordinates, values, **seeds)
    else:
        model = GSG(
            n_lags=2, lag_step=1.0, lag_tolerance=0.1, plot_lags=(),
            structure_orders=(2.0,),
        ).fit(coordinates, values)
    model.mom_b_options[key] = value

    def unexpected_increment_computation(*args, **kwargs):
        pytest.fail("reserved MOM_B options must be rejected before increments")

    monkeypatch.setattr(
        "gsgscales.models.compute_point_1d_increment_moments",
        unexpected_increment_computation,
    )
    monkeypatch.setattr(
        gsg_mix, "compute_point_1d_increment_moments",
        unexpected_increment_computation,
    )
    with pytest.raises(
        ValueError, match=rf"mom_b_options cannot set {key}; .*MOM_A",
    ):
        model.analyze()
    assert model.analysis_ is None
