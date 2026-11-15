"""Tests for the installed package and interface."""

from importlib.metadata import version

import numpy as np
import pandas as pd
import pytest

import gsgscales
from gsgscales import GSG, GSGMIX


def _gsg() -> GSG:
    return GSG(
        n_lags=2,
        lag_step=1.0,
        lag_tolerance=0.1,
        plot_lags=(1.0,),
        spatial_layout="REGULAR",
    )


def _gsg_mix() -> GSGMIX:
    return GSGMIX(
        n_lags=2,
        lag_step=1.0,
        lag_tolerance=0.1,
        plot_lags=(1.0,),
    )


def test_package_exports_and_runtime_version_match_installed_metadata() -> None:
    assert set(gsgscales.__all__) == {"GSG", "GSGMIX", "__version__"}
    assert gsgscales.__version__ == version("gsgscales")


def test_gsg_configuration_is_canonical_and_detached() -> None:
    model = _gsg()
    configuration = model.configuration()

    assert model.spatial_layout == "regular"
    assert configuration["plot_lags"] == [1.0]

    configuration["plot_lags"].append(2.0)
    assert model.plot_lags == (1.0,)


def test_gsg_fit_returns_model_and_sorts_one_dimensional_input() -> None:
    data = pd.DataFrame({
        "x": [2.0, 0.0, 4.0, 1.0, 3.0],
        "y": [0.0, -2.0, 2.0, -1.0, 1.0],
    })
    model = _gsg()

    returned = model.fit(data)

    assert returned is model
    np.testing.assert_array_equal(model.data_["x"], np.arange(5.0))
    assert np.mean(model.fluctuations_) == pytest.approx(0.0, abs=1e-15)


def test_gsg_result_tables_use_excess_kurtosis_only() -> None:
    data = pd.DataFrame({
        "x": [2.0, 0.0, 4.0, 1.0, 3.0],
        "y": [0.0, -2.0, 2.0, -1.0, 1.0],
    })
    model = _gsg().fit(data)
    result = model.analyze().finalize(parameter_method="mom_a")

    tables = result.tables()
    variable = tables["moments_variable"]
    increments = tables["moments_increments"]

    assert "kurtosis" not in variable.columns
    assert "kurtosis" not in increments.columns
    np.testing.assert_allclose(
        variable["excess_kurtosis"],
        variable["M4Y"] / variable["M2Y"] ** 2 - 3.0,
    )
    np.testing.assert_allclose(
        increments["excess_kurtosis"],
        increments["M4DY"] / increments["M2DY"] ** 2 - 3.0,
    )
    np.testing.assert_allclose(
        tables["variogram"]["empirical_variogram"],
        increments["M2DY"] / 2.0,
    )
    second_order = tables["structure_functions"].query("q == 2.0")
    np.testing.assert_allclose(second_order["empirical_Sq"], increments["M2DY"])
    np.testing.assert_allclose(
        result.final_parameters[["alpha", "sigmaG"]],
        model.mom_a_parameters_[["alpha", "sigmaG"]],
    )
    assert len(result.mom_b_parameters) == len(increments)
    assert "model_increment_kurtosis" not in result.lag_summary.columns


def test_gsg_requires_fit_before_analysis() -> None:
    with pytest.raises(RuntimeError, match=r"fit\(\) must be called"):
        _gsg().analyze()


@pytest.mark.parametrize("method", ["select_lags", "analyze"])
def test_gsg_mix_requires_fit_before_downstream_stages(method: str) -> None:
    with pytest.raises(RuntimeError, match=r"fit\(\) must be called"):
        getattr(_gsg_mix(), method)()


def test_invalid_lag_configuration_is_rejected() -> None:
    with pytest.raises(ValueError, match="n_lags"):
        GSG(
            n_lags=0,
            lag_step=1.0,
            lag_tolerance=0.1,
            plot_lags=(),
        )


@pytest.mark.parametrize("model_type", (GSG, GSGMIX))
@pytest.mark.parametrize("key,value", (
    ("initial", (1.8, 0.5, 0.2)),
    ("initial_alpha_sigma", (1.8, 0.5)),
))
def test_models_reject_reserved_mom_b_initialization(model_type, key, value) -> None:
    with pytest.raises(
        ValueError, match=rf"mom_b_options cannot set {key}; .*MOM_A",
    ):
        model_type(
            n_lags=2, lag_step=1.0, lag_tolerance=0.1, plot_lags=(),
            mom_b_options={key: value},
        )


@pytest.mark.parametrize("model_type", (GSG, GSGMIX))
def test_models_copy_supported_mom_b_options(model_type) -> None:
    options = {"max_nfev": 200, "alpha_bounds": (1.2, 1.9)}
    model = model_type(
        n_lags=2, lag_step=1.0, lag_tolerance=0.1, plot_lags=(),
        mom_b_options=options,
    )

    assert model.mom_b_options == options
    options["max_nfev"] = 1
    assert model.mom_b_options["max_nfev"] == 200
