"""Tests for increment statistics."""
 
import numpy as np
import pytest

from gsgscales.increments import (
    compute_point_1d_increment_moments,
    compute_point_2d_increment_moments,
    compute_regular_2d_increment_moments,
    regular_grid_offsets,
)


@pytest.mark.parametrize("spacing", (1.0, 2.5))
def test_point_1d_increment_moments_match_manual_values(spacing) -> None:
    values = np.asarray([0.0, 1.0, 3.0, 6.0])

    moments, structures, raw = compute_point_1d_increment_moments(
        values,
        np.arange(values.size, dtype=float) * spacing,
        n_lags=2,
        lag_step=spacing,
        lag_tol=0.0,
        plot_lags=(spacing, 2.0 * spacing),
        structure_orders=(1.0, 2.0, 4.0),
    )

    first = moments.iloc[0]
    assert first["N"] == 3
    assert first["M2DY"] == pytest.approx(14.0 / 3.0)
    assert first["M4DY"] == pytest.approx(98.0 / 3.0)
    assert first["excess_kurtosis"] == pytest.approx(-1.5)
    assert "kurtosis" not in moments.columns
    np.testing.assert_array_equal(raw[spacing], [-1.0, -2.0, -3.0])
    second = moments.iloc[1]
    assert second["N"] == 2
    assert second["M2DY"] == pytest.approx(17.0)
    assert second["M4DY"] == pytest.approx(353.0)
    np.testing.assert_array_equal(raw[2.0 * spacing], [-3.0, -5.0])

    q1 = structures.query("lag == @spacing and q == 1.0").iloc[0]
    assert q1["Sq"] == pytest.approx(2.0)


def test_active_mask_excludes_pairs_with_inactive_endpoints() -> None:
    moments, _, raw = compute_point_1d_increment_moments(
        np.asarray([0.0, 1.0, 3.0, 6.0]),
        np.arange(4.0),
        n_lags=1,
        lag_step=1.0,
        lag_tol=0.0,
        plot_lags=(1.0,),
        active_mask=np.asarray([True, True, False, True]),
    )

    assert moments.iloc[0]["N"] == 1
    np.testing.assert_array_equal(raw[1.0], [-1.0])


def test_empty_point_lag_bin_retains_zero_count_and_nan_moments() -> None:
    moments, _, raw = compute_point_1d_increment_moments(
        np.asarray([0.0, 1.0]),
        np.asarray([0.0, 1.0]),
        n_lags=2,
        lag_step=1.0,
        lag_tol=0.0,
        plot_lags=(2.0,),
    )

    assert moments.iloc[1]["N"] == 0
    assert np.isnan(moments.iloc[1]["M2DY"])
    assert raw[2.0].size == 0


def test_point_2d_orientation_is_invariant_to_row_order() -> None:
    x = np.asarray([0.0, 1.0, 0.0])
    y = np.asarray([0.0, 0.0, 1.0])
    values = np.asarray([0.0, 1.0, 2.0])

    first, _, first_raw = compute_point_2d_increment_moments(
        values,
        x,
        y,
        n_lags=1,
        lag_step=1.0,
        lag_tol=0.0,
        plot_lags=(1.0,),
    )
    order = np.asarray([2, 1, 0])
    second, _, second_raw = compute_point_2d_increment_moments(
        values[order],
        x[order],
        y[order],
        n_lags=1,
        lag_step=1.0,
        lag_tol=0.0,
        plot_lags=(1.0,),
    )

    assert first.iloc[0]["N"] == 2
    assert first.iloc[0]["M2DY"] == pytest.approx(2.5)
    np.testing.assert_allclose(first[["M2DY", "M4DY"]], second[["M2DY", "M4DY"]])
    np.testing.assert_array_equal(
        np.sort(first_raw[1.0]), np.sort(second_raw[1.0])
    )
    np.testing.assert_array_equal(np.sort(first_raw[1.0]), [-2.0, -1.0])


def test_regular_2d_counts_each_unordered_axis_pair_once() -> None:
    moments, _, raw = compute_regular_2d_increment_moments(
        np.asarray([[0.0, 1.0], [2.0, 3.0]]),
        lags=(1.0,),
        plot_lags=(1.0,),
        lag_tol=0.0,
        sampling_rate=1.0,
    )

    assert moments.iloc[0]["N"] == 4
    assert moments.iloc[0]["M2DY"] == pytest.approx(2.5)
    np.testing.assert_array_equal(np.sort(raw[1.0]), [-2.0, -2.0, -1.0, -1.0])


def test_regular_grid_offsets_use_the_canonical_positive_half_plane() -> None:
    dx, dy, distance = regular_grid_offsets(1.0, 0.0)

    assert set(zip(dx.tolist(), dy.tolist())) == {(1, 0), (0, 1)}
    np.testing.assert_array_equal(distance, [1.0, 1.0])


def test_point_2d_rejects_duplicate_locations() -> None:
    with pytest.raises(ValueError, match="unique point locations"):
        compute_point_2d_increment_moments(
            np.asarray([1.0, 2.0]),
            np.asarray([0.0, 0.0]),
            np.asarray([0.0, 0.0]),
            n_lags=1,
            lag_step=1.0,
            lag_tol=0.1,
        )
