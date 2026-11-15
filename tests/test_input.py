"""Tests for file loading and preparation."""

import numpy as np
import pandas as pd
import pytest

from gsgscales.gsg import (
    load_series,
    prepare_point_field,
    prepare_regular_grid,
    prepare_series,
)


@pytest.mark.parametrize(
    "content",
    [
        "0,1\n1,2\n2,3\n",
        "0;1\n1;2\n2;3\n",
        "0 1\n1 2\n2 3\n",
    ],
)
def test_load_series_detects_supported_delimiters(tmp_path, content: str) -> None:
    input_path = tmp_path / "series.txt"
    input_path.write_text(content, encoding="utf-8")

    loaded = load_series(input_path)

    np.testing.assert_array_equal(loaded.to_numpy(), [[0, 1], [1, 2], [2, 3]])
    assert list(loaded.columns) == ["x", "y"]


def test_load_series_rejects_a_header_row(tmp_path) -> None:
    input_path = tmp_path / "series.csv"
    input_path.write_text("x,y\n0,1\n1,2\n", encoding="utf-8")

    with pytest.raises(ValueError, match="headerless numeric table"):
        load_series(input_path)


def test_prepare_series_sorts_coordinates_and_removes_mean() -> None:
    series = pd.DataFrame({"x": [2.0, 0.0, 1.0], "y": [4.0, 0.0, 2.0]})

    ordered, values, fluctuations, summary = prepare_series(series)

    np.testing.assert_array_equal(ordered["x"], [0.0, 1.0, 2.0])
    np.testing.assert_array_equal(values, [0.0, 2.0, 4.0])
    np.testing.assert_array_equal(fluctuations, [-2.0, 0.0, 2.0])
    assert summary["mean"] == pytest.approx(2.0)
    assert summary["fluctuation_mean"] == pytest.approx(0.0)


def test_prepare_series_rejects_duplicate_coordinates() -> None:
    series = pd.DataFrame({"x": [0.0, 0.0, 1.0], "y": [1.0, 2.0, 3.0]})

    with pytest.raises(ValueError, match="unique"):
        prepare_series(series)


def test_prepare_regular_grid_is_row_order_invariant_and_canonicalizes_axes() -> None:
    x = [0.0, 1.02, 1.98]
    y = [0.0, 2.01, 3.99]
    rows = [
        {"x": x_value, "y": y_value, "value": 10.0 * row + column}
        for row, y_value in enumerate(y)
        for column, x_value in enumerate(x)
    ]
    shuffled = pd.DataFrame(rows).sample(frac=1.0, random_state=17)

    ordered, field, fluctuations, x_axis, y_axis, summary = prepare_regular_grid(
        shuffled
    )

    np.testing.assert_array_equal(
        field,
        [[0.0, 1.0, 2.0], [10.0, 11.0, 12.0], [20.0, 21.0, 22.0]],
    )
    assert np.ptp(np.diff(x_axis)) == pytest.approx(0.0, abs=1e-15)
    assert np.ptp(np.diff(y_axis)) == pytest.approx(0.0, abs=1e-15)
    np.testing.assert_allclose(ordered["value"], field.ravel())
    assert np.mean(fluctuations) == pytest.approx(0.0, abs=1e-15)
    assert summary["n_values"] == 9


def test_prepare_regular_grid_rejects_incomplete_lattice() -> None:
    incomplete = pd.DataFrame({
        "x": [0.0, 1.0, 0.0],
        "y": [0.0, 0.0, 1.0],
        "value": [1.0, 2.0, 3.0],
    })

    with pytest.raises(ValueError, match="at least four observations"):
        prepare_regular_grid(incomplete)


def test_prepare_point_field_rejects_duplicate_locations() -> None:
    points = pd.DataFrame({
        "x": [0.0, 0.0],
        "y": [1.0, 1.0],
        "value": [2.0, 3.0],
    })

    with pytest.raises(ValueError, match="duplicate"):
        prepare_point_field(points)
