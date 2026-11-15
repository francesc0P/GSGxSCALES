""" Tests for helpers shared by all four notebooks."""

import numpy as np
import pandas as pd
import pytest

from gsgscales import notebook_support as support


@pytest.mark.parametrize("value,digits,expected", [
    (None, 4, "-"), (np.nan, 4, "-"), (pd.NA, 4, "-"),
    (0.0, 4, "0"), (-0.0, 4, "0"), (10.0, 4, "10"),
    (1.23456, 4, "1.235"), (1.23456, 3, "1.23"),
])
def test_format_float_preserves_missing_zero_and_precision(value, digits, expected):
    assert support.format_float(value, digits) == expected


def test_display_table_formats_a_copy_and_preserves_index(monkeypatch):
    table = pd.DataFrame({
        "value": [1.23456, np.nan, 0.0],
        "count": [1, 2, 3],
        "label": ["a", "b", "c"],
    }, index=[10, 20, 30])
    original = table.copy(deep=True)
    displayed = []
    monkeypatch.setattr(support, "display", displayed.append)

    returned = support.display_table(
        table, rows=2, significant_digits=3, columns=["value", "count"],
    )

    assert returned is None
    assert len(displayed) == 1
    pd.testing.assert_frame_equal(displayed[0], pd.DataFrame({
        "value": ["1.23", "-"], "count": [1, 2],
    }, index=[10, 20]))
    pd.testing.assert_frame_equal(table, original)


@pytest.mark.parametrize("kwargs,length", [({}, 5), ({"rows": None}, 6)])
def test_display_table_default_and_unlimited_rows(monkeypatch, kwargs, length):
    table = pd.DataFrame({"value": np.arange(6.0), "count": np.arange(6)})
    displayed = []
    monkeypatch.setattr(support, "display", displayed.append)
    support.display_table(table, **kwargs)
    assert len(displayed[0]) == length
    assert list(displayed[0].columns) == list(table.columns)
    np.testing.assert_array_equal(displayed[0]["count"], table["count"][:length])


def test_histogram_pdf_keeps_bin_widths_and_count_threshold():
    centers, density, counts, keep, edges = support.histogram_pdf(
        [[0.1, 0.5, 1.5, 2.5, 2.75]], bins=[0.0, 1.0, 3.0, 4.0], min_count=3,
    )
    np.testing.assert_allclose(centers, [0.5, 2.0, 3.5])
    np.testing.assert_allclose(density, [0.4, 0.3, 0.0])
    np.testing.assert_array_equal(counts, [2, 3, 0])
    np.testing.assert_array_equal(keep, [False, True, False])
    np.testing.assert_allclose(edges, [0.0, 1.0, 3.0, 4.0])
    assert np.sum(density * np.diff(edges)) == pytest.approx(1.0)


def test_histogram_pdf_accepts_an_integer_bin_count():
    centers, density, counts, keep, edges = support.histogram_pdf(
        [0.0, 1.0, 2.0, 3.0], bins=2, min_count=1,
    )
    np.testing.assert_allclose(centers, [0.75, 2.25])
    np.testing.assert_allclose(density, [1.0 / 3.0, 1.0 / 3.0])
    np.testing.assert_array_equal(counts, [2, 2])
    np.testing.assert_array_equal(keep, [True, True])
    np.testing.assert_allclose(edges, [0.0, 1.5, 3.0])


def test_gaussian_reference_uses_sample_mean_and_population_variance():
    grid = np.array([[4.0, 5.0], [6.0, 7.0]])
    density = support.gaussian_reference_pdf(grid, [[4.0, 6.0]])
    expected = np.exp([[-0.5, 0.0], [-0.5, -2.0]]) / np.sqrt(2.0 * np.pi)
    assert density.shape == grid.shape
    np.testing.assert_allclose(density, expected)


@pytest.mark.parametrize("sample", [[5.0, 5.0], [np.nan, 6.0]])
def test_gaussian_reference_returns_nan_for_invalid_variance(sample):
    density = support.gaussian_reference_pdf([4, 5, 6], sample)
    assert density.shape == (3,)
    assert density.dtype.kind == "f"
    assert np.isnan(density).all()


@pytest.mark.parametrize("include_model", [False, True])
@pytest.mark.parametrize("include_gaussian", [False, True])
def test_pdf_curve_table_preserves_schema_and_optional_curves(
    include_model, include_gaussian,
):
    table = support.pdf_curve_table(
        "mode_1", [0.0, 1.0], [0.25, 0.5], [1, 2], [False, True],
        [-0.5, 0.0, 0.5], [0.1, 0.2, 0.1] if include_model else None,
        gaussian_pdf_values=[0.3, 0.4, 0.3] if include_gaussian else None,
        lag=1.5, lag_mean=1.6,
    )
    assert list(table.columns) == [
        "label", "lag", "lag_mean", "curve", "x", "pdf", "count", "used_for_plot",
    ]
    assert table["label"].eq("mode_1").all()
    assert table["lag"].eq(1.5).all()
    assert table["lag_mean"].eq(1.6).all()
    assert table.index.tolist() == list(range(len(table)))
    expected_curves = ["sample"] * 2
    if include_model:
        expected_curves += ["model"] * 3
    if include_gaussian:
        expected_curves += ["gaussian"] * 3
    assert table["curve"].tolist() == expected_curves

    sample = table.iloc[:2]
    np.testing.assert_allclose(sample["x"], [0.0, 1.0])
    np.testing.assert_allclose(sample["pdf"], [0.25, 0.5])
    np.testing.assert_array_equal(sample["count"], [1, 2])
    np.testing.assert_array_equal(sample["used_for_plot"], [False, True])
    for curve, expected in (
        ("model", [0.1, 0.2, 0.1]), ("gaussian", [0.3, 0.4, 0.3]),
    ):
        rows = table.loc[table["curve"] == curve]
        if rows.empty:
            continue
        np.testing.assert_allclose(rows["x"], [-0.5, 0.0, 0.5])
        np.testing.assert_allclose(rows["pdf"], expected)
        assert rows["count"].isna().all()
        assert rows["used_for_plot"].all()


def test_pdf_curve_table_default_lag_metadata_is_missing():
    table = support.pdf_curve_table(
        "variable", [0.0], [1.0], [1], [True], [0.0], None,
    )
    assert table[["lag", "lag_mean"]].isna().all().all()
    assert table["curve"].tolist() == ["sample"]
