"""Tests for GSG densities, quadrature, random seeds, and classification. """

import numpy as np
import pytest

from gsgscales.classification import (
    CLASSIFIER_DIAGNOSTIC_COLUMNS,
    CLASSIFIER_PARAMETER_COLUMNS,
    CLASSIFIER_TERMINATION_STATUSES,
    classify_gsg_mix_values,
)
from gsgscales.gsg import _gauss_hermite_rule, gsg_marginal_pdf
from gsgscales.gsg_mix import (
    build_interval_seed_masks,
    gsg_mixture_pdf,
)


def test_gauss_hermite_weights_are_positive_and_normalized() -> None:
    nodes, weights = _gauss_hermite_rule(16)

    assert nodes.shape == weights.shape == (16,)
    assert np.all(np.isfinite(nodes))
    assert np.all(weights > 0.0)
    assert np.sum(weights) == pytest.approx(1.0, rel=1e-14, abs=1e-14)


def test_gsg_marginal_pdf_is_positive_finite_and_symmetric() -> None:
    x = np.asarray([-3.0, -1.0, 0.0, 1.0, 3.0])

    density = gsg_marginal_pdf(x, alpha=1.8, sigma_g=1.2, gh_points=32)

    assert np.all(np.isfinite(density))
    assert np.all(density > 0.0)
    np.testing.assert_allclose(density, density[::-1], rtol=1e-13, atol=0.0)


def test_mixture_pdf_is_the_weighted_sum_of_component_densities() -> None:
    x = np.linspace(-4.0, 4.0, 17)
    proportion = 0.3
    component_1 = gsg_marginal_pdf(
        x + 1.0, alpha=1.85, sigma_g=0.8, gh_points=24
    )
    component_2 = gsg_marginal_pdf(
        x - 1.5, alpha=1.7, sigma_g=1.1, gh_points=24
    )

    mixture = gsg_mixture_pdf(
        x,
        proportion,
        -1.0,
        1.85,
        0.8,
        1.5,
        1.7,
        1.1,
        gh_points=24,
    )

    np.testing.assert_allclose(
        mixture,
        proportion * component_1 + (1.0 - proportion) * component_2,
        rtol=1e-13,
        atol=0.0,
    )


def test_interval_seed_masks_are_inclusive_and_non_overlapping() -> None:
    x = np.arange(6.0)

    mode_1, mode_2 = build_interval_seed_masks(
        x,
        mode_1_intervals=((0.0, 1.0),),
        mode_2_intervals=((4.0, 5.0),),
    )

    np.testing.assert_array_equal(mode_1, [True, True, False, False, False, False])
    np.testing.assert_array_equal(mode_2, [False, False, False, False, True, True])


def test_overlapping_interval_seed_masks_are_rejected() -> None:
    with pytest.raises(ValueError, match="must not overlap"):
        build_interval_seed_masks(
            np.arange(5.0),
            mode_1_intervals=((0.0, 2.0),),
            mode_2_intervals=((2.0, 4.0),),
        )


def test_classifier_is_reproducible_and_respects_result_schemas() -> None:
    values = np.asarray([-4.0, -3.5, -3.0, -2.5, 2.5, 3.0, 3.5, 4.0])
    seed_1 = np.asarray([True, True, True, False, False, False, False, False])
    seed_2 = np.asarray([False, False, False, False, False, True, True, True])
    nodes, weights = _gauss_hermite_rule(16)

    first = classify_gsg_mix_values(
        values,
        seed_1,
        seed_2,
        max_reps=5,
        random_seed=91,
        gh_nodes=nodes,
        gh_weights=weights,
    )
    second = classify_gsg_mix_values(
        values,
        seed_1,
        seed_2,
        max_reps=5,
        random_seed=91,
        gh_nodes=nodes,
        gh_weights=weights,
    )

    assert first.termination_status in CLASSIFIER_TERMINATION_STATUSES
    assert first.parameters.shape == (
        first.n_reps,
        len(CLASSIFIER_PARAMETER_COLUMNS),
    )
    assert first.diagnostics.shape == (
        first.n_reps,
        len(CLASSIFIER_DIAGNOSTIC_COLUMNS),
    )
    assert set(np.unique(first.indicator)).issubset({0, 1})
    np.testing.assert_allclose(first.parameters, second.parameters, equal_nan=True)
    np.testing.assert_allclose(first.diagnostics, second.diagnostics, equal_nan=True)
    np.testing.assert_array_equal(first.indicator, second.indicator)
