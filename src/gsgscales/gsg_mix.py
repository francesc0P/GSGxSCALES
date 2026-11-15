"""Backend utilities for GSG-MIX workflows."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from functools import lru_cache
import math
import warnings
from typing import Any

import numpy as np
import pandas as pd
from scipy import ndimage
from scipy.special import hyp1f1
from scipy.spatial import ConvexHull, QhullError, distance_matrix

from .classification import (
    CLASSIFIER_DIAGNOSTIC_COLUMNS,
    CLASSIFIER_PARAMETER_COLUMNS,
    CLASSIFIER_TERMINATION_STATUSES,
    MAX_CLASSIFIER_REPS,
    TERMINATION_CONVERGED,
    TERMINATION_MAX_REPS,
    TERMINATION_MODE_COLLAPSE,
    ClassificationBackendResult,
    classify_gsg_mix_values as _classify_gsg_mix_values,
)
from .increments import (
    compute_point_1d_increment_moments as _compute_point_1d_increment_moments,
    compute_point_2d_increment_moments as _compute_point_2d_increment_moments,
    compute_regular_2d_increment_moments as _compute_regular_2d_increment_moments,
)
from .gsg import (
    PreparedSpatialField2D,
    _DEFAULT_GH_POINTS,
    _gauss_hermite_rule,
    _validate_gsg_alpha,
    _validate_gh_points,
    build_empirical_structure_functions,
    build_final_lag_summary as _build_final_lag_summary,
    compute_spatial_increment_moments,
    fit_method_b_by_lag,
    gsg_increment_pdf as _gsg_increment_pdf,
    gsg_marginal_pdf as _gsg_marginal_pdf,
    gsg_model_structure_function,
    regular_grid_lags,
    summarize_stable_lags,
)


GEOMETRY_METHODS = ("convex_hull", "maximum_inscribed_ball")
MIN_MODE_PROPORTION = 0.01


def _validate_mixture_proportion(
    p: float,
    *,
    strict: bool = False,
) -> float:
    value = float(p)
    if not np.isfinite(value):
        raise ValueError("p must be finite")
    valid = 0.0 < value < 1.0 if strict else 0.0 <= value <= 1.0
    if not valid:
        interval = "0 < p < 1" if strict else "0 <= p <= 1"
        raise ValueError(f"p must satisfy {interval}")
    return value


def _validate_positive_finite(value: float, *, label: str) -> float:
    result = float(value)
    if not np.isfinite(result) or result <= 0.0:
        raise ValueError(f"{label} must be positive and finite")
    return result


def _validate_indicator_variogram(
    indicator_variogram: float,
    *,
    p: float,
) -> float:
    gamma_i = float(indicator_variogram)
    p_value = _validate_mixture_proportion(p)
    upper_bound = min(p_value, 1.0 - p_value)
    if (
        not np.isfinite(gamma_i)
        or gamma_i < 0.0
        or gamma_i > upper_bound
    ):
        raise ValueError(
            "indicator_variogram must satisfy "
            "0 <= indicator_variogram <= min(p, 1 - p)"
        )
    return gamma_i


@dataclass(frozen=True)
class GSGMixConfig:

    max_reps: int = 100
    random_seed: int = 1234
    classifier_gh_points: int = _DEFAULT_GH_POINTS
    pdf_floor: float = 1e-300

    def __post_init__(self) -> None:
        if isinstance(self.max_reps, bool) or not isinstance(
            self.max_reps,
            (int, np.integer),
        ):
            raise ValueError("max_reps must be an integer")
        repetitions = int(self.max_reps)
        if not 1 <= repetitions <= MAX_CLASSIFIER_REPS:
            raise ValueError(
                f"max_reps must be an integer between 1 and {MAX_CLASSIFIER_REPS}"
            )
        if isinstance(self.random_seed, bool) or not isinstance(
            self.random_seed,
            (int, np.integer),
        ):
            raise ValueError("random_seed must be a non-negative integer")
        seed = int(self.random_seed)
        if seed < 0:
            raise ValueError("random_seed must be a non-negative integer")
        quadrature_points = _validate_gh_points(
            self.classifier_gh_points,
            label="classifier_gh_points",
        )
        floor = _validate_positive_finite(self.pdf_floor, label="pdf_floor")
        object.__setattr__(self, "max_reps", repetitions)
        object.__setattr__(self, "random_seed", seed)
        object.__setattr__(self, "classifier_gh_points", quadrature_points)
        object.__setattr__(self, "pdf_floor", floor)


@dataclass
class GSGMixResult:

    preliminary_parameters: np.ndarray
    parameters: pd.DataFrame
    diagnostics: pd.DataFrame
    probability: np.ndarray
    indicator: np.ndarray
    converged: bool
    n_reps: int
    termination_status: str


@dataclass(frozen=True)
class SpatialModeLagSelection:

    spatial_layout: str
    full_lags: tuple[float, ...]
    mode_1_lags: tuple[float, ...]
    mode_2_lags: tuple[float, ...]
    mode_1_summary: dict[str, Any]
    mode_2_summary: dict[str, Any]
    geometry_mask_1: np.ndarray | None = None
    geometry_mask_2: np.ndarray | None = None


def polygon_to_mask(
    vertices: Iterable[tuple[float, float]],
    shape: tuple[int, int],
    *,
    x_coordinates: np.ndarray | None = None,
    y_coordinates: np.ndarray | None = None,
) -> np.ndarray:
    try:
        shape_values = tuple(shape)
    except TypeError as exc:
        raise ValueError("shape must contain two positive integers") from exc
    if (
        len(shape_values) != 2
        or any(isinstance(size, bool) for size in shape_values)
        or any(not isinstance(size, (int, np.integer)) for size in shape_values)
        or any(int(size) <= 0 for size in shape_values)
    ):
        raise ValueError("shape must contain two positive integers")
    grid_shape = (int(shape_values[0]), int(shape_values[1]))
    if x_coordinates is None and y_coordinates is None:
        rows, columns = np.mgrid[: grid_shape[0], : grid_shape[1]]
        x_values = columns.ravel()
        y_values = rows.ravel()
    else:
        if x_coordinates is None or y_coordinates is None:
            raise ValueError(
                "x_coordinates and y_coordinates must be provided together"
            )
        x = np.asarray(x_coordinates, dtype=float).ravel()
        y = np.asarray(y_coordinates, dtype=float).ravel()
        if x.size != grid_shape[1] or y.size != grid_shape[0]:
            raise ValueError("coordinate-axis lengths must match the mask shape")
        xx, yy = np.meshgrid(x, y)
        x_values = xx.ravel()
        y_values = yy.ravel()
    return polygon_to_point_mask(vertices, x_values, y_values).reshape(grid_shape)


def polygon_to_point_mask(
    vertices: Iterable[tuple[float, float]],
    x: np.ndarray,
    y: np.ndarray,
) -> np.ndarray:
    from matplotlib.path import Path as MplPath

    x_values = np.asarray(x, dtype=np.float64).ravel()
    y_values = np.asarray(y, dtype=np.float64).ravel()
    if x_values.size != y_values.size:
        raise ValueError("x and y must have the same length")
    if not np.all(np.isfinite(x_values)) or not np.all(np.isfinite(y_values)):
        raise ValueError("point coordinates must be finite")
    vertices_array = np.asarray(list(vertices), dtype=np.float64)
    if (
        vertices_array.ndim != 2
        or vertices_array.shape[0] < 3
        or vertices_array.shape[1] != 2
    ):
        raise ValueError(
            "seed polygon must contain at least three finite (x, y) vertices"
        )
    if not np.all(np.isfinite(vertices_array)):
        raise ValueError("seed polygon vertices must be finite")
    points = np.column_stack((x_values, y_values))
    return MplPath(vertices_array).contains_points(points)


def polygon_to_spatial_mask(
    vertices: Iterable[tuple[float, float]],
    prepared: PreparedSpatialField2D,
) -> np.ndarray:
    if not isinstance(prepared, PreparedSpatialField2D):
        raise TypeError("prepared must be a PreparedSpatialField2D instance")
    if prepared.is_regular:
        if (
            prepared.grid_values is None
            or prepared.x_axis is None
            or prepared.y_axis is None
        ):
            raise ValueError("prepared regular field is missing regular-grid data")
        return polygon_to_mask(
            vertices,
            prepared.grid_values.shape,
            x_coordinates=prepared.x_axis,
            y_coordinates=prepared.y_axis,
        )
    return polygon_to_point_mask(vertices, prepared.point_x, prepared.point_y)


def build_interval_seed_mask(
    x: np.ndarray,
    intervals: Iterable[tuple[float, float]],
    *,
    label: str = "Seed",
) -> np.ndarray:
    coordinates = np.asarray(x, dtype=np.float64).ravel()
    if coordinates.size < 2 or not np.all(np.isfinite(coordinates)):
        raise ValueError("x must contain at least two finite coordinates")

    selected = np.zeros(coordinates.size, dtype=bool)
    interval_list = list(intervals)
    if not interval_list:
        raise ValueError(f"{label} intervals must not be empty")
    for interval in interval_list:
        if len(interval) != 2:
            raise ValueError(
                f"each {label} interval must contain exactly two bounds"
            )
        lower, upper = (float(interval[0]), float(interval[1]))
        if not np.isfinite(lower) or not np.isfinite(upper) or lower > upper:
            raise ValueError(
                f"{label} interval bounds must be finite and ordered"
            )
        selected |= (coordinates >= lower) & (coordinates <= upper)
    if not np.any(selected):
        raise ValueError(f"{label} intervals select no observations")
    return selected


def build_interval_seed_masks(
    x: np.ndarray,
    mode_1_intervals: Iterable[tuple[float, float]],
    mode_2_intervals: Iterable[tuple[float, float]],
) -> tuple[np.ndarray, np.ndarray]:
    mask_1 = build_interval_seed_mask(
        x,
        mode_1_intervals,
        label="Mode 1",
    )
    mask_2 = build_interval_seed_mask(
        x,
        mode_2_intervals,
        label="Mode 2",
    )
    if np.any(mask_1 & mask_2):
        raise ValueError("Mode 1 and Mode 2 seed intervals must not overlap")
    return mask_1, mask_2


def gsg_mixture_pdf(
    x: np.ndarray,
    p: float,
    mu1: float,
    alpha1: float,
    sigma_g1: float,
    mu2: float,
    alpha2: float,
    sigma_g2: float,
    *,
    gh_points: int = _DEFAULT_GH_POINTS,
    floor: float = 1e-300,
) -> np.ndarray:
    values = np.asarray(x, dtype=np.float64)
    p_value = _validate_mixture_proportion(p)
    means = np.asarray([mu1, mu2], dtype=np.float64)
    if not np.all(np.isfinite(means)):
        raise ValueError("mu1 and mu2 must be finite")
    pdf_1 = _gsg_marginal_pdf(
        values - float(mu1),
        alpha1,
        sigma_g1,
        gh_points=gh_points,
        floor=floor,
    )
    pdf_2 = _gsg_marginal_pdf(
        values - float(mu2),
        alpha2,
        sigma_g2,
        gh_points=gh_points,
        floor=floor,
    )
    return p_value * pdf_1 + (1.0 - p_value) * pdf_2


def _gsg_cross_increment_pdf(
    x: np.ndarray,
    alpha1: float,
    sigma_g1: float,
    alpha2: float,
    sigma_g2: float,
    mean_shift: float,
    *,
    gh_points: int,
    floor: float,
) -> np.ndarray:
    values = np.asarray(x, dtype=np.float64)
    if not np.all(np.isfinite(values)):
        raise ValueError("x must contain only finite values")
    beta1 = 2.0 - _validate_gsg_alpha(alpha1, label="alpha1")
    beta2 = 2.0 - _validate_gsg_alpha(alpha2, label="alpha2")
    sigma_1 = _validate_positive_finite(sigma_g1, label="sigma_g1")
    sigma_2 = _validate_positive_finite(sigma_g2, label="sigma_g2")
    shift = float(mean_shift)
    if not np.isfinite(shift):
        raise ValueError("mean_shift must be finite")
    nodes, normalized_weights = _gauss_hermite_rule(gh_points)
    scale_1 = np.exp(math.sqrt(2.0) * beta1 * nodes)
    scale_2 = np.exp(math.sqrt(2.0) * beta2 * nodes)
    sigma = np.sqrt(
        sigma_1**2 * scale_1[:, None] ** 2
        + sigma_2**2 * scale_2[None, :] ** 2
    )
    mixture_weights = normalized_weights[:, None] * normalized_weights[None, :]
    output = np.empty_like(values)
    for index, value in np.ndenumerate(values):
        shifted = float(value) - shift
        density = (
            np.exp(-0.5 * (shifted / sigma) ** 2)
            / (math.sqrt(2.0 * math.pi) * sigma)
        )
        result = float(np.sum(mixture_weights * density))
        output[index] = result if np.isfinite(result) and result > floor else floor
    return output


def gsg_mixture_increment_pdf(
    x: np.ndarray,
    p: float,
    mu1: float,
    alpha1: float,
    sigma_g1: float,
    rho_g1: float,
    mu2: float,
    alpha2: float,
    sigma_g2: float,
    rho_g2: float,
    indicator_variogram: float,
    *,
    gh_points: int = _DEFAULT_GH_POINTS,
    floor: float = 1e-300,
) -> np.ndarray:
    """Return the full-mixture increment PDF from two within-mode and two
    cross-mode densities.
    """
    p_value = _validate_mixture_proportion(p)
    gamma_i = _validate_indicator_variogram(
        indicator_variogram,
        p=p_value,
    )
    floor_value = _validate_positive_finite(floor, label="floor")
    within_1 = _gsg_increment_pdf(
        x,
        alpha1,
        sigma_g1,
        rho_g1,
        gh_points=gh_points,
        floor=floor_value,
    )
    within_2 = _gsg_increment_pdf(
        x,
        alpha2,
        sigma_g2,
        rho_g2,
        gh_points=gh_points,
        floor=floor_value,
    )
    one_to_two = _gsg_cross_increment_pdf(
        x, alpha1, sigma_g1, alpha2, sigma_g2, float(mu2) - float(mu1),
        gh_points=gh_points, floor=floor_value,
    )
    two_to_one = _gsg_cross_increment_pdf(
        x, alpha2, sigma_g2, alpha1, sigma_g1, float(mu1) - float(mu2),
        gh_points=gh_points, floor=floor_value,
    )
    weight_11 = p_value - gamma_i
    weight_22 = 1.0 - p_value - gamma_i
    weight_cross = gamma_i
    output = weight_11 * within_1 + weight_22 * within_2 + weight_cross * (
        one_to_two + two_to_one
    )
    return np.maximum(output, floor_value)


def _geometry_mask(mask: np.ndarray) -> tuple[np.ndarray, dict[str, int]]:
    binary = np.asarray(mask, dtype=bool)
    labels, n_components = ndimage.label(binary)
    full_size = int(binary.sum())
    if n_components:
        component_sizes = np.bincount(labels.ravel())[1:]
        largest_label = int(np.argmax(component_sizes)) + 1
        largest_size = int(component_sizes[largest_label - 1])
        geometry_mask = labels == largest_label
    else:
        largest_size = 0
        geometry_mask = np.zeros_like(binary)
    diagnostics = {
        "n_components": int(n_components),
        "largest_component_pixels": largest_size,
        "full_mask_pixels": full_size,
        "geometry_mask_pixels": int(geometry_mask.sum()),
        "removed_pixels": full_size - largest_size,
    }
    return geometry_mask, diagnostics


def geometry_summary(
    mask: np.ndarray,
    method: str,
    *,
    x_coordinates: np.ndarray | None = None,
    y_coordinates: np.ndarray | None = None,
    spacing_x: float,
    spacing_y: float,
) -> dict[str, Any]:
    if method not in GEOMETRY_METHODS:
        raise ValueError(f"geometry method must be one of {GEOMETRY_METHODS}")
    binary = np.asarray(mask, dtype=bool)
    if binary.ndim != 2 or min(binary.shape) < 2:
        raise ValueError("geometry mask must be a 2-D array of at least 2 x 2")
    dx = float(spacing_x)
    dy = float(spacing_y)
    if not np.isfinite(dx) or dx <= 0.0:
        raise ValueError("spacing_x must be positive and finite")
    if not np.isfinite(dy) or dy <= 0.0:
        raise ValueError("spacing_y must be positive and finite")
    x = (
        np.arange(binary.shape[1], dtype=float) * dx
        if x_coordinates is None
        else np.asarray(x_coordinates, dtype=float).ravel()
    )
    y = (
        np.arange(binary.shape[0], dtype=float) * dy
        if y_coordinates is None
        else np.asarray(y_coordinates, dtype=float).ravel()
    )
    if x.size != binary.shape[1] or y.size != binary.shape[0]:
        raise ValueError("coordinate-axis lengths must match the geometry mask")
    if not np.all(np.isfinite(x)) or not np.all(np.isfinite(y)):
        raise ValueError("geometry coordinates must be finite")
    if np.any(np.diff(x) <= 0.0) or np.any(np.diff(y) <= 0.0):
        raise ValueError("geometry coordinates must be strictly increasing")
    rows, cols = np.nonzero(binary)
    points_rc = np.column_stack((rows, cols)).astype(float)
    points_xy = np.column_stack((x[cols], y[rows])).astype(float)
    if points_xy.size == 0:
        return {
            "method": method, "length": 0.0, "area": 0.0,
            "center_rc": None, "center_xy": None,
            "line_rc": None, "line_xy": None, "hull_xy": None,
            "ball_center_rc": None, "ball_center_xy": None, "ball_radius": None,
        }
    center_rc = points_rc.mean(axis=0)
    center_xy = points_xy.mean(axis=0)
    result = {
        "method": method, "length": 0.0,
        "area": float(len(points_xy) * dx * dy),
        "center_rc": tuple(center_rc), "center_xy": tuple(center_xy),
        "line_rc": None, "line_xy": None, "hull_xy": None,
        "ball_center_rc": None, "ball_center_xy": None, "ball_radius": None,
    }
    if method == "maximum_inscribed_ball":
        # Padding makes the observed domain exterior an explicit obstacle.
        padded = np.pad(binary, 1, constant_values=False)
        distances = ndimage.distance_transform_edt(
            padded, sampling=(dy, dx),
        )[1:-1, 1:-1]
        row, col = np.unravel_index(int(np.argmax(distances)), distances.shape)
        radius = float(distances[row, col])
        result.update({
            "length": 2.0 * radius,
            "center_rc": (float(row), float(col)),
            "center_xy": (float(x[col]), float(y[row])),
            "ball_center_rc": (float(row), float(col)),
            "ball_center_xy": (float(x[col]), float(y[row])),
            "ball_radius": radius,
        })
        return result
    if len(points_xy) < 2:
        return result
    try:
        hull_indices = (
            ConvexHull(points_xy).vertices
            if len(points_xy) >= 3
            else np.arange(len(points_xy))
        )
    except QhullError:
        hull_indices = np.arange(len(points_xy))
    hull_xy = points_xy[hull_indices]
    hull_rc = points_rc[hull_indices]
    distances = distance_matrix(hull_xy, hull_xy)
    i, j = np.unravel_index(int(np.argmax(distances)), distances.shape)
    result.update({
        "length": float(distances[i, j]),
        "center_rc": tuple(0.5 * (hull_rc[i] + hull_rc[j])),
        "center_xy": tuple(0.5 * (hull_xy[i] + hull_xy[j])),
        "line_rc": (tuple(hull_rc[i]), tuple(hull_rc[j])),
        "line_xy": (tuple(hull_xy[i]), tuple(hull_xy[j])),
        "hull_xy": hull_xy,
    })
    return result


def select_mode_lags(
    mask_1: np.ndarray,
    mask_2: np.ndarray,
    lags: Iterable[float],
    *,
    x_coordinates: np.ndarray,
    y_coordinates: np.ndarray,
    spacing_x: float,
    spacing_y: float,
    limit_mode: str,
    geometry_method: str = "convex_hull",
    geometry_fraction: float = 0.5,
    manual_max_lag_1: float | None = None,
    manual_max_lag_2: float | None = None,
) -> tuple[
    list[float],
    list[float],
    dict[str, Any],
    dict[str, Any],
    np.ndarray,
    np.ndarray,
]:
    first_mask = np.asarray(mask_1, dtype=bool)
    second_mask = np.asarray(mask_2, dtype=bool)
    if first_mask.ndim != 2 or second_mask.ndim != 2:
        raise ValueError("Mode 1 and Mode 2 masks must be 2-D arrays")
    if first_mask.shape != second_mask.shape:
        raise ValueError("Mode 1 and Mode 2 masks must have the same shape")
    lag_values = [float(value) for value in lags]
    if not lag_values or any(
        not np.isfinite(value) or value <= 0.0 for value in lag_values
    ):
        raise ValueError("lags must contain positive finite values")
    if any(right <= left for left, right in zip(lag_values, lag_values[1:])):
        raise ValueError("lags must be strictly increasing")
    x = np.asarray(x_coordinates, dtype=float).ravel()
    y = np.asarray(y_coordinates, dtype=float).ravel()
    if x.size != first_mask.shape[1] or y.size != first_mask.shape[0]:
        raise ValueError("coordinate-axis lengths must match the mode-mask shape")
    fraction = float(geometry_fraction)
    if not np.isfinite(fraction) or not 0.0 < fraction <= 1.0:
        raise ValueError("geometry_fraction must satisfy 0 < value <= 1")
    clean_1, cluster_1 = _geometry_mask(first_mask)
    clean_2, cluster_2 = _geometry_mask(second_mask)
    summary_1 = geometry_summary(
        clean_1,
        geometry_method,
        x_coordinates=x,
        y_coordinates=y,
        spacing_x=spacing_x,
        spacing_y=spacing_y,
    )
    summary_2 = geometry_summary(
        clean_2,
        geometry_method,
        x_coordinates=x,
        y_coordinates=y,
        spacing_x=spacing_x,
        spacing_y=spacing_y,
    )
    summary_1.update(cluster_1)
    summary_2.update(cluster_2)
    if limit_mode == "geometry":
        requested_1 = fraction * float(summary_1["length"])
        requested_2 = fraction * float(summary_2["length"])
    elif limit_mode == "manual":
        if manual_max_lag_1 is None or manual_max_lag_2 is None:
            raise ValueError(
                "manual lag mode requires MANUAL_MAX_LAG_1 and "
                "MANUAL_MAX_LAG_2"
            )
        requested_1, requested_2 = float(manual_max_lag_1), float(manual_max_lag_2)
    else:
        raise ValueError("limit_mode must be 'geometry' or 'manual'")

    def capped_lags(
        requested: float, label: str, *, clamp_to_full_range: bool,
    ) -> tuple[list[float], bool]:
        if not np.isfinite(requested) or requested <= 0.0:
            raise ValueError(f"{label} maximum lag must be positive and finite")
        tolerance = 1e-10 * max(1.0, abs(requested), lag_values[-1])
        limited_by_n_lags = requested > lag_values[-1] + tolerance
        if limited_by_n_lags:
            if not clamp_to_full_range:
                raise ValueError(
                    f"{label} maximum lag {requested:.4g} exceeds the configured "
                    f"maximum nominal lag {lag_values[-1]:.4g}"
                )
            warnings.warn(
                f"{label} geometry-based maximum lag {requested:.4g} exceeds the "
                f"configured maximum nominal lag {lag_values[-1]:.4g}. Using "
                f"{lag_values[-1]:.4g}; increase N_LAGS to cover the complete "
                "geometry-derived range.",
                UserWarning,
                stacklevel=2,
            )
        effective_limit = min(requested, lag_values[-1])
        selected = [
            value
            for value in lag_values
            if value <= effective_limit + tolerance
        ]
        if not selected:
            raise ValueError(
                f"{label} maximum lag {requested:.4g} is below the first nominal "
                f"lag {lag_values[0]:.4g}"
            )
        return selected, limited_by_n_lags

    clamp_geometry = limit_mode == "geometry"
    selected_1, limited_1 = capped_lags(
        requested_1, "Mode 1", clamp_to_full_range=clamp_geometry,
    )
    selected_2, limited_2 = capped_lags(
        requested_2, "Mode 2", clamp_to_full_range=clamp_geometry,
    )
    summary_1["requested_max_lag"] = requested_1
    summary_2["requested_max_lag"] = requested_2
    summary_1["max_lag"] = selected_1[-1]
    summary_2["max_lag"] = selected_2[-1]
    summary_1["limited_by_n_lags"] = limited_1
    summary_2["limited_by_n_lags"] = limited_2
    return selected_1, selected_2, summary_1, summary_2, clean_1, clean_2


def _select_capped_nominal_lags(
    *,
    n_lags: int,
    lag_step: float,
    mode_1_max_lag: float | None,
    mode_2_max_lag: float | None,
    spatial_layout: str,
) -> tuple[
    tuple[float, ...],
    tuple[float, ...],
    tuple[float, ...],
    dict[str, Any],
    dict[str, Any],
]:
    """Return the full nominal lag sequence, each mode sequence limited by
    its optional maximum, and selection summaries.
    """
    if isinstance(n_lags, bool) or not isinstance(n_lags, (int, np.integer)):
        raise ValueError("n_lags must be a positive integer")
    lag_count = int(n_lags)
    step = float(lag_step)
    if lag_count < 1:
        raise ValueError("n_lags must be a positive integer")
    if not np.isfinite(step) or step <= 0.0:
        raise ValueError("lag_step must be positive and finite")
    nominal_lags = tuple(
        float(index * step) for index in range(1, lag_count + 1)
    )

    def resolve(
        requested_maximum: float | None,
        label: str,
    ) -> tuple[tuple[float, ...], dict[str, Any]]:
        if requested_maximum is None:
            selected = nominal_lags
            method = "full_range"
            requested = None
        else:
            if isinstance(requested_maximum, (bool, np.bool_)):
                raise ValueError(f"{label} maximum lag must be numeric or None")
            try:
                requested = float(requested_maximum)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"{label} maximum lag must be numeric or None"
                ) from exc
            if not np.isfinite(requested) or requested <= 0.0:
                raise ValueError(f"{label} maximum lag must be positive and finite")
            tolerance = 1e-10 * max(1.0, abs(step), abs(requested))
            if requested > nominal_lags[-1] + tolerance:
                raise ValueError(
                    f"{label} maximum lag {requested:.4g} exceeds the configured "
                    f"maximum nominal lag {nominal_lags[-1]:.4g}"
                )
            selected = tuple(
                lag for lag in nominal_lags if lag <= requested + tolerance
            )
            if not selected:
                raise ValueError(
                    f"{label} maximum lag {requested:.4g} is below the first nominal "
                    f"lag {nominal_lags[0]:.4g}"
                )
            method = "manual_cap"
        return selected, {
            "spatial_layout": spatial_layout,
            "lag_selection_method": method,
            "requested_max_lag": requested,
            "max_lag": selected[-1],
            "n_lags": len(selected),
            "limited_by_n_lags": False,
        }

    lags_1, summary_1 = resolve(mode_1_max_lag, "Mode 1")
    lags_2, summary_2 = resolve(mode_2_max_lag, "Mode 2")
    return nominal_lags, lags_1, lags_2, summary_1, summary_2


def select_mode_lags_1d(
    *,
    n_lags: int,
    lag_step: float,
    mode_1_max_lag: float | None = None,
    mode_2_max_lag: float | None = None,
) -> SpatialModeLagSelection:
    full_lags, lags_1, lags_2, summary_1, summary_2 = (
        _select_capped_nominal_lags(
            n_lags=n_lags,
            lag_step=lag_step,
            mode_1_max_lag=mode_1_max_lag,
            mode_2_max_lag=mode_2_max_lag,
            spatial_layout="coordinate_1d",
        )
    )
    return SpatialModeLagSelection(
        spatial_layout="coordinate_1d",
        full_lags=full_lags,
        mode_1_lags=lags_1,
        mode_2_lags=lags_2,
        mode_1_summary=summary_1,
        mode_2_summary=summary_2,
    )


def select_spatial_mode_lags(
    prepared: PreparedSpatialField2D,
    mask_1: np.ndarray,
    mask_2: np.ndarray,
    *,
    n_lags: int,
    lag_step: float,
    regular_limit_mode: str = "geometry",
    geometry_method: str = "convex_hull",
    geometry_fraction: float = 0.5,
    regular_manual_max_lag_1: float | None = None,
    regular_manual_max_lag_2: float | None = None,
    irregular_max_lag_1: float | None = None,
    irregular_max_lag_2: float | None = None,
) -> SpatialModeLagSelection:
    if not isinstance(prepared, PreparedSpatialField2D):
        raise TypeError("prepared must be a PreparedSpatialField2D instance")
    first_mask = np.asarray(mask_1, dtype=bool).ravel()
    second_mask = np.asarray(mask_2, dtype=bool).ravel()
    if first_mask.size != prepared.point_values.size:
        raise ValueError("mask_1 must contain one entry per prepared observation")
    if second_mask.size != prepared.point_values.size:
        raise ValueError("mask_2 must contain one entry per prepared observation")
    if not np.any(first_mask) or not np.any(second_mask) or np.any(
        first_mask & second_mask
    ):
        raise ValueError("mode masks must be non-empty and non-overlapping")

    if prepared.is_regular:
        if (
            prepared.grid_values is None
            or prepared.x_axis is None
            or prepared.y_axis is None
        ):
            raise ValueError("prepared regular field is missing regular-grid data")
        grid_shape = prepared.grid_values.shape
        full_lags = regular_grid_lags(
            n_lags,
            lag_step,
            field_shape=grid_shape,
            spacing_x=float(prepared.summary["spacing_x"]),
            spacing_y=float(prepared.summary["spacing_y"]),
        )
        (
            mode_1_lags,
            mode_2_lags,
            summary_1,
            summary_2,
            geometry_mask_1,
            geometry_mask_2,
        ) = select_mode_lags(
            first_mask.reshape(grid_shape),
            second_mask.reshape(grid_shape),
            full_lags,
            x_coordinates=prepared.x_axis,
            y_coordinates=prepared.y_axis,
            spacing_x=float(prepared.summary["spacing_x"]),
            spacing_y=float(prepared.summary["spacing_y"]),
            limit_mode=regular_limit_mode,
            geometry_method=geometry_method,
            geometry_fraction=geometry_fraction,
            manual_max_lag_1=regular_manual_max_lag_1,
            manual_max_lag_2=regular_manual_max_lag_2,
        )
        for summary in (summary_1, summary_2):
            summary["spatial_layout"] = "regular"
            summary["lag_selection_method"] = str(regular_limit_mode)
        return SpatialModeLagSelection(
            spatial_layout="regular",
            full_lags=tuple(full_lags),
            mode_1_lags=tuple(mode_1_lags),
            mode_2_lags=tuple(mode_2_lags),
            mode_1_summary=summary_1,
            mode_2_summary=summary_2,
            geometry_mask_1=geometry_mask_1,
            geometry_mask_2=geometry_mask_2,
        )

    full_lags, mode_1_lags, mode_2_lags, summary_1, summary_2 = (
        _select_capped_nominal_lags(
            n_lags=n_lags,
            lag_step=lag_step,
            mode_1_max_lag=irregular_max_lag_1,
            mode_2_max_lag=irregular_max_lag_2,
            spatial_layout="irregular",
        )
    )
    return SpatialModeLagSelection(
        spatial_layout="irregular",
        full_lags=full_lags,
        mode_1_lags=mode_1_lags,
        mode_2_lags=mode_2_lags,
        mode_1_summary=summary_1,
        mode_2_summary=summary_2,
    )


def _assemble_gsg_mix_result(
    values: np.ndarray,
    computed: ClassificationBackendResult,
    config: GSGMixConfig,
    *,
    field_shape: tuple[int, int] | None,
    location_shift: float,
) -> GSGMixResult:
    if not isinstance(computed, ClassificationBackendResult):
        raise TypeError("computed must be a ClassificationBackendResult")
    flattened = np.asarray(values, dtype=np.float64).ravel()
    shift = float(location_shift)
    if not np.isfinite(shift):
        raise RuntimeError("classifier location shift must be finite")
    termination_status = str(computed.termination_status)
    if termination_status not in CLASSIFIER_TERMINATION_STATUSES:
        raise RuntimeError(
            "classifier backend returned unknown termination status "
            f"{termination_status!r}"
        )
    if isinstance(computed.n_reps, bool) or not isinstance(
        computed.n_reps,
        (int, np.integer),
    ):
        raise RuntimeError("classifier n_reps must be a positive integer")
    n_reps = int(computed.n_reps)
    if n_reps < 1:
        raise RuntimeError("classifier n_reps must be a positive integer")
    if not isinstance(computed.converged, (bool, np.bool_)):
        raise RuntimeError("classifier converged flag must be Boolean")
    converged = bool(computed.converged)
    if converged != (termination_status == TERMINATION_CONVERGED):
        raise RuntimeError(
            "classifier convergence flag and termination status disagree"
        )

    preliminary_parameters = np.asarray(
        computed.preliminary_parameters, dtype=np.float64,
    )
    expected_parameter_shape = (len(CLASSIFIER_PARAMETER_COLUMNS),)
    if preliminary_parameters.shape != expected_parameter_shape:
        raise RuntimeError("preliminary parameter vector has an unexpected shape")
    preliminary_parameters = preliminary_parameters.copy()

    sequential_parameters = np.asarray(computed.parameters, dtype=np.float64)
    if sequential_parameters.shape != (n_reps, len(CLASSIFIER_PARAMETER_COLUMNS)):
        raise RuntimeError("parameter history does not match n_reps")
    parameter_values = np.vstack((preliminary_parameters, sequential_parameters))
    parameter_values[:, 1:3] += shift
    preliminary_parameters = parameter_values[0].copy()
    parameters = pd.DataFrame(
        parameter_values,
        columns=CLASSIFIER_PARAMETER_COLUMNS,
    )
    parameters.insert(0, "rep", np.arange(len(parameters)))

    preliminary_diagnostics = np.asarray(
        computed.preliminary_diagnostics, dtype=np.float64,
    )
    expected_diagnostic_shape = (len(CLASSIFIER_DIAGNOSTIC_COLUMNS),)
    if preliminary_diagnostics.shape != expected_diagnostic_shape:
        raise RuntimeError("preliminary diagnostics have an unexpected shape")
    sequential_diagnostics = np.asarray(
        computed.diagnostics, dtype=np.float64,
    )
    if sequential_diagnostics.shape != (
        n_reps,
        len(CLASSIFIER_DIAGNOSTIC_COLUMNS),
    ):
        raise RuntimeError("diagnostic history does not match n_reps")
    diagnostic_values = np.vstack(
        (preliminary_diagnostics, sequential_diagnostics)
    )
    diagnostic_values[:, 4:6] += shift
    diagnostics = pd.DataFrame(
        diagnostic_values,
        columns=CLASSIFIER_DIAGNOSTIC_COLUMNS,
    )
    diagnostics[["rep", "n1", "n2"]] = diagnostics[
        ["rep", "n1", "n2"]
    ].astype(int)
    diagnostics[["fallback1", "fallback2"]] = diagnostics[
        ["fallback1", "fallback2"]
    ].astype(bool)
    diagnostics["n_changed"] = pd.array(diagnostics["n_changed"], dtype="Int64")
    diagnostics["status"] = "running"
    diagnostics.loc[diagnostics.index[0], "status"] = "preliminary"
    diagnostics.loc[diagnostics.index[-1], "status"] = termination_status

    indicator_values = np.asarray(computed.indicator, dtype=np.uint8)
    if indicator_values.shape != flattened.shape:
        raise RuntimeError("final indicator shape does not match classified values")
    indicator = indicator_values.astype(bool)
    if field_shape is not None:
        indicator = indicator.reshape(field_shape)
    final = parameters.iloc[-1]
    if termination_status == TERMINATION_MODE_COLLAPSE:
        probability = np.full(flattened.shape, np.nan, dtype=np.float64)
    else:
        pdf_1 = _gsg_marginal_pdf(
            flattened - final.mu1, final.alpha1, final.sigmaG1,
            gh_points=config.classifier_gh_points, floor=config.pdf_floor,
        )
        pdf_2 = _gsg_marginal_pdf(
            flattened - final.mu2, final.alpha2, final.sigmaG2,
            gh_points=config.classifier_gh_points, floor=config.pdf_floor,
        )
        denominator = final.p * pdf_1 + (1.0 - final.p) * pdf_2
        probability = np.divide(
            final.p * pdf_1,
            denominator,
            out=np.zeros_like(pdf_1),
            where=denominator > 0.0,
        )
    if (
        termination_status != TERMINATION_MODE_COLLAPSE
        and min(float(final.p), 1.0 - float(final.p)) < MIN_MODE_PROPORTION
    ):
        warnings.warn(
            f"Minority mode proportion is below {MIN_MODE_PROPORTION}. "
            "Inspect the classifier diagnostics and "
            "carefully verify how many observations "
            "belong to that mode, because its "
            "mode-specific increment statistics may be "
            "unreliable. If the data do not support "
            "two distinct modes, consider using the "
            "unimodal GSG workflow. Otherwise, consider"
            " rerunning the classifier with a different seed "
            "or a different mode mask to see if the "
            "minority mode is robust.",
            RuntimeWarning,
            stacklevel=2,
        )
    if (
        termination_status != TERMINATION_MODE_COLLAPSE
        and (
            bool(diagnostics.iloc[-1]["fallback1"])
            or bool(diagnostics.iloc[-1]["fallback2"])
        )
    ):
        warnings.warn(
            "Final MOM_A parameters use the alpha = 1.99 fallback for at "
            "least one mode.",
            RuntimeWarning,
            stacklevel=2,
        )
    if termination_status == TERMINATION_MAX_REPS:
        warnings.warn(
            "GSG-MIX classification reached max_reps before label convergence; "
            "inspect the classifier diagnostics.",
            RuntimeWarning,
            stacklevel=2,
        )
    elif termination_status == TERMINATION_MODE_COLLAPSE:
        warnings.warn(
            "GSG-MIX classification stopped because one mode collapsed; the "
            "diagnostics remain available but downstream analysis is disabled.",
            RuntimeWarning,
            stacklevel=2,
        )
    probability_output = (
        probability
        if field_shape is None
        else probability.reshape(field_shape)
    )
    return GSGMixResult(
        preliminary_parameters=preliminary_parameters,
        parameters=parameters,
        diagnostics=diagnostics,
        probability=probability_output,
        indicator=indicator,
        converged=converged,
        n_reps=n_reps,
        termination_status=termination_status,
    )


def _classifier_arguments(config: GSGMixConfig, verbose: bool) -> dict[str, Any]:
    nodes, weights = _gauss_hermite_rule(int(config.classifier_gh_points))
    if not np.all(np.isfinite(nodes)) or not np.all(np.isfinite(weights)):
        raise RuntimeError("classifier Gauss-Hermite nodes and weights must be finite")
    return {
        "max_reps": int(config.max_reps),
        "random_seed": int(config.random_seed),
        "gh_nodes": nodes,
        "gh_weights": weights,
        "pdf_floor": float(config.pdf_floor),
        "verbose": bool(verbose),
    }


def _shift_classifier_values(values: np.ndarray) -> tuple[np.ndarray, float]:
    location_shift = float(np.mean(values))
    return values - location_shift, location_shift


def _run_gsg_mix_value_classifier(
    values: np.ndarray,
    mask_1_seed: np.ndarray,
    *,
    mask_2_seed: np.ndarray,
    config: GSGMixConfig,
    verbose: bool,
    field_shape: tuple[int, int] | None,
) -> GSGMixResult:
    if not isinstance(config, GSGMixConfig):
        raise TypeError("config must be a GSGMixConfig instance")
    observations = np.asarray(values, dtype=np.float64).ravel()
    mask_1 = np.asarray(mask_1_seed, dtype=bool).ravel()
    mask_2 = np.asarray(mask_2_seed, dtype=bool).ravel()
    if observations.size < 4 or not np.all(np.isfinite(observations)):
        raise ValueError("values must contain at least four finite observations")
    if mask_1.size != observations.size or mask_2.size != observations.size:
        raise ValueError("both seed masks must contain one entry per observation")
    if np.any(mask_1 & mask_2):
        raise ValueError("Mode 1 and Mode 2 seed masks must not overlap")
    if int(mask_1.sum()) < 2 or int(mask_2.sum()) < 2:
        raise ValueError("each seed mode must contain at least two observations")
    if field_shape is not None and math.prod(field_shape) != observations.size:
        raise RuntimeError("classifier output shape does not match the observations")
    arguments = _classifier_arguments(config, verbose)
    working_values, location_shift = _shift_classifier_values(observations)
    if not np.isfinite(location_shift) or not np.all(np.isfinite(working_values)):
        raise ValueError("values could not be mean-centred to finite values")
    computed = _classify_gsg_mix_values(
        working_values,
        mask_1,
        mask_2,
        **arguments,
    )
    return _assemble_gsg_mix_result(
        observations,
        computed,
        config,
        field_shape=field_shape,
        location_shift=location_shift,
    )


def run_gsg_mix_spatial_classifier(
    prepared: PreparedSpatialField2D,
    mask_1_seed: np.ndarray,
    *,
    mask_2_seed: np.ndarray,
    config: GSGMixConfig = GSGMixConfig(),
    verbose: bool = False,
) -> GSGMixResult:
    if not isinstance(prepared, PreparedSpatialField2D):
        raise TypeError("prepared must be a PreparedSpatialField2D instance")
    if prepared.is_regular:
        if prepared.grid_values is None:
            raise ValueError("prepared regular field is missing regular-grid data")
        return _run_gsg_mix_value_classifier(
            prepared.grid_values,
            mask_1_seed,
            mask_2_seed=mask_2_seed,
            config=config,
            verbose=verbose,
            field_shape=prepared.grid_values.shape,
        )

    return _run_gsg_mix_value_classifier(
        prepared.point_values,
        mask_1_seed,
        mask_2_seed=mask_2_seed,
        config=config,
        verbose=verbose,
        field_shape=None,
    )


def run_gsg_mix_series_classifier(
    values: np.ndarray,
    mask_1_seed: np.ndarray,
    *,
    mask_2_seed: np.ndarray,
    config: GSGMixConfig = GSGMixConfig(),
    verbose: bool = False,
) -> GSGMixResult:
    observations = np.asarray(values, dtype=np.float64)
    if observations.ndim != 1:
        raise ValueError("values must be a one-dimensional series")
    return _run_gsg_mix_value_classifier(
        observations,
        mask_1_seed,
        mask_2_seed=mask_2_seed,
        config=config,
        verbose=verbose,
        field_shape=None,
    )


def fit_gsg_mix_mode_method_b(
    moments: pd.DataFrame,
    mode_values: np.ndarray,
    *,
    mom_a_alpha: float,
    mom_a_sigma_g: float,
    component: str,
    **fit_options: Any,
) -> pd.DataFrame:
    label = str(component).strip()
    if not label:
        raise ValueError("component must be a non-empty label")
    alpha_value = _validate_gsg_alpha(
        mom_a_alpha,
        label=f"{label} MOM_A alpha",
    )
    sigma_value = _validate_positive_finite(
        mom_a_sigma_g,
        label=f"{label} MOM_A sigma_g",
    )

    values = np.asarray(mode_values, dtype=np.float64).ravel()
    if values.size < 2:
        raise ValueError(
            f"{label} values must contain at least two observations"
        )
    if not np.all(np.isfinite(values)):
        raise ValueError(f"{label} values must contain only finite observations")
    fluctuations = values - float(np.mean(values))
    output = fit_method_b_by_lag(
        moments,
        fluctuations,
        initial_alpha_sigma=(alpha_value, sigma_value),
        **fit_options,
    )
    output.insert(0, "component", label)
    return output


def summarize_gsg_mix_mode_method_b(
    method_b: pd.DataFrame,
    stable_lag_min: float,
    stable_lag_max: float,
    *,
    component: str | None = None,
) -> pd.DataFrame:
    required = {
        "lag", "alpha", "sigmaG", "rhoG", "fit_success", "fit_resnorm",
    }
    missing = required.difference(method_b.columns)
    if missing:
        raise ValueError(f"MOM_B table is missing columns: {sorted(missing)}")
    summary = summarize_stable_lags(
        method_b,
        stable_lag_min,
        stable_lag_max,
    )
    if int(summary.iloc[0]["n_lags"]) < 2:
        raise ValueError(
            "the stable range must contain at least two successful MOM_B fits"
        )

    if component is None:
        if "component" not in method_b.columns:
            raise ValueError(
                "component must be supplied when the MOM_B table has no "
                "component column"
            )
        labels = method_b["component"].dropna().astype(str).unique()
        if labels.size != 1:
            raise ValueError("the MOM_B table must contain exactly one component")
        label = str(labels[0])
    else:
        label = str(component).strip()
        if not label:
            raise ValueError("component must be a non-empty label")

    summary.insert(0, "component", label)
    if "lag_mean" in method_b.columns:
        lag_min = float(summary.iloc[0]["lag_min"])
        lag_max = float(summary.iloc[0]["lag_max"])
        successful = method_b[
            method_b["fit_success"].astype(bool)
            & method_b["lag"].between(lag_min, lag_max, inclusive="both")
            & np.isfinite(method_b["lag_mean"])
            & np.isfinite(method_b["alpha"])
            & np.isfinite(method_b["sigmaG"])
            & np.isfinite(method_b["rhoG"])
            & np.isfinite(method_b["fit_resnorm"])
        ]
        summary["lag_mean_min"] = float(successful["lag_mean"].min())
        summary["lag_mean_max"] = float(successful["lag_mean"].max())
    return summary


def _single_parameter_row(
    values: pd.DataFrame | pd.Series | dict[str, Any],
    *,
    label: str,
) -> pd.Series:
    if isinstance(values, pd.DataFrame):
        if values.shape[0] != 1:
            raise ValueError(f"{label} must contain exactly one row")
        return values.iloc[0]
    if isinstance(values, pd.Series):
        return values
    if isinstance(values, dict):
        return pd.Series(values)
    raise TypeError(f"{label} must be a DataFrame, Series, or dictionary")


_STABLE_SUMMARY_COLUMNS = {
    "n_lags",
    "lag_min",
    "lag_max",
    "alpha_mean",
    "alpha_std",
    "sigmaG2_mean",
    "sigmaG2_std",
    "fit_resnorm_median",
}


def _validated_stable_summary(
    values: pd.DataFrame | pd.Series | dict[str, Any],
    *,
    label: str,
) -> pd.Series:
    summary = _single_parameter_row(values, label=label).copy()
    missing = _STABLE_SUMMARY_COLUMNS.difference(summary.index)
    if missing:
        raise ValueError(f"{label} is missing columns: {sorted(missing)}")

    n_lags_value = float(summary["n_lags"])
    if (
        not np.isfinite(n_lags_value)
        or not n_lags_value.is_integer()
        or n_lags_value < 2.0
    ):
        raise ValueError(f"{label} n_lags must be an integer of at least two")
    lag_min = float(summary["lag_min"])
    lag_max = float(summary["lag_max"])
    if (
        not np.isfinite(lag_min)
        or not np.isfinite(lag_max)
        or lag_min <= 0.0
        or lag_max <= lag_min
    ):
        raise ValueError(f"{label} lag bounds must satisfy 0 < lag_min < lag_max")

    alpha_mean = _validate_gsg_alpha(
        summary["alpha_mean"],
        label=f"{label} alpha_mean",
    )
    sigma_g2_mean = _validate_positive_finite(
        summary["sigmaG2_mean"],
        label=f"{label} sigmaG2_mean",
    )
    nonnegative_values: dict[str, float] = {}
    for column in ("alpha_std", "sigmaG2_std", "fit_resnorm_median"):
        value = float(summary[column])
        if not np.isfinite(value) or value < 0.0:
            raise ValueError(f"{label} {column} must be non-negative and finite")
        nonnegative_values[column] = value

    summary["n_lags"] = int(n_lags_value)
    summary["lag_min"] = lag_min
    summary["lag_max"] = lag_max
    summary["alpha_mean"] = alpha_mean
    summary["sigmaG2_mean"] = sigma_g2_mean
    for column, value in nonnegative_values.items():
        summary[column] = value
    return summary


def select_final_gsg_mix_parameters(
    final_parameter_method: str,
    classifier_parameters: pd.DataFrame | pd.Series | dict[str, Any],
    mode_1_stable_summary: pd.DataFrame | pd.Series | dict[str, Any] | None = None,
    mode_2_stable_summary: pd.DataFrame | pd.Series | dict[str, Any] | None = None,
) -> pd.DataFrame:
    method = str(final_parameter_method).strip().lower()
    if method not in {"mom_a", "mom_b"}:
        raise ValueError("FINAL_PARAMETER_METHOD must be 'mom_a' or 'mom_b'")

    classifier = _single_parameter_row(
        classifier_parameters,
        label="classifier_parameters",
    )
    stable_1 = (
        _validated_stable_summary(
            mode_1_stable_summary,
            label="mode_1_stable_summary",
        )
        if mode_1_stable_summary is not None
        else None
    )
    stable_2 = (
        _validated_stable_summary(
            mode_2_stable_summary,
            label="mode_2_stable_summary",
        )
        if mode_2_stable_summary is not None
        else None
    )
    required_classifier = set(CLASSIFIER_PARAMETER_COLUMNS)
    missing_classifier = required_classifier.difference(classifier.index)
    if missing_classifier:
        raise ValueError(
            "classifier parameters are missing columns: "
            f"{sorted(missing_classifier)}"
        )

    p_value = _validate_mixture_proportion(classifier["p"], strict=True)
    mu_1 = float(classifier["mu1"])
    mu_2 = float(classifier["mu2"])
    mom_a_alpha_1 = _validate_gsg_alpha(
        classifier["alpha1"],
        label="classifier MOM_A alpha1",
    )
    mom_a_alpha_2 = _validate_gsg_alpha(
        classifier["alpha2"],
        label="classifier MOM_A alpha2",
    )
    mom_a_sigma_1 = _validate_positive_finite(
        classifier["sigmaG1"],
        label="classifier MOM_A sigmaG1",
    )
    mom_a_sigma_2 = _validate_positive_finite(
        classifier["sigmaG2"],
        label="classifier MOM_A sigmaG2",
    )
    if (
        not np.isfinite(mu_1)
        or not np.isfinite(mu_2)
    ):
        raise ValueError("classifier mode means must be finite")

    if method == "mom_b" and (stable_1 is None or stable_2 is None):
        raise ValueError(
            "both mode stable summaries are required when "
            "FINAL_PARAMETER_METHOD='mom_b'"
        )

    mom_b_alpha_1 = (
        float(stable_1["alpha_mean"])
        if stable_1 is not None
        else np.nan
    )
    mom_b_alpha_2 = (
        float(stable_2["alpha_mean"])
        if stable_2 is not None
        else np.nan
    )
    mom_b_sigma_g2_1 = (
        float(stable_1["sigmaG2_mean"]) if stable_1 is not None else np.nan
    )
    mom_b_sigma_g2_2 = (
        float(stable_2["sigmaG2_mean"]) if stable_2 is not None else np.nan
    )

    mom_b_sigma_1 = math.sqrt(mom_b_sigma_g2_1) if stable_1 is not None else np.nan
    mom_b_sigma_2 = math.sqrt(mom_b_sigma_g2_2) if stable_2 is not None else np.nan

    if method == "mom_a":
        alpha_1, alpha_2 = mom_a_alpha_1, mom_a_alpha_2
        sigma_1, sigma_2 = mom_a_sigma_1, mom_a_sigma_2
    else:
        alpha_1, alpha_2 = mom_b_alpha_1, mom_b_alpha_2
        sigma_1, sigma_2 = mom_b_sigma_1, mom_b_sigma_2

    return pd.DataFrame([{
        "parameter_method": method,
        "classifier_rep": (
            int(classifier["rep"]) if "rep" in classifier.index else np.nan
        ),
        "p": p_value,
        "mu1": mu_1,
        "mu2": mu_2,
        "alpha1": alpha_1,
        "alpha2": alpha_2,
        "sigmaG1": sigma_1,
        "sigmaG2": sigma_2,
        "sigmaG1_squared": sigma_1**2,
        "sigmaG2_squared": sigma_2**2,
        "mom_a_alpha1": mom_a_alpha_1,
        "mom_a_alpha2": mom_a_alpha_2,
        "mom_a_sigmaG1_squared": mom_a_sigma_1**2,
        "mom_a_sigmaG2_squared": mom_a_sigma_2**2,
        "mom_b_alpha1": mom_b_alpha_1,
        "mom_b_alpha2": mom_b_alpha_2,
        "mom_b_sigmaG1_squared": mom_b_sigma_g2_1,
        "mom_b_sigmaG2_squared": mom_b_sigma_g2_2,
        "mom_b_n_lags_1": (
            int(stable_1["n_lags"]) if stable_1 is not None else np.nan
        ),
        "mom_b_n_lags_2": (
            int(stable_2["n_lags"]) if stable_2 is not None else np.nan
        ),
        "mom_b_lag_min_1": (
            float(stable_1["lag_min"]) if stable_1 is not None else np.nan
        ),
        "mom_b_lag_max_1": (
            float(stable_1["lag_max"]) if stable_1 is not None else np.nan
        ),
        "mom_b_lag_min_2": (
            float(stable_2["lag_min"]) if stable_2 is not None else np.nan
        ),
        "mom_b_lag_max_2": (
            float(stable_2["lag_max"]) if stable_2 is not None else np.nan
        ),
        "mom_b_alpha_std_1": (
            float(stable_1["alpha_std"]) if stable_1 is not None else np.nan
        ),
        "mom_b_alpha_std_2": (
            float(stable_2["alpha_std"]) if stable_2 is not None else np.nan
        ),
        "mom_b_sigmaG2_std_1": (
            float(stable_1["sigmaG2_std"]) if stable_1 is not None else np.nan
        ),
        "mom_b_sigmaG2_std_2": (
            float(stable_2["sigmaG2_std"]) if stable_2 is not None else np.nan
        ),
        "mom_b_fit_resnorm_median_1": (
            float(stable_1["fit_resnorm_median"])
            if stable_1 is not None
            else np.nan
        ),
        "mom_b_fit_resnorm_median_2": (
            float(stable_2["fit_resnorm_median"])
            if stable_2 is not None
            else np.nan
        ),
    }])


def build_gsg_mix_parameter_comparison(
    final_parameters: pd.DataFrame | pd.Series | dict[str, Any],
) -> pd.DataFrame:
    final = _single_parameter_row(
        final_parameters,
        label="final_parameters",
    )
    required = {
        "parameter_method",
        "mom_a_alpha1",
        "mom_a_alpha2",
        "mom_a_sigmaG1_squared",
        "mom_a_sigmaG2_squared",
        "mom_b_alpha1",
        "mom_b_alpha2",
        "mom_b_sigmaG1_squared",
        "mom_b_sigmaG2_squared",
        "mom_b_alpha_std_1",
        "mom_b_alpha_std_2",
        "mom_b_sigmaG2_std_1",
        "mom_b_sigmaG2_std_2",
    }
    missing = required.difference(final.index)
    if missing:
        raise ValueError(
            f"final_parameters is missing columns: {sorted(missing)}"
        )
    method = str(final["parameter_method"]).strip().lower()
    if method not in {"mom_a", "mom_b"}:
        raise ValueError("final parameter method must be 'mom_a' or 'mom_b'")

    rows: list[dict[str, Any]] = []
    for component, suffix in (("mode_1", "1"), ("mode_2", "2")):
        alpha_a = _validate_gsg_alpha(
            final[f"mom_a_alpha{suffix}"],
            label=f"{component} MOM_A alpha",
        )
        sigma_g2_a = _validate_positive_finite(
            final[f"mom_a_sigmaG{suffix}_squared"],
            label=f"{component} MOM_A sigmaG2",
        )
        alpha_b = float(final[f"mom_b_alpha{suffix}"])
        sigma_g2_b = float(final[f"mom_b_sigmaG{suffix}_squared"])
        alpha_std = float(final[f"mom_b_alpha_std_{suffix}"])
        sigma_g2_std = float(final[f"mom_b_sigmaG2_std_{suffix}"])
        missing_mom_b = np.all(np.isnan([
            alpha_b, sigma_g2_b, alpha_std, sigma_g2_std,
        ]))
        if method == "mom_b" or not missing_mom_b:
            alpha_b = _validate_gsg_alpha(
                alpha_b, label=f"{component} MOM_B alpha",
            )
            sigma_g2_b = _validate_positive_finite(
                sigma_g2_b, label=f"{component} MOM_B sigmaG2",
            )
            if not np.isfinite(alpha_std) or alpha_std < 0.0:
                raise ValueError(
                    f"{component} MOM_B alpha_std must be non-negative and finite"
                )
            if not np.isfinite(sigma_g2_std) or sigma_g2_std < 0.0:
                raise ValueError(
                    f"{component} MOM_B sigmaG2_std must be non-negative and finite"
                )
        rows.extend(
            [
                {
                    "component": component,
                    "method": "MOM_A",
                    "alpha": alpha_a,
                    "alpha_std": np.nan,
                    "sigmaG2": sigma_g2_a,
                    "sigmaG2_std": np.nan,
                    "selected": method == "mom_a",
                },
                {
                    "component": component,
                    "method": "MOM_B",
                    "alpha": alpha_b,
                    "alpha_std": alpha_std,
                    "sigmaG2": sigma_g2_b,
                    "sigmaG2_std": sigma_g2_std,
                    "selected": method == "mom_b",
                },
            ]
        )
    return pd.DataFrame(rows)


def _validate_lag_keys(table: pd.DataFrame, *, label: str) -> np.ndarray:
    if "lag" not in table.columns:
        raise ValueError(f"{label} is missing the lag column")
    try:
        lags = table["lag"].to_numpy(dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} lags must be numeric") from exc
    if lags.size == 0:
        raise ValueError(f"{label} must contain at least one lag")
    if not np.all(np.isfinite(lags)) or np.any(lags <= 0.0):
        raise ValueError(f"{label} lags must be positive and finite")
    if np.unique(lags).size != lags.size:
        raise ValueError(f"{label} lags must be unique")
    return lags


def _single_parameter_method(table: pd.DataFrame, *, label: str) -> str:
    if "parameter_method" not in table.columns:
        raise ValueError(f"{label} is missing the parameter_method column")
    methods = (
        table["parameter_method"]
        .dropna()
        .astype(str)
        .str.strip()
        .str.lower()
        .unique()
    )
    if methods.size != 1 or methods[0] not in {"mom_a", "mom_b"}:
        raise ValueError(f"{label} must contain one valid parameter method")
    return str(methods[0])


def build_gsg_mix_mode_lag_summary(
    moments: pd.DataFrame,
    *,
    alpha: float,
    sigma_g: float,
    parameter_method: str = "mom_a",
    method_b: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Return sample and model lag statistics for one mode, using reconstructed
    MOM_A correlations or MOM_B correlations.
    """
    _validate_lag_keys(moments, label="mode moments table")
    method = str(parameter_method).strip().lower()
    if method not in {"mom_a", "mom_b"}:
        raise ValueError("parameter_method must be 'mom_a' or 'mom_b'")
    alpha_value = _validate_gsg_alpha(alpha, label="mode alpha")
    sigma_value = _validate_positive_finite(sigma_g, label="mode sigma_g")
    if method == "mom_b":
        if method_b is None:
            raise ValueError("method_b is required when parameter_method='mom_b'")
        _validate_lag_keys(method_b, label="MOM_B table")
    final_parameters = pd.DataFrame(
        [
            {
                "parameter_method": method,
                "alpha": alpha_value,
                "sigmaG": sigma_value,
            }
        ]
    )
    return _build_final_lag_summary(
        moments,
        final_parameters,
        method_b,
    )


def build_gsg_mix_full_lag_summary(
    moments: pd.DataFrame,
    mode_1: pd.DataFrame,
    mode_2: pd.DataFrame,
    indicator: pd.DataFrame,
    *,
    p: float,
    mu_1: float,
    mu_2: float,
    alpha_1: float,
    sigma_g_1: float,
    alpha_2: float,
    sigma_g_2: float,
) -> pd.DataFrame:
    required_moments = {"lag", "M2DY", "M4DY", "excess_kurtosis", "N"}
    missing_moments = required_moments.difference(moments.columns)
    if missing_moments:
        raise ValueError(
            f"full-mixture moments table is missing columns: {sorted(missing_moments)}"
        )
    _validate_lag_keys(moments, label="full-mixture moments table")
    mode_methods: list[str] = []
    for label, table in (("mode_1", mode_1), ("mode_2", mode_2)):
        missing = {"lag", "rhoG", "parameter_method"}.difference(table.columns)
        if missing:
            raise ValueError(
                f"{label} lag summary is missing columns: {sorted(missing)}"
            )
        _validate_lag_keys(table, label=f"{label} lag summary")
        mode_methods.append(
            _single_parameter_method(table, label=f"{label} lag summary")
        )
    if mode_methods[0] != mode_methods[1]:
        raise ValueError("both mode lag summaries must use the same parameter method")
    parameter_method = mode_methods[0]
    missing_indicator = {"lag", "variogram_indicator"}.difference(indicator.columns)
    if missing_indicator:
        raise ValueError(
            f"indicator summary is missing columns: {sorted(missing_indicator)}"
        )
    _validate_lag_keys(indicator, label="indicator summary")

    p_value = _validate_mixture_proportion(p, strict=True)
    means = np.asarray([mu_1, mu_2], dtype=np.float64)
    if not np.all(np.isfinite(means)):
        raise ValueError("mode means must be finite")
    mu_1_value, mu_2_value = (float(value) for value in means)
    alpha_1_value = _validate_gsg_alpha(alpha_1, label="alpha_1")
    alpha_2_value = _validate_gsg_alpha(alpha_2, label="alpha_2")
    sigma_g_1_value = _validate_positive_finite(
        sigma_g_1,
        label="sigma_g_1",
    )
    sigma_g_2_value = _validate_positive_finite(
        sigma_g_2,
        label="sigma_g_2",
    )

    optional_lag_columns = ["lag_mean"] if "lag_mean" in moments.columns else []
    output = moments.loc[:, [
        "lag", *optional_lag_columns, "M2DY", "M4DY", "excess_kurtosis", "N",
    ]].copy().reset_index(drop=True)
    output.insert(0, "parameter_method", parameter_method)
    output["variogram"] = 0.5 * output["M2DY"].astype(float)
    model_inputs = output.loc[:, ["lag"]].merge(
        mode_1.loc[:, ["lag", "rhoG"]].rename(columns={"rhoG": "rhoG1"}),
        on="lag", how="left", validate="one_to_one",
    ).merge(
        mode_2.loc[:, ["lag", "rhoG"]].rename(columns={"rhoG": "rhoG2"}),
        on="lag", how="left", validate="one_to_one",
    ).merge(
        indicator.loc[:, ["lag", "variogram_indicator"]].rename(
            columns={"variogram_indicator": "gammaI"}
        ),
        on="lag", how="left", validate="one_to_one",
    )

    beta_factor_1 = math.exp((2.0 - alpha_1_value) ** 2)
    beta_factor_2 = math.exp((2.0 - alpha_2_value) ** 2)
    sigma_sq_1 = sigma_g_1_value**2
    sigma_sq_2 = sigma_g_2_value**2
    q_value = 1.0 - p_value
    nugget = (
        p_value * sigma_sq_1 * beta_factor_1 * (beta_factor_1 - 1.0)
        + q_value * sigma_sq_2 * beta_factor_2 * (beta_factor_2 - 1.0)
    )
    rho_g_1 = model_inputs["rhoG1"].astype(float)
    rho_g_2 = model_inputs["rhoG2"].astype(float)
    gamma_i = model_inputs["gammaI"].astype(float)
    transition_admissible = (
        np.isfinite(gamma_i)
        & (gamma_i >= 0.0)
        & (gamma_i <= min(p_value, 1.0 - p_value))
    )
    gamma_g_1 = sigma_sq_1 * (1.0 - rho_g_1)
    gamma_g_2 = sigma_sq_2 * (1.0 - rho_g_2)
    output["model_variogram"] = (
        nugget
        + p_value**2 * beta_factor_1 * gamma_g_1
        + q_value**2 * beta_factor_2 * gamma_g_2
        + (mu_1_value - mu_2_value) ** 2 * gamma_i
        + sigma_sq_1 * beta_factor_1 * (
            p_value * q_value * (1.0 - rho_g_1) + gamma_i * rho_g_1
        )
        + sigma_sq_2 * beta_factor_2 * (
            p_value * q_value * (1.0 - rho_g_2) + gamma_i * rho_g_2
        )
    )
    output["model_variogram"] = output["model_variogram"].where(
        transition_admissible,
        np.nan,
    )
    output["model_available"] = np.isfinite(output["model_variogram"])
    return output.sort_values("lag").reset_index(drop=True)


def _gsg_mix_cross_orientation_expectation(
    order: float,
    mu_m: float,
    alpha_m: float,
    sigma_g_m: float,
    mu_n: float,
    alpha_n: float,
    sigma_g_n: float,
    *,
    gh_points: int,
) -> float:
    q = float(order)
    beta_m = 2.0 - _validate_gsg_alpha(alpha_m, label="alpha_m")
    beta_n = 2.0 - _validate_gsg_alpha(alpha_n, label="alpha_n")
    sigma_m = _validate_positive_finite(sigma_g_m, label="sigma_g_m")
    sigma_n = _validate_positive_finite(sigma_g_n, label="sigma_g_n")
    means = np.asarray([mu_m, mu_n], dtype=float)
    if not np.all(np.isfinite(means)):
        raise ValueError("cross-mode means must be finite")
    if not np.isfinite(q) or q <= 0.0:
        raise ValueError("structure-function order must be positive and finite")

    hermite_nodes, hermite_weights = _gauss_hermite_rule(gh_points)
    subordinator_m = np.exp(math.sqrt(2.0) * beta_m * hermite_nodes)
    subordinator_n = np.exp(math.sqrt(2.0) * beta_n * hermite_nodes)
    conditional_variance = (
        sigma_m * sigma_m * subordinator_m[:, None] ** 2
        + sigma_n * sigma_n * subordinator_n[None, :] ** 2
    )
    pair_weights = hermite_weights[:, None] * hermite_weights[None, :]
    mean_difference_sq = (float(mu_m) - float(mu_n)) ** 2
    hypergeometric = hyp1f1(
        -0.5 * q,
        0.5,
        -0.5 * mean_difference_sq / conditional_variance,
    )
    gaussian_absolute_moment = math.exp(
        0.5 * q * math.log(2.0)
        + math.lgamma(0.5 * (q + 1.0))
        - 0.5 * math.log(math.pi)
    )
    result = gaussian_absolute_moment * float(
        np.sum(
            pair_weights
            * conditional_variance ** (0.5 * q)
            * hypergeometric
        )
    )
    return result if np.isfinite(result) and result >= 0.0 else np.nan


@lru_cache(maxsize=128)
def _gsg_mix_cross_structure_base(
    order: float,
    mu_1: float,
    alpha_1: float,
    sigma_g_1: float,
    mu_2: float,
    alpha_2: float,
    sigma_g_2: float,
    gh_points: int,
) -> float:
    one_orientation = _gsg_mix_cross_orientation_expectation(
        order,
        mu_1,
        alpha_1,
        sigma_g_1,
        mu_2,
        alpha_2,
        sigma_g_2,
        gh_points=gh_points,
    )
    return 2.0 * one_orientation


def gsg_mix_model_structure_function(
    order: float,
    p: float,
    mu_1: float,
    alpha_1: float,
    sigma_g_1: float,
    rho_g_1: np.ndarray | float,
    mu_2: float,
    alpha_2: float,
    sigma_g_2: float,
    rho_g_2: np.ndarray | float,
    indicator_variogram: np.ndarray | float,
    *,
    gh_points: int = _DEFAULT_GH_POINTS,
) -> np.ndarray:
    q = float(order)
    if not np.isfinite(q) or q <= 0.0:
        raise ValueError("structure-function order must be positive and finite")
    p_value = _validate_mixture_proportion(p, strict=True)
    means = np.asarray([mu_1, mu_2], dtype=np.float64)
    if not np.all(np.isfinite(means)):
        raise ValueError("mode means must be finite")
    mu_1_value, mu_2_value = (float(value) for value in means)
    alpha_1_value = _validate_gsg_alpha(alpha_1, label="alpha_1")
    alpha_2_value = _validate_gsg_alpha(alpha_2, label="alpha_2")
    sigma_g_1_value = _validate_positive_finite(
        sigma_g_1,
        label="sigma_g_1",
    )
    sigma_g_2_value = _validate_positive_finite(
        sigma_g_2,
        label="sigma_g_2",
    )
    gh_count = _validate_gh_points(gh_points)
    rho_1, rho_2, gamma_i = np.broadcast_arrays(
        np.asarray(rho_g_1, dtype=np.float64),
        np.asarray(rho_g_2, dtype=np.float64),
        np.asarray(indicator_variogram, dtype=np.float64),
    )
    transition_admissible = (
        np.isfinite(gamma_i)
        & (gamma_i >= 0.0)
        & (gamma_i <= min(p_value, 1.0 - p_value))
    )
    within_1 = gsg_model_structure_function(
        q,
        alpha_1_value,
        sigma_g_1_value,
        rho_1,
        gh_points=gh_count,
    )
    within_2 = gsg_model_structure_function(
        q,
        alpha_2_value,
        sigma_g_2_value,
        rho_2,
        gh_points=gh_count,
    )
    cross_base = _gsg_mix_cross_structure_base(
        q,
        mu_1_value,
        alpha_1_value,
        sigma_g_1_value,
        mu_2_value,
        alpha_2_value,
        sigma_g_2_value,
        gh_count,
    )
    p_2 = 1.0 - p_value
    output = (
        (p_value - gamma_i) * within_1
        + (p_2 - gamma_i) * within_2
        + gamma_i * cross_base
    )
    valid = transition_admissible & np.isfinite(output) & (output >= 0.0)
    return np.where(valid, output, np.nan)


def build_gsg_mix_structure_function_summary(
    full_lag_summary: pd.DataFrame,
    sample_structure_functions: pd.DataFrame,
    mode_1: pd.DataFrame,
    mode_2: pd.DataFrame,
    indicator: pd.DataFrame,
    *,
    p: float,
    mu_1: float,
    mu_2: float,
    alpha_1: float,
    sigma_g_1: float,
    alpha_2: float,
    sigma_g_2: float,
    orders: Iterable[float],
    gh_points: int = _DEFAULT_GH_POINTS,
    component: str = "full_field",
) -> pd.DataFrame:
    component_label = str(component).strip()
    if not component_label:
        raise ValueError("component must be a non-empty string")
    required_full = {"lag", "model_variogram", "parameter_method"}
    missing_full = required_full.difference(full_lag_summary.columns)
    if missing_full:
        raise ValueError(
            f"full lag summary is missing columns: {sorted(missing_full)}"
        )
    _validate_lag_keys(full_lag_summary, label="full lag summary")
    parameter_method = _single_parameter_method(
        full_lag_summary,
        label="full lag summary",
    )
    for label, table in (("mode_1", mode_1), ("mode_2", mode_2)):
        missing = {"lag", "rhoG", "parameter_method"}.difference(table.columns)
        if missing:
            raise ValueError(
                f"{label} lag summary is missing columns: {sorted(missing)}"
            )
        _validate_lag_keys(table, label=f"{label} lag summary")
        method = _single_parameter_method(
            table,
            label=f"{label} lag summary",
        )
        if method != parameter_method:
            raise ValueError(
                "full and mode lag summaries must use the same parameter method"
            )
    missing_indicator = {"lag", "variogram_indicator"}.difference(indicator.columns)
    if missing_indicator:
        raise ValueError(
            f"indicator summary is missing columns: {sorted(missing_indicator)}"
        )
    _validate_lag_keys(indicator, label="indicator summary")

    output = build_empirical_structure_functions(
        sample_structure_functions, orders=orders
    )
    model_inputs = full_lag_summary.loc[:, ["lag"]].merge(
        mode_1.loc[:, ["lag", "rhoG"]].rename(columns={"rhoG": "rhoG1"}),
        on="lag", how="left", validate="one_to_one",
    ).merge(
        mode_2.loc[:, ["lag", "rhoG"]].rename(columns={"rhoG": "rhoG2"}),
        on="lag", how="left", validate="one_to_one",
    ).merge(
        indicator.loc[:, ["lag", "variogram_indicator"]].rename(
            columns={"variogram_indicator": "gammaI"}
        ),
        on="lag", how="left", validate="one_to_one",
    ).set_index("lag")
    p_value = _validate_mixture_proportion(p, strict=True)
    variogram_by_lag = (
        full_lag_summary.set_index("lag")["model_variogram"].astype(float)
    )
    output["model_Sq"] = np.nan
    for order in output["q"].drop_duplicates().to_numpy(dtype=float):
        selected = output["q"] == order
        if order == 2.0:
            output.loc[selected, "model_Sq"] = (
                2.0
                * output.loc[selected, "lag"]
                .map(variogram_by_lag)
                .to_numpy(dtype=float)
            )
            continue
        selected_inputs = model_inputs.reindex(output.loc[selected, "lag"].to_numpy())
        output.loc[selected, "model_Sq"] = gsg_mix_model_structure_function(
            order,
            p_value,
            mu_1,
            alpha_1,
            sigma_g_1,
            selected_inputs["rhoG1"].to_numpy(dtype=float),
            mu_2,
            alpha_2,
            sigma_g_2,
            selected_inputs["rhoG2"].to_numpy(dtype=float),
            selected_inputs["gammaI"].to_numpy(dtype=float),
            gh_points=gh_points,
        )
    output.insert(0, "component", component_label)
    if "parameter_method" in output.columns:
        output["parameter_method"] = parameter_method
        method_values = output.pop("parameter_method")
        output.insert(0, "parameter_method", method_values)
    else:
        output.insert(0, "parameter_method", parameter_method)
    output["model_available"] = np.isfinite(output["model_Sq"])
    return output


def _report_increment_moments(
    moments: pd.DataFrame,
    *,
    label: str,
) -> None:
    for row in moments.itertuples(index=False):
        storage = ", increments stored" if row.increments_stored else ""
        mean_text = f"{row.lag_mean:.4g}" if np.isfinite(row.lag_mean) else "-"
        print(
            f"{label}, lag={row.lag:.4g}, mean lag={mean_text}: "
            f"N={row.N}, M2={row.M2DY:.4g}, "
            f"M4={row.M4DY:.4g}{storage}"
        )


def _validated_binary_indicator(indicator: np.ndarray) -> np.ndarray:
    try:
        values = np.asarray(indicator, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError("indicator must contain numeric binary values") from exc
    if values.size < 2:
        raise ValueError("indicator must contain at least two values")
    if not np.all(np.isfinite(values)) or not np.all(
        (values == 0.0) | (values == 1.0)
    ):
        raise ValueError("indicator must contain only finite binary values 0 and 1")
    if not np.any(values == 0.0) or not np.any(values == 1.0):
        raise ValueError(
            "indicator must contain at least one value from each binary mode"
        )
    return np.ascontiguousarray(values)


def _indicator_summary_from_moments(
    moments: pd.DataFrame,
    *,
    verbose: bool,
) -> pd.DataFrame:
    required = {"lag", "N", "MI2"}
    missing = required.difference(moments.columns)
    if missing:
        raise ValueError(
            f"indicator backend returned an incomplete table: {sorted(missing)}"
        )
    lag_metadata = ["lag_mean"] if "lag_mean" in moments.columns else []
    output = moments.loc[:, ["lag", *lag_metadata, "N", "MI2"]].copy()
    output["variogram_indicator"] = 0.5 * output["MI2"].astype(float)
    if verbose:
        for row in output.itertuples(index=False):
            if "lag_mean" in output.columns:
                mean_text = (
                    f"{row.lag_mean:.4g}" if np.isfinite(row.lag_mean) else "-"
                )
                lag_text = f"lag={row.lag:.4g}, mean lag={mean_text}"
            else:
                lag_text = f"s={row.lag:.4g}"
            print(
                f"Indicator, {lag_text}: N={row.N}, MI2={row.MI2:.4g}"
            )
    return output


def compute_gsg_mix_spatial_increment_moments(
    prepared: PreparedSpatialField2D,
    mask: np.ndarray,
    *,
    n_lags: int,
    lag_step: float,
    lag_tol: float,
    plot_lags: Iterable[float] = (),
    structure_orders: Iterable[float] = (),
    regular_sampling_rate: float = 0.1,
    random_seed: int = 1234,
    label: str = "field",
    verbose: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[float, np.ndarray]]:
    moments, structure_functions, raw_increments = compute_spatial_increment_moments(
        prepared,
        n_lags=n_lags,
        lag_step=lag_step,
        lag_tol=lag_tol,
        plot_lags=plot_lags,
        structure_orders=structure_orders,
        values=prepared.point_values,
        active_mask=mask,
        regular_sampling_rate=regular_sampling_rate,
        random_seed=random_seed,
        verbose=False,
    )
    if verbose:
        _report_increment_moments(moments, label=label)
    return moments, structure_functions, raw_increments


def compute_point_1d_increment_moments(
    values: np.ndarray,
    x: np.ndarray,
    mask: np.ndarray,
    *,
    n_lags: int,
    lag_step: float,
    lag_tol: float,
    plot_lags: Iterable[float] = (),
    structure_orders: Iterable[float] = (),
    label: str = "series",
    verbose: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[float, np.ndarray]]:
    moments, structure_functions, raw_increments = _compute_point_1d_increment_moments(
        values,
        x,
        n_lags=n_lags,
        lag_step=lag_step,
        lag_tol=lag_tol,
        plot_lags=plot_lags,
        structure_orders=structure_orders,
        active_mask=mask,
        verbose=False,
    )
    if verbose:
        _report_increment_moments(moments, label=label)
    return moments, structure_functions, raw_increments


def _regular_2d_indicator_statistics(
    indicator: np.ndarray,
    lags: Iterable[float],
    *,
    lag_tol: float = 0.5,
    spacing_x: float = 1.0,
    spacing_y: float = 1.0,
    sampling_rate: float = 0.1,
    random_seed: int = 1234,
    verbose: bool = False,
) -> pd.DataFrame:
    moments, _, _ = _compute_regular_2d_increment_moments(
        indicator,
        lags,
        (),
        lag_tol=lag_tol,
        spacing_x=spacing_x,
        spacing_y=spacing_y,
        sampling_rate=sampling_rate,
        random_seed=random_seed,
        verbose=False,
        _indicator_only=True,
    )
    return _indicator_summary_from_moments(moments, verbose=verbose)


def _point_2d_indicator_statistics(
    indicator: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    *,
    n_lags: int,
    lag_step: float,
    lag_tol: float,
    verbose: bool = False,
) -> pd.DataFrame:
    moments, _, _ = _compute_point_2d_increment_moments(
        indicator,
        x,
        y,
        n_lags=n_lags,
        lag_step=lag_step,
        lag_tol=lag_tol,
        plot_lags=(),
        verbose=False,
        _indicator_only=True,
    )
    return _indicator_summary_from_moments(moments, verbose=verbose)


def indicator_spatial_statistics(
    prepared: PreparedSpatialField2D,
    indicator: np.ndarray,
    *,
    n_lags: int,
    lag_step: float,
    lag_tol: float,
    regular_sampling_rate: float = 0.1,
    random_seed: int = 1234,
    verbose: bool = False,
) -> pd.DataFrame:
    if not isinstance(prepared, PreparedSpatialField2D):
        raise TypeError("prepared must be a PreparedSpatialField2D instance")
    indicator_values = _validated_binary_indicator(indicator).ravel()
    if indicator_values.size != prepared.point_values.size:
        raise ValueError(
            "indicator must contain one entry per prepared observation"
        )

    if prepared.is_regular:
        if prepared.grid_values is None:
            raise ValueError("prepared regular field is missing regular-grid data")
        lags = regular_grid_lags(
            n_lags,
            lag_step,
            field_shape=prepared.grid_values.shape,
            spacing_x=float(prepared.summary["spacing_x"]),
            spacing_y=float(prepared.summary["spacing_y"]),
        )
        return _regular_2d_indicator_statistics(
            indicator_values.reshape(prepared.grid_values.shape),
            lags,
            lag_tol=lag_tol,
            spacing_x=float(prepared.summary["spacing_x"]),
            spacing_y=float(prepared.summary["spacing_y"]),
            sampling_rate=regular_sampling_rate,
            random_seed=random_seed,
            verbose=verbose,
        )

    return _point_2d_indicator_statistics(
        indicator_values,
        prepared.point_x,
        prepared.point_y,
        n_lags=n_lags,
        lag_step=lag_step,
        lag_tol=lag_tol,
        verbose=verbose,
    )


def indicator_point_1d_statistics(
    indicator: np.ndarray,
    x: np.ndarray,
    *,
    n_lags: int,
    lag_step: float,
    lag_tol: float,
    verbose: bool = False,
) -> pd.DataFrame:
    indicator_values = _validated_binary_indicator(indicator).ravel()
    moments, _, _ = _compute_point_1d_increment_moments(
        indicator_values,
        x,
        n_lags=n_lags,
        lag_step=lag_step,
        lag_tol=lag_tol,
        plot_lags=(),
        verbose=False,
        _indicator_only=True,
    )
    return _indicator_summary_from_moments(moments, verbose=verbose)
