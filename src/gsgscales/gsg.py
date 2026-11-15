"""Backend utilities for GSG workflows."""


from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from functools import lru_cache
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.special import gammaln

from .increments import (
    compute_point_2d_increment_moments as _compute_point_2d_increment_moments,
    compute_regular_2d_increment_moments as _compute_regular_2d_increment_moments,
)


_GSG_ALPHA_MAX = 1.99
_MOM_B_ALPHA_BOUNDS = (np.finfo(float).eps, _GSG_ALPHA_MAX)
_RHO_G_MODEL_ABS_MAX = 0.999
_DEFAULT_GH_POINTS = 64
_MIN_GH_POINTS = 2
_MAX_GH_POINTS = 100


def _validate_gh_points(points: int, *, label: str = "gh_points") -> int:
    if isinstance(points, bool) or not isinstance(points, (int, np.integer)):
        raise ValueError(f"{label} must be an integer")
    count = int(points)
    if not _MIN_GH_POINTS <= count <= _MAX_GH_POINTS:
        raise ValueError(
            f"{label} must be between {_MIN_GH_POINTS} and {_MAX_GH_POINTS}"
        )
    return count


def _validate_gsg_alpha(alpha: float, *, label: str = "alpha") -> float:
    value = float(alpha)
    if not np.isfinite(value) or not 0.0 < value <= _GSG_ALPHA_MAX:
        raise ValueError(f"{label} must satisfy 0 < {label} <= {_GSG_ALPHA_MAX}")
    return value


def _rho_g_from_increment_second_moment(
    m2dy: np.ndarray | float,
    *,
    alpha: float,
    sigma_g: float,
) -> np.ndarray:
    alpha_value = _validate_gsg_alpha(alpha)
    sigma_value = float(sigma_g)
    if not np.isfinite(sigma_value) or sigma_value <= 0.0:
        raise ValueError("sigma_g must be positive and finite")
    beta_factor = math.exp((2.0 - alpha_value) ** 2)
    denominator = 2.0 * sigma_value * sigma_value * beta_factor
    return beta_factor - np.asarray(m2dy, dtype=np.float64) / denominator


def _clip_rho_g_for_model(
    rho_g: np.ndarray | float,
    *,
    rho_abs_max: float = _RHO_G_MODEL_ABS_MAX,
) -> tuple[np.ndarray, np.ndarray]:
    limit = float(rho_abs_max)
    if not np.isfinite(limit) or not 0.0 < limit < 1.0:
        raise ValueError("rho_abs_max must be finite and lie in (0, 1)")
    raw = np.asarray(rho_g, dtype=np.float64)
    finite = np.isfinite(raw)
    clipped = np.where(finite, np.clip(raw, -limit, limit), np.nan)
    was_clipped = finite & ((raw < -limit) | (raw > limit))
    return clipped, was_clipped


def gsg_model_variable_excess_kurtosis(alpha: float) -> float:
    alpha_value = _validate_gsg_alpha(alpha)
    beta_squared = (2.0 - alpha_value) ** 2
    return 3.0 * math.expm1(4.0 * beta_squared)


def _bounded_mom_a_alpha(alpha: float) -> float:
    value = float(alpha)
    if not np.isfinite(value) or value <= 0.0:
        raise ValueError(
            "MOM_A estimated alpha <= 0, outside the supported practical range"
        )
    return min(value, _GSG_ALPHA_MAX)


@dataclass(frozen=True)
class PreparedSpatialField2D:

    spatial_layout: str
    points: pd.DataFrame
    point_x: np.ndarray
    point_y: np.ndarray
    point_values: np.ndarray
    point_fluctuations: np.ndarray
    summary: dict[str, float | int | str]
    grid_values: np.ndarray | None = None
    grid_fluctuations: np.ndarray | None = None
    x_axis: np.ndarray | None = None
    y_axis: np.ndarray | None = None

    @property
    def is_regular(self) -> bool:
        return self.spatial_layout == "regular"


def _detect_table_delimiter(path: Path) -> str | None:
    with path.open("r", encoding="utf-8-sig") as stream:
        for line in stream:
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            if ";" in stripped:
                return ";"
            if "," in stripped:
                return ","
            return None
    raise ValueError(f"input table is empty: {path}")


def _load_headerless_numeric_table(
    path: Path | str,
    *,
    expected_columns: int | None = None,
) -> np.ndarray:
    input_path = Path(path).expanduser().resolve()
    if not input_path.is_file():
        raise FileNotFoundError(f"input table not found: {input_path}")
    selected_delimiter = _detect_table_delimiter(input_path)
    try:
        table = np.loadtxt(
            input_path,
            delimiter=selected_delimiter,
            dtype=np.float64,
            ndmin=2,
            encoding="utf-8-sig",
        )
    except (OSError, ValueError) as exc:
        raise ValueError(
            "input must be a headerless numeric table separated by commas, "
            "semicolons, or whitespace"
        ) from exc
    if table.size == 0 or not np.all(np.isfinite(table)):
        raise ValueError("input table must contain only finite numeric values")
    if expected_columns is not None and table.shape[1] != int(expected_columns):
        raise ValueError(
            f"input table must contain exactly {int(expected_columns)} columns; "
            f"found {table.shape[1]}"
        )
    return np.asarray(table, dtype=np.float64)


def load_point_field(
    path: Path | str,
) -> pd.DataFrame:
    table = _load_headerless_numeric_table(path, expected_columns=3)
    return pd.DataFrame(table, columns=["x", "y", "value"])


def load_series(
    path: Path | str,
) -> pd.DataFrame:
    table = _load_headerless_numeric_table(path, expected_columns=2)
    return pd.DataFrame(table, columns=["x", "y"])


def prepare_point_field(
    point_field: pd.DataFrame,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, dict[str, float | int]]:
    required = ["x", "y", "value"]
    missing = set(required).difference(point_field.columns)
    if missing:
        raise ValueError(f"point field is missing columns: {sorted(missing)}")
    points = point_field.loc[:, required].astype(np.float64).reset_index(drop=True)
    if len(points) < 2:
        raise ValueError("point field must contain at least two observations")
    if not np.all(np.isfinite(points.to_numpy(dtype=np.float64))):
        raise ValueError("point coordinates and values must be finite")
    if points.duplicated(subset=["x", "y"]).any():
        raise ValueError("point field contains duplicate x,y locations")

    values = points["value"].to_numpy(dtype=np.float64)
    mean = float(np.mean(values))
    fluctuations = values - mean
    summary: dict[str, float | int] = {
        "n_points": int(values.size),
        "x_min": float(points["x"].min()),
        "x_max": float(points["x"].max()),
        "y_min": float(points["y"].min()),
        "y_max": float(points["y"].max()),
        "mean": mean,
        "std": float(np.std(values, ddof=1)),
        "variance": float(np.var(values, ddof=1)),
        "fluctuation_mean": float(np.mean(fluctuations)),
    }
    return points, values, fluctuations, summary


def _canonical_regular_axis(
    coordinates: np.ndarray,
    *,
    axis: str,
) -> tuple[np.ndarray, float]:
    indices = np.arange(coordinates.size, dtype=np.float64)
    centered_indices = indices - float(np.mean(indices))
    denominator = float(np.dot(centered_indices, centered_indices))
    if denominator <= 0.0:
        raise ValueError(
            f"regular grid must contain at least two unique {axis} coordinates"
        )

    coordinate_mean = float(np.mean(coordinates))
    spacing = float(
        np.dot(centered_indices, coordinates - coordinate_mean) / denominator
    )
    if not np.isfinite(spacing) or spacing <= 0.0:
        raise ValueError(f"{axis} coordinates do not define a positive regular spacing")

    origin = coordinate_mean - spacing * float(np.mean(indices))
    canonical = origin + spacing * indices
    maximum_correction = float(np.max(np.abs(coordinates - canonical)))
    if not np.isfinite(maximum_correction) or maximum_correction >= 0.5 * spacing:
        raise ValueError(
            f"{axis} coordinates cannot be mapped unambiguously to a regular axis"
        )
    return canonical, spacing


def prepare_regular_grid(
    point_field: pd.DataFrame,
) -> tuple[
    pd.DataFrame,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    dict[str, float | int],
]:
    """Reconstruct a complete axis-aligned grid from x,y,value observations;
    return ordered points, raw and mean-removed grids, fitted axes, and
    summary statistics. Adjust coordinates to equally spaced positions;
    reject corrections of half the fitted spacing or more on either axis.
    """
    required = ["x", "y", "value"]
    missing = set(required).difference(point_field.columns)
    if missing:
        raise ValueError(f"regular grid is missing columns: {sorted(missing)}")
    points = point_field.loc[:, required].astype(np.float64).reset_index(drop=True)
    if len(points) < 4:
        raise ValueError("regular grid must contain at least four observations")
    if not np.all(np.isfinite(points.to_numpy(dtype=np.float64))):
        raise ValueError("grid coordinates and values must be finite")
    if points.duplicated(subset=["x", "y"]).any():
        raise ValueError("regular grid contains duplicate x,y locations")

    x_coordinates = np.sort(points["x"].unique().astype(np.float64))
    y_coordinates = np.sort(points["y"].unique().astype(np.float64))
    if x_coordinates.size < 2 or y_coordinates.size < 2:
        raise ValueError(
            "regular grid must contain at least two unique x and y coordinates"
        )
    expected_size = int(x_coordinates.size * y_coordinates.size)
    if len(points) != expected_size:
        raise ValueError("x,y locations do not form a complete Cartesian lattice")

    canonical_x, spacing_x = _canonical_regular_axis(x_coordinates, axis="x")
    canonical_y, spacing_y = _canonical_regular_axis(y_coordinates, axis="y")
    x_indices = np.searchsorted(x_coordinates, points["x"].to_numpy(dtype=np.float64))
    y_indices = np.searchsorted(y_coordinates, points["y"].to_numpy(dtype=np.float64))
    points["x"] = canonical_x[x_indices]
    points["y"] = canonical_y[y_indices]
    x_coordinates = canonical_x
    y_coordinates = canonical_y
    ordered = points.sort_values(["y", "x"], kind="mergesort").reset_index(drop=True)
    field = ordered["value"].to_numpy(dtype=np.float64).reshape(
        y_coordinates.size, x_coordinates.size,
    )
    mean = float(np.mean(field))
    fluctuations = field - mean
    x_span = float(x_coordinates[-1] - x_coordinates[0])
    y_span = float(y_coordinates[-1] - y_coordinates[0])
    summary: dict[str, float | int] = {
        "n_rows": int(field.shape[0]),
        "n_cols": int(field.shape[1]),
        "n_values": int(field.size),
        "x_min": float(x_coordinates[0]),
        "x_max": float(x_coordinates[-1]),
        "y_min": float(y_coordinates[0]),
        "y_max": float(y_coordinates[-1]),
        "spacing_x": spacing_x,
        "spacing_y": spacing_y,
        "x_span": x_span,
        "y_span": y_span,
        "recommended_max_lag": 0.5 * min(x_span, y_span),
        "max_pair_distance": float(math.hypot(x_span, y_span)),
        "mean": mean,
        "std": float(np.std(field, ddof=1)),
        "variance": float(np.var(field, ddof=1)),
        "fluctuation_mean": float(np.mean(fluctuations)),
    }
    return ordered, field, fluctuations, x_coordinates, y_coordinates, summary


def prepare_spatial_field_2d(
    point_field: pd.DataFrame,
    *,
    spatial_layout: str,
) -> PreparedSpatialField2D:
    if not isinstance(spatial_layout, str):
        raise ValueError("spatial_layout must be 'regular' or 'irregular'")
    layout = spatial_layout.strip().lower()
    if layout not in {"regular", "irregular"}:
        raise ValueError("spatial_layout must be 'regular' or 'irregular'")

    if layout == "regular":
        points, grid, grid_fluctuations, x_axis, y_axis, summary = (
            prepare_regular_grid(point_field)
        )
        point_values = points["value"].to_numpy(dtype=np.float64)
        point_fluctuations = grid_fluctuations.ravel()
        prepared_summary: dict[str, float | int | str] = dict(summary)
        prepared_summary.update({
            "spatial_layout": layout,
            "n_points": int(point_values.size),
        })
        return PreparedSpatialField2D(
            spatial_layout=layout,
            points=points,
            point_x=points["x"].to_numpy(dtype=np.float64),
            point_y=points["y"].to_numpy(dtype=np.float64),
            point_values=point_values,
            point_fluctuations=point_fluctuations,
            summary=prepared_summary,
            grid_values=grid,
            grid_fluctuations=grid_fluctuations,
            x_axis=x_axis,
            y_axis=y_axis,
        )

    points, point_values, point_fluctuations, summary = prepare_point_field(
        point_field
    )
    prepared_summary = dict(summary)
    prepared_summary.update({
        "spatial_layout": layout,
        "n_values": int(point_values.size),
    })
    return PreparedSpatialField2D(
        spatial_layout=layout,
        points=points,
        point_x=points["x"].to_numpy(dtype=np.float64),
        point_y=points["y"].to_numpy(dtype=np.float64),
        point_values=point_values,
        point_fluctuations=point_fluctuations,
        summary=prepared_summary,
    )


def prepare_series(
    series: pd.DataFrame,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, dict[str, float | int]]:
    missing = {"x", "y"}.difference(series.columns)
    if missing:
        raise ValueError(f"series is missing columns: {sorted(missing)}")
    ordered = series.loc[:, ["x", "y"]].astype(np.float64).sort_values(
        "x", kind="mergesort"
    ).reset_index(drop=True)
    if len(ordered) < 3:
        raise ValueError("series must contain at least three observations")
    if not np.all(np.isfinite(ordered.to_numpy(dtype=np.float64))):
        raise ValueError("series coordinates and values must be finite")

    x = ordered["x"].to_numpy(dtype=np.float64)
    differences = np.diff(x)
    if np.any(differences <= 0.0):
        raise ValueError("x coordinates must be unique")

    values = ordered["y"].to_numpy(dtype=np.float64)
    mean = float(np.mean(values))
    fluctuations = values - mean
    summary: dict[str, float | int] = {
        "n_points": int(values.size),
        "x_min": float(x[0]),
        "x_max": float(x[-1]),
        "mean": mean,
        "std": float(np.std(values, ddof=1)),
        "variance": float(np.var(values, ddof=1)),
        "fluctuation_mean": float(np.mean(fluctuations)),
    }
    return ordered, values, fluctuations, summary


def regular_grid_lags(
    n_lags: int,
    lag_step: float,
    *,
    field_shape: tuple[int, int],
    spacing_x: float,
    spacing_y: float,
) -> list[float]:
    if isinstance(n_lags, bool) or not isinstance(n_lags, (int, np.integer)):
        raise ValueError("n_lags must be a positive integer")
    count = int(n_lags)
    step = float(lag_step)
    dx = float(spacing_x)
    dy = float(spacing_y)
    if count < 1:
        raise ValueError("n_lags must be a positive integer")
    if not np.isfinite(step) or step <= 0.0:
        raise ValueError("lag_step must be positive and finite")
    if len(field_shape) != 2 or min(field_shape) < 2:
        raise ValueError("field_shape must describe a 2-D field of at least 2 x 2")
    if not np.isfinite(dx) or dx <= 0.0 or not np.isfinite(dy) or dy <= 0.0:
        raise ValueError("spacing_x and spacing_y must be positive and finite")
    n_rows, n_cols = (int(value) for value in field_shape)
    maximum_distance = math.hypot((n_cols - 1) * dx, (n_rows - 1) * dy)
    requested_maximum = count * step
    tolerance = 1e-10 * max(1.0, maximum_distance, requested_maximum)
    if requested_maximum > maximum_distance + tolerance:
        raise ValueError(
            f"maximum nominal lag {requested_maximum:.4g} exceeds the grid's "
            f"maximum pair distance {maximum_distance:.4g}"
        )
    return [float(index * step) for index in range(1, count + 1)]


def compute_spatial_increment_moments(
    prepared: PreparedSpatialField2D,
    *,
    n_lags: int,
    lag_step: float,
    lag_tol: float,
    plot_lags: Iterable[float] = (),
    structure_orders: Iterable[float] = (),
    values: np.ndarray | None = None,
    active_mask: np.ndarray | None = None,
    regular_sampling_rate: float = 0.1,
    random_seed: int = 1234,
    verbose: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[float, np.ndarray]]:
    if not isinstance(prepared, PreparedSpatialField2D):
        raise TypeError("prepared must be a PreparedSpatialField2D instance")
    if isinstance(n_lags, bool) or not isinstance(n_lags, (int, np.integer)):
        raise ValueError("n_lags must be a positive integer")
    lag_count = int(n_lags)
    step = float(lag_step)
    tolerance = float(lag_tol)
    if lag_count < 1:
        raise ValueError("n_lags must be a positive integer")
    if not np.isfinite(step) or step <= 0.0:
        raise ValueError("lag_step must be positive and finite")
    if not np.isfinite(tolerance) or tolerance < 0.0:
        raise ValueError("lag_tol must be non-negative and finite")

    selected_values = (
        prepared.point_fluctuations
        if values is None
        else np.asarray(values, dtype=np.float64)
    )
    if selected_values.size != prepared.point_values.size:
        raise ValueError("values must contain one entry per prepared observation")
    if not np.all(np.isfinite(selected_values)):
        raise ValueError("values must contain only finite entries")

    if prepared.is_regular:
        if (
            prepared.grid_values is None
            or prepared.grid_fluctuations is None
            or prepared.x_axis is None
            or prepared.y_axis is None
        ):
            raise ValueError("prepared regular field is missing regular-grid data")
        grid_shape = prepared.grid_values.shape
        grid_values = np.asarray(selected_values, dtype=np.float64).reshape(grid_shape)
        if active_mask is None:
            grid_mask = None
        else:
            mask = np.asarray(active_mask, dtype=bool)
            if mask.size != prepared.point_values.size:
                raise ValueError(
                    "active_mask must contain one entry per prepared observation"
                )
            grid_mask = mask.reshape(grid_shape)
        lags = regular_grid_lags(
            lag_count,
            step,
            field_shape=grid_shape,
            spacing_x=float(prepared.summary["spacing_x"]),
            spacing_y=float(prepared.summary["spacing_y"]),
        )
        moments, structure_functions, raw_increments = (
            _compute_regular_2d_increment_moments(
                grid_values,
                lags,
                plot_lags,
                lag_tol=tolerance,
                spacing_x=float(prepared.summary["spacing_x"]),
                spacing_y=float(prepared.summary["spacing_y"]),
                sampling_rate=regular_sampling_rate,
                random_seed=random_seed,
                structure_orders=structure_orders,
                active_mask=grid_mask,
                verbose=verbose,
            )
        )
    else:
        point_mask = (
            None
            if active_mask is None
            else np.asarray(active_mask, dtype=bool).ravel()
        )
        if point_mask is not None and point_mask.size != prepared.point_values.size:
            raise ValueError(
                "active_mask must contain one entry per prepared observation"
            )
        moments, structure_functions, raw_increments = (
            _compute_point_2d_increment_moments(
                np.asarray(selected_values, dtype=np.float64).ravel(),
                prepared.point_x,
                prepared.point_y,
                n_lags=lag_count,
                lag_step=step,
                lag_tol=tolerance,
                plot_lags=plot_lags,
                structure_orders=structure_orders,
                active_mask=point_mask,
                verbose=verbose,
            )
        )

    required_columns = [
        "lag", "lag_mean", "M2DY", "M4DY", "excess_kurtosis", "N",
        "increments_stored",
    ]
    missing = set(required_columns).difference(moments.columns)
    if missing:
        raise ValueError(
            f"increment backend returned an incomplete table: {sorted(missing)}"
        )
    output = moments.loc[:, required_columns].copy()
    return output, structure_functions, raw_increments


def _method_b_residuals(
    theta: np.ndarray,
    m2y: float,
    m2dy: float,
    m4dy: float,
) -> np.ndarray:
    """Return the three dimensionless equation residuals of MOM_B system"""
    alpha, sigma_g, rho_g = [float(value) for value in theta]
    if sigma_g <= 0.0:
        return np.full(3, 1e6, dtype=np.float64)

    beta_sq = (2.0 - alpha) ** 2
    exp_beta = math.exp(beta_sq)
    exp_two_beta = math.exp(2.0 * beta_sq)
    denominator = exp_beta - rho_g
    if abs(denominator) <= 1e-14:
        return np.full(3, 1e6, dtype=np.float64)

    empirical_second_ratio = m2dy / (2.0 * m2y)
    empirical_fourth_ratio = m4dy / (m2dy * m2dy)
    model_second_ratio = 1.0 - rho_g / exp_beta
    model_fourth_ratio = 3.0 * exp_two_beta * (
        1.0 + 0.5 * ((exp_two_beta - 1.0) / denominator) ** 2
    )
    model_m2y = sigma_g * sigma_g * exp_two_beta
    return np.array(
        [
            model_m2y / m2y - 1.0,
            empirical_second_ratio - model_second_ratio,
            empirical_fourth_ratio - model_fourth_ratio,
        ],
        dtype=np.float64,
    )


def fit_method_b_lag(
    m2y: float,
    m2dy: float,
    m4dy: float,
    *,
    initial: Iterable[float] | None = None,
    alpha_bounds: tuple[float, float] = _MOM_B_ALPHA_BOUNDS,
    rho_bounds: tuple[float, float] = (
        -_RHO_G_MODEL_ABS_MAX,
        _RHO_G_MODEL_ABS_MAX,
    ),
    sigma_upper_factor: float = 2.0,
    max_nfev: int = 100000,
) -> dict[str, Any]:
    m2y, m2dy, m4dy = float(m2y), float(m2dy), float(m4dy)
    try:
        alpha_low, alpha_high = map(float, alpha_bounds)
    except (TypeError, ValueError) as exc:
        raise ValueError("alpha_bounds must contain two numeric values") from exc
    try:
        rho_low, rho_high = map(float, rho_bounds)
    except (TypeError, ValueError) as exc:
        raise ValueError("rho_bounds must contain two numeric values") from exc
    if not 0.0 < alpha_low < alpha_high <= _GSG_ALPHA_MAX:
        raise ValueError(
            f"MOM_B alpha bounds must satisfy 0 < lower < upper <= {_GSG_ALPHA_MAX}"
        )
    if not (
        -_RHO_G_MODEL_ABS_MAX
        <= rho_low
        < rho_high
        <= _RHO_G_MODEL_ABS_MAX
    ):
        raise ValueError(
            "MOM_B rho bounds must be increasing and lie within "
            f"[-{_RHO_G_MODEL_ABS_MAX}, {_RHO_G_MODEL_ABS_MAX}]"
        )
    try:
        upper_factor = float(sigma_upper_factor)
    except (TypeError, ValueError) as exc:
        raise ValueError("sigma_upper_factor must be positive and finite") from exc
    if not np.isfinite(upper_factor) or upper_factor <= 0.0:
        raise ValueError("sigma_upper_factor must be positive and finite")
    if (
        isinstance(max_nfev, bool)
        or not isinstance(max_nfev, (int, np.integer))
        or int(max_nfev) < 1
    ):
        raise ValueError("max_nfev must be a positive integer")
    iteration_limit = int(max_nfev)

    initial_values: tuple[float, float, float] | None = None
    if initial is not None:
        try:
            initial_sequence = tuple(map(float, initial))
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "initial must contain numeric alpha, sigmaG, and rhoG values"
            ) from exc
        if len(initial_sequence) != 3:
            raise ValueError("initial must contain exactly three values")
        initial_values = (
            initial_sequence[0],
            initial_sequence[1],
            initial_sequence[2],
        )
        if not all(np.isfinite(value) for value in initial_values):
            raise ValueError("initial values must be finite")
        if initial_values[1] <= 0.0:
            raise ValueError("initial sigmaG must be positive")

    if not all(np.isfinite(value) and value > 0.0 for value in (m2y, m2dy, m4dy)):
        return _failed_method_b_fit("invalid moments")

    field_std = math.sqrt(m2y)
    sigma_low = max(np.finfo(float).tiny, 1e-15 * field_std)
    sigma_high = max(10.0 * sigma_low, upper_factor * field_std)

    if initial_values is None:
        alpha0 = np.clip(1.75, alpha_low, alpha_high)
        beta_sq0 = (2.0 - alpha0) ** 2
        sigma0 = math.sqrt(max(m2y / math.exp(2.0 * beta_sq0), sigma_low**2))
        rho0 = math.exp(beta_sq0) * (1.0 - m2dy / (2.0 * m2y))
    else:
        alpha0, sigma0, rho0 = initial_values

    x0 = np.array(
        [
            np.clip(alpha0, alpha_low, alpha_high),
            np.clip(sigma0, sigma_low, sigma_high),
            np.clip(rho0, rho_low, rho_high),
        ]
    )
    try:
        result = least_squares(
            _method_b_residuals,
            x0,
            args=(m2y, m2dy, m4dy),
            bounds=(
                [alpha_low, sigma_low, rho_low],
                [alpha_high, sigma_high, rho_high],
            ),
            method="trf",
            max_nfev=iteration_limit,
            xtol=1e-12,
            ftol=1e-12,
            gtol=1e-12,
        )
    except Exception as exc:
        return _failed_method_b_fit(f"least_squares failed: {exc}")

    residuals = _method_b_residuals(result.x, m2y, m2dy, m4dy)
    finite_fit = bool(
        np.all(np.isfinite(result.x))
        and np.all(np.isfinite(residuals))
        and np.isfinite(result.cost)
    )
    return {
        "alpha": float(result.x[0]),
        "sigmaG": float(result.x[1]),
        "rhoG": float(result.x[2]),
        "fit_success": bool(result.success and finite_fit),
        "fit_cost": float(result.cost),
        "fit_resnorm": float(np.linalg.norm(residuals)),
        "fit_nfev": int(result.nfev),
        "fit_message": str(result.message),
    }


def _failed_method_b_fit(message: str) -> dict[str, Any]:
    return {
        "alpha": np.nan,
        "sigmaG": np.nan,
        "rhoG": np.nan,
        "fit_success": False,
        "fit_cost": np.nan,
        "fit_resnorm": np.nan,
        "fit_nfev": 0,
        "fit_message": message,
    }


def fit_method_b_by_lag(
    moments: pd.DataFrame,
    fluctuations: np.ndarray,
    *,
    initial_alpha_sigma: tuple[float, float] | None = None,
    **fit_options: Any,
) -> pd.DataFrame:
    required_columns = {"lag", "M2DY", "M4DY"}
    missing = required_columns.difference(moments.columns)
    if missing:
        raise ValueError(f"moments table is missing columns: {sorted(missing)}")

    values = np.asarray(fluctuations, dtype=np.float64).ravel()
    if values.size < 2 or not np.all(np.isfinite(values)):
        raise ValueError("fluctuations must contain at least two finite values")
    m2y = float(np.var(values, ddof=1))

    if "initial" in fit_options:
        raise ValueError(
            "use initial_alpha_sigma to configure the fixed MOM_B warm start"
        )
    if initial_alpha_sigma is None:
        method_a = fit_method_a(values).iloc[0]
        fixed_initial = (
            float(method_a["alpha"]),
            float(method_a["sigmaG"]),
        )
    else:
        try:
            initial_alpha, initial_sigma_g = map(float, initial_alpha_sigma)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "initial_alpha_sigma must contain numeric alpha and sigmaG values"
            ) from exc
        _validate_gsg_alpha(initial_alpha, label="initial alpha")
        if not np.isfinite(initial_sigma_g) or initial_sigma_g <= 0.0:
            raise ValueError("initial sigmaG must be positive and finite")
        fixed_initial = (initial_alpha, initial_sigma_g)

    rows: list[dict[str, Any]] = []
    for _, moment_row in moments.sort_values("lag").iterrows():
        m2dy = float(moment_row["M2DY"])
        initial_alpha, initial_sigma_g = fixed_initial
        initial_rho_g = (
            float(_rho_g_from_increment_second_moment(
                m2dy,
                alpha=initial_alpha,
                sigma_g=initial_sigma_g,
            ))
            if np.isfinite(m2dy)
            else 0.0
        )
        fit_initial = (
            initial_alpha,
            initial_sigma_g,
            initial_rho_g,
        )
        fit = fit_method_b_lag(
            m2y,
            m2dy,
            float(moment_row["M4DY"]),
            initial=fit_initial,
            **fit_options,
        )
        output_row = moment_row.to_dict()
        output_row.update(fit)
        output_row["M2Y"] = m2y
        rows.append(output_row)
    return pd.DataFrame(rows)


def summarize_stable_lags(
    method_b: pd.DataFrame,
    stable_lag_min: float,
    stable_lag_max: float,
) -> pd.DataFrame:
    try:
        lag_min = float(stable_lag_min)
        lag_max = float(stable_lag_max)
    except (TypeError, ValueError) as exc:
        raise ValueError("stable-lag bounds must be finite") from exc
    if not np.isfinite(lag_min) or not np.isfinite(lag_max):
        raise ValueError("stable-lag bounds must be finite")
    if lag_min > lag_max:
        raise ValueError("stable_lag_min must not exceed stable_lag_max")
    required = {"lag", "alpha", "sigmaG", "rhoG", "fit_success", "fit_resnorm"}
    missing = required.difference(method_b.columns)
    if missing:
        raise ValueError(f"MOM_B table is missing columns: {sorted(missing)}")

    selected = method_b[
        method_b["fit_success"].astype(bool)
        & method_b["lag"].between(lag_min, lag_max, inclusive="both")
        & np.isfinite(method_b["alpha"])
        & np.isfinite(method_b["sigmaG"])
        & np.isfinite(method_b["rhoG"])
        & np.isfinite(method_b["fit_resnorm"])
    ]
    if selected.empty:
        raise ValueError(
            "the selected stable-lag interval contains no successful MOM_B fits"
        )

    sigma_g2 = selected["sigmaG"].astype(float) ** 2
    summary = {
        "n_lags": int(len(selected)),
        "lag_min": float(selected["lag"].min()),
        "lag_max": float(selected["lag"].max()),
        "alpha_mean": float(selected["alpha"].mean()),
        "alpha_std": float(selected["alpha"].std(ddof=1)) if len(selected) > 1 else 0.0,
        "sigmaG2_mean": float(sigma_g2.mean()),
        "sigmaG2_std": float(sigma_g2.std(ddof=1)) if len(selected) > 1 else 0.0,
        "rhoG_min": float(selected["rhoG"].min()),
        "rhoG_max": float(selected["rhoG"].max()),
        "fit_resnorm_median": float(selected["fit_resnorm"].median()),
    }
    return pd.DataFrame([summary])


def build_gsg_lag_summary(
    moments: pd.DataFrame,
    method_b: pd.DataFrame,
) -> pd.DataFrame:
    moment_columns = ["lag", "M2DY", "M4DY", "excess_kurtosis", "N"]
    optional_lag_columns = ["lag_mean"] if "lag_mean" in moments.columns else []
    method_b_columns = ["lag", "alpha", "sigmaG", "rhoG", "fit_success", "fit_resnorm"]
    missing_moments = set(moment_columns).difference(moments.columns)
    if missing_moments:
        raise ValueError(f"moments table is missing columns: {sorted(missing_moments)}")
    missing_method_b = set(method_b_columns).difference(method_b.columns)
    if missing_method_b:
        raise ValueError(f"MOM_B table is missing columns: {sorted(missing_method_b)}")

    output = moments.loc[:, ["lag", *optional_lag_columns, *moment_columns[1:]]].copy()
    output["variogram"] = 0.5 * output["M2DY"].astype(float)
    output = output.merge(
        method_b.loc[:, method_b_columns],
        on="lag",
        how="left",
        validate="one_to_one",
    )
    return output.sort_values("lag").reset_index(drop=True)


_MOM_A_ALPHA_FALLBACK = _GSG_ALPHA_MAX


def _mom_a_sigmag_floor(data: np.ndarray) -> float:
    values = np.asarray(data, dtype=np.float64).ravel()
    values = values[np.isfinite(values)]
    variance = float(np.var(values, ddof=1)) if values.size > 1 else np.nan
    if np.isfinite(variance) and variance > 0.0:
        scale = math.sqrt(variance)
    else:
        scale = math.sqrt(float(np.mean(values**2))) if values.size else 0.0
    return max(
        float(np.finfo(np.float64).tiny),
        float(np.finfo(np.float64).eps) * scale,
    )


def fit_method_a(fluctuations: np.ndarray) -> pd.DataFrame:
    data = np.asarray(fluctuations, dtype=np.float64).ravel()
    if data.size < 2:
        raise ValueError("fluctuations must contain at least two observations")
    if not np.all(np.isfinite(data)):
        raise ValueError("fluctuations must contain only finite values")
    sigmag_floor = _mom_a_sigmag_floor(data)
    mean = float(np.mean(data))
    centered = data - mean
    variance_population = float(np.mean(centered**2))
    variance = float(np.var(centered, ddof=1))
    fourth_population = float(np.mean(centered**4))
    invalid = (
        not np.isfinite(variance)
        or variance <= 0.0
        or not np.isfinite(variance_population)
        or variance_population <= 0.0
        or not np.isfinite(fourth_population)
        or fourth_population <= 0.0
    )
    if invalid:
        raise ValueError(
            "fluctuations must have positive finite variance and fourth moment"
        )

    biased_kurtosis = fourth_population / variance_population**2
    fourth_moment = biased_kurtosis * variance**2
    ratio = fourth_moment / (3.0 * variance**2)
    if not np.isfinite(ratio) or ratio <= 0.0:
        raise ValueError("MOM_A moment ratio must be positive and finite")
    fallback = math.log(ratio) <= 0.0
    alpha = (
        _MOM_A_ALPHA_FALLBACK
        if fallback
        else _bounded_mom_a_alpha(2.0 - 0.5 * math.sqrt(math.log(ratio)))
    )
    sigma_g = math.sqrt(max(
        variance * math.exp(-2.0 * (2.0 - alpha) ** 2),
        sigmag_floor**2,
    ))
    return pd.DataFrame([{
        "N": int(data.size),
        "mean": mean,
        "M2Y": variance,
        "M4Y": fourth_moment,
        "ratio": ratio,
        "alpha": alpha,
        "sigmaG": sigma_g,
        "fallback": fallback,
    }])


def select_final_gsg_parameters(
    final_parameter_method: str,
    stable_summary: pd.DataFrame | None = None,
    method_a: pd.DataFrame | None = None,
) -> pd.DataFrame:
    method = str(final_parameter_method).strip().lower()
    if method not in {"mom_b", "mom_a"}:
        raise ValueError("FINAL_PARAMETER_METHOD must be 'mom_b' or 'mom_a'")

    if method == "mom_b":
        if stable_summary is None or stable_summary.shape[0] != 1:
            raise ValueError(
                "stable_summary must contain exactly one row when "
                "FINAL_PARAMETER_METHOD='mom_b'"
            )
        source = stable_summary.iloc[0]
        required = {
            "n_lags", "lag_min", "lag_max", "alpha_mean", "alpha_std",
            "sigmaG2_mean", "sigmaG2_std", "fit_resnorm_median",
        }
        missing = required.difference(source.index)
        if missing:
            raise ValueError(
                f"stable_summary is missing columns: {sorted(missing)}"
            )
        alpha = _validate_gsg_alpha(source["alpha_mean"], label="MOM_B alpha")
        sigma_g2 = float(source["sigmaG2_mean"])
        if not np.isfinite(sigma_g2) or sigma_g2 <= 0.0:
            raise ValueError("MOM_B sigmaG2 must be positive and finite")
        return pd.DataFrame([{
            "parameter_method": method,
            "alpha": alpha,
            "sigmaG": math.sqrt(sigma_g2),
            "sigmaG2": sigma_g2,
            "mom_b_n_lags": int(source["n_lags"]),
            "mom_b_lag_min": float(source["lag_min"]),
            "mom_b_lag_max": float(source["lag_max"]),
            "mom_b_alpha_std": float(source["alpha_std"]),
            "mom_b_sigmaG2_std": float(source["sigmaG2_std"]),
            "mom_b_fit_resnorm_median": float(source["fit_resnorm_median"]),
            "mom_a_ratio": np.nan,
            "mom_a_fallback": np.nan,
        }])

    if method_a is None or method_a.shape[0] != 1:
        raise ValueError(
            "method_a must contain exactly one row when "
            "FINAL_PARAMETER_METHOD='mom_a'"
        )
    source = method_a.iloc[0]
    required = {"alpha", "sigmaG", "ratio", "fallback"}
    missing = required.difference(source.index)
    if missing:
        raise ValueError(f"method_a is missing columns: {sorted(missing)}")
    alpha = _validate_gsg_alpha(source["alpha"], label="MOM_A alpha")
    sigma_g = float(source["sigmaG"])
    if not np.isfinite(sigma_g) or sigma_g <= 0.0:
        raise ValueError("MOM_A sigmaG must be positive and finite")
    return pd.DataFrame([{
        "parameter_method": method,
        "alpha": alpha,
        "sigmaG": sigma_g,
        "sigmaG2": sigma_g**2,
        "mom_b_n_lags": np.nan,
        "mom_b_lag_min": np.nan,
        "mom_b_lag_max": np.nan,
        "mom_b_alpha_std": np.nan,
        "mom_b_sigmaG2_std": np.nan,
        "mom_b_fit_resnorm_median": np.nan,
        "mom_a_ratio": (
            float(source["ratio"])
            if np.isfinite(source["ratio"])
            else np.nan
        ),
        "mom_a_fallback": bool(source["fallback"]),
    }])


def build_gsg_parameter_comparison(
    stable_summary: pd.DataFrame | None,
    method_a: pd.DataFrame,
    final_parameter_method: str,
) -> pd.DataFrame:
    method = str(final_parameter_method).strip().lower()
    if method not in {"mom_a", "mom_b"}:
        raise ValueError("FINAL_PARAMETER_METHOD must be 'mom_a' or 'mom_b'")
    if method_a.shape[0] != 1:
        raise ValueError("method_a must contain exactly one row")
    if stable_summary is None:
        if method == "mom_b":
            raise ValueError(
                "stable_summary is required when FINAL_PARAMETER_METHOD='mom_b'"
            )
    elif stable_summary.shape[0] != 1:
        raise ValueError("stable_summary must contain exactly one row")

    mom_a = method_a.iloc[0]
    required_mom_a = {"alpha", "sigmaG"}
    missing_mom_a = required_mom_a.difference(mom_a.index)
    if missing_mom_a:
        raise ValueError(f"method_a is missing columns: {sorted(missing_mom_a)}")
    mom_a_alpha = _validate_gsg_alpha(mom_a["alpha"], label="MOM_A alpha")
    mom_a_sigma_g = float(mom_a["sigmaG"])
    if not np.isfinite(mom_a_sigma_g) or mom_a_sigma_g <= 0.0:
        raise ValueError("MOM_A sigmaG must be positive and finite")
    rows = [
        {
            "method": "MOM_A",
            "alpha": mom_a_alpha,
            "alpha_std": np.nan,
            "sigmaG2": mom_a_sigma_g**2,
            "sigmaG2_std": np.nan,
            "selected": method == "mom_a",
        }
    ]
    if stable_summary is not None:
        stable = stable_summary.iloc[0]
        required_stable = {
            "alpha_mean", "alpha_std", "sigmaG2_mean", "sigmaG2_std",
        }
        missing_stable = required_stable.difference(stable.index)
        if missing_stable:
            raise ValueError(
                f"stable_summary is missing columns: {sorted(missing_stable)}"
            )
        stable_alpha = _validate_gsg_alpha(
            stable["alpha_mean"],
            label="MOM_B alpha",
        )
        stable_sigma_g2 = float(stable["sigmaG2_mean"])
        if not np.isfinite(stable_sigma_g2) or stable_sigma_g2 <= 0.0:
            raise ValueError("MOM_B sigmaG2 must be positive and finite")
        rows.append({
            "method": "MOM_B",
            "alpha": stable_alpha,
            "alpha_std": float(stable["alpha_std"]),
            "sigmaG2": stable_sigma_g2,
            "sigmaG2_std": float(stable["sigmaG2_std"]),
            "selected": method == "mom_b",
        })
    return pd.DataFrame(rows)


def build_final_lag_summary(
    moments: pd.DataFrame,
    final_parameters: pd.DataFrame,
    mom_b_lag_summary: pd.DataFrame | None = None,
) -> pd.DataFrame:
    if final_parameters.shape[0] != 1:
        raise ValueError("final_parameters must contain exactly one row")
    required_final = {"parameter_method", "alpha", "sigmaG"}
    missing_final = required_final.difference(final_parameters.columns)
    if missing_final:
        raise ValueError(
            f"final_parameters is missing columns: {sorted(missing_final)}"
        )
    method = str(final_parameters.iloc[0]["parameter_method"]).strip().lower()
    if method not in {"mom_b", "mom_a"}:
        raise ValueError("final parameter method must be 'mom_b' or 'mom_a'")
    required_moments = {"lag", "M2DY", "M4DY", "excess_kurtosis", "N"}
    missing_moments = required_moments.difference(moments.columns)
    if missing_moments:
        raise ValueError(f"moments table is missing columns: {sorted(missing_moments)}")

    optional_lag_columns = ["lag_mean"] if "lag_mean" in moments.columns else []
    output = moments.loc[:, [
        "lag",
        *optional_lag_columns,
        "M2DY",
        "M4DY",
        "excess_kurtosis",
        "N",
    ]].copy()
    output["variogram"] = 0.5 * output["M2DY"].astype(float)
    output["parameter_method"] = method
    alpha = _validate_gsg_alpha(
        final_parameters.iloc[0]["alpha"],
        label="final alpha",
    )
    sigma_g = float(final_parameters.iloc[0]["sigmaG"])
    if not np.isfinite(sigma_g) or sigma_g <= 0.0:
        raise ValueError("final sigmaG must be positive and finite")
    beta_factor = math.exp((2.0 - alpha) ** 2)
    if method == "mom_b":
        if mom_b_lag_summary is None:
            raise ValueError(
                "mom_b_lag_summary is required when parameter_method='mom_b'"
            )
        required_mom_b = {"lag", "rhoG", "fit_success"}
        missing_mom_b = required_mom_b.difference(mom_b_lag_summary.columns)
        if missing_mom_b:
            raise ValueError(
                f"MOM_B lag summary is missing columns: {sorted(missing_mom_b)}"
            )
        rho_by_lag = mom_b_lag_summary.loc[
            :, ["lag", "rhoG", "fit_success"]
        ].copy()
        rho_by_lag["rhoG"] = rho_by_lag["rhoG"].where(
            rho_by_lag["fit_success"].astype(bool),
            np.nan,
        )
        output = output.merge(
            rho_by_lag.loc[:, ["lag", "rhoG"]],
            on="lag",
            how="left",
            validate="one_to_one",
        )
        rho_g_raw = output["rhoG"].to_numpy(dtype=float)
        rho_g, rho_g_clipped = _clip_rho_g_for_model(rho_g_raw)
        output["rhoG_raw"] = rho_g_raw
        output["rhoG"] = rho_g
        output["rhoG_clipped"] = rho_g_clipped
    else:
        rho_g_raw = _rho_g_from_increment_second_moment(
            output["M2DY"].to_numpy(dtype=float),
            alpha=alpha,
            sigma_g=sigma_g,
        )
        rho_g, rho_g_clipped = _clip_rho_g_for_model(rho_g_raw)
        output["rhoG_raw"] = rho_g_raw
        output["rhoG"] = rho_g
        output["rhoG_clipped"] = rho_g_clipped
    output["model_variogram"] = sigma_g * sigma_g * beta_factor * (
        beta_factor - output["rhoG"].astype(float)
    )
    denominator = beta_factor - output["rhoG"].astype(float)
    exp_two_beta = math.exp(2.0 * (2.0 - alpha) ** 2)
    output["model_variable_excess_kurtosis"] = (
        gsg_model_variable_excess_kurtosis(alpha)
    )
    output["model_increment_excess_kurtosis"] = 3.0 * exp_two_beta * (
        1.0 + 0.5 * ((exp_two_beta - 1.0) / denominator) ** 2
    ) - 3.0
    return output.sort_values("lag").reset_index(drop=True)


def _canonical_structure_orders(orders: Iterable[float]) -> tuple[float, ...]:
    values = tuple(float(order) for order in orders)
    if not values:
        raise ValueError("structure-function orders must not be empty")
    if any(not np.isfinite(order) or order <= 0.0 for order in values):
        raise ValueError("structure-function orders must be positive and finite")
    for index, order in enumerate(values):
        if any(
            math.isclose(order, previous, rel_tol=1e-12)
            for previous in values[:index]
        ):
            raise ValueError("structure-function orders must not contain duplicates")
    return values


def build_empirical_structure_functions(
    structure_functions: pd.DataFrame,
    *,
    orders: Iterable[float],
) -> pd.DataFrame:
    order_values = _canonical_structure_orders(orders)
    required = {"lag", "N", "q", "Sq"}
    missing = required.difference(structure_functions.columns)
    if missing:
        raise ValueError(
            f"structure-function table is missing columns: {sorted(missing)}"
        )
    tables: list[pd.DataFrame] = []
    for order in order_values:
        selected = np.isclose(
            structure_functions["q"].to_numpy(dtype=float),
            order,
            rtol=1e-12,
            atol=0.0,
        )
        if not np.any(selected):
            raise ValueError(
                f"structure-function order q={order:g} was not accumulated"
            )
        table = structure_functions.loc[selected].copy()
        if table["lag"].duplicated().any():
            raise ValueError(
                f"structure-function order q={order:g} contains duplicate lags"
            )
        table["q"] = order
        table = table.rename(columns={"Sq": "empirical_Sq"})
        tables.append(table)
    return pd.concat(tables, ignore_index=True)


@lru_cache(maxsize=None)
def _gauss_hermite_rule(points: int) -> tuple[np.ndarray, np.ndarray]:
    """Return Hermite nodes and normalized weights (weights / sqrt(pi))."""
    count = _validate_gh_points(points)
    nodes, weights = np.polynomial.hermite.hermgauss(count)
    if not np.all(np.isfinite(nodes)) or not np.all(np.isfinite(weights)):
        raise ValueError(
            f"Gauss-Hermite quadrature with {count} points is not numerically finite"
        )
    normalized_weights = weights / math.sqrt(math.pi)
    nodes.setflags(write=False)
    normalized_weights.setflags(write=False)
    return nodes, normalized_weights


def gsg_model_structure_function(
    order: float,
    alpha: float,
    sigma_g: float,
    rho_g: np.ndarray | float,
    *,
    gh_points: int = _DEFAULT_GH_POINTS,
) -> np.ndarray:
    q = float(order)
    alpha_value = _validate_gsg_alpha(alpha)
    sigma_value = float(sigma_g)
    rho_values = np.asarray(rho_g, dtype=np.float64)
    if not np.isfinite(q) or q <= 0.0:
        raise ValueError("structure-function order must be positive and finite")
    if not np.isfinite(sigma_value) or sigma_value <= 0.0:
        raise ValueError("sigma_g must be positive and finite")

    nodes, weights = _gauss_hermite_rule(gh_points)
    subordinator = np.exp(math.sqrt(2.0) * (2.0 - alpha_value) * nodes)
    subordinator_sq = subordinator * subordinator
    radial_constant = subordinator_sq[:, None] + subordinator_sq[None, :]
    radial_product = subordinator[:, None] * subordinator[None, :]
    pair_weights = weights[:, None] * weights[None, :]
    prefactor = math.exp(
        0.5 * q * math.log(2.0)
        + float(gammaln(0.5 * (q + 1.0)))
        - 0.5 * math.log(math.pi)
        + q * math.log(sigma_value)
    )

    output = np.full(rho_values.shape, np.nan, dtype=np.float64)
    flat_rho = rho_values.ravel()
    flat_output = output.ravel()
    for index, rho in enumerate(flat_rho):
        if not np.isfinite(rho) or abs(float(rho)) > 1.0:
            continue
        radial_sq = np.maximum(
            radial_constant - 2.0 * float(rho) * radial_product,
            0.0,
        )
        value = prefactor * float(np.sum(pair_weights * radial_sq ** (0.5 * q)))
        flat_output[index] = value if np.isfinite(value) and value >= 0.0 else np.nan
    return output


def build_gsg_structure_function_summary(
    lag_summary: pd.DataFrame,
    sample_structure_functions: pd.DataFrame,
    *,
    alpha: float,
    sigma_g: float,
    orders: Iterable[float],
    gh_points: int = _DEFAULT_GH_POINTS,
) -> pd.DataFrame:
    required = {"lag", "rhoG", "model_variogram"}
    missing = required.difference(lag_summary.columns)
    if missing:
        raise ValueError(f"GSG lag summary is missing columns: {sorted(missing)}")
    if lag_summary["lag"].duplicated().any():
        raise ValueError("GSG lag summary contains duplicate lags")
    output = build_empirical_structure_functions(
        sample_structure_functions,
        orders=orders,
    )
    order_values = tuple(
        output["q"].drop_duplicates().to_numpy(dtype=float)
    )
    rho_by_lag = lag_summary.set_index("lag")["rhoG"].astype(float)
    variogram_by_lag = lag_summary.set_index("lag")["model_variogram"].astype(float)
    output["model_Sq"] = np.nan
    for order in order_values:
        selected = output["q"] == order
        if order == 2.0:
            output.loc[selected, "model_Sq"] = (
                2.0
                * output.loc[selected, "lag"]
                .map(variogram_by_lag)
                .to_numpy(dtype=float)
            )
            continue
        rho_values = output.loc[selected, "lag"].map(rho_by_lag).to_numpy(dtype=float)
        output.loc[selected, "model_Sq"] = gsg_model_structure_function(
            order, alpha, sigma_g, rho_values, gh_points=gh_points,
        )
    if "parameter_method" in lag_summary.columns:
        methods = (
            lag_summary["parameter_method"]
            .dropna()
            .astype(str)
            .str.lower()
            .unique()
        )
        if methods.size != 1:
            raise ValueError(
                "GSG lag summary must contain exactly one parameter method"
            )
        output.insert(0, "parameter_method", str(methods[0]))
    output["model_available"] = np.isfinite(output["model_Sq"])
    return output


def gsg_marginal_pdf(
    fluctuations: np.ndarray,
    alpha: float,
    sigma_g: float,
    *,
    gh_points: int = _DEFAULT_GH_POINTS,
    floor: float = 1e-300,
) -> np.ndarray:
    x = np.asarray(fluctuations, dtype=np.float64)
    if not np.all(np.isfinite(x)):
        raise ValueError("fluctuations must contain only finite values")
    beta = 2.0 - _validate_gsg_alpha(alpha)
    sigma_value = float(sigma_g)
    if not np.isfinite(sigma_value) or sigma_value <= 0.0:
        raise ValueError("sigma_g must be positive and finite")
    floor_value = float(floor)
    if not np.isfinite(floor_value) or floor_value <= 0.0:
        raise ValueError("floor must be positive and finite")

    nodes, normalized_weights = _gauss_hermite_rule(gh_points)
    local_sigma = sigma_value * np.exp(math.sqrt(2.0) * beta * nodes)
    output = np.empty_like(x, dtype=np.float64)
    normalizer = 1.0 / math.sqrt(2.0 * math.pi)
    for index, value in np.ndenumerate(x):
        densities = (
            normalizer
            * np.exp(-0.5 * (float(value) / local_sigma) ** 2)
            / local_sigma
        )
        pdf_value = float(np.sum(normalized_weights * densities))
        output[index] = (
            pdf_value
            if np.isfinite(pdf_value) and pdf_value > floor_value
            else floor_value
        )
    return output


def gsg_increment_pdf(
    increments: np.ndarray,
    alpha: float,
    sigma_g: float,
    rho_g: float,
    *,
    gh_points: int = _DEFAULT_GH_POINTS,
    rho_abs_max: float = _RHO_G_MODEL_ABS_MAX,
    floor: float = 1e-300,
) -> np.ndarray:
    x = np.asarray(increments, dtype=np.float64)
    if not np.all(np.isfinite(x)):
        raise ValueError("increments must contain only finite values")
    beta = 2.0 - _validate_gsg_alpha(alpha)
    sigma_value = float(sigma_g)
    if not np.isfinite(sigma_value) or sigma_value <= 0.0:
        raise ValueError("sigma_g must be positive and finite")
    floor_value = float(floor)
    if not np.isfinite(floor_value) or floor_value <= 0.0:
        raise ValueError("floor must be positive and finite")
    rho_limit = float(rho_abs_max)
    if not np.isfinite(rho_limit) or not 0.0 < rho_limit < 1.0:
        raise ValueError("rho_abs_max must be finite and lie in (0, 1)")
    rho_value = float(rho_g)
    if not np.isfinite(rho_value) or abs(rho_value) > rho_limit:
        raise ValueError(
            f"rho_g={rho_value:.4g} is outside the admissible PDF range "
            f"[-{rho_limit:.4g}, {rho_limit:.4g}]"
        )

    nodes, normalized_weights = _gauss_hermite_rule(gh_points)
    subordinator = np.exp(math.sqrt(2.0) * beta * nodes)
    radial_sq = (
        subordinator[:, None] ** 2
        + subordinator[None, :] ** 2
        - 2.0 * rho_value * subordinator[:, None] * subordinator[None, :]
    )
    radial = np.sqrt(np.maximum(radial_sq, 1e-30))
    mixture_weights = normalized_weights[:, None] * normalized_weights[None, :]
    local_sigma = sigma_value * radial
    output = np.empty_like(x, dtype=np.float64)
    normalizer = 1.0 / math.sqrt(2.0 * math.pi)
    for index, value in np.ndenumerate(x):
        densities = (
            normalizer
            * np.exp(-0.5 * (float(value) / local_sigma) ** 2)
            / local_sigma
        )
        pdf_value = float(np.sum(mixture_weights * densities))
        output[index] = (
            pdf_value
            if np.isfinite(pdf_value) and pdf_value > floor_value
            else floor_value
        )
    return output
