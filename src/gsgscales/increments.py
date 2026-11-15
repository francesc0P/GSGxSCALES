""" Computation of spatial/temporal increments and related moments."""

from __future__ import annotations

from collections.abc import Iterable
import math

from numba import njit
import numpy as np
import pandas as pd


_MOMENT_COLUMNS = ("M2DY", "M4DY")
_N_MOMENTS = len(_MOMENT_COLUMNS)
_FLOAT64_EPSILON = np.finfo(np.float64).eps


@njit(cache=True, inline="always")
def _lag_boundary_roundoff(
    distance: float,
    nominal_lag: float,
    lag_tol: float,
) -> float:
    scale = abs(distance)
    nominal_scale = abs(nominal_lag)
    tolerance_scale = abs(lag_tol)
    if nominal_scale > scale:
        scale = nominal_scale
    if tolerance_scale > scale:
        scale = tolerance_scale
    return 8.0 * _FLOAT64_EPSILON * scale


@njit(cache=True, inline="always")
def _closed_lag_window_contains(
    distance: float,
    nominal_lag: float,
    lag_tol: float,
) -> bool:
    roundoff = _lag_boundary_roundoff(distance, nominal_lag, lag_tol)
    return (
        nominal_lag - lag_tol - roundoff
        <= distance
        <= nominal_lag + lag_tol + roundoff
    )


@njit(cache=True, inline="always")
def _candidate_lag_numbers(
    distance: float,
    n_lags: int,
    lag_step: float,
    lag_tol: float,
) -> tuple[int, int]:
    roundoff = _lag_boundary_roundoff(distance, lag_step, lag_tol)
    first_lag = max(
        1,
        int(math.ceil((distance - lag_tol - roundoff) / lag_step)),
    )
    last_lag = min(
        n_lags,
        int(math.floor((distance + lag_tol + roundoff) / lag_step)),
    )
    return first_lag, last_lag


@njit(cache=True, inline="always")
def _accumulate_increment_statistics(
    moment_sums: np.ndarray,
    structure_sums: np.ndarray,
    structure_orders: np.ndarray,
    lag_index: int,
    increment: float,
    indicator_only: bool,
) -> None:
    square = increment * increment
    moment_sums[lag_index, 0] += square
    if indicator_only:
        return
    absolute = abs(increment)
    moment_sums[lag_index, 1] += square * square
    for order_index in range(structure_orders.size):
        order = structure_orders[order_index]
        if order != 2.0 and order != 4.0:
            structure_sums[lag_index, order_index] += absolute**order


@njit(cache=True, inline="always")
def _canonical_source_minus_target_2d(
    first_value: float,
    second_value: float,
    dx: float,
    dy: float,
) -> float:
    """Return source minus target with displacement in the positive half-plane:
    dy > 0, or dy = 0 and dx > 0.
    """
    if dy > 0.0 or (dy == 0.0 and dx > 0.0):
        return first_value - second_value
    return second_value - first_value


@njit(cache=True)
def _regular_2d_moment_kernel(
    field: np.ndarray,
    active_mask: np.ndarray,
    source_indices: np.ndarray,
    offset_dx: np.ndarray,
    offset_dy: np.ndarray,
    offset_distance: np.ndarray,
    structure_orders: np.ndarray,
    indicator_only: bool,
) -> tuple[int, float, np.ndarray, np.ndarray]:
    n_rows, n_cols = field.shape
    count = 0
    distance_sum = 0.0
    moment_sums = np.zeros((1, _N_MOMENTS), dtype=np.float64)
    structure_sums = np.zeros((1, structure_orders.size), dtype=np.float64)
    for flat_source in source_indices:
        source_row = flat_source // n_cols
        source_col = flat_source - source_row * n_cols
        source_value = field[source_row, source_col]
        for offset_index in range(offset_dx.size):
            target_row = source_row + offset_dy[offset_index]
            target_col = source_col + offset_dx[offset_index]
            if (
                0 <= target_row < n_rows
                and 0 <= target_col < n_cols
                and active_mask[target_row, target_col]
            ):
                increment = source_value - field[target_row, target_col]
                count += 1
                distance_sum += offset_distance[offset_index]
                _accumulate_increment_statistics(
                    moment_sums, structure_sums, structure_orders,
                    0, increment, indicator_only
                )
    return count, distance_sum, moment_sums[0], structure_sums[0]


@njit(cache=True)
def _regular_2d_raw_kernel(
    field: np.ndarray,
    active_mask: np.ndarray,
    source_indices: np.ndarray,
    offset_dx: np.ndarray,
    offset_dy: np.ndarray,
    n_increments: int,
) -> np.ndarray:
    n_rows, n_cols = field.shape
    output = np.empty(n_increments, dtype=np.float64)
    cursor = 0
    for flat_source in source_indices:
        source_row = flat_source // n_cols
        source_col = flat_source - source_row * n_cols
        source_value = field[source_row, source_col]
        for offset_index in range(offset_dx.size):
            target_row = source_row + offset_dy[offset_index]
            target_col = source_col + offset_dx[offset_index]
            if (
                0 <= target_row < n_rows
                and 0 <= target_col < n_cols
                and active_mask[target_row, target_col]
            ):
                output[cursor] = source_value - field[target_row, target_col]
                cursor += 1
    return output


@njit(cache=True)
def _point_1d_moment_kernel(
    values: np.ndarray,
    x: np.ndarray,
    active_mask: np.ndarray,
    n_lags: int,
    lag_step: float,
    lag_tol: float,
    structure_orders: np.ndarray,
    indicator_only: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    counts = np.zeros(n_lags, dtype=np.int64)
    distance_sums = np.zeros(n_lags, dtype=np.float64)
    moment_sums = np.zeros((n_lags, _N_MOMENTS), dtype=np.float64)
    structure_sums = np.zeros((n_lags, structure_orders.size), dtype=np.float64)
    maximum_nominal_lag = n_lags * lag_step
    maximum_distance = maximum_nominal_lag + lag_tol
    maximum_distance += _lag_boundary_roundoff(
        maximum_distance,
        maximum_nominal_lag,
        lag_tol,
    )
    for source in range(values.size - 1):
        if not active_mask[source]:
            continue
        source_value = values[source]
        source_x = x[source]
        for target in range(source + 1, values.size):
            distance = x[target] - source_x
            if distance > maximum_distance:
                break
            if not active_mask[target]:
                continue
            first_lag, last_lag = _candidate_lag_numbers(
                distance,
                n_lags,
                lag_step,
                lag_tol,
            )
            if first_lag > last_lag:
                continue
            increment = source_value - values[target]
            for lag_number in range(first_lag, last_lag + 1):
                lag_index = lag_number - 1
                nominal_lag = lag_number * lag_step
                if _closed_lag_window_contains(distance, nominal_lag, lag_tol):
                    counts[lag_index] += 1
                    distance_sums[lag_index] += distance
                    _accumulate_increment_statistics(
                        moment_sums, structure_sums, structure_orders,
                        lag_index, increment, indicator_only
                    )
    return counts, distance_sums, moment_sums, structure_sums


@njit(cache=True)
def _point_1d_raw_kernel(
    values: np.ndarray,
    x: np.ndarray,
    active_mask: np.ndarray,
    n_lags: int,
    lag_step: float,
    lag_tol: float,
    selected_positions: np.ndarray,
    starts: np.ndarray,
    n_increments: int,
) -> np.ndarray:
    output = np.empty(n_increments, dtype=np.float64)
    cursors = starts.copy()
    maximum_nominal_lag = n_lags * lag_step
    maximum_distance = maximum_nominal_lag + lag_tol
    maximum_distance += _lag_boundary_roundoff(
        maximum_distance,
        maximum_nominal_lag,
        lag_tol,
    )
    for source in range(values.size - 1):
        if not active_mask[source]:
            continue
        source_value = values[source]
        source_x = x[source]
        for target in range(source + 1, values.size):
            distance = x[target] - source_x
            if distance > maximum_distance:
                break
            if not active_mask[target]:
                continue
            first_lag, last_lag = _candidate_lag_numbers(
                distance,
                n_lags,
                lag_step,
                lag_tol,
            )
            if first_lag > last_lag:
                continue
            increment = source_value - values[target]
            for lag_number in range(first_lag, last_lag + 1):
                lag_index = lag_number - 1
                selected_position = selected_positions[lag_index]
                if selected_position < 0:
                    continue
                nominal_lag = lag_number * lag_step
                if _closed_lag_window_contains(distance, nominal_lag, lag_tol):
                    cursor = cursors[selected_position]
                    output[cursor] = increment
                    cursors[selected_position] += 1
    return output


@njit(cache=True)
def _point_2d_moment_kernel(
    values: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    active_mask: np.ndarray,
    n_lags: int,
    lag_step: float,
    lag_tol: float,
    structure_orders: np.ndarray,
    indicator_only: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    counts = np.zeros(n_lags, dtype=np.int64)
    distance_sums = np.zeros(n_lags, dtype=np.float64)
    moment_sums = np.zeros((n_lags, _N_MOMENTS), dtype=np.float64)
    structure_sums = np.zeros((n_lags, structure_orders.size), dtype=np.float64)
    maximum_nominal_lag = n_lags * lag_step
    maximum_distance = maximum_nominal_lag + lag_tol
    maximum_distance += _lag_boundary_roundoff(
        maximum_distance,
        maximum_nominal_lag,
        lag_tol,
    )
    maximum_distance_squared = maximum_distance * maximum_distance
    for source in range(values.size - 1):
        if not active_mask[source]:
            continue
        source_value = values[source]
        source_x = x[source]
        source_y = y[source]
        for target in range(source + 1, values.size):
            if not active_mask[target]:
                continue
            dx = x[target] - source_x
            dy = y[target] - source_y
            distance_squared = dx * dx + dy * dy
            if distance_squared == 0.0 or distance_squared > maximum_distance_squared:
                continue
            distance = math.sqrt(distance_squared)
            first_lag, last_lag = _candidate_lag_numbers(
                distance,
                n_lags,
                lag_step,
                lag_tol,
            )
            if first_lag > last_lag:
                continue
            increment = _canonical_source_minus_target_2d(
                source_value,
                values[target],
                dx,
                dy,
            )
            for lag_number in range(first_lag, last_lag + 1):
                lag_index = lag_number - 1
                nominal_lag = lag_number * lag_step
                if _closed_lag_window_contains(distance, nominal_lag, lag_tol):
                    counts[lag_index] += 1
                    distance_sums[lag_index] += distance
                    _accumulate_increment_statistics(
                        moment_sums, structure_sums, structure_orders,
                        lag_index, increment, indicator_only
                    )
    return counts, distance_sums, moment_sums, structure_sums


@njit(cache=True)
def _point_2d_raw_kernel(
    values: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    active_mask: np.ndarray,
    n_lags: int,
    lag_step: float,
    lag_tol: float,
    selected_positions: np.ndarray,
    starts: np.ndarray,
    n_increments: int,
) -> np.ndarray:
    output = np.empty(n_increments, dtype=np.float64)
    cursors = starts.copy()
    maximum_nominal_lag = n_lags * lag_step
    maximum_distance = maximum_nominal_lag + lag_tol
    maximum_distance += _lag_boundary_roundoff(
        maximum_distance,
        maximum_nominal_lag,
        lag_tol,
    )
    maximum_distance_squared = maximum_distance * maximum_distance
    for source in range(values.size - 1):
        if not active_mask[source]:
            continue
        source_value = values[source]
        source_x = x[source]
        source_y = y[source]
        for target in range(source + 1, values.size):
            if not active_mask[target]:
                continue
            dx = x[target] - source_x
            dy = y[target] - source_y
            distance_squared = dx * dx + dy * dy
            if distance_squared == 0.0 or distance_squared > maximum_distance_squared:
                continue
            distance = math.sqrt(distance_squared)
            first_lag, last_lag = _candidate_lag_numbers(
                distance,
                n_lags,
                lag_step,
                lag_tol,
            )
            if first_lag > last_lag:
                continue
            increment = _canonical_source_minus_target_2d(
                source_value,
                values[target],
                dx,
                dy,
            )
            for lag_number in range(first_lag, last_lag + 1):
                lag_index = lag_number - 1
                selected_position = selected_positions[lag_index]
                if selected_position < 0:
                    continue
                nominal_lag = lag_number * lag_step
                if _closed_lag_window_contains(distance, nominal_lag, lag_tol):
                    cursor = cursors[selected_position]
                    output[cursor] = increment
                    cursors[selected_position] += 1
    return output


def regular_grid_offsets(
    lag: float,
    lag_tol: float,
    *,
    spacing_x: float = 1.0,
    spacing_y: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    lag_value = float(lag)
    tolerance = float(lag_tol)
    dx_scale = float(spacing_x)
    dy_scale = float(spacing_y)
    if not np.isfinite(lag_value) or lag_value <= 0.0:
        raise ValueError("lag must be positive and finite")
    if not np.isfinite(tolerance) or tolerance < 0.0:
        raise ValueError("lag_tol must be non-negative and finite")
    if not np.isfinite(dx_scale) or dx_scale <= 0.0:
        raise ValueError("spacing_x must be positive and finite")
    if not np.isfinite(dy_scale) or dy_scale <= 0.0:
        raise ValueError("spacing_y must be positive and finite")

    lower = max(0.0, lag_value - tolerance)
    upper = lag_value + tolerance
    if not np.isfinite(upper):
        raise ValueError("lag + lag_tol must be finite")
    search_x_extent = upper / dx_scale
    search_y_extent = upper / dy_scale
    if not np.isfinite(search_x_extent) or not np.isfinite(search_y_extent):
        raise ValueError("lag window must be finite relative to the grid spacing")
    search_x = int(math.ceil(search_x_extent))
    search_y = int(math.ceil(search_y_extent))
    offsets: list[tuple[int, int, float]] = []
    for dy in range(-search_y, search_y + 1):
        for dx in range(-search_x, search_x + 1):
            if dy < 0 or (dy == 0 and dx <= 0):
                continue
            distance = math.hypot(dx * dx_scale, dy * dy_scale)
            scale = max(abs(distance), abs(lag_value), abs(tolerance))
            roundoff = 8.0 * _FLOAT64_EPSILON * scale
            if lower - roundoff <= distance <= upper + roundoff:
                offsets.append((dx, dy, distance))
    if not offsets:
        return (
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.float64),
        )
    array = np.asarray(offsets, dtype=np.float64)
    return (
        np.ascontiguousarray(array[:, 0], dtype=np.int64),
        np.ascontiguousarray(array[:, 1], dtype=np.int64),
        np.ascontiguousarray(array[:, 2], dtype=np.float64),
    )


def _finite_values(values: np.ndarray, *, dimensions: int, label: str) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != dimensions or not np.all(np.isfinite(array)):
        shape = "vector" if dimensions == 1 else "2-D array"
        raise ValueError(f"{label} must be a finite {shape}")
    return np.ascontiguousarray(array)


def _active_mask(mask: np.ndarray | None, shape: tuple[int, ...]) -> np.ndarray:
    output = (
        np.ones(shape, dtype=np.bool_)
        if mask is None
        else np.asarray(mask, dtype=np.bool_)
    )
    if output.shape != shape:
        raise ValueError("active_mask must match the values shape")
    if not np.any(output):
        raise ValueError("active_mask must contain at least one active observation")
    return np.ascontiguousarray(output)


def _positive_lags(lags: Iterable[float]) -> list[float]:
    output = [float(value) for value in lags]
    if not output or any(
        not np.isfinite(value) or value <= 0.0 for value in output
    ):
        raise ValueError("lags must contain positive finite values")
    if len(set(output)) != len(output):
        raise ValueError("lags must not contain duplicates")
    return output


def _structure_order_array(orders: Iterable[float]) -> np.ndarray:
    values = np.asarray([float(order) for order in orders], dtype=np.float64)
    if values.ndim != 1 or np.any(~np.isfinite(values)) or np.any(values <= 0.0):
        raise ValueError("structure_orders must contain positive finite values")
    for index, value in enumerate(values):
        if np.any(np.isclose(values[:index], value, rtol=1e-12, atol=0.0)):
            raise ValueError("structure_orders must not contain duplicates")
    return np.ascontiguousarray(values)


def _canonical_plot_lags(
    plot_lags: Iterable[float],
    available_lags: np.ndarray,
    *,
    atol: float,
) -> list[float]:
    output: list[float] = []
    for requested in (float(value) for value in plot_lags):
        if not np.isfinite(requested) or requested <= 0.0:
            raise ValueError("plot_lags must contain positive finite values")
        matches = available_lags[
            np.isclose(available_lags, requested, rtol=1e-10, atol=atol)
        ]
        if matches.size != 1:
            raise ValueError(f"plot lag {requested:.4g} is not an available lag")
        output.append(float(matches[0]))
    if len(set(output)) != len(output):
        raise ValueError("plot_lags must not contain duplicates")
    return output


def _normalized_moments(counts: np.ndarray, sums: np.ndarray) -> np.ndarray:
    normalized = np.full(sums.shape, np.nan, dtype=np.float64)
    valid = counts > 0
    normalized[valid] = sums[valid] / counts[valid, None]
    return normalized


def _moment_row(
    values: np.ndarray,
    count: int,
    *,
    indicator_only: bool = False,
) -> dict[str, float | int]:
    if indicator_only:
        return {"MI2": float(values[0]), "N": int(count)}
    row: dict[str, float | int] = {
        column: float(value) for column, value in zip(_MOMENT_COLUMNS, values)
    }
    m2 = float(row["M2DY"])
    m4 = float(row["M4DY"])
    row["excess_kurtosis"] = (
        m4 / (m2 * m2) - 3.0
        if np.isfinite(m2) and m2 > 0.0
        else np.nan
    )
    row["N"] = int(count)
    return row


def _structure_function_table(
    moments: pd.DataFrame,
    values: np.ndarray,
    orders: np.ndarray,
) -> pd.DataFrame:
    identity_columns = [
        column for column in (
            "lag", "lag_mean", "N",
        ) if column in moments.columns
    ]
    columns = [*identity_columns, "q", "Sq"]
    if orders.size == 0:
        return pd.DataFrame(columns=columns)
    tables: list[pd.DataFrame] = []
    for order_index, order in enumerate(orders):
        table = moments.loc[:, identity_columns].copy()
        table["q"] = float(order)
        if order == 2.0:
            table["Sq"] = moments["M2DY"].astype(float)
        elif order == 4.0:
            table["Sq"] = moments["M4DY"].astype(float)
        else:
            table["Sq"] = values[:, order_index]
        tables.append(table)
    return pd.concat(tables, ignore_index=True)


def _point_settings(
    n_lags: int,
    lag_step: float,
    lag_tol: float,
    plot_lags: Iterable[float],
) -> tuple[int, float, float, np.ndarray, list[float]]:
    if isinstance(n_lags, bool) or not isinstance(n_lags, (int, np.integer)):
        raise ValueError("n_lags must be a positive integer")
    count = int(n_lags)
    step = float(lag_step)
    tolerance = float(lag_tol)
    if count < 1:
        raise ValueError("n_lags must be a positive integer")
    if not np.isfinite(step) or step <= 0.0:
        raise ValueError("lag_step must be positive and finite")
    if not np.isfinite(tolerance) or tolerance < 0.0:
        raise ValueError("lag_tol must be non-negative and finite")
    maximum_lag = count * step
    maximum_distance = maximum_lag + tolerance
    if not np.isfinite(maximum_lag) or not np.isfinite(maximum_distance):
        raise ValueError("n_lags * lag_step + lag_tol must be finite")
    nominal = step * np.arange(1, count + 1, dtype=np.float64)
    selected = _canonical_plot_lags(
        plot_lags,
        nominal,
        atol=1e-12 * max(1.0, abs(step)),
    )
    return count, step, tolerance, nominal, selected


def _selected_raw_layout(
    nominal_lags: np.ndarray,
    selected_lags: list[float],
    counts: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    selected_indices = np.asarray(
        [int(np.flatnonzero(nominal_lags == lag)[0]) for lag in selected_lags],
        dtype=np.int64,
    )
    selected_positions = np.full(nominal_lags.size, -1, dtype=np.int64)
    for position, lag_index in enumerate(selected_indices):
        selected_positions[lag_index] = position
    selected_counts = counts[selected_indices]
    starts = np.zeros(selected_indices.size, dtype=np.int64)
    if starts.size > 1:
        starts[1:] = np.cumsum(selected_counts[:-1])
    return selected_indices, selected_positions, starts


def _split_raw(
    flat: np.ndarray,
    selected_lags: list[float],
    selected_indices: np.ndarray,
    starts: np.ndarray,
    counts: np.ndarray,
) -> dict[float, np.ndarray]:
    output: dict[float, np.ndarray] = {}
    for position, (lag, lag_index) in enumerate(zip(selected_lags, selected_indices)):
        start = int(starts[position])
        stop = start + int(counts[lag_index])
        output[lag] = np.asarray(flat[start:stop], dtype=np.float64)
    return output


def compute_regular_2d_increment_moments(
    values: np.ndarray,
    lags: Iterable[float],
    plot_lags: Iterable[float] = (),
    *,
    lag_tol: float = 0.5,
    spacing_x: float = 1.0,
    spacing_y: float = 1.0,
    sampling_rate: float = 0.1,
    random_seed: int = 1234,
    structure_orders: Iterable[float] = (),
    active_mask: np.ndarray | None = None,
    verbose: bool = False,
    _indicator_only: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[float, np.ndarray]]:
    """Return moment and structure-function tables and raw increments retained
    for plotting. Empty bins have N = 0 and NaN normalized statistics.
    """
    field = _finite_values(values, dimensions=2, label="values")
    if min(field.shape) < 2:
        raise ValueError("values must be a 2-D array of at least 2 x 2")
    mask = _active_mask(active_mask, field.shape)
    lag_values = _positive_lags(lags)
    lag_array = np.asarray(lag_values, dtype=np.float64)
    selected = _canonical_plot_lags(plot_lags, lag_array, atol=0.0)
    selected_set = set(selected)
    rate = float(sampling_rate)
    if not 0.0 < rate <= 1.0:
        raise ValueError("sampling_rate must be in (0, 1]")
    if (
        isinstance(random_seed, bool)
        or not isinstance(random_seed, (int, np.integer))
        or int(random_seed) < 0
    ):
        raise ValueError("random_seed must be a non-negative integer")
    seed = int(random_seed)

    active_indices = np.flatnonzero(mask.ravel()).astype(np.int64)
    sample_count = min(
        active_indices.size,
        max(1, int(math.floor(active_indices.size * rate))),
    )
    if sample_count == active_indices.size:
        source_indices = active_indices
    else:
        rng = np.random.default_rng(seed)
        source_indices = np.asarray(
            rng.choice(active_indices, size=sample_count, replace=False),
            dtype=np.int64,
        )
    source_indices = np.ascontiguousarray(source_indices)

    indicator_only = bool(_indicator_only)
    order_array = _structure_order_array(()) if indicator_only else _structure_order_array(
        structure_orders
    )
    rows: list[dict[str, float | int | bool]] = []
    structure_values: list[np.ndarray] = []
    raw: dict[float, np.ndarray] = {}
    for lag in lag_values:
        dx, dy, distances = regular_grid_offsets(
            lag,
            lag_tol,
            spacing_x=spacing_x,
            spacing_y=spacing_y,
        )
        count, distance_sum, moment_sums, structure_sums = _regular_2d_moment_kernel(
            field,
            mask,
            source_indices,
            dx,
            dy,
            distances,
            order_array,
            indicator_only,
        )
        moment_values = (
            moment_sums / count if count > 0 else np.full(_N_MOMENTS, np.nan)
        )
        structure_values.append(
            structure_sums / count
            if count > 0
            else np.full(order_array.size, np.nan)
        )
        lag_mean = distance_sum / count if count > 0 else np.nan
        store = lag in selected_set
        row = {
            "lag": lag,
            "lag_mean": lag_mean,
            **_moment_row(moment_values, count, indicator_only=indicator_only),
            "sampling_rate": rate,
            "increments_stored": store,
        }
        rows.append(row)
        if store:
            raw[lag] = _regular_2d_raw_kernel(
                field,
                mask,
                source_indices,
                dx,
                dy,
                count,
            )
        if verbose:
            storage = "increments stored" if store else "moments only"
            mean_text = f"{lag_mean:.4g}" if np.isfinite(lag_mean) else "-"
            print(f"lag={lag:.4g}, mean lag={mean_text}: N={count}, {storage}")
    moment_table = pd.DataFrame(rows)
    structure_array = np.asarray(structure_values, dtype=np.float64).reshape(
        len(rows), order_array.size
    )
    structure_table = _structure_function_table(
        moment_table, structure_array, order_array
    )
    return moment_table, structure_table, raw


def compute_point_1d_increment_moments(
    values: np.ndarray,
    x: np.ndarray,
    *,
    n_lags: int,
    lag_step: float,
    lag_tol: float,
    plot_lags: Iterable[float] = (),
    structure_orders: Iterable[float] = (),
    active_mask: np.ndarray | None = None,
    verbose: bool = False,
    _indicator_only: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[float, np.ndarray]]:
    """Return moment and structure-function tables and raw increments retained
    for plotting. Empty bins have N = 0 and NaN normalized statistics.
    """
    series = _finite_values(values, dimensions=1, label="values")
    coordinates = _finite_values(x, dimensions=1, label="x")
    if series.size < 2 or coordinates.size != series.size:
        raise ValueError("values and x must have the same length of at least 2")
    if np.any(np.diff(coordinates) <= 0.0):
        raise ValueError("x coordinates must be strictly increasing and unique")
    mask = _active_mask(active_mask, series.shape)
    count, step, tolerance, nominal, selected = _point_settings(
        n_lags,
        lag_step,
        lag_tol,
        plot_lags,
    )
    indicator_only = bool(_indicator_only)
    order_array = _structure_order_array(()) if indicator_only else _structure_order_array(
        structure_orders
    )
    counts, distance_sums, moment_sums, structure_sums = _point_1d_moment_kernel(
        series,
        coordinates,
        mask,
        count,
        step,
        tolerance,
        order_array,
        indicator_only,
    )
    moments = _normalized_moments(counts, moment_sums)
    structures = _normalized_moments(counts, structure_sums)
    selected_set = set(selected)
    rows: list[dict[str, float | int | bool]] = []
    for lag_index, lag in enumerate(nominal):
        lag_value = float(lag)
        lag_mean = (
            distance_sums[lag_index] / counts[lag_index]
            if counts[lag_index] > 0
            else np.nan
        )
        store = lag_value in selected_set
        row = {
            "lag": lag_value,
            "lag_mean": lag_mean,
            **_moment_row(
                moments[lag_index],
                int(counts[lag_index]),
                indicator_only=indicator_only,
            ),
            "increments_stored": store,
        }
        rows.append(row)
        if verbose:
            storage = "increments stored" if store else "moments only"
            mean_text = f"{lag_mean:.4g}" if np.isfinite(lag_mean) else "-"
            print(f"lag={lag_value:.4g}, mean lag={mean_text}: N={row['N']}, {storage}")

    raw: dict[float, np.ndarray] = {}
    if selected:
        selected_indices, selected_positions, starts = _selected_raw_layout(
            nominal,
            selected,
            counts,
        )
        flat = _point_1d_raw_kernel(
            series,
            coordinates,
            mask,
            count,
            step,
            tolerance,
            selected_positions,
            starts,
            int(np.sum(counts[selected_indices])),
        )
        raw = _split_raw(flat, selected, selected_indices, starts, counts)
    moment_table = pd.DataFrame(rows)
    structure_table = _structure_function_table(moment_table, structures, order_array)
    return moment_table, structure_table, raw


def compute_point_2d_increment_moments(
    values: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    *,
    n_lags: int,
    lag_step: float,
    lag_tol: float,
    plot_lags: Iterable[float] = (),
    structure_orders: Iterable[float] = (),
    active_mask: np.ndarray | None = None,
    verbose: bool = False,
    _indicator_only: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[float, np.ndarray]]:
    """Return moment and structure-function tables and raw increments retained
    for plotting. Empty bins have N = 0 and NaN normalized statistics.
    """
    point_values = _finite_values(values, dimensions=1, label="values")
    x_values = _finite_values(x, dimensions=1, label="x")
    y_values = _finite_values(y, dimensions=1, label="y")
    if (
        point_values.size < 2
        or x_values.size != point_values.size
        or y_values.size != point_values.size
    ):
        raise ValueError("values, x, and y must have the same length of at least 2")
    coordinates = np.column_stack((x_values, y_values))
    if np.unique(coordinates, axis=0).shape[0] != point_values.size:
        raise ValueError("x and y coordinates must define unique point locations")
    mask = _active_mask(active_mask, point_values.shape)
    count, step, tolerance, nominal, selected = _point_settings(
        n_lags,
        lag_step,
        lag_tol,
        plot_lags,
    )
    indicator_only = bool(_indicator_only)
    order_array = _structure_order_array(()) if indicator_only else _structure_order_array(
        structure_orders
    )
    counts, distance_sums, moment_sums, structure_sums = _point_2d_moment_kernel(
        point_values,
        x_values,
        y_values,
        mask,
        count,
        step,
        tolerance,
        order_array,
        indicator_only,
    )
    moments = _normalized_moments(counts, moment_sums)
    structures = _normalized_moments(counts, structure_sums)
    selected_set = set(selected)
    rows: list[dict[str, float | int | bool]] = []
    for lag_index, lag in enumerate(nominal):
        lag_value = float(lag)
        lag_mean = (
            distance_sums[lag_index] / counts[lag_index]
            if counts[lag_index] > 0
            else np.nan
        )
        store = lag_value in selected_set
        row = {
            "lag": lag_value,
            "lag_mean": lag_mean,
            **_moment_row(
                moments[lag_index],
                int(counts[lag_index]),
                indicator_only=indicator_only,
            ),
            "increments_stored": store,
        }
        rows.append(row)
        if verbose:
            storage = "increments stored" if store else "moments only"
            mean_text = f"{lag_mean:.4g}" if np.isfinite(lag_mean) else "-"
            print(f"lag={lag_value:.4g}, mean lag={mean_text}: N={row['N']}, {storage}")

    raw: dict[float, np.ndarray] = {}
    if selected:
        selected_indices, selected_positions, starts = _selected_raw_layout(
            nominal,
            selected,
            counts,
        )
        flat = _point_2d_raw_kernel(
            point_values,
            x_values,
            y_values,
            mask,
            count,
            step,
            tolerance,
            selected_positions,
            starts,
            int(np.sum(counts[selected_indices])),
        )
        raw = _split_raw(flat, selected, selected_indices, starts, counts)
    moment_table = pd.DataFrame(rows)
    structure_table = _structure_function_table(moment_table, structures, order_array)
    return moment_table, structure_table, raw
