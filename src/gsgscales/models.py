"""
The classes in this module coordinate the existing numerical helpers without
reimplementing their mathematical operations.  **fit** prepares observations
and estimates MOM_A parameters, **analyze** computes lagwise statistics and
performs MOM_B estimation, and **finalize** selects MOM_A directly or applies
user-confirmed MOM_B stable lag ranges.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
import json
from dataclasses import dataclass, field, fields, replace
from importlib.metadata import PackageNotFoundError, version as distribution_version
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

import numpy as np
import pandas as pd

from . import gsg, gsg_mix
from .classification import TERMINATION_MODE_COLLAPSE
from .increments import compute_point_1d_increment_moments
from .pdf_tables import gaussian_reference_pdf, histogram_pdf, pdf_curve_table


_UNSET = object()


@dataclass(frozen=True)
class _PreparedObservations:

    dimension: int
    data: pd.DataFrame
    values: np.ndarray
    fluctuations: np.ndarray
    summary: dict[str, Any]
    spatial: gsg.PreparedSpatialField2D | None
    preparation_order: np.ndarray


def _positive_integer(value: int, *, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be a positive integer")
    result = int(value)
    if result < 1:
        raise ValueError(f"{name} must be a positive integer")
    return result


def _nonnegative_integer(value: int, *, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be a non-negative integer")
    result = int(value)
    if result < 0:
        raise ValueError(f"{name} must be a non-negative integer")
    return result


def _positive_float(value: float, *, name: str) -> float:
    result = float(value)
    if not np.isfinite(result) or result <= 0.0:
        raise ValueError(f"{name} must be positive and finite")
    return result


def _nonnegative_float(value: float, *, name: str) -> float:
    result = float(value)
    if not np.isfinite(result) or result < 0.0:
        raise ValueError(f"{name} must be non-negative and finite")
    return result


def _positive_values(
    values: Iterable[float],
    *,
    name: str,
    allow_empty: bool = False,
) -> tuple[float, ...]:
    result = tuple(float(value) for value in values)
    if not result and not allow_empty:
        raise ValueError(f"{name} must not be empty")
    if any(not np.isfinite(value) or value <= 0.0 for value in result):
        raise ValueError(f"{name} must contain positive finite values")
    for index, value in enumerate(result):
        if np.any(np.isclose(result[:index], value, rtol=1e-12, atol=0.0)):
            raise ValueError(f"{name} must not contain numerical duplicates")
    return result


def _canonical_spatial_layout(value: str) -> str:
    if not isinstance(value, str):
        raise ValueError("spatial_layout must be 'regular' or 'irregular'")
    layout = value.strip().lower()
    if layout not in {"regular", "irregular"}:
        raise ValueError("spatial_layout must be 'regular' or 'irregular'")
    return layout


def _canonical_choice(
    value: str,
    *,
    name: str,
    choices: tuple[str, ...],
) -> str:
    if not isinstance(value, str):
        options = ", ".join(repr(choice) for choice in choices)
        raise ValueError(f"{name} must be one of {options}")
    result = value.strip().lower()
    if result not in choices:
        options = ", ".join(repr(choice) for choice in choices)
        raise ValueError(f"{name} must be one of {options}")
    return result


def _unit_interval_float(value: float, *, name: str) -> float:
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must lie in (0, 1]")
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must lie in (0, 1]") from exc
    if not np.isfinite(result) or not 0.0 < result <= 1.0:
        raise ValueError(f"{name} must lie in (0, 1]")
    return result


def _optional_positive_float(value: float | None, *, name: str) -> float | None:
    if value is None:
        return None
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be positive and finite or None")
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"{name} must be positive and finite or None"
        ) from exc
    if not np.isfinite(result) or result <= 0.0:
        raise ValueError(f"{name} must be positive and finite or None")
    return result


def _validated_mom_b_options(value: Any) -> dict[str, Any]:
    try:
        options = dict(value)
    except (TypeError, ValueError) as exc:
        raise ValueError("mom_b_options must be a mapping") from exc
    if any(not isinstance(name, str) for name in options):
        raise ValueError("mom_b_options keys must be strings")
    reserved = sorted(options.keys() & {"initial", "initial_alpha_sigma"})
    if reserved:
        raise ValueError(
            f"mom_b_options cannot set {', '.join(reserved)}; "
            "MOM_B initialization is provided by MOM_A"
        )
    return options


def _binary_seed_mask(values: Any, *, name: str) -> np.ndarray:
    array = np.asarray(values)
    if array.dtype.kind == "b":
        return np.ascontiguousarray(array.ravel(), dtype=bool)
    if array.dtype.kind not in "iuf":
        raise ValueError(f"{name} must contain only booleans or numeric 0/1")
    numeric = np.asarray(array, dtype=np.float64).ravel()
    if (
        not np.all(np.isfinite(numeric))
        or np.any((numeric != 0.0) & (numeric != 1.0))
    ):
        raise ValueError(f"{name} must contain only booleans or numeric 0/1")
    return np.ascontiguousarray(numeric, dtype=bool)


def _lag_analysis_configuration(
    *,
    n_lags: int,
    lag_step: float,
    lag_tolerance: float,
    plot_lags: Iterable[float],
) -> tuple[int, float, float, tuple[float, ...]]:
    count = _positive_integer(n_lags, name="n_lags")
    step = _positive_float(lag_step, name="lag_step")
    tolerance = _nonnegative_float(
        lag_tolerance, name="lag_tolerance",
    )
    try:
        maximum_lag = count * step
        maximum_distance = maximum_lag + tolerance
    except OverflowError as exc:
        raise ValueError(
            "n_lags * lag_step + lag_tolerance must be finite"
        ) from exc
    if not np.isfinite(maximum_lag) or not np.isfinite(maximum_distance):
        raise ValueError("n_lags * lag_step + lag_tolerance must be finite")
    requested_lags = _positive_values(
        plot_lags,
        name="plot_lags",
        allow_empty=True,
    )
    if not requested_lags:
        return count, step, tolerance, ()
    nominal_lags = step * np.arange(1, count + 1, dtype=np.float64)
    absolute_tolerance = 1e-12 * max(1.0, abs(step))
    resolved: list[float] = []
    missing: list[float] = []
    for requested in requested_lags:
        matches = nominal_lags[np.isclose(
            nominal_lags,
            requested,
            rtol=1e-10,
            atol=absolute_tolerance,
        )]
        if matches.size != 1:
            missing.append(requested)
            continue
        lag = float(matches[0])
        if lag in resolved:
            raise ValueError("plot_lags must not resolve to duplicate lag bins")
        resolved.append(lag)
    if missing:
        values = ", ".join(f"{value:.4g}" for value in missing)
        raise ValueError(
            f"plot_lags contains values that are not generated nominal lags: {values}"
        )
    return count, step, tolerance, tuple(resolved)


def _validate_regular_lag_extent(
    model: Any,
    *,
    n_lags: int,
    lag_step: float,
) -> None:
    prepared = getattr(model, "prepared_spatial_", None)
    if (
        getattr(model, "dimension_", None) != 2
        or prepared is None
        or not prepared.is_regular
    ):
        return
    gsg.regular_grid_lags(
        n_lags,
        lag_step,
        field_shape=prepared.grid_values.shape,
        spacing_x=float(prepared.summary["spacing_x"]),
        spacing_y=float(prepared.summary["spacing_y"]),
    )


def _coordinates_and_values(
    coordinates: np.ndarray | pd.DataFrame,
    values: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray]:
    if isinstance(coordinates, pd.DataFrame):
        frame = coordinates.copy()
        if not frame.columns.is_unique:
            raise ValueError("coordinate table must have unique column labels")
        if values is None:
            if {"x", "y", "value"}.issubset(frame.columns):
                coordinate_values = frame.loc[:, ["x", "y"]].to_numpy(dtype=float)
                observed = frame["value"].to_numpy(dtype=float)
            elif {"x", "y"}.issubset(frame.columns) and frame.shape[1] == 2:
                coordinate_values = frame.loc[:, ["x"]].to_numpy(dtype=float)
                observed = frame["y"].to_numpy(dtype=float)
            else:
                raise ValueError(
                    "when values is omitted, coordinates must be an x,y series "
                    "or an x,y,value point table"
                )
        else:
            if "x" not in frame:
                raise ValueError("coordinate table must contain x or x,y columns")
            coordinate_columns = ["x", "y"] if "y" in frame else ["x"]
            coordinate_values = frame.loc[:, coordinate_columns].to_numpy(dtype=float)
            observed = np.asarray(values, dtype=float).ravel()
    else:
        coordinate_values = np.asarray(coordinates, dtype=float)
        if coordinate_values.ndim == 1:
            coordinate_values = coordinate_values[:, None]
        if values is None:
            raise ValueError("values must be supplied with array coordinates")
        observed = np.asarray(values, dtype=float).ravel()

    if coordinate_values.ndim != 2 or coordinate_values.shape[1] not in {1, 2}:
        raise ValueError("coordinates must have shape (N,), (N, 1), or (N, 2)")
    if coordinate_values.shape[0] != observed.size:
        raise ValueError("coordinates and values must contain the same number of rows")
    if observed.size < 3:
        raise ValueError("at least three observations are required")
    if not np.all(np.isfinite(coordinate_values)) or not np.all(np.isfinite(observed)):
        raise ValueError("coordinates and values must be finite")
    return np.ascontiguousarray(coordinate_values), np.ascontiguousarray(observed)


def _prepare_observations(
    coordinates: np.ndarray | pd.DataFrame,
    values: np.ndarray | None,
    *,
    spatial_layout: str,
) -> _PreparedObservations:
    coordinate_values, observed = _coordinates_and_values(coordinates, values)
    dimension = int(coordinate_values.shape[1])
    if dimension == 1:
        preparation_order = np.argsort(
            coordinate_values[:, 0],
            kind="stable",
        )
        table = pd.DataFrame({"x": coordinate_values[:, 0], "y": observed})
        ordered, prepared_values, fluctuations, summary = gsg.prepare_series(table)
        return _PreparedObservations(
            dimension=dimension,
            data=ordered,
            values=prepared_values,
            fluctuations=fluctuations,
            summary=dict(summary),
            spatial=None,
            preparation_order=np.asarray(preparation_order, dtype=np.int64),
        )

    layout = _canonical_spatial_layout(spatial_layout)
    preparation_order = (
        np.lexsort((coordinate_values[:, 0], coordinate_values[:, 1]))
        if layout == "regular"
        else np.arange(observed.size, dtype=np.int64)
    )
    table = pd.DataFrame({
        "x": coordinate_values[:, 0],
        "y": coordinate_values[:, 1],
        "value": observed,
    })
    prepared = gsg.prepare_spatial_field_2d(table, spatial_layout=layout)
    return _PreparedObservations(
        dimension=dimension,
        data=prepared.points,
        values=prepared.point_values,
        fluctuations=prepared.point_fluctuations,
        summary=dict(prepared.summary),
        spatial=prepared,
        preparation_order=np.asarray(preparation_order, dtype=np.int64),
    )


def _central_moment_table(
    components: Iterable[tuple[str, np.ndarray]],
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    labels: set[str] = set()
    for raw_label, values in components:
        label = str(raw_label).strip()
        if not label:
            raise ValueError("component labels must be non-empty")
        if label in labels:
            raise ValueError(f"duplicate component label: {label}")
        labels.add(label)
        data = np.asarray(values, dtype=np.float64).ravel()
        if data.size == 0:
            raise ValueError(f"{label} must contain at least one value")
        if not np.all(np.isfinite(data)):
            raise ValueError(f"{label} must contain only finite values")
        mean = float(np.mean(data))
        centered = data - mean
        m2 = float(np.mean(centered**2))
        m3 = float(np.mean(centered**3))
        m4 = float(np.mean(centered**4))
        valid_variance = np.isfinite(m2) and m2 > 0.0
        excess_kurtosis = float(m4 / m2**2 - 3.0) if valid_variance else np.nan
        rows.append({
            "label": label,
            "N": int(data.size),
            "mean": mean,
            "M2Y": m2,
            "M3Y": m3,
            "M4Y": m4,
            "skewness": float(m3 / m2**1.5) if valid_variance else np.nan,
            "excess_kurtosis": excess_kurtosis,
        })
    if not rows:
        raise ValueError("components must contain at least one named value array")
    return pd.DataFrame(rows)


def _validate_plot_lag_support(
    plot_lags: tuple[float, ...],
    tables: Iterable[tuple[str, pd.DataFrame]],
) -> None:
    unavailable: dict[str, list[float]] = {}
    for label, table in tables:
        missing_columns = {"lag", "N"}.difference(table.columns)
        if missing_columns:
            raise ValueError(
                f"{label} increment table is missing columns: "
                f"{sorted(missing_columns)}"
            )
        available_lags = np.asarray(
            _positive_values(
                table["lag"].to_numpy(dtype=float),
                name=f"{label} increment-table lags",
            ),
            dtype=np.float64,
        )
        missing: list[float] = []
        for lag in plot_lags:
            matches = np.flatnonzero(
                np.isclose(
                    available_lags,
                    lag,
                    rtol=1e-10,
                    atol=1e-12 * max(1.0, abs(lag)),
                )
            )
            count = (
                float(table.iloc[int(matches[0])]["N"])
                if matches.size == 1
                else np.nan
            )
            if matches.size != 1 or not np.isfinite(count) or count <= 0.0:
                missing.append(float(lag))
        if missing:
            unavailable[label] = missing
    if unavailable:
        raise ValueError(
            f"N=0 or unavailable at selected plot lags: {unavailable}. "
            "Adjust plot_lags or lag_tolerance and rerun analyze()."
        )


def _validate_gsg_mix_plot_lag_ranges(
    plot_lags: tuple[float, ...],
    selection: gsg_mix.SpatialModeLagSelection,
) -> None:
    unavailable: dict[str, list[float]] = {}
    for label, supported in (
        ("mode_1", selection.mode_1_lags),
        ("mode_2", selection.mode_2_lags),
    ):
        available = np.asarray(supported, dtype=np.float64)
        missing = [
            float(lag)
            for lag in plot_lags
            if not np.any(np.isclose(
                available,
                lag,
                rtol=1e-10,
                atol=1e-12 * max(1.0, abs(lag)),
            ))
        ]
        if missing:
            unavailable[label] = missing
    if unavailable:
        raise ValueError(
            f"plot_lags exceed the resolved mode lag ranges: {unavailable}"
        )


def _selected_lag_bounds(
    method_b: pd.DataFrame,
    selected_lags: Iterable[float],
    *,
    label: str,
) -> tuple[tuple[float, ...], float, float]:
    """Require at least two successful finite fits and every such fit within
    the selected closed interval; return lags and interval bounds.
    """
    requested = _positive_values(selected_lags, name=f"{label} stable_lags")
    if len(requested) < 2:
        raise ValueError(f"{label} stable_lags must contain at least two lags")
    required = {"lag", "alpha", "sigmaG", "rhoG", "fit_success", "fit_resnorm"}
    missing = required.difference(method_b.columns)
    if missing:
        raise ValueError(
            f"{label} MOM_B table is missing columns: {sorted(missing)}"
        )
    available = np.asarray(
        _positive_values(
            method_b["lag"].to_numpy(dtype=float),
            name=f"{label} MOM_B lags",
        ),
        dtype=np.float64,
    )
    successful_finite = (
        method_b["fit_success"].astype(bool).to_numpy()
        & np.isfinite(method_b["alpha"].to_numpy(dtype=float))
        & np.isfinite(method_b["sigmaG"].to_numpy(dtype=float))
        & np.isfinite(method_b["rhoG"].to_numpy(dtype=float))
        & np.isfinite(method_b["fit_resnorm"].to_numpy(dtype=float))
    )
    selected_indices: list[int] = []
    for lag in requested:
        matches = np.flatnonzero(
            np.isclose(
                available,
                lag,
                rtol=1e-10,
                atol=1e-12 * max(1.0, abs(lag)),
            )
        )
        if matches.size != 1:
            raise ValueError(
                f"{label} stable lag {lag:.4g} is not uniquely available"
            )
        index = int(matches[0])
        if index in selected_indices:
            raise ValueError(f"{label} stable_lags must resolve to distinct rows")
        if not successful_finite[index]:
            raise ValueError(
                f"{label} stable lag {lag:.4g} is not a successful finite "
                "MOM_B fit"
            )
        selected_indices.append(index)

    lag_min = float(np.min(available[selected_indices]))
    lag_max = float(np.max(available[selected_indices]))
    interval_indices = np.flatnonzero(
        successful_finite & (available >= lag_min) & (available <= lag_max)
    )
    omitted_indices = sorted(set(interval_indices).difference(selected_indices))
    if omitted_indices:
        omitted = [float(available[index]) for index in omitted_indices]
        raise ValueError(
            f"{label} stable_lags must contain every successful finite MOM_B "
            f"lag in the closed interval; missing: {omitted}"
        )

    canonical = tuple(float(available[index]) for index in interval_indices)
    return canonical, lag_min, lag_max


def _json_compatible(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        if not np.isfinite(value):
            raise ValueError(
                f"non-finite float is not JSON-compatible: {value}"
            )
        return value
    if isinstance(value, np.generic):
        return _json_compatible(value.item())
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {
            str(key): _json_compatible(item)
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [_json_compatible(item) for item in value]
    if isinstance(value, np.ndarray):
        return [_json_compatible(item) for item in value.tolist()]
    raise TypeError(f"value of type {type(value).__name__} is not JSON-compatible")


def _model_configuration(model: Any) -> dict[str, Any]:
    return {
        definition.name: _json_compatible(getattr(model, definition.name))
        for definition in fields(model)
        if definition.init
    }


def _fit_configuration(model: Any, dimension: int) -> dict[str, Any]:
    configuration: dict[str, Any] = {}
    if dimension == 2:
        configuration["spatial_layout"] = _canonical_spatial_layout(
            model.spatial_layout,
        )
    if isinstance(model, GSGMIX):
        config = gsg_mix.GSGMixConfig(
            max_reps=model.max_reps,
            random_seed=model.random_seed,
            classifier_gh_points=model.classifier_gh_points,
        )
        configuration.update(
            max_reps=config.max_reps,
            random_seed=config.random_seed,
            classifier_gh_points=config.classifier_gh_points,
        )
    return configuration


def _check_fit_configuration(model: Any) -> None:
    current = _fit_configuration(model, model.dimension_)
    changed = [
        name for name, value in current.items()
        if value != model._fit_configuration_[name]
    ]
    if changed:
        raise RuntimeError(
            f"fit settings changed: {', '.join(changed)}; call fit() again"
        )


def _software_metadata() -> dict[str, str]:
    try:
        package_version = distribution_version("gsgscales")
    except PackageNotFoundError:
        package_version = "0+unknown"
    return {"name": "gsgscales", "version": package_version}


def _metadata_configuration(
    model_configuration: dict[str, Any],
    *,
    plot_lags: Iterable[float] | None,
) -> dict[str, Any]:
    configuration = _json_compatible(model_configuration)
    if plot_lags is None:
        return configuration

    selected = _positive_values(
        plot_lags,
        name="plot_lags",
        allow_empty=True,
    )
    if not selected:
        configuration["plot_lags"] = []
        return configuration
    available = np.asarray(
        _positive_values(
            configuration.get("plot_lags", ()),
            name="stored plot_lags",
            allow_empty=True,
        ),
        dtype=np.float64,
    )
    if available.size == 0:
        raise ValueError("model configuration does not contain stored plot lags")
    resolved: list[float] = []
    missing: list[float] = []
    for lag in selected:
        matches = np.flatnonzero(np.isclose(
            available,
            lag,
            rtol=1e-10,
            atol=1e-12 * max(1.0, abs(lag)),
        ))
        if matches.size != 1:
            missing.append(lag)
        else:
            matched = float(available[matches[0]])
            if any(np.isclose(
                matched,
                previous,
                rtol=1e-10,
                atol=1e-12 * max(1.0, abs(matched)),
            ) for previous in resolved):
                raise ValueError("plot_lags must not contain duplicates")
            resolved.append(matched)
    if missing:
        values = ", ".join(f"{value:.4g}" for value in missing)
        raise ValueError(
            f"plot_lags contains values that were not stored during analysis: {values}"
        )
    configuration["plot_lags"] = resolved
    return configuration


def _stored_sample_structure_functions(
    structure_functions: pd.DataFrame,
) -> pd.DataFrame:
    required = {"lag", "N", "q", "empirical_Sq"}
    missing = required.difference(structure_functions.columns)
    if missing:
        raise ValueError(
            f"structure-function table is missing columns: {sorted(missing)}"
        )
    optional = ["lag_mean"] if "lag_mean" in structure_functions.columns else []
    return structure_functions.loc[
        :, ["lag", *optional, "N", "q", "empirical_Sq"]
    ].rename(columns={"empirical_Sq": "Sq"}).copy()


def _data_metadata(
    prepared_data: pd.DataFrame,
    data_summary: dict[str, Any],
) -> dict[str, Any]:
    dimension = 2 if "value" in prepared_data.columns else 1
    spatial_layout = (
        str(data_summary.get("spatial_layout", "irregular"))
        if dimension == 2
        else "coordinate_1d"
    )
    return {
        "dimension": dimension,
        "spatial_layout": spatial_layout,
        "n_observations": int(len(prepared_data)),
    }


def _export_result_metadata(
    metadata: dict[str, Any],
    output_path: str | Path,
    *,
    overwrite: bool,
) -> Path:
    path = Path(output_path)
    if path.exists() and not overwrite:
        raise FileExistsError(f"analysis metadata already exists: {path}")
    payload = (
        json.dumps(_json_compatible(metadata), indent=2, allow_nan=False)
        + "\n"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as stream:
            temporary_path = Path(stream.name)
            stream.write(payload)
        temporary_path.replace(path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
    return path


def _export_result_tables(
    tables: dict[str, pd.DataFrame],
    directory: str | Path,
    *,
    overwrite: bool,
) -> dict[str, Path]:
    output_directory = Path(directory)
    paths = {
        name: output_directory / f"{name}.csv"
        for name in tables
    }
    if not overwrite:
        existing = [path for path in paths.values() if path.exists()]
        if existing:
            listed = ", ".join(str(path) for path in existing)
            raise FileExistsError(f"result table already exists: {listed}")

    output_directory.mkdir(parents=True, exist_ok=True)
    temporary_paths: dict[str, Path] = {}
    try:
        for name, table in tables.items():
            with NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                newline="",
                dir=output_directory,
                prefix=f".{paths[name].name}.",
                suffix=".tmp",
                delete=False,
            ) as stream:
                temporary_paths[name] = Path(stream.name)
                table.to_csv(stream, index=False)
        for name, temporary_path in temporary_paths.items():
            temporary_path.replace(paths[name])
    finally:
        for temporary_path in temporary_paths.values():
            temporary_path.unlink(missing_ok=True)
    return paths


def _pdf_table_settings(
    bins: int,
    min_count: int,
    grid_points: int,
    gh_points: int,
) -> tuple[int, int, int, int]:
    bin_count = _positive_integer(bins, name="bins")
    minimum_count = _positive_integer(min_count, name="min_count")
    grid_count = _positive_integer(grid_points, name="grid_points")
    if grid_count < 2:
        raise ValueError("grid_points must be at least 2")
    quadrature_count = gsg._validate_gh_points(gh_points)
    return bin_count, minimum_count, grid_count, quadrature_count


def _observed_values(prepared_data: pd.DataFrame) -> np.ndarray:
    column = "value" if "value" in prepared_data else "y"
    if column not in prepared_data:
        raise ValueError("prepared data must contain a value or y column")
    return prepared_data[column].to_numpy(dtype=np.float64)


def _retained_pdf_lag(
    lag: float,
    raw_increments: dict[float, np.ndarray],
) -> float:
    requested = _positive_float(lag, name="lag")
    matches = [
        float(available)
        for available in raw_increments
        if np.isclose(
            float(available), requested,
            rtol=1e-10, atol=1e-12 * max(1.0, abs(requested)),
        )
    ]
    if len(matches) != 1:
        raise ValueError(
            f"lag {requested:.4g} is not uniquely available among retained "
            "raw increments; include it in plot_lags before analyze()"
        )
    return matches[0]


def _pdf_lag_row(table: pd.DataFrame, lag: float, *, label: str) -> pd.Series:
    matches = np.flatnonzero(np.isclose(
        table["lag"].to_numpy(dtype=np.float64),
        lag,
        rtol=1e-10,
        atol=1e-12 * max(1.0, abs(lag)),
    ))
    if matches.size != 1:
        raise ValueError(f"{label} has no unique row for lag {lag:.4g}")
    return table.iloc[int(matches[0])]


def _result_pdf_table(
    values: np.ndarray,
    *,
    component: str,
    parameter_method: str,
    model: Callable[[np.ndarray], np.ndarray] | None,
    gaussian_reference: bool,
    bins: int,
    min_count: int,
    grid_points: int,
    lag: float = np.nan,
    lag_mean: float = np.nan,
) -> pd.DataFrame:
    sample = np.asarray(values, dtype=np.float64).ravel()
    if sample.size == 0 or not np.all(np.isfinite(sample)):
        raise ValueError("PDF sample must contain finite observations")
    centers, density, counts, keep, edges = histogram_pdf(
        sample, bins=bins, min_count=min_count,
    )
    grid = np.linspace(edges[0], edges[-1], grid_points)
    model_values = model(grid) if model is not None else None
    gaussian_values = (
        gaussian_reference_pdf(grid, sample) if gaussian_reference else None
    )
    output = pdf_curve_table(
        component, centers, density, counts, keep, grid, model_values,
        gaussian_pdf_values=gaussian_values, lag=lag, lag_mean=lag_mean,
    ).rename(columns={"label": "component"})
    output.insert(0, "parameter_method", parameter_method)
    output.insert(4, "model_available", model is not None)
    return output


@dataclass(frozen=True)
class GSGAnalysisResult:

    parameter_method: str
    final_parameters: pd.DataFrame
    parameter_comparison: pd.DataFrame
    mom_a_parameters: pd.DataFrame
    mom_b_parameters: pd.DataFrame
    mom_b_stable_summary: pd.DataFrame
    moments_variable: pd.DataFrame
    moments_increments: pd.DataFrame
    lag_summary: pd.DataFrame
    structure_functions: pd.DataFrame
    raw_increments: dict[float, np.ndarray]
    prepared_data: pd.DataFrame
    data_summary: dict[str, Any]
    model_configuration: dict[str, Any]

    def variable_pdf_table(
        self,
        *,
        bins: int = 80,
        min_count: int = 1,
        grid_points: int = 400,
        gh_points: int = gsg._DEFAULT_GH_POINTS,
    ) -> pd.DataFrame:
        """Return sample, model, and Gaussian-reference PDF rows for
        mean-removed observations.
        """
        bins, min_count, grid_points, gh_points = _pdf_table_settings(
            bins, min_count, grid_points, gh_points,
        )
        fluctuations = (
            _observed_values(self.prepared_data)
            - float(self.data_summary["mean"])
        )
        final = self.final_parameters.iloc[0]
        return _result_pdf_table(
            fluctuations,
            component=(
                "full_field" if "value" in self.prepared_data else "full_series"
            ),
            parameter_method=self.parameter_method,
            model=lambda grid: gsg.gsg_marginal_pdf(
                grid, float(final["alpha"]), float(final["sigmaG"]),
                gh_points=gh_points,
            ),
            gaussian_reference=True,
            bins=bins,
            min_count=min_count,
            grid_points=grid_points,
        )

    def increment_pdf_table(
        self,
        lag: float,
        *,
        bins: int = 80,
        min_count: int = 1,
        grid_points: int = 400,
        gh_points: int = gsg._DEFAULT_GH_POINTS,
    ) -> pd.DataFrame:
        """Return sample and available model PDF rows at a lag retained through
        plot_lags. Unavailable model curves are omitted; sample rows remain.
        """
        bins, min_count, grid_points, gh_points = _pdf_table_settings(
            bins, min_count, grid_points, gh_points,
        )
        selected_lag = _retained_pdf_lag(lag, self.raw_increments)
        row = _pdf_lag_row(self.lag_summary, selected_lag, label="GSG lag summary")
        rho_g = float(row["rhoG"])
        final = self.final_parameters.iloc[0]
        model = (
            (
                lambda grid: gsg.gsg_increment_pdf(
                    grid, float(final["alpha"]), float(final["sigmaG"]), rho_g,
                    gh_points=gh_points,
                )
            )
            if np.isfinite(rho_g)
            else None
        )
        return _result_pdf_table(
            self.raw_increments[selected_lag],
            component=(
                "full_field" if "value" in self.prepared_data else "full_series"
            ),
            parameter_method=self.parameter_method,
            model=model,
            gaussian_reference=True,
            bins=bins,
            min_count=min_count,
            grid_points=grid_points,
            lag=selected_lag,
            lag_mean=float(row.get("lag_mean", np.nan)),
        )

    def reevaluate_structure_functions(
        self,
        *,
        gh_points: int,
    ) -> "GSGAnalysisResult":
        count = gsg._validate_gh_points(
            gh_points, label="structure_gh_points",
        )
        if self.final_parameters.shape[0] != 1:
            raise ValueError("final_parameters must contain exactly one row")
        final = self.final_parameters.iloc[0]
        orders = tuple(
            self.structure_functions["q"].drop_duplicates().to_numpy(dtype=float)
        )
        structure_functions = gsg.build_gsg_structure_function_summary(
            self.lag_summary,
            _stored_sample_structure_functions(self.structure_functions),
            alpha=float(final["alpha"]),
            sigma_g=float(final["sigmaG"]),
            orders=orders,
            gh_points=count,
        )
        configuration = dict(self.model_configuration)
        configuration["structure_gh_points"] = count
        return replace(
            self,
            structure_functions=structure_functions,
            model_configuration=configuration,
        )

    def metadata(
        self,
        *,
        plot_lags: Iterable[float] | None = None,
        pdf_settings: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Return analysis metadata. Settings must be JSON-compatible and are
        copied into the output.
        """
        stable_range: list[float] | None = None
        if not self.mom_b_stable_summary.empty:
            stable = self.mom_b_stable_summary.iloc[0]
            stable_range = [float(stable["lag_min"]), float(stable["lag_max"])]
        metadata = {
            "software": _software_metadata(),
            "model": "GSG",
            "configuration": _metadata_configuration(
                self.model_configuration, plot_lags=plot_lags,
            ),
            "analysis": {
                "parameter_method": str(self.parameter_method),
                "mom_b_stable_range": stable_range,
            },
            "data": _data_metadata(self.prepared_data, self.data_summary),
        }
        if pdf_settings is not None:
            metadata["pdf_settings"] = _json_compatible(pdf_settings)
        return metadata

    def export_metadata(
        self,
        output_path: str | Path,
        *,
        overwrite: bool = True,
        plot_lags: Iterable[float] | None = None,
        pdf_settings: dict[str, Any] | None = None,
    ) -> Path:
        return _export_result_metadata(
            self.metadata(plot_lags=plot_lags, pdf_settings=pdf_settings),
            output_path,
            overwrite=bool(overwrite),
        )

    def tables(self) -> dict[str, pd.DataFrame]:
        final_method = str(self.parameter_method)
        variable_moments = self.moments_variable.loc[:, [
            "N", "M2Y", "M3Y", "M4Y", "skewness", "excess_kurtosis",
        ]].copy()
        increment_moments = self.lag_summary.loc[:, [
            "parameter_method", "lag", "lag_mean", "N", "M2DY", "M4DY",
            "excess_kurtosis",
        ]].copy()
        variogram = self.lag_summary.loc[:, [
            "parameter_method", "lag", "lag_mean", "N", "variogram",
            "model_variogram",
        ]].rename(columns={"variogram": "empirical_variogram"}).copy()
        structure_functions = self.structure_functions.loc[:, [
            "parameter_method", "lag", "lag_mean", "N", "q",
            "empirical_Sq", "model_Sq",
        ]].copy()
        rho_g = self.lag_summary.loc[:, [
            "parameter_method", "lag", "lag_mean", "N", "rhoG_raw", "rhoG",
            "rhoG_clipped",
        ]].copy()

        sample_variable_excess = float(
            self.moments_variable.iloc[0]["excess_kurtosis"]
        )
        excess_kurtosis = self.lag_summary.loc[:, [
            "lag", "lag_mean", "N", "model_variable_excess_kurtosis",
            "excess_kurtosis", "model_increment_excess_kurtosis",
        ]].rename(columns={
            "excess_kurtosis": "sample_increment_excess_kurtosis",
        }).copy()
        excess_kurtosis.insert(
            3, "sample_variable_excess_kurtosis", sample_variable_excess,
        )
        component = "field" if "value" in self.prepared_data.columns else "series"
        excess_kurtosis.insert(0, "component", component)

        mom_a = self.mom_a_parameters.loc[:, [
            "N", "M2Y", "M4Y", "ratio", "alpha", "fallback",
        ]].copy()
        mom_a.insert(
            5,
            "sigmaG2",
            self.mom_a_parameters["sigmaG"].to_numpy(dtype=float) ** 2,
        )
        mom_a["selected_for_model"] = final_method == "mom_a"

        mom_b = self.mom_b_parameters.loc[:, [
            "lag", "lag_mean", "alpha", "rhoG", "fit_success",
        ]].copy()
        mom_b.insert(
            3,
            "sigmaG2",
            self.mom_b_parameters["sigmaG"].to_numpy(dtype=float) ** 2,
        )
        stable_interval = np.zeros(len(mom_b), dtype=bool)
        if not self.mom_b_stable_summary.empty:
            stable = self.mom_b_stable_summary.iloc[0]
            lag_min = float(stable["lag_min"])
            lag_max = float(stable["lag_max"])
            stable_interval = mom_b["lag"].between(lag_min, lag_max).to_numpy()
        mom_b["stable_interval"] = stable_interval
        successful_finite_fit = (
            mom_b["fit_success"].astype(bool)
            & np.isfinite(mom_b["alpha"])
            & np.isfinite(mom_b["sigmaG2"])
            & np.isfinite(mom_b["rhoG"])
            & np.isfinite(self.mom_b_parameters["fit_resnorm"])
        )
        mom_b["selected_for_parameter_estimate"] = (
            (final_method == "mom_b")
            & mom_b["stable_interval"]
            & successful_finite_fit
        )
        mom_b["selected_for_model"] = (
            (final_method == "mom_b") & successful_finite_fit
        )
        final_parameters = self.final_parameters.drop(
            columns=["mom_b_fit_resnorm_median"], errors="ignore",
        ).copy()
        stable_summary = self.mom_b_stable_summary.drop(
            columns=["fit_resnorm_median"], errors="ignore",
        ).copy()

        return {
            "moments_variable": variable_moments,
            "moments_increments": increment_moments,
            "variogram": variogram,
            "structure_functions": structure_functions,
            "rhoG": rho_g,
            "excess_kurtosis": excess_kurtosis,
            "final_parameters": final_parameters,
            "parameter_comparison": self.parameter_comparison.copy(),
            "mom_a_parameters": mom_a,
            "mom_b_parameters": mom_b,
            "mom_b_stable_summary": stable_summary,
        }

    def export_tables(
        self,
        directory: str | Path,
        *,
        overwrite: bool = True,
    ) -> dict[str, Path]:
        return _export_result_tables(
            self.tables(), directory, overwrite=bool(overwrite),
        )


@dataclass
class GSGLagAnalysis:

    model: "GSG"
    moments: pd.DataFrame
    sample_structure_functions: pd.DataFrame
    raw_increments: dict[float, np.ndarray]
    mom_b_parameters: pd.DataFrame
    mom_b_lag_summary: pd.DataFrame
    model_configuration: dict[str, Any]

    def finalize(
        self,
        *,
        parameter_method: str,
        stable_lags: Iterable[float] | None = None,
    ) -> GSGAnalysisResult:
        """Return GSGAnalysisResult using MOM_A or MOM_B."""
        if getattr(self.model, "analysis_", None) is not self:
            raise RuntimeError(
                "this lag analysis is no longer current; call analyze() again"
            )
        _check_fit_configuration(self.model)
        if self.model.configuration() != self.model_configuration:
            raise RuntimeError(
                "model configuration changed after analyze(); call analyze() again"
            )
        method = str(parameter_method).strip().lower()
        if method not in {"mom_a", "mom_b"}:
            raise ValueError("parameter_method must be 'mom_a' or 'mom_b'")

        stable_summary: pd.DataFrame | None = None
        if stable_lags is not None:
            _, lag_min, lag_max = _selected_lag_bounds(
                self.mom_b_parameters, stable_lags, label="MOM_B",
            )
            stable_summary = gsg.summarize_stable_lags(
                self.mom_b_parameters, lag_min, lag_max,
            )
            if int(stable_summary.iloc[0]["n_lags"]) < 2:
                raise ValueError(
                    "the stable range must contain at least two successful MOM_B fits"
                )
        elif method == "mom_b":
            raise ValueError("stable_lags are required when parameter_method='mom_b'")

        final_parameters = gsg.select_final_gsg_parameters(
            method, stable_summary, self.model.mom_a_parameters_,
        )
        comparison = gsg.build_gsg_parameter_comparison(
            stable_summary, self.model.mom_a_parameters_, method,
        )
        lag_summary = gsg.build_final_lag_summary(
            self.moments, final_parameters, self.mom_b_lag_summary,
        )
        final = final_parameters.iloc[0]
        structure_functions = gsg.build_gsg_structure_function_summary(
            lag_summary,
            self.sample_structure_functions,
            alpha=float(final["alpha"]),
            sigma_g=float(final["sigmaG"]),
            orders=self.model_configuration["structure_orders"],
            gh_points=int(self.model_configuration["structure_gh_points"]),
        )
        variable_moments = _central_moment_table([
            ("series" if self.model.dimension_ == 1 else "field", self.model.values_),
        ])
        stable_summary_output = (
            stable_summary
            if stable_summary is not None
            else pd.DataFrame(columns=[
                "n_lags", "lag_min", "lag_max", "alpha_mean", "alpha_std",
                "sigmaG2_mean", "sigmaG2_std", "rhoG_min", "rhoG_max",
                "fit_resnorm_median",
            ])
        )
        result = GSGAnalysisResult(
            parameter_method=str(final["parameter_method"]),
            final_parameters=final_parameters,
            parameter_comparison=comparison,
            mom_a_parameters=self.model.mom_a_parameters_.copy(),
            mom_b_parameters=self.mom_b_parameters.copy(),
            mom_b_stable_summary=stable_summary_output,
            moments_variable=variable_moments,
            moments_increments=self.moments.copy(),
            lag_summary=lag_summary,
            structure_functions=structure_functions,
            raw_increments={
                lag: increments.copy()
                for lag, increments in self.raw_increments.items()
            },
            prepared_data=self.model.data_.copy(),
            data_summary=dict(self.model.data_summary_),
            model_configuration=_json_compatible(self.model_configuration),
        )
        self.model.result_ = result
        return result


@dataclass
class GSG:

    n_lags: int
    lag_step: float
    lag_tolerance: float
    plot_lags: Iterable[float]
    structure_orders: Iterable[float] = (0.5, 1.0, 1.5, 2.0)
    spatial_layout: str = "regular"
    structure_gh_points: int = gsg._DEFAULT_GH_POINTS
    regular_sampling_rate: float = 0.1
    random_seed: int = 1234
    mom_b_options: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        (
            self.n_lags,
            self.lag_step,
            self.lag_tolerance,
            self.plot_lags,
        ) = _lag_analysis_configuration(
            n_lags=self.n_lags,
            lag_step=self.lag_step,
            lag_tolerance=self.lag_tolerance,
            plot_lags=self.plot_lags,
        )
        self.structure_orders = _positive_values(
            self.structure_orders, name="structure_orders",
        )
        self.spatial_layout = _canonical_spatial_layout(self.spatial_layout)
        self.structure_gh_points = _positive_integer(
            self.structure_gh_points, name="structure_gh_points",
        )
        self.structure_gh_points = gsg._validate_gh_points(
            self.structure_gh_points, label="structure_gh_points",
        )
        self.regular_sampling_rate = float(self.regular_sampling_rate)
        if not 0.0 < self.regular_sampling_rate <= 1.0:
            raise ValueError("regular_sampling_rate must lie in (0, 1]")
        self.random_seed = _nonnegative_integer(
            self.random_seed, name="random_seed",
        )
        self.mom_b_options = _validated_mom_b_options(self.mom_b_options)

    def configure_lag_analysis(
        self,
        *,
        n_lags: int,
        lag_step: float,
        lag_tolerance: float,
        plot_lags: Iterable[float],
    ) -> "GSG":
        """Replace lag settings and return self, invalidating previous analysis
        and results without repeating fit().
        """
        count, step, tolerance, selected_lags = _lag_analysis_configuration(
            n_lags=n_lags,
            lag_step=lag_step,
            lag_tolerance=lag_tolerance,
            plot_lags=plot_lags,
        )
        _validate_regular_lag_extent(self, n_lags=count, lag_step=step)
        self.n_lags = count
        self.lag_step = step
        self.lag_tolerance = tolerance
        self.plot_lags = selected_lags
        self.analysis_ = None
        self.__dict__.pop("result_", None)
        return self

    def configuration(self) -> dict[str, Any]:
        configuration = _model_configuration(self)
        if getattr(self, "dimension_", None) == 1:
            for name in ("spatial_layout", "regular_sampling_rate", "random_seed"):
                configuration.pop(name, None)
        elif (
            getattr(self, "dimension_", None) == 2
            and not self.prepared_spatial_.is_regular
        ):
            configuration.pop("regular_sampling_rate", None)
            configuration.pop("random_seed", None)
        return configuration

    def fit(
        self,
        coordinates: np.ndarray | pd.DataFrame,
        values: np.ndarray | None = None,
    ) -> "GSG":
        """Accept a 1D x,y table, a 2D x,y,value table, or coordinate arrays
        with values; return the fitted model with MOM_A estimates.
        """
        prepared = _prepare_observations(
            coordinates, values, spatial_layout=self.spatial_layout,
        )
        fit_configuration = _fit_configuration(self, prepared.dimension)
        mom_a_parameters = gsg.fit_method_a(prepared.fluctuations)
        self.dimension_ = prepared.dimension
        self.data_ = prepared.data
        self.values_ = prepared.values
        self.fluctuations_ = prepared.fluctuations
        self.data_summary_ = prepared.summary
        self.prepared_spatial_ = prepared.spatial
        self.preparation_order_ = prepared.preparation_order
        self.mom_a_parameters_ = mom_a_parameters
        self._fit_configuration_ = fit_configuration
        self.analysis_ = None
        self.__dict__.pop("result_", None)
        return self

    def analyze(self, *, verbose: bool = False) -> GSGLagAnalysis:
        """After fit(), return increment statistics, sample structure
        functions, retained increments, and lagwise MOM_B fits in a
        GSGLagAnalysis.
        """
        if not hasattr(self, "values_"):
            raise RuntimeError("fit() must be called before analyze()")
        mom_b_options = _validated_mom_b_options(self.mom_b_options)
        _check_fit_configuration(self)
        model_configuration = self.configuration()
        if self.dimension_ == 1:
            moments, structure_functions, raw_increments = (
                compute_point_1d_increment_moments(
                    self.fluctuations_,
                    self.data_["x"].to_numpy(dtype=float),
                    n_lags=self.n_lags,
                    lag_step=self.lag_step,
                    lag_tol=self.lag_tolerance,
                    plot_lags=self.plot_lags,
                    structure_orders=self.structure_orders,
                    verbose=verbose,
                )
            )
        else:
            moments, structure_functions, raw_increments = (
                gsg.compute_spatial_increment_moments(
                    self.prepared_spatial_,
                    n_lags=self.n_lags,
                    lag_step=self.lag_step,
                    lag_tol=self.lag_tolerance,
                    plot_lags=self.plot_lags,
                    structure_orders=self.structure_orders,
                    regular_sampling_rate=self.regular_sampling_rate,
                    random_seed=self.random_seed,
                    verbose=verbose,
                )
            )
        _validate_plot_lag_support(self.plot_lags, [("GSG", moments)])
        mom_a = self.mom_a_parameters_.iloc[0]
        mom_b = gsg.fit_method_b_by_lag(
            moments,
            self.fluctuations_,
            initial_alpha_sigma=(
                float(mom_a["alpha"]),
                float(mom_a["sigmaG"]),
            ),
            **mom_b_options,
        )
        analysis = GSGLagAnalysis(
            model=self,
            moments=moments,
            sample_structure_functions=structure_functions,
            raw_increments=raw_increments,
            mom_b_parameters=mom_b,
            mom_b_lag_summary=gsg.build_gsg_lag_summary(moments, mom_b),
            model_configuration=model_configuration,
        )
        self.analysis_ = analysis
        self.__dict__.pop("result_", None)
        return analysis


def _copy_gsg_mix_classifier_result(
    result: gsg_mix.GSGMixResult,
) -> gsg_mix.GSGMixResult:
    return gsg_mix.GSGMixResult(
        preliminary_parameters=result.preliminary_parameters.copy(),
        parameters=result.parameters.copy(),
        diagnostics=result.diagnostics.copy(),
        probability=result.probability.copy(),
        indicator=result.indicator.copy(),
        converged=bool(result.converged),
        n_reps=int(result.n_reps),
        termination_status=str(result.termination_status),
    )


def _copy_mode_lag_selection(
    selection: gsg_mix.SpatialModeLagSelection,
) -> gsg_mix.SpatialModeLagSelection:
    return gsg_mix.SpatialModeLagSelection(
        spatial_layout=str(selection.spatial_layout),
        full_lags=tuple(float(lag) for lag in selection.full_lags),
        mode_1_lags=tuple(float(lag) for lag in selection.mode_1_lags),
        mode_2_lags=tuple(float(lag) for lag in selection.mode_2_lags),
        mode_1_summary=_json_compatible(selection.mode_1_summary),
        mode_2_summary=_json_compatible(selection.mode_2_summary),
        geometry_mask_1=(
            None
            if selection.geometry_mask_1 is None
            else selection.geometry_mask_1.copy()
        ),
        geometry_mask_2=(
            None
            if selection.geometry_mask_2 is None
            else selection.geometry_mask_2.copy()
        ),
    )


def _annotate_gsg_mix_mom_b_selection(
    parameters: pd.DataFrame,
    lag_min: float | None,
    lag_max: float | None,
    *,
    parameter_method: str,
) -> pd.DataFrame:
    output = parameters.copy()
    required = {
        "lag", "alpha", "sigmaG", "rhoG", "fit_success", "fit_resnorm",
    }
    missing = required.difference(output.columns)
    if missing:
        raise RuntimeError(
            f"MOM_B parameters are missing columns: {sorted(missing)}"
        )
    stable_interval = (
        output["lag"].between(float(lag_min), float(lag_max), inclusive="both")
        if lag_min is not None and lag_max is not None
        else pd.Series(False, index=output.index)
    )
    successful_finite_fit = (
        output["fit_success"].astype(bool)
        & np.isfinite(output["alpha"])
        & np.isfinite(output["sigmaG"])
        & np.isfinite(output["rhoG"])
        & np.isfinite(output["fit_resnorm"])
    )
    use_mom_b = str(parameter_method) == "mom_b"
    output["stable_interval"] = stable_interval
    output["selected_for_parameter_estimate"] = (
        use_mom_b & output["stable_interval"] & successful_finite_fit
    )
    output["selected_for_model"] = use_mom_b & successful_finite_fit
    return output


@dataclass(frozen=True)
class GSGMIXAnalysisResult:

    parameter_method: str
    final_parameters: pd.DataFrame
    parameter_comparison: pd.DataFrame
    mom_a_parameters: pd.DataFrame
    mom_b_parameters: pd.DataFrame
    mom_b_stable_summary: pd.DataFrame
    moments_variable: pd.DataFrame
    moments_increments: dict[str, pd.DataFrame]
    mode_lag_summaries: dict[str, pd.DataFrame]
    full_lag_summary: pd.DataFrame
    indicator_lag_summary: pd.DataFrame
    structure_functions: pd.DataFrame
    raw_increments: dict[str, dict[float, np.ndarray]]
    classifier_result: gsg_mix.GSGMixResult
    lag_selection: gsg_mix.SpatialModeLagSelection
    prepared_data: pd.DataFrame
    data_summary: dict[str, Any]
    model_configuration: dict[str, Any]
    initial_seed_counts: dict[str, int]

    def variable_pdf_table(
        self,
        component: str = "bimodal",
        *,
        bins: int = 80,
        min_count: int = 1,
        grid_points: int = 400,
        gh_points: int = gsg._DEFAULT_GH_POINTS,
    ) -> pd.DataFrame:
        """Return sample and model PDF rows for original observations,
        selecting the full mixture or one mode. Mode tables also include a
        Gaussian reference.
        """
        component = _canonical_choice(
            component, name="component", choices=("bimodal", "mode_1", "mode_2"),
        )
        bins, min_count, grid_points, gh_points = _pdf_table_settings(
            bins, min_count, grid_points, gh_points,
        )
        values = _observed_values(self.prepared_data)
        final = self.final_parameters.iloc[0]
        if component == "bimodal":
            sample = values
            model = lambda grid: gsg_mix.gsg_mixture_pdf(
                grid,
                float(final["p"]),
                float(final["mu1"]), float(final["alpha1"]), float(final["sigmaG1"]),
                float(final["mu2"]), float(final["alpha2"]), float(final["sigmaG2"]),
                gh_points=gh_points,
            )
        else:
            mask_1 = np.asarray(self.classifier_result.indicator, dtype=bool).ravel()
            if mask_1.size != values.size:
                raise ValueError("classifier indicator does not match prepared data")
            mode_1 = component == "mode_1"
            sample = values[mask_1 if mode_1 else ~mask_1]
            suffix = "1" if mode_1 else "2"
            mean = float(final[f"mu{suffix}"])
            alpha = float(final[f"alpha{suffix}"])
            sigma_g = float(final[f"sigmaG{suffix}"])
            model = lambda grid: gsg.gsg_marginal_pdf(
                grid - mean, alpha, sigma_g, gh_points=gh_points,
            )
        return _result_pdf_table(
            sample,
            component=component,
            parameter_method=self.parameter_method,
            model=model,
            gaussian_reference=component != "bimodal",
            bins=bins,
            min_count=min_count,
            grid_points=grid_points,
        )

    def increment_pdf_table(
        self,
        lag: float,
        component: str = "bimodal",
        *,
        bins: int = 80,
        min_count: int = 1,
        grid_points: int = 400,
        gh_points: int = gsg._DEFAULT_GH_POINTS,
    ) -> pd.DataFrame:
        """Return sample and available model PDF rows at a lag retained through
        plot_lags. Unavailable model curves are omitted; sample rows remain.
        """
        component = _canonical_choice(
            component, name="component", choices=("bimodal", "mode_1", "mode_2"),
        )
        bins, min_count, grid_points, gh_points = _pdf_table_settings(
            bins, min_count, grid_points, gh_points,
        )
        increments = self.raw_increments[component]
        selected_lag = _retained_pdf_lag(lag, increments)
        final = self.final_parameters.iloc[0]
        if component == "bimodal":
            row = _pdf_lag_row(
                self.full_lag_summary, selected_lag, label="bimodal lag summary",
            )
            model = None
            if bool(row["model_available"]):
                mode_1 = _pdf_lag_row(
                    self.mode_lag_summaries["mode_1"], selected_lag,
                    label="mode_1 lag summary",
                )
                mode_2 = _pdf_lag_row(
                    self.mode_lag_summaries["mode_2"], selected_lag,
                    label="mode_2 lag summary",
                )
                indicator = _pdf_lag_row(
                    self.indicator_lag_summary, selected_lag,
                    label="indicator lag summary",
                )
                model = lambda grid: gsg_mix.gsg_mixture_increment_pdf(
                    grid,
                    float(final["p"]),
                    float(final["mu1"]), float(final["alpha1"]),
                    float(final["sigmaG1"]), float(mode_1["rhoG"]),
                    float(final["mu2"]), float(final["alpha2"]),
                    float(final["sigmaG2"]), float(mode_2["rhoG"]),
                    float(indicator["variogram_indicator"]),
                    gh_points=gh_points,
                )
        else:
            row = _pdf_lag_row(
                self.mode_lag_summaries[component], selected_lag,
                label=f"{component} lag summary",
            )
            suffix = "1" if component == "mode_1" else "2"
            rho_g = float(row["rhoG"])
            model = (
                (
                    lambda grid: gsg.gsg_increment_pdf(
                        grid, float(final[f"alpha{suffix}"]),
                        float(final[f"sigmaG{suffix}"]), rho_g,
                        gh_points=gh_points,
                    )
                )
                if np.isfinite(rho_g)
                else None
            )
        return _result_pdf_table(
            increments[selected_lag],
            component=component,
            parameter_method=self.parameter_method,
            model=model,
            gaussian_reference=component != "bimodal",
            bins=bins,
            min_count=min_count,
            grid_points=grid_points,
            lag=selected_lag,
            lag_mean=float(row.get("lag_mean", np.nan)),
        )

    def reevaluate_structure_functions(
        self,
        *,
        gh_points: int,
    ) -> "GSGMIXAnalysisResult":
        count = gsg._validate_gh_points(
            gh_points, label="structure_gh_points",
        )
        if self.final_parameters.shape[0] != 1:
            raise ValueError("final_parameters must contain exactly one row")
        final = self.final_parameters.iloc[0]
        orders = tuple(
            self.structure_functions["q"].drop_duplicates().to_numpy(dtype=float)
        )
        components = self.structure_functions["component"].dropna().unique()
        if components.size != 1:
            raise ValueError(
                "structure_functions must contain exactly one component"
            )
        structure_functions = gsg_mix.build_gsg_mix_structure_function_summary(
            self.full_lag_summary,
            _stored_sample_structure_functions(self.structure_functions),
            self.mode_lag_summaries["mode_1"],
            self.mode_lag_summaries["mode_2"],
            self.indicator_lag_summary,
            p=float(final["p"]),
            mu_1=float(final["mu1"]),
            mu_2=float(final["mu2"]),
            alpha_1=float(final["alpha1"]),
            sigma_g_1=float(final["sigmaG1"]),
            alpha_2=float(final["alpha2"]),
            sigma_g_2=float(final["sigmaG2"]),
            orders=orders,
            gh_points=count,
            component=str(components[0]),
        )
        configuration = dict(self.model_configuration)
        configuration["structure_gh_points"] = count
        return replace(
            self,
            structure_functions=structure_functions,
            model_configuration=configuration,
        )

    def metadata(
        self,
        *,
        plot_lags: Iterable[float] | None = None,
        pdf_settings: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Return analysis metadata. Settings must be JSON-compatible and are
        copied into the output.
        """
        stable_ranges: dict[str, list[float]] = {}
        for _, row in self.mom_b_stable_summary.iterrows():
            stable_ranges[str(row["component"])] = [
                float(row["lag_min"]),
                float(row["lag_max"]),
            ]
        metadata = {
            "software": _software_metadata(),
            "model": "GSG-MIX",
            "configuration": _metadata_configuration(
                self.model_configuration, plot_lags=plot_lags,
            ),
            "analysis": {
                "parameter_method": str(self.parameter_method),
                "classifier_status": str(
                    self.classifier_result.termination_status
                ),
                "classifier_repetitions": int(self.classifier_result.n_reps),
                "initial_seed_counts": _json_compatible(
                    self.initial_seed_counts
                ),
                "mode_1_stable_range": stable_ranges.get("mode_1"),
                "mode_2_stable_range": stable_ranges.get("mode_2"),
            },
            "data": _data_metadata(self.prepared_data, self.data_summary),
        }
        if pdf_settings is not None:
            metadata["pdf_settings"] = _json_compatible(pdf_settings)
        return metadata

    def export_metadata(
        self,
        output_path: str | Path,
        *,
        overwrite: bool = True,
        plot_lags: Iterable[float] | None = None,
        pdf_settings: dict[str, Any] | None = None,
    ) -> Path:
        return _export_result_metadata(
            self.metadata(plot_lags=plot_lags, pdf_settings=pdf_settings),
            output_path,
            overwrite=bool(overwrite),
        )

    def tables(self) -> dict[str, pd.DataFrame]:
        final_method = str(self.parameter_method)
        variable_moments = self.moments_variable.loc[:, [
            "label", "N", "mean", "M2Y", "M3Y", "M4Y", "skewness",
            "excess_kurtosis",
        ]].rename(columns={"label": "component"}).copy()

        increment_tables: list[pd.DataFrame] = []
        for component, table in (
            ("bimodal", self.full_lag_summary),
            ("mode_1", self.mode_lag_summaries["mode_1"]),
            ("mode_2", self.mode_lag_summaries["mode_2"]),
        ):
            view = table.loc[:, [
                "lag", "lag_mean", "N", "M2DY", "M4DY", "excess_kurtosis",
            ]].copy()
            view.insert(0, "component", component)
            increment_tables.append(view)
        increment_moments = pd.concat(increment_tables, ignore_index=True)

        variogram = self.full_lag_summary.loc[:, [
            "parameter_method", "lag", "lag_mean", "N", "variogram",
            "model_variogram",
        ]].rename(columns={"variogram": "empirical_variogram"}).copy()
        structure_functions = self.structure_functions.loc[:, [
            "parameter_method", "component", "lag", "lag_mean", "N", "q",
            "empirical_Sq", "model_Sq",
        ]].copy()

        rho_g = pd.concat([
            self.mode_lag_summaries["mode_1"].loc[:, [
                "parameter_method", "lag", "lag_mean", "N", "rhoG_raw", "rhoG",
                "rhoG_clipped",
            ]].assign(component="mode_1"),
            self.mode_lag_summaries["mode_2"].loc[:, [
                "parameter_method", "lag", "lag_mean", "N", "rhoG_raw", "rhoG",
                "rhoG_clipped",
            ]].assign(component="mode_2"),
        ], ignore_index=True).loc[:, [
            "parameter_method", "component", "lag", "lag_mean", "N", "rhoG_raw",
            "rhoG", "rhoG_clipped",
        ]]
        indicator_variogram = self.indicator_lag_summary.loc[:, [
            "lag", "lag_mean", "N", "MI2", "variogram_indicator",
        ]].rename(columns={"variogram_indicator": "variogram"}).copy()

        excess_kurtosis_tables: list[pd.DataFrame] = []
        for component in ("mode_1", "mode_2"):
            sample_variable_excess = float(
                self.moments_variable.loc[
                    self.moments_variable["label"] == component,
                    "excess_kurtosis",
                ].iloc[0]
            )
            view = self.mode_lag_summaries[component].loc[:, [
                "lag", "lag_mean", "N", "model_variable_excess_kurtosis",
                "excess_kurtosis", "model_increment_excess_kurtosis",
            ]].rename(columns={
                "excess_kurtosis": "sample_increment_excess_kurtosis",
            }).copy()
            view.insert(0, "component", component)
            view.insert(
                4, "sample_variable_excess_kurtosis", sample_variable_excess,
            )
            excess_kurtosis_tables.append(view)
        excess_kurtosis = pd.concat(excess_kurtosis_tables, ignore_index=True)

        classifier_diagnostics = self.classifier_result.diagnostics.copy()
        classifier_diagnostics["sigmaG1"] = (
            classifier_diagnostics["sigmaG1"].to_numpy(dtype=float) ** 2
        )
        classifier_diagnostics["sigmaG2"] = (
            classifier_diagnostics["sigmaG2"].to_numpy(dtype=float) ** 2
        )
        classifier_diagnostics = classifier_diagnostics.rename(columns={
            "sigmaG1": "sigmaG1_squared",
            "sigmaG2": "sigmaG2_squared",
        })

        mom_a = self.mom_a_parameters.drop(columns=["sigmaG"]).copy()
        mom_a.insert(
            6,
            "sigmaG2",
            self.mom_a_parameters["sigmaG"].to_numpy(dtype=float) ** 2,
        )
        mom_a["selected_for_model"] = final_method == "mom_a"
        mom_b = self.mom_b_parameters.loc[:, [
            "component", "lag", "lag_mean", "alpha", "rhoG", "fit_success",
            "stable_interval", "selected_for_parameter_estimate",
            "selected_for_model",
        ]].copy()
        mom_b.insert(
            4,
            "sigmaG2",
            self.mom_b_parameters["sigmaG"].to_numpy(dtype=float) ** 2,
        )
        final_parameters = self.final_parameters.drop(columns=[
            "mom_b_fit_resnorm_median_1",
            "mom_b_fit_resnorm_median_2",
        ], errors="ignore").copy()
        stable_summary = self.mom_b_stable_summary.drop(
            columns=["fit_resnorm_median"], errors="ignore",
        ).copy()

        indicator = np.asarray(
            self.classifier_result.indicator, dtype=int,
        ).ravel()
        probability = np.asarray(
            self.classifier_result.probability, dtype=float,
        ).ravel()
        if "value" in self.prepared_data.columns:
            indicator_table = self.prepared_data.loc[:, ["x", "y"]].copy()
            indicator_table["z"] = indicator
            probability_table = self.prepared_data.loc[:, ["x", "y"]].copy()
            probability_table["z"] = probability
            indicator_name = "indicator_field"
            probability_name = "posterior_probability_field"
        else:
            indicator_table = pd.DataFrame({
                "x": self.prepared_data["x"].to_numpy(dtype=float),
                "y": indicator,
            })
            probability_table = pd.DataFrame({
                "x": self.prepared_data["x"].to_numpy(dtype=float),
                "y": probability,
            })
            indicator_name = "indicator"
            probability_name = "posterior_probability"

        return {
            "moments_variable": variable_moments,
            "moments_increments": increment_moments,
            "variogram": variogram,
            "structure_functions": structure_functions,
            "rhoG": rho_g,
            "indicator_variogram": indicator_variogram,
            "excess_kurtosis": excess_kurtosis,
            "classifier_diagnostics": classifier_diagnostics,
            "final_parameters": final_parameters,
            "parameter_comparison": self.parameter_comparison.copy(),
            "mom_a_parameters": mom_a,
            "mom_b_parameters": mom_b,
            "mom_b_stable_summary": stable_summary,
            indicator_name: indicator_table,
            probability_name: probability_table,
        }

    def export_tables(
        self,
        directory: str | Path,
        *,
        overwrite: bool = True,
    ) -> dict[str, Path]:
        return _export_result_tables(
            self.tables(), directory, overwrite=bool(overwrite),
        )


@dataclass
class GSGMIXLagAnalysis:

    model: "GSGMIX"
    moments: dict[str, pd.DataFrame]
    sample_structure_functions: pd.DataFrame
    raw_increments: dict[str, dict[float, np.ndarray]]
    indicator_lag_summary: pd.DataFrame
    mom_b_parameters: dict[str, pd.DataFrame]
    lag_selection: gsg_mix.SpatialModeLagSelection
    model_configuration: dict[str, Any]

    def finalize(
        self,
        *,
        parameter_method: str,
        mode_1_stable_lags: Iterable[float] | None = None,
        mode_2_stable_lags: Iterable[float] | None = None,
    ) -> GSGMIXAnalysisResult:
        """Return GSGMIXAnalysisResult using MOM_A or MOM_B."""
        if getattr(self.model, "analysis_", None) is not self:
            raise RuntimeError(
                "this lag analysis is no longer current; call analyze() again"
            )
        _check_fit_configuration(self.model)
        if self.model.configuration() != self.model_configuration:
            raise RuntimeError(
                "model configuration changed after analyze(); call analyze() again"
            )
        method = str(parameter_method).strip().lower()
        if method not in {"mom_a", "mom_b"}:
            raise ValueError("parameter_method must be 'mom_a' or 'mom_b'")
        if method == "mom_b" and (
            mode_1_stable_lags is None or mode_2_stable_lags is None
        ):
            raise ValueError("both mode stable ranges are required for MOM_B")
        summaries: dict[str, pd.DataFrame | None] = {}
        annotated: list[pd.DataFrame] = []
        for component, selected_lags in (
            ("mode_1", mode_1_stable_lags), ("mode_2", mode_2_stable_lags),
        ):
            parameters = self.mom_b_parameters[component]
            lower = upper = None
            summary = None
            if selected_lags is not None:
                _, lower, upper = _selected_lag_bounds(
                    parameters, selected_lags, label=f"{component} MOM_B",
                )
                summary = gsg_mix.summarize_gsg_mix_mode_method_b(
                    parameters, lower, upper, component=component,
                )
            summaries[component] = summary
            annotated.append(_annotate_gsg_mix_mom_b_selection(
                parameters, lower, upper, parameter_method=method,
            ))
        classifier_final = self.model.classifier_result_.parameters.iloc[-1]
        final_parameters = gsg_mix.select_final_gsg_mix_parameters(
            method, classifier_final, summaries["mode_1"], summaries["mode_2"],
        )
        comparison = gsg_mix.build_gsg_mix_parameter_comparison(
            final_parameters,
        )
        final = final_parameters.iloc[0]
        mode_1_summary = gsg_mix.build_gsg_mix_mode_lag_summary(
            self.moments["mode_1"],
            alpha=float(final["alpha1"]),
            sigma_g=float(final["sigmaG1"]),
            parameter_method=str(final["parameter_method"]),
            method_b=self.mom_b_parameters["mode_1"],
        )
        mode_2_summary = gsg_mix.build_gsg_mix_mode_lag_summary(
            self.moments["mode_2"],
            alpha=float(final["alpha2"]),
            sigma_g=float(final["sigmaG2"]),
            parameter_method=str(final["parameter_method"]),
            method_b=self.mom_b_parameters["mode_2"],
        )
        full_summary = gsg_mix.build_gsg_mix_full_lag_summary(
            self.moments["bimodal"],
            mode_1_summary,
            mode_2_summary,
            self.indicator_lag_summary,
            p=float(final["p"]),
            mu_1=float(final["mu1"]),
            mu_2=float(final["mu2"]),
            alpha_1=float(final["alpha1"]),
            sigma_g_1=float(final["sigmaG1"]),
            alpha_2=float(final["alpha2"]),
            sigma_g_2=float(final["sigmaG2"]),
        )
        structure_functions = gsg_mix.build_gsg_mix_structure_function_summary(
            full_summary,
            self.sample_structure_functions,
            mode_1_summary,
            mode_2_summary,
            self.indicator_lag_summary,
            p=float(final["p"]),
            mu_1=float(final["mu1"]),
            mu_2=float(final["mu2"]),
            alpha_1=float(final["alpha1"]),
            sigma_g_1=float(final["sigmaG1"]),
            alpha_2=float(final["alpha2"]),
            sigma_g_2=float(final["sigmaG2"]),
            orders=self.model_configuration["structure_orders"],
            gh_points=int(self.model_configuration["structure_gh_points"]),
            component="bimodal",
        )
        stable_frames = [value for value in summaries.values() if value is not None]
        stable_summary = (
            pd.concat(stable_frames, ignore_index=True)
            if stable_frames
            else pd.DataFrame(columns=[
                "component", "n_lags", "lag_min", "lag_max", "alpha_mean",
                "alpha_std", "sigmaG2_mean", "sigmaG2_std", "rhoG_min", "rhoG_max",
                "fit_resnorm_median", "lag_mean_min", "lag_mean_max",
            ])
        )
        mom_b_parameters = pd.concat(annotated, ignore_index=True)
        mask_1 = self.model.mask_1_
        mask_2 = self.model.mask_2_
        variable_moments = _central_moment_table([
            ("mode_1", self.model.values_[mask_1]),
            ("mode_2", self.model.values_[mask_2]),
        ])
        mom_a_parameters = self.model.mom_a_parameters_.copy()
        result = GSGMIXAnalysisResult(
            parameter_method=str(final["parameter_method"]),
            final_parameters=final_parameters,
            parameter_comparison=comparison,
            mom_a_parameters=mom_a_parameters,
            mom_b_parameters=mom_b_parameters,
            mom_b_stable_summary=stable_summary,
            moments_variable=variable_moments,
            moments_increments={
                key: value.copy() for key, value in self.moments.items()
            },
            mode_lag_summaries={
                "mode_1": mode_1_summary,
                "mode_2": mode_2_summary,
            },
            full_lag_summary=full_summary,
            indicator_lag_summary=self.indicator_lag_summary.copy(),
            structure_functions=structure_functions,
            raw_increments={
                component: {
                    lag: increments.copy()
                    for lag, increments in lagged.items()
                }
                for component, lagged in self.raw_increments.items()
            },
            classifier_result=_copy_gsg_mix_classifier_result(
                self.model.classifier_result_
            ),
            lag_selection=_copy_mode_lag_selection(self.lag_selection),
            prepared_data=self.model.data_.copy(),
            data_summary=dict(self.model.data_summary_),
            model_configuration=_json_compatible(self.model_configuration),
            initial_seed_counts=dict(self.model.initial_seed_counts_),
        )
        self.model.result_ = result
        return result


@dataclass
class GSGMIX:

    n_lags: int
    lag_step: float
    lag_tolerance: float
    plot_lags: Iterable[float]
    structure_orders: Iterable[float] = (0.5, 1.0, 1.5, 2.0)
    spatial_layout: str = "regular"
    max_reps: int = 100
    random_seed: int = 1234
    classifier_gh_points: int = gsg._DEFAULT_GH_POINTS
    structure_gh_points: int = gsg._DEFAULT_GH_POINTS
    regular_sampling_rate_mode_1: float = 1.0
    regular_sampling_rate_mode_2: float = 1.0
    regular_sampling_rate_full: float = 1.0
    regular_lag_limit_mode: str = "geometry"
    regular_geometry_method: str = "convex_hull"
    regular_geometry_fraction: float = 0.5
    regular_manual_max_lag_1: float | None = None
    regular_manual_max_lag_2: float | None = None
    irregular_max_lag_1: float | None = None
    irregular_max_lag_2: float | None = None
    mode_1_max_lag: float | None = None
    mode_2_max_lag: float | None = None
    mom_b_options: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        (
            self.n_lags,
            self.lag_step,
            self.lag_tolerance,
            self.plot_lags,
        ) = _lag_analysis_configuration(
            n_lags=self.n_lags,
            lag_step=self.lag_step,
            lag_tolerance=self.lag_tolerance,
            plot_lags=self.plot_lags,
        )
        self.structure_orders = _positive_values(
            self.structure_orders, name="structure_orders",
        )
        self.spatial_layout = _canonical_spatial_layout(self.spatial_layout)
        classifier_config = gsg_mix.GSGMixConfig(
            max_reps=self.max_reps,
            random_seed=self.random_seed,
            classifier_gh_points=self.classifier_gh_points,
        )
        self.max_reps = classifier_config.max_reps
        self.random_seed = classifier_config.random_seed
        self.classifier_gh_points = classifier_config.classifier_gh_points
        self.structure_gh_points = gsg._validate_gh_points(
            self.structure_gh_points, label="structure_gh_points",
        )
        for name in (
            "regular_sampling_rate_mode_1",
            "regular_sampling_rate_mode_2",
            "regular_sampling_rate_full",
        ):
            setattr(
                self,
                name,
                _unit_interval_float(getattr(self, name), name=name),
            )
        self.regular_lag_limit_mode = _canonical_choice(
            self.regular_lag_limit_mode,
            name="regular_lag_limit_mode",
            choices=("geometry", "manual"),
        )
        self.regular_geometry_method = _canonical_choice(
            self.regular_geometry_method,
            name="regular_geometry_method",
            choices=gsg_mix.GEOMETRY_METHODS,
        )
        self.regular_geometry_fraction = _unit_interval_float(
            self.regular_geometry_fraction,
            name="regular_geometry_fraction",
        )
        for name in (
            "regular_manual_max_lag_1",
            "regular_manual_max_lag_2",
            "irregular_max_lag_1",
            "irregular_max_lag_2",
            "mode_1_max_lag",
            "mode_2_max_lag",
        ):
            setattr(
                self,
                name,
                _optional_positive_float(getattr(self, name), name=name),
            )
        self.mom_b_options = _validated_mom_b_options(self.mom_b_options)

    def configure_lag_analysis(
        self,
        *,
        n_lags: int,
        lag_step: float,
        lag_tolerance: float,
        plot_lags: Iterable[float],
    ) -> "GSGMIX":
        """Replace lag settings and return self, invalidating previous analysis
        and results without repeating fit().
        """
        count, step, tolerance, selected_lags = _lag_analysis_configuration(
            n_lags=n_lags,
            lag_step=lag_step,
            lag_tolerance=lag_tolerance,
            plot_lags=plot_lags,
        )
        _validate_regular_lag_extent(self, n_lags=count, lag_step=step)
        self.n_lags = count
        self.lag_step = step
        self.lag_tolerance = tolerance
        self.plot_lags = selected_lags
        self.__dict__.pop("lag_selection_", None)
        self.__dict__.pop("lag_selection_configuration_", None)
        self.analysis_ = None
        self.__dict__.pop("result_", None)
        return self

    def configuration(self) -> dict[str, Any]:
        configuration = _model_configuration(self)
        dimension = getattr(self, "dimension_", None)
        if dimension == 1:
            for name in (
                "spatial_layout",
                "regular_sampling_rate_mode_1",
                "regular_sampling_rate_mode_2",
                "regular_sampling_rate_full",
                "regular_lag_limit_mode",
                "regular_geometry_method",
                "regular_geometry_fraction",
                "regular_manual_max_lag_1",
                "regular_manual_max_lag_2",
                "irregular_max_lag_1",
                "irregular_max_lag_2",
            ):
                configuration.pop(name, None)
        elif dimension == 2:
            configuration.pop("mode_1_max_lag", None)
            configuration.pop("mode_2_max_lag", None)
            if self.prepared_spatial_.is_regular:
                configuration.pop("irregular_max_lag_1", None)
                configuration.pop("irregular_max_lag_2", None)
                if self.regular_lag_limit_mode == "geometry":
                    configuration.pop("regular_manual_max_lag_1", None)
                    configuration.pop("regular_manual_max_lag_2", None)
                else:
                    configuration.pop("regular_geometry_fraction", None)
            else:
                for name in (
                    "regular_sampling_rate_mode_1",
                    "regular_sampling_rate_mode_2",
                    "regular_sampling_rate_full",
                    "regular_lag_limit_mode",
                    "regular_geometry_method",
                    "regular_geometry_fraction",
                    "regular_manual_max_lag_1",
                    "regular_manual_max_lag_2",
                ):
                    configuration.pop(name, None)
        return configuration

    def fit(
        self,
        coordinates: np.ndarray | pd.DataFrame,
        values: np.ndarray | None = None,
        *,
        mode_1_seed: np.ndarray,
        mode_2_seed: np.ndarray,
        verbose: bool = False,
    ) -> "GSGMIX":
        """Classify observations and return the fitted model with mode MOM_A
        estimates. Seed masks must follow original input rows, must not
        overlap, and must select at least two observations per mode.
        """
        prepared = _prepare_observations(
            coordinates, values, spatial_layout=self.spatial_layout,
        )
        fit_configuration = _fit_configuration(self, prepared.dimension)
        seed_1_input = _binary_seed_mask(mode_1_seed, name="mode_1_seed")
        seed_2_input = _binary_seed_mask(mode_2_seed, name="mode_2_seed")
        if (
            seed_1_input.size != prepared.values.size
            or seed_2_input.size != prepared.values.size
        ):
            raise ValueError("each seed mask must contain one entry per observation")
        seed_1 = np.ascontiguousarray(
            seed_1_input[prepared.preparation_order],
            dtype=bool,
        )
        seed_2 = np.ascontiguousarray(
            seed_2_input[prepared.preparation_order],
            dtype=bool,
        )
        initial_seed_counts = {
            "mode_1": int(np.count_nonzero(seed_1)),
            "mode_2": int(np.count_nonzero(seed_2)),
        }
        config = gsg_mix.GSGMixConfig(
            max_reps=self.max_reps,
            random_seed=self.random_seed,
            classifier_gh_points=self.classifier_gh_points,
        )
        if prepared.dimension == 1:
            classifier_result = gsg_mix.run_gsg_mix_series_classifier(
                prepared.values, seed_1, mask_2_seed=seed_2,
                config=config, verbose=verbose,
            )
        else:
            if prepared.spatial is None:
                raise RuntimeError("prepared 2-D observations are missing spatial data")
            classifier_result = gsg_mix.run_gsg_mix_spatial_classifier(
                prepared.spatial, seed_1, mask_2_seed=seed_2,
                config=config, verbose=verbose,
            )
        mask_1 = np.asarray(classifier_result.indicator, dtype=bool).ravel()
        mask_2 = ~mask_1
        final = classifier_result.parameters.iloc[-1]
        final_diagnostics = classifier_result.diagnostics.iloc[-1]
        mom_a_parameters = pd.DataFrame([
            {
                "component": "mode_1",
                "N": int(final_diagnostics["n1"]),
                "proportion": float(final["p"]),
                "mean": float(final["mu1"]),
                "ratio": float(final_diagnostics["ratio1"]),
                "alpha": float(final["alpha1"]),
                "sigmaG": float(final["sigmaG1"]),
                "fallback": bool(final_diagnostics["fallback1"]),
            },
            {
                "component": "mode_2",
                "N": int(final_diagnostics["n2"]),
                "proportion": float(1.0 - final["p"]),
                "mean": float(final["mu2"]),
                "ratio": float(final_diagnostics["ratio2"]),
                "alpha": float(final["alpha2"]),
                "sigmaG": float(final["sigmaG2"]),
                "fallback": bool(final_diagnostics["fallback2"]),
            },
        ])
        self.dimension_ = prepared.dimension
        self.data_ = prepared.data
        self.values_ = prepared.values
        self.fluctuations_ = prepared.fluctuations
        self.data_summary_ = prepared.summary
        self.prepared_spatial_ = prepared.spatial
        self.preparation_order_ = prepared.preparation_order
        self.initial_seed_counts_ = initial_seed_counts
        self.classifier_result_ = classifier_result
        self.mask_1_ = mask_1
        self.mask_2_ = mask_2
        self.mom_a_parameters_ = mom_a_parameters
        self._fit_configuration_ = fit_configuration
        self.__dict__.pop("lag_selection_", None)
        self.__dict__.pop("lag_selection_configuration_", None)
        self.analysis_ = None
        self.__dict__.pop("result_", None)
        return self

    def _select_lags(self) -> gsg_mix.SpatialModeLagSelection:
        if self.dimension_ == 1:
            return gsg_mix.select_mode_lags_1d(
                n_lags=self.n_lags,
                lag_step=self.lag_step,
                mode_1_max_lag=self.mode_1_max_lag,
                mode_2_max_lag=self.mode_2_max_lag,
            )
        return gsg_mix.select_spatial_mode_lags(
            self.prepared_spatial_, self.mask_1_, self.mask_2_,
            n_lags=self.n_lags,
            lag_step=self.lag_step,
            regular_limit_mode=self.regular_lag_limit_mode,
            geometry_method=self.regular_geometry_method,
            geometry_fraction=self.regular_geometry_fraction,
            regular_manual_max_lag_1=self.regular_manual_max_lag_1,
            regular_manual_max_lag_2=self.regular_manual_max_lag_2,
            irregular_max_lag_1=self.irregular_max_lag_1,
            irregular_max_lag_2=self.irregular_max_lag_2,
        )

    def select_lags(
        self,
        *,
        mode_1_max_lag: Any = _UNSET,
        mode_2_max_lag: Any = _UNSET,
        regular_lag_limit_mode: Any = _UNSET,
        regular_geometry_method: Any = _UNSET,
        regular_geometry_fraction: Any = _UNSET,
        regular_manual_max_lag_1: Any = _UNSET,
        regular_manual_max_lag_2: Any = _UNSET,
        irregular_max_lag_1: Any = _UNSET,
        irregular_max_lag_2: Any = _UNSET,
    ) -> gsg_mix.SpatialModeLagSelection:
        """After fit(), return full and mode-specific lag supports and
        summaries. Supplied overrides invalidate previous analysis and
        results.
        """
        if not hasattr(self, "classifier_result_"):
            raise RuntimeError("fit() must be called before select_lags()")
        _check_fit_configuration(self)
        if (
            self.classifier_result_.termination_status
            == TERMINATION_MODE_COLLAPSE
        ):
            raise RuntimeError(
                "classifier stopped because one mode lost sufficient support "
                "for MOM_A estimation; revise the "
                "seed regions or use the unimodal GSG workflow"
            )

        overrides = {
            "mode_1_max_lag": mode_1_max_lag,
            "mode_2_max_lag": mode_2_max_lag,
            "regular_lag_limit_mode": regular_lag_limit_mode,
            "regular_geometry_method": regular_geometry_method,
            "regular_geometry_fraction": regular_geometry_fraction,
            "regular_manual_max_lag_1": regular_manual_max_lag_1,
            "regular_manual_max_lag_2": regular_manual_max_lag_2,
            "irregular_max_lag_1": irregular_max_lag_1,
            "irregular_max_lag_2": irregular_max_lag_2,
        }
        updates = {
            name: value for name, value in overrides.items()
            if value is not _UNSET
        }
        one_dimensional = {"mode_1_max_lag", "mode_2_max_lag"}
        two_dimensional = set(overrides).difference(one_dimensional)
        incompatible: set[str] = set(
            updates.keys() & two_dimensional
            if self.dimension_ == 1
            else updates.keys() & one_dimensional
        )
        regular_only = {
            "regular_lag_limit_mode",
            "regular_geometry_method",
            "regular_geometry_fraction",
            "regular_manual_max_lag_1",
            "regular_manual_max_lag_2",
        }
        irregular_only = {"irregular_max_lag_1", "irregular_max_lag_2"}
        if self.dimension_ == 2:
            if self.prepared_spatial_.is_regular:
                incompatible.update(updates.keys() & irregular_only)
            else:
                incompatible.update(updates.keys() & regular_only)
        if incompatible:
            names = ", ".join(sorted(incompatible))
            layout = (
                "1-D"
                if self.dimension_ == 1
                else f"{self.prepared_spatial_.spatial_layout} 2-D"
            )
            raise ValueError(f"{names} cannot be used for a {layout} analysis")

        optional_maxima = one_dimensional | irregular_only | {
            "regular_manual_max_lag_1",
            "regular_manual_max_lag_2",
        }
        canonical_updates: dict[str, Any] = {}
        for name, value in updates.items():
            if name in optional_maxima:
                canonical_updates[name] = _optional_positive_float(
                    value, name=name,
                )
            elif name == "regular_lag_limit_mode":
                canonical_updates[name] = _canonical_choice(
                    value,
                    name=name,
                    choices=("geometry", "manual"),
                )
            elif name == "regular_geometry_method":
                canonical_updates[name] = _canonical_choice(
                    value,
                    name=name,
                    choices=gsg_mix.GEOMETRY_METHODS,
                )
            elif name == "regular_geometry_fraction":
                canonical_updates[name] = _unit_interval_float(
                    value, name=name,
                )

        if self.dimension_ == 2 and self.prepared_spatial_.is_regular:
            limit_mode = canonical_updates.get(
                "regular_lag_limit_mode", self.regular_lag_limit_mode,
            )
            method_incompatible = (
                {
                    "regular_manual_max_lag_1",
                    "regular_manual_max_lag_2",
                }
                if limit_mode == "geometry"
                else {"regular_geometry_fraction"}
            )
            incompatible = canonical_updates.keys() & method_incompatible
            if incompatible:
                names = ", ".join(sorted(incompatible))
                raise ValueError(
                    f"{names} cannot be used with regular_lag_limit_mode="
                    f"{limit_mode!r}"
                )

        previous = {
            name: getattr(self, name) for name in canonical_updates
        }
        for name, value in canonical_updates.items():
            setattr(self, name, value)
        try:
            lag_selection = self._select_lags()
            _validate_gsg_mix_plot_lag_ranges(
                self.plot_lags, lag_selection,
            )
            selection_configuration = self.configuration()
        except Exception:
            for name, value in previous.items():
                setattr(self, name, value)
            raise

        self.lag_selection_ = lag_selection
        self.lag_selection_configuration_ = selection_configuration
        self.analysis_ = None
        self.__dict__.pop("result_", None)
        return self.lag_selection_

    def analyze(self, *, verbose: bool = False) -> GSGMIXLagAnalysis:
        """After fit(), return full-mixture, mode, and indicator lag statistics
        and mode MOM_B fits in a GSGMIXLagAnalysis. Analysis is unavailable
        after mode collapse.
        """
        if not hasattr(self, "classifier_result_"):
            raise RuntimeError("fit() must be called before analyze()")
        mom_b_options = _validated_mom_b_options(self.mom_b_options)
        _check_fit_configuration(self)
        if (
            self.classifier_result_.termination_status
            == TERMINATION_MODE_COLLAPSE
        ):
            raise RuntimeError(
                "classifier stopped because one mode lost sufficient support "
                "for MOM_A estimation; revise the "
                "seed regions or use the unimodal GSG workflow"
            )
        model_configuration = self.configuration()
        selection_is_current = (
            hasattr(self, "lag_selection_")
            and getattr(self, "lag_selection_configuration_", None)
            == model_configuration
        )
        if selection_is_current:
            lag_selection = self.lag_selection_
        else:
            lag_selection = self._select_lags()
            _validate_gsg_mix_plot_lag_ranges(
                self.plot_lags, lag_selection,
            )
        lags_1 = lag_selection.mode_1_lags
        lags_2 = lag_selection.mode_2_lags
        full_mask = np.ones(self.values_.size, dtype=bool)

        if self.dimension_ == 1:
            x = self.data_["x"].to_numpy(dtype=float)
            moments_1, _, raw_1 = gsg_mix.compute_point_1d_increment_moments(
                self.values_, x, self.mask_1_, n_lags=len(lags_1),
                lag_step=self.lag_step, lag_tol=self.lag_tolerance,
                plot_lags=self.plot_lags, label="Mode 1", verbose=verbose,
            )
            moments_2, _, raw_2 = gsg_mix.compute_point_1d_increment_moments(
                self.values_, x, self.mask_2_, n_lags=len(lags_2),
                lag_step=self.lag_step, lag_tol=self.lag_tolerance,
                plot_lags=self.plot_lags, label="Mode 2", verbose=verbose,
            )
            moments_full, sample_structure, raw_full = (
                gsg_mix.compute_point_1d_increment_moments(
                    self.values_, x, full_mask, n_lags=self.n_lags,
                    lag_step=self.lag_step, lag_tol=self.lag_tolerance,
                    plot_lags=self.plot_lags,
                    structure_orders=self.structure_orders,
                    label="Bimodal variable", verbose=verbose,
                )
            )
            indicator_summary = gsg_mix.indicator_point_1d_statistics(
                self.classifier_result_.indicator, x,
                n_lags=self.n_lags, lag_step=self.lag_step,
                lag_tol=self.lag_tolerance, verbose=verbose,
            )
        else:
            moments_1, _, raw_1 = gsg_mix.compute_gsg_mix_spatial_increment_moments(
                self.prepared_spatial_, self.mask_1_, n_lags=len(lags_1),
                lag_step=self.lag_step, lag_tol=self.lag_tolerance,
                plot_lags=self.plot_lags,
                regular_sampling_rate=self.regular_sampling_rate_mode_1,
                random_seed=self.random_seed, label="Mode 1", verbose=verbose,
            )
            moments_2, _, raw_2 = gsg_mix.compute_gsg_mix_spatial_increment_moments(
                self.prepared_spatial_, self.mask_2_, n_lags=len(lags_2),
                lag_step=self.lag_step, lag_tol=self.lag_tolerance,
                plot_lags=self.plot_lags,
                regular_sampling_rate=self.regular_sampling_rate_mode_2,
                random_seed=self.random_seed, label="Mode 2", verbose=verbose,
            )
            moments_full, sample_structure, raw_full = (
                gsg_mix.compute_gsg_mix_spatial_increment_moments(
                    self.prepared_spatial_, full_mask, n_lags=self.n_lags,
                    lag_step=self.lag_step, lag_tol=self.lag_tolerance,
                    plot_lags=self.plot_lags,
                    structure_orders=self.structure_orders,
                    regular_sampling_rate=self.regular_sampling_rate_full,
                    random_seed=self.random_seed,
                    label="Bimodal variable", verbose=verbose,
                )
            )
            indicator_summary = gsg_mix.indicator_spatial_statistics(
                self.prepared_spatial_, self.classifier_result_.indicator,
                n_lags=self.n_lags, lag_step=self.lag_step,
                lag_tol=self.lag_tolerance,
                regular_sampling_rate=self.regular_sampling_rate_full,
                random_seed=self.random_seed, verbose=verbose,
            )

        moments = {
            "mode_1": moments_1,
            "mode_2": moments_2,
            "bimodal": moments_full,
        }
        _validate_plot_lag_support(self.plot_lags, moments.items())
        classifier_final = self.classifier_result_.parameters.iloc[-1]
        mom_b_1 = gsg_mix.fit_gsg_mix_mode_method_b(
            moments_1, self.values_[self.mask_1_],
            mom_a_alpha=float(classifier_final["alpha1"]),
            mom_a_sigma_g=float(classifier_final["sigmaG1"]),
            component="mode_1", **mom_b_options,
        )
        mom_b_2 = gsg_mix.fit_gsg_mix_mode_method_b(
            moments_2, self.values_[self.mask_2_],
            mom_a_alpha=float(classifier_final["alpha2"]),
            mom_a_sigma_g=float(classifier_final["sigmaG2"]),
            component="mode_2", **mom_b_options,
        )
        analysis = GSGMIXLagAnalysis(
            model=self,
            moments=moments,
            sample_structure_functions=sample_structure,
            raw_increments={
                "mode_1": raw_1, "mode_2": raw_2, "bimodal": raw_full,
            },
            indicator_lag_summary=indicator_summary,
            mom_b_parameters={"mode_1": mom_b_1, "mode_2": mom_b_2},
            lag_selection=_copy_mode_lag_selection(lag_selection),
            model_configuration=model_configuration,
        )
        if not selection_is_current:
            self.lag_selection_ = lag_selection
            self.lag_selection_configuration_ = _json_compatible(
                model_configuration
            )
        self.analysis_ = analysis
        self.__dict__.pop("result_", None)
        return analysis
