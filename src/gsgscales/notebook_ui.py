"""Interactive controls used by the GSGxSCALES notebooks."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from html import escape
from typing import Any

import ipywidgets as widgets
import numpy as np
from matplotlib.axes import Axes
from matplotlib.ticker import MaxNLocator, StrMethodFormatter
from matplotlib.widgets import PolygonSelector, SpanSelector

__all__ = [
    "GSGMixStableLagSelector",
    "IntervalSeedSelector1D",
    "PolygonSeedSelector2D",
    "StableLagSelector",
    "resolve_available_values",
]


MaskBuilder2D = Callable[[Sequence[tuple[float, float]]], np.ndarray]
IntervalMaskBuilder = Callable[
    [Iterable[tuple[float, float]]],
    np.ndarray,
]

_EMPTY_OFFSETS = np.empty((0, 2), dtype=float)
_ALPHA_DISPLAY_MIN = 0.0
_ALPHA_DISPLAY_MAX = 2.0
_ALPHA_MIN_DISPLAY_SPAN = 0.10
_ALPHA_MIN_PADDING = 0.02
_ALPHA_PADDING_FRACTION = 0.20
_STATUS_COLORS = {
    "info": "#444444",
    "success": "#1b6e3c",
    "error": "#a61b1b",
}


def resolve_available_values(
    requested: Iterable[float],
    available: Iterable[float],
    *,
    name: str,
) -> tuple[float, ...]:
    if not isinstance(name, str) or not name.strip():
        raise ValueError("name must be a non-empty string")
    label = name.strip()
    try:
        requested_values = np.asarray(tuple(requested), dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must contain numeric values") from exc
    try:
        available_values = np.asarray(tuple(available), dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"available values for {label} must be numeric") from exc
    if requested_values.ndim != 1 or requested_values.size == 0:
        raise ValueError(f"{label} must contain at least one value")
    if not np.all(np.isfinite(requested_values)):
        raise ValueError(f"{label} must contain only finite values")
    if np.any(requested_values <= 0.0):
        raise ValueError(f"{label} must contain only positive values")
    if available_values.ndim != 1 or available_values.size == 0:
        raise ValueError(f"no computed values are available for {label}")
    if (
        not np.all(np.isfinite(available_values))
        or np.any(available_values <= 0.0)
    ):
        raise ValueError("available values must be positive and finite")

    for values, value_label in (
        (requested_values, label),
        (available_values, "available values"),
    ):
        for index, value in enumerate(values):
            if np.any(np.isclose(
                values[:index],
                value,
                rtol=1e-10,
                atol=1e-12 * max(1.0, abs(float(value))),
            )):
                raise ValueError(f"{value_label} must not contain duplicates")

    resolved: list[float] = []
    unavailable: list[float] = []
    for requested_value in requested_values:
        matches = np.flatnonzero(np.isclose(
            available_values,
            requested_value,
            rtol=1e-10,
            atol=1e-12 * max(1.0, abs(float(requested_value))),
        ))
        if matches.size == 0:
            unavailable.append(float(requested_value))
            continue
        if matches.size > 1:
            raise ValueError(
                f"computed values contain multiple matches for "
                f"{label}={requested_value:.4g}"
            )
        matched = float(available_values[matches[0]])
        resolved.append(matched)

    if unavailable:
        values = ", ".join(f"{value:.4g}" for value in unavailable)
        raise ValueError(
            f"{label} contains values that were not previously computed: "
            f"{values}. Rerun the increment-computation cell to add them."
        )
    return tuple(resolved)


def _remove_artist(artist: Any | None) -> None:
    if artist is not None:
        artist.remove()


def _set_adaptive_alpha_limits(
    ax: Axes,
    alpha: np.ndarray,
    reference: float | None,
) -> None:
    values = np.asarray(alpha, dtype=float).ravel()
    values = values[np.isfinite(values)]
    if values.size == 0:
        raise ValueError("alpha display values must contain a finite value")
    if reference is not None:
        reference_value = float(reference)
        if not np.isfinite(reference_value):
            raise ValueError("alpha_reference must be finite")
        values = np.append(values, reference_value)

    data_lower = float(np.min(values))
    data_upper = float(np.max(values))
    data_span = data_upper - data_lower
    padding = max(_ALPHA_MIN_PADDING, _ALPHA_PADDING_FRACTION * data_span)
    lower = data_lower - padding
    upper = data_upper + padding

    if upper - lower < _ALPHA_MIN_DISPLAY_SPAN:
        center = 0.5 * (data_lower + data_upper)
        lower = center - 0.5 * _ALPHA_MIN_DISPLAY_SPAN
        upper = center + 0.5 * _ALPHA_MIN_DISPLAY_SPAN

    if lower < _ALPHA_DISPLAY_MIN:
        upper += _ALPHA_DISPLAY_MIN - lower
        lower = _ALPHA_DISPLAY_MIN
    if upper > _ALPHA_DISPLAY_MAX:
        lower -= upper - _ALPHA_DISPLAY_MAX
        upper = _ALPHA_DISPLAY_MAX
    lower = max(_ALPHA_DISPLAY_MIN, lower)
    upper = min(_ALPHA_DISPLAY_MAX, upper)

    ax.set_ylim(lower, upper)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5, min_n_ticks=4))
    ax.yaxis.set_major_formatter(StrMethodFormatter("{x:.4g}"))


def _coordinate_vectors(
    x: np.ndarray,
    y: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    x_values = np.array(x, dtype=float, copy=True).ravel()
    y_values = np.array(y, dtype=float, copy=True).ravel()
    if x_values.size < 2 or x_values.size != y_values.size:
        raise ValueError("x and y must contain the same number of observations")
    if not np.all(np.isfinite(x_values)) or not np.all(np.isfinite(y_values)):
        raise ValueError("x and y must contain only finite values")
    return x_values, y_values


def _mask_with_size(mask: np.ndarray, size: int, label: str) -> np.ndarray:
    values = np.asarray(mask)
    if values.size != size:
        raise ValueError(f"{label} must contain one entry per observation")
    if values.dtype.kind == "b":
        return np.array(values, dtype=bool, copy=True, order="C")
    if values.dtype.kind not in "iuf":
        raise ValueError(f"{label} must contain only booleans or numeric 0/1")
    numeric = np.asarray(values, dtype=np.float64)
    if (
        not np.all(np.isfinite(numeric))
        or np.any((numeric != 0.0) & (numeric != 1.0))
    ):
        raise ValueError(f"{label} must contain only booleans or numeric 0/1")
    return np.ascontiguousarray(numeric, dtype=bool)


def _seed_selector_configuration(
    ax: Axes,
    mask_builder: Callable[..., np.ndarray],
    min_seed_points: int,
    point_size: float,
    mode_colors: tuple[str, str],
) -> tuple[int, float, tuple[str, str]]:
    if not isinstance(ax, Axes):
        raise TypeError("ax must be a Matplotlib Axes")
    if not callable(mask_builder):
        raise TypeError("mask_builder must be callable")
    if isinstance(min_seed_points, bool) or not isinstance(
        min_seed_points,
        (int, np.integer),
    ):
        raise ValueError("min_seed_points must be a positive integer")
    minimum = int(min_seed_points)
    if minimum < 1:
        raise ValueError("min_seed_points must be a positive integer")
    if isinstance(point_size, (bool, np.bool_)):
        raise ValueError("point_size must be positive and finite")
    try:
        marker_size = float(point_size)
    except (TypeError, ValueError) as exc:
        raise ValueError("point_size must be positive and finite") from exc
    if not np.isfinite(marker_size) or marker_size <= 0.0:
        raise ValueError("point_size must be positive and finite")
    try:
        colors = tuple(mode_colors)
    except TypeError as exc:
        raise ValueError("mode_colors must contain exactly two colors") from exc
    if len(colors) != 2:
        raise ValueError("mode_colors must contain exactly two colors")
    return minimum, marker_size, (colors[0], colors[1])


def _status_markup(message: str, *, kind: str) -> str:
    if kind not in _STATUS_COLORS:
        raise ValueError(f"unknown status kind: {kind!r}")
    return (
        f"<span style='color:{_STATUS_COLORS[kind]}'>"
        f"{escape(str(message))}</span>"
    )


def _integer_at_least(value: int, *, name: str, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer of at least {minimum}")
    result = int(value)
    if result < minimum:
        raise ValueError(f"{name} must be an integer of at least {minimum}")
    return result


class PolygonSeedSelector2D:

    def __init__(
        self,
        ax: Axes,
        x: np.ndarray,
        y: np.ndarray,
        mask_builder: MaskBuilder2D,
        *,
        min_seed_points: int = 2,
        point_size: float = 20.0,
        mode_colors: tuple[str, str] = ("tab:blue", "tab:orange"),
    ) -> None:
        minimum, marker_size, colors = _seed_selector_configuration(
            ax,
            mask_builder,
            min_seed_points,
            point_size,
            mode_colors,
        )

        self.ax = ax
        self.figure = ax.figure
        self.x, self.y = _coordinate_vectors(x, y)
        self._mask_builder = mask_builder
        self._min_seed_points = minimum
        self._mode_colors = {1: colors[0], 2: colors[1]}
        self._closed = False
        self._candidate_vertices: tuple[tuple[float, float], ...] | None = None
        self._candidate_mask: np.ndarray | None = None
        self._confirmed_vertices: dict[
            int, tuple[tuple[float, float], ...] | None
        ] = {1: None, 2: None}
        self._confirmed_masks: dict[int, np.ndarray | None] = {1: None, 2: None}

        self.mode = widgets.ToggleButtons(
            options=(("Mode 1", 1), ("Mode 2", 2)),
            value=1,
            description="Seed:",
        )
        self.confirm_button = widgets.Button(
            description="Confirm polygon",
            icon="check",
            button_style="success",
            disabled=True,
            tooltip="Use the current polygon as the selected mode seed",
        )
        self.clear_button = widgets.Button(
            description="Clear mode",
            icon="trash",
            tooltip="Clear the active mode selection",
        )
        self.reset_button = widgets.Button(
            description="Reset all",
            icon="refresh",
            tooltip="Clear both mode selections",
        )
        self.status = widgets.HTML()
        self.widget = widgets.VBox(
            [
                self.mode,
                widgets.HBox(
                    [self.confirm_button, self.clear_button, self.reset_button]
                ),
                self.status,
            ]
        )

        self._candidate_artist = ax.scatter(
            [],
            [],
            s=marker_size * 1.25,
            facecolors="none",
            edgecolors=self._mode_colors[1],
            linewidths=1.5,
            zorder=5,
        )
        self._confirmed_artists = {
            mode: ax.scatter(
                [],
                [],
                s=marker_size,
                color=color,
                alpha=0.65,
                edgecolors="none",
                label=f"Mode {mode} seeds",
                zorder=4,
            )
            for mode, color in self._mode_colors.items()
        }
        self.selector = PolygonSelector(
            ax,
            self._on_polygon,
            useblit=False,
            props={"color": "0.2", "linewidth": 1.0, "alpha": 0.9},
            handle_props={
                "marker": "o",
                "markersize": 3,
                "markerfacecolor": "0.2",
                "markeredgecolor": "white",
                "markeredgewidth": 0.6,
            },
        )

        self.mode.observe(self._on_mode_change, names="value")
        self.confirm_button.on_click(self._confirm_polygon)
        self.clear_button.on_click(self._clear_mode)
        self.reset_button.on_click(self._reset_all)
        self._set_status("Draw a Mode 1 polygon.", kind="info")

    @property
    def is_complete(self) -> bool:
        return (
            all(mask is not None for mask in self._confirmed_masks.values())
            and not self._has_pending_polygon()
        )

    @property
    def seed_counts(self) -> tuple[int, int]:
        return tuple(
            0 if self._confirmed_masks[mode] is None
            else int(np.count_nonzero(self._confirmed_masks[mode]))
            for mode in (1, 2)
        )

    def confirmed_masks(self) -> tuple[np.ndarray, np.ndarray]:
        if self._has_pending_polygon():
            raise RuntimeError(
                "confirm or clear the current polygon before continuing"
            )
        if not self.is_complete:
            raise RuntimeError("confirm both polygon seeds before continuing")
        mask_1 = self._confirmed_masks[1]
        mask_2 = self._confirmed_masks[2]
        assert mask_1 is not None and mask_2 is not None
        return mask_1.copy(), mask_2.copy()

    def confirmed_vertices(
        self,
    ) -> tuple[
        tuple[tuple[float, float], ...],
        tuple[tuple[float, float], ...],
    ]:
        if not self.is_complete:
            raise RuntimeError("confirm both polygon seeds before continuing")
        vertices_1 = self._confirmed_vertices[1]
        vertices_2 = self._confirmed_vertices[2]
        assert vertices_1 is not None and vertices_2 is not None
        return vertices_1, vertices_2

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self.mode.unobserve(self._on_mode_change, names="value")
        self.confirm_button.on_click(self._confirm_polygon, remove=True)
        self.clear_button.on_click(self._clear_mode, remove=True)
        self.reset_button.on_click(self._reset_all, remove=True)
        self.selector.disconnect_events()
        self.widget.close()

    def _on_polygon(self, vertices: Sequence[tuple[float, float]]) -> None:
        try:
            normalized = tuple(
                (float(vertex[0]), float(vertex[1])) for vertex in vertices
            )
            if len(normalized) < 3:
                raise ValueError("a seed polygon requires at least three vertices")
            vertex_array = np.asarray(normalized, dtype=float)
            if not np.all(np.isfinite(vertex_array)):
                raise ValueError("polygon vertices must be finite")
            mask = _mask_with_size(
                self._mask_builder(normalized),
                self.x.size,
                "polygon mask",
            )
            self._validate_candidate(mask)
        except (TypeError, ValueError) as exc:
            self._clear_candidate(clear_selector=False)
            self._set_status(str(exc), kind="error")
            return

        self._candidate_vertices = normalized
        self._candidate_mask = mask
        self._candidate_artist.set_offsets(
            np.column_stack((self.x[mask.ravel()], self.y[mask.ravel()]))
        )
        self._candidate_artist.set_edgecolor(
            self._mode_colors[int(self.mode.value)]
        )
        self.confirm_button.disabled = False
        self._set_status(
            f"Mode {self.mode.value} preview: "
            f"{int(np.count_nonzero(mask))} observations.",
            kind="info",
        )
        self.figure.canvas.draw_idle()

    def _validate_candidate(self, mask: np.ndarray) -> None:
        count = int(np.count_nonzero(mask))
        if count < self._min_seed_points:
            raise ValueError(
                f"the polygon must select at least {self._min_seed_points} observations"
            )
        if count == mask.size:
            raise ValueError("a seed polygon cannot select the complete field")
        other_mode = 2 if int(self.mode.value) == 1 else 1
        other_mask = self._confirmed_masks[other_mode]
        if other_mask is not None and np.any(mask.ravel() & other_mask.ravel()):
            raise ValueError(
                f"the polygon overlaps the confirmed Mode {other_mode} seed"
            )

    def _confirm_polygon(self, _: widgets.Button) -> None:
        if self._candidate_mask is None or self._candidate_vertices is None:
            self._set_status(
                "Select at least three polygon vertices before confirming.",
                kind="error",
            )
            return
        mode = int(self.mode.value)
        try:
            self._validate_candidate(self._candidate_mask)
        except ValueError as exc:
            self._set_status(str(exc), kind="error")
            return

        self._confirmed_masks[mode] = self._candidate_mask.copy()
        self._confirmed_vertices[mode] = self._candidate_vertices
        self._update_confirmed_artist(mode)
        self._clear_candidate(clear_selector=True)

        count_1, count_2 = self.seed_counts
        if self.is_complete:
            self._set_status(
                f"Seeds confirmed: Mode 1 = {count_1}, Mode 2 = {count_2}.",
                kind="success",
            )
        else:
            other_mode = 2 if mode == 1 else 1
            self.mode.value = other_mode
            self._set_status(
                f"Mode {mode} confirmed with "
                f"{self.seed_counts[mode - 1]} observations.",
                kind="success",
            )
        self.figure.canvas.draw_idle()

    def _clear_mode(self, _: widgets.Button) -> None:
        mode = int(self.mode.value)
        self._confirmed_masks[mode] = None
        self._confirmed_vertices[mode] = None
        self._confirmed_artists[mode].set_offsets(_EMPTY_OFFSETS)
        self._clear_candidate(clear_selector=True)
        self._set_status(f"Mode {mode} selection cleared.", kind="info")
        self.figure.canvas.draw_idle()

    def _reset_all(self, _: widgets.Button) -> None:
        for mode in (1, 2):
            self._confirmed_masks[mode] = None
            self._confirmed_vertices[mode] = None
            self._confirmed_artists[mode].set_offsets(_EMPTY_OFFSETS)
        self.mode.value = 1
        self._clear_candidate(clear_selector=True)
        self._set_status("Both mode selections were cleared.", kind="info")
        self.figure.canvas.draw_idle()

    def _on_mode_change(self, change: dict[str, Any]) -> None:
        if change.get("name") != "value":
            return
        self._clear_candidate(clear_selector=True)
        self._set_status(
            f"Draw a Mode {int(change['new'])} polygon.",
            kind="info",
        )
        self.figure.canvas.draw_idle()

    def _update_confirmed_artist(self, mode: int) -> None:
        mask = self._confirmed_masks[mode]
        if mask is None:
            offsets = _EMPTY_OFFSETS
        else:
            flat_mask = mask.ravel()
            offsets = np.column_stack((self.x[flat_mask], self.y[flat_mask]))
        self._confirmed_artists[mode].set_offsets(offsets)

    def _clear_candidate(self, *, clear_selector: bool) -> None:
        self._candidate_vertices = None
        self._candidate_mask = None
        self._candidate_artist.set_offsets(_EMPTY_OFFSETS)
        self.confirm_button.disabled = True
        if clear_selector:
            self.selector.clear()

    def _set_status(self, message: str, *, kind: str) -> None:
        self.status.value = _status_markup(message, kind=kind)

    def _has_pending_polygon(self) -> bool:
        return (
            self._candidate_mask is not None
            or self._candidate_vertices is not None
            or bool(self.selector.verts)
        )


class IntervalSeedSelector1D:

    def __init__(
        self,
        ax: Axes,
        x: np.ndarray,
        y: np.ndarray,
        mask_builder: IntervalMaskBuilder,
        *,
        min_seed_points: int = 2,
        point_size: float = 20.0,
        mode_colors: tuple[str, str] = ("tab:blue", "tab:orange"),
    ) -> None:
        minimum, marker_size, colors = _seed_selector_configuration(
            ax,
            mask_builder,
            min_seed_points,
            point_size,
            mode_colors,
        )

        self.ax = ax
        self.figure = ax.figure
        self.x, self.y = _coordinate_vectors(x, y)
        if np.unique(self.x).size != self.x.size:
            raise ValueError("x coordinates must be unique")
        self._mask_builder = mask_builder
        self._min_seed_points = minimum
        self._mode_colors = {1: colors[0], 2: colors[1]}
        self._closed = False
        self._candidate_interval: tuple[float, float] | None = None
        self._candidate_mask: np.ndarray | None = None
        self._confirmed_intervals: dict[
            int, tuple[float, float] | None
        ] = {1: None, 2: None}
        self._confirmed_masks: dict[int, np.ndarray | None] = {
            1: None,
            2: None,
        }
        self._interval_patches: dict[int, Any | None] = {1: None, 2: None}

        self.mode = widgets.ToggleButtons(
            options=(("Mode 1", 1), ("Mode 2", 2)),
            value=1,
            description="Seed:",
        )
        self.confirm_interval_button = widgets.Button(
            description="Confirm interval",
            icon="check",
            button_style="success",
            disabled=True,
            tooltip="Confirm the current interval for the active mode",
        )
        self.clear_button = widgets.Button(
            description="Clear mode",
            icon="trash",
            tooltip="Clear all intervals assigned to the active mode",
        )
        self.reset_button = widgets.Button(
            description="Reset all",
            icon="refresh",
            tooltip="Clear both mode interval selections",
        )
        self.status = widgets.HTML()
        self.widget = widgets.VBox(
            [
                self.mode,
                widgets.HBox(
                    [
                        self.confirm_interval_button,
                        self.clear_button,
                        self.reset_button,
                    ]
                ),
                self.status,
            ]
        )

        self._candidate_artist = ax.scatter(
            [],
            [],
            s=marker_size * 1.25,
            facecolors="none",
            edgecolors=self._mode_colors[1],
            linewidths=1.5,
            zorder=5,
        )
        self._mode_artists = {
            mode: ax.scatter(
                [],
                [],
                s=marker_size,
                color=color,
                alpha=0.8,
                edgecolors="none",
                label=f"Mode {mode} seeds",
                zorder=4,
            )
            for mode, color in self._mode_colors.items()
        }
        self.selector = SpanSelector(
            ax,
            self._on_span,
            "horizontal",
            minspan=0.0,
            useblit=False,
            props={"facecolor": self._mode_colors[1], "alpha": 0.15},
            interactive=True,
            drag_from_anywhere=True,
            ignore_event_outside=True,
            snap_values=np.sort(self.x),
        )

        self.mode.observe(self._on_mode_change, names="value")
        self.confirm_interval_button.on_click(self._confirm_interval)
        self.clear_button.on_click(self._clear_mode)
        self.reset_button.on_click(self._reset_all)
        self._update_controls()
        self._set_status("Drag a Mode 1 interval.", kind="info")

    @property
    def is_complete(self) -> bool:
        return (
            all(mask is not None for mask in self._confirmed_masks.values())
            and self._candidate_interval is None
        )

    @property
    def intervals(
        self,
    ) -> tuple[
        tuple[float, float] | None,
        tuple[float, float] | None,
    ]:
        return (
            self._confirmed_intervals[1],
            self._confirmed_intervals[2],
        )

    @property
    def seed_counts(self) -> tuple[int, int]:
        return tuple(
            0 if self._confirmed_masks[mode] is None
            else int(np.count_nonzero(self._confirmed_masks[mode]))
            for mode in (1, 2)
        )

    def confirmed_masks(self) -> tuple[np.ndarray, np.ndarray]:
        if self._candidate_interval is not None:
            raise RuntimeError(
                "confirm or clear the current interval before continuing"
            )
        if not self.is_complete:
            raise RuntimeError(
                "confirm one valid interval for each mode before continuing"
            )
        mask_1 = self._confirmed_masks[1]
        mask_2 = self._confirmed_masks[2]
        assert mask_1 is not None and mask_2 is not None
        return mask_1.copy(), mask_2.copy()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self.mode.unobserve(self._on_mode_change, names="value")
        self.confirm_interval_button.on_click(
            self._confirm_interval,
            remove=True,
        )
        self.clear_button.on_click(self._clear_mode, remove=True)
        self.reset_button.on_click(self._reset_all, remove=True)
        self.selector.disconnect_events()
        self.widget.close()

    def _on_span(self, lower: float, upper: float) -> None:
        if not np.isfinite(lower) or not np.isfinite(upper):
            self._clear_candidate()
            self._set_status("Interval bounds must be finite.", kind="error")
            return
        snapped_lower = float(self.x[np.argmin(np.abs(self.x - lower))])
        snapped_upper = float(self.x[np.argmin(np.abs(self.x - upper))])
        if snapped_lower > snapped_upper:
            snapped_lower, snapped_upper = snapped_upper, snapped_lower
        candidate = (snapped_lower, snapped_upper)
        try:
            candidate_mask = _mask_with_size(
                self._mask_builder((candidate,)),
                self.x.size,
                "interval mask",
            ).ravel()
            self._validate_candidate(candidate_mask)
        except (TypeError, ValueError) as exc:
            self._clear_candidate()
            self._set_status(str(exc), kind="error")
            return

        self._candidate_interval = candidate
        self._candidate_mask = candidate_mask
        self._candidate_artist.set_offsets(
            np.column_stack((self.x[candidate_mask], self.y[candidate_mask]))
        )
        self._candidate_artist.set_edgecolor(
            self._mode_colors[int(self.mode.value)]
        )
        self.confirm_interval_button.disabled = False
        self._set_status(
            f"Mode {self.mode.value} preview: "
            f"{int(np.count_nonzero(candidate_mask))} observations.",
            kind="info",
        )
        self.figure.canvas.draw_idle()

    def _confirm_interval(self, _: widgets.Button) -> None:
        if self._candidate_interval is None or self._candidate_mask is None:
            self._set_status(
                "Drag an interval before confirming it.",
                kind="error",
            )
            return
        mode = int(self.mode.value)
        other_mode = 2 if mode == 1 else 1
        try:
            self._validate_candidate(self._candidate_mask)
            tentative_intervals = dict(self._confirmed_intervals)
            tentative_intervals[mode] = self._candidate_interval
            tentative_masks: dict[int, np.ndarray | None] = {1: None, 2: None}
            for current_mode, interval in tentative_intervals.items():
                if interval is None:
                    continue
                tentative_masks[current_mode] = _mask_with_size(
                    self._mask_builder((interval,)),
                    self.x.size,
                    f"Mode {current_mode} mask",
                ).ravel()

            candidate_mask = tentative_masks[mode]
            assert candidate_mask is not None
            self._validate_candidate(candidate_mask)

            if tentative_intervals[other_mode] is not None:
                mask_1 = tentative_masks[1]
                mask_2 = tentative_masks[2]
                assert mask_1 is not None and mask_2 is not None
                self._validate_final_masks(mask_1, mask_2)
        except (TypeError, ValueError) as exc:
            self._set_status(str(exc), kind="error")
            return

        other_was_empty = self._confirmed_intervals[other_mode] is None
        self._confirmed_intervals = tentative_intervals
        self._confirmed_masks = tentative_masks
        self._clear_candidate()
        self._update_artists()
        self._update_controls()

        if self.is_complete:
            count_1, count_2 = self.seed_counts
            self._set_status(
                f"Seeds ready: Mode 1 = {count_1}, Mode 2 = {count_2}.",
                kind="success",
            )
        else:
            if other_was_empty:
                self.mode.value = other_mode
            self._set_status(
                f"Mode {mode} interval confirmed; "
                f"{self.seed_counts[mode - 1]} observations selected. "
                f"Mode {other_mode} is active.",
                kind="success",
            )
        self.figure.canvas.draw_idle()

    def _clear_mode(self, _: widgets.Button) -> None:
        mode = int(self.mode.value)
        self._confirmed_intervals[mode] = None
        self._confirmed_masks[mode] = None
        self._clear_candidate()
        self._update_artists()
        self._update_controls()
        self._set_status(f"Mode {mode} interval cleared.", kind="info")
        self.figure.canvas.draw_idle()

    def _reset_all(self, _: widgets.Button) -> None:
        self._confirmed_intervals = {1: None, 2: None}
        self._confirmed_masks = {1: None, 2: None}
        self.mode.value = 1
        self._clear_candidate()
        self._update_artists()
        self._update_controls()
        self._set_status("Both mode interval selections were cleared.", kind="info")
        self.figure.canvas.draw_idle()

    def _validate_candidate(self, mask: np.ndarray) -> None:
        count = int(np.count_nonzero(mask))
        if count < self._min_seed_points:
            raise ValueError(
                f"the interval must select at least "
                f"{self._min_seed_points} observations"
            )
        if count == mask.size:
            raise ValueError("a seed interval cannot select the complete series")
        other_mode = 2 if int(self.mode.value) == 1 else 1
        other_mask = self._confirmed_masks[other_mode]
        if other_mask is not None and np.any(mask & other_mask):
            raise ValueError(
                f"the interval overlaps the confirmed Mode {other_mode} seed"
            )

    def _validate_final_masks(
        self,
        mask_1: np.ndarray,
        mask_2: np.ndarray,
    ) -> None:
        for mode, mask in ((1, mask_1), (2, mask_2)):
            if int(np.count_nonzero(mask)) < self._min_seed_points:
                raise ValueError(
                    f"Mode {mode} must select at least "
                    f"{self._min_seed_points} observations"
                )
        if np.any(mask_1.ravel() & mask_2.ravel()):
            raise ValueError("Mode 1 and Mode 2 seed intervals must not overlap")

    def _on_mode_change(self, change: dict[str, Any]) -> None:
        if change.get("name") != "value":
            return
        self._clear_candidate()
        self._update_controls()
        self._set_status(
            f"Drag a Mode {int(change['new'])} interval.",
            kind="info",
        )
        self.figure.canvas.draw_idle()

    def _clear_candidate(self) -> None:
        self._candidate_interval = None
        self._candidate_mask = None
        self._candidate_artist.set_offsets(_EMPTY_OFFSETS)
        self.confirm_interval_button.disabled = True
        self.selector.clear()

    def _update_artists(self) -> None:
        for mode in (1, 2):
            mask = self._confirmed_masks[mode]
            self._mode_artists[mode].set_offsets(
                np.column_stack((self.x[mask], self.y[mask]))
                if mask is not None and np.any(mask)
                else _EMPTY_OFFSETS
            )
            patch = self._interval_patches[mode]
            if patch is not None:
                patch.remove()
            interval = self._confirmed_intervals[mode]
            self._interval_patches[mode] = (
                self.ax.axvspan(
                    interval[0],
                    interval[1],
                    color=self._mode_colors[mode],
                    alpha=0.08,
                    zorder=1,
                )
                if interval is not None
                else None
            )

    def _update_controls(self) -> None:
        mode = int(self.mode.value)
        self.clear_button.disabled = self._confirmed_intervals[mode] is None

    def _set_status(self, message: str, *, kind: str) -> None:
        self.status.value = _status_markup(message, kind=kind)


class StableLagSelector:
    """Select and confirm a closed lag interval."""

    def __init__(
        self,
        alpha_ax: Axes,
        sigma_g2_ax: Axes,
        lag: np.ndarray,
        alpha: np.ndarray,
        sigma_g2: np.ndarray,
        *,
        fit_success: np.ndarray | None = None,
        alpha_reference: float | None = None,
        min_successful_lags: int = 2,
        span_color: str = "tab:blue",
        mean_color: str = "black",
        legend_ax: Axes | None = None,
        legend_ncols: int = 4,
    ) -> None:
        if not isinstance(alpha_ax, Axes) or not isinstance(sigma_g2_ax, Axes):
            raise TypeError("alpha_ax and sigma_g2_ax must be Matplotlib Axes")
        if alpha_ax.figure is not sigma_g2_ax.figure:
            raise ValueError("alpha_ax and sigma_g2_ax must belong to the same figure")
        if legend_ax is not None:
            if not isinstance(legend_ax, Axes):
                raise TypeError("legend_ax must be a Matplotlib Axes or None")
            if legend_ax.figure is not alpha_ax.figure:
                raise ValueError("legend_ax must belong to the parameter figure")
            if legend_ax is alpha_ax or legend_ax is sigma_g2_ax:
                raise ValueError("legend_ax must be separate from the parameter axes")
        legend_columns = _integer_at_least(
            legend_ncols,
            name="legend_ncols",
            minimum=1,
        )
        minimum_lags = _integer_at_least(
            min_successful_lags,
            name="min_successful_lags",
            minimum=2,
        )

        arrays = [
            np.array(values, dtype=float, copy=True).ravel()
            for values in (lag, alpha, sigma_g2)
        ]
        sizes = {values.size for values in arrays}
        if len(sizes) != 1 or not arrays[0].size:
            raise ValueError(
                "lag, alpha, and sigma_g2 must be equally sized"
            )
        self.lag, self.alpha, self.sigma_g2 = arrays
        if (
            not np.all(np.isfinite(self.lag))
            or np.any(self.lag <= 0.0)
            or np.any(np.diff(self.lag) <= 0.0)
        ):
            raise ValueError("lag must contain strictly increasing positive values")
        if fit_success is None:
            successful = np.ones(self.lag.size, dtype=bool)
        else:
            successful = _mask_with_size(
                fit_success,
                self.lag.size,
                "fit_success",
            ).ravel()

        self._valid = successful & np.all(
            np.vstack(
                [
                    np.isfinite(self.lag),
                    np.isfinite(self.alpha),
                    np.isfinite(self.sigma_g2),
                ]
            ),
            axis=0,
        )
        if int(np.count_nonzero(self._valid)) < minimum_lags:
            raise ValueError(
                f"at least {minimum_lags} successful finite MOM_B lag fits "
                "are required"
            )

        self.alpha_ax = alpha_ax
        self.sigma_g2_ax = sigma_g2_ax
        self.figure = alpha_ax.figure
        self._min_successful_lags = minimum_lags
        self._span_color = span_color
        self._mean_color = mean_color
        self._legend_ax = legend_ax
        self._legend_ncols = legend_columns
        self._closed = False
        self._legend: Any | None = None
        if self._legend_ax is not None:
            self._legend_ax.set_axis_off()
        self._candidate_mask: np.ndarray | None = None
        self._confirmed_mask: np.ndarray | None = None
        self._candidate_sigma_patch: Any | None = None
        self._confirmed_patches: list[Any] = []
        self._mean_lines: list[Any] = []
        self._alpha_mean: float | None = None
        self._sigma_g2_mean: float | None = None

        _set_adaptive_alpha_limits(
            self.alpha_ax,
            self.alpha[self._valid],
            alpha_reference,
        )

        self.confirm_button = widgets.Button(
            description="Confirm stable range",
            icon="check",
            button_style="success",
            disabled=True,
            tooltip="Use the current lag span to average MOM_B alpha and sigmaG^2",
        )
        self.reset_button = widgets.Button(
            description="Reset",
            icon="refresh",
            disabled=True,
            tooltip="Clear the confirmed stable range",
        )
        self.status = widgets.HTML()
        self.widget = widgets.VBox(
            [
                widgets.HBox([self.confirm_button, self.reset_button]),
                self.status,
            ]
        )

        snap_values = np.unique(np.sort(self.lag[self._valid]))
        self.selector = SpanSelector(
            alpha_ax,
            self._on_span,
            "horizontal",
            minspan=0.0,
            useblit=False,
            props={"facecolor": span_color, "alpha": 0.18},
            interactive=True,
            drag_from_anywhere=True,
            ignore_event_outside=True,
            snap_values=snap_values,
        )
        self.confirm_button.on_click(self._confirm)
        self.reset_button.on_click(self._reset)
        self._set_status(
            "Drag a stable lag range on the alpha panel.",
            kind="info",
        )

    @property
    def is_complete(self) -> bool:
        return self._confirmed_mask is not None

    @property
    def selected_mask(self) -> np.ndarray:
        if self._confirmed_mask is None:
            raise RuntimeError("confirm a stable lag range before continuing")
        return self._confirmed_mask.copy()

    @property
    def selected_lags(self) -> np.ndarray:
        return self.lag[self.selected_mask].copy()

    @property
    def lag_bounds(self) -> tuple[float, float]:
        selected = self.selected_mask
        return (
            float(np.min(self.lag[selected])),
            float(np.max(self.lag[selected])),
        )

    @property
    def alpha_mean(self) -> float:
        if self._alpha_mean is None:
            raise RuntimeError("confirm a stable lag range before continuing")
        return self._alpha_mean

    @property
    def sigma_g2_mean(self) -> float:
        if self._sigma_g2_mean is None:
            raise RuntimeError("confirm a stable lag range before continuing")
        return self._sigma_g2_mean

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        _remove_artist(self._legend)
        self._legend = None
        self.confirm_button.on_click(self._confirm, remove=True)
        self.reset_button.on_click(self._reset, remove=True)
        self.selector.disconnect_events()
        self.widget.close()

    def _on_span(self, lower: float, upper: float) -> None:
        if self.is_complete:
            return
        if not np.isfinite(lower) or not np.isfinite(upper):
            self._clear_candidate()
            self._set_status("Stable-range bounds must be finite.", kind="error")
            return
        valid_lags = self.lag[self._valid]
        snapped_lower = float(valid_lags[np.argmin(np.abs(valid_lags - lower))])
        snapped_upper = float(valid_lags[np.argmin(np.abs(valid_lags - upper))])
        if snapped_lower > snapped_upper:
            snapped_lower, snapped_upper = snapped_upper, snapped_lower
        tolerance = np.finfo(float).eps * max(
            1.0,
            abs(snapped_lower),
            abs(snapped_upper),
        ) * 16.0
        selected = (
            self._valid
            & (self.lag >= snapped_lower - tolerance)
            & (self.lag <= snapped_upper + tolerance)
        )
        count = int(np.count_nonzero(selected))
        if count < self._min_successful_lags:
            self._clear_candidate()
            self._set_status(
                f"Select at least {self._min_successful_lags} successful lag fits.",
                kind="error",
            )
            return

        self._candidate_mask = selected
        _remove_artist(self._candidate_sigma_patch)
        self._candidate_sigma_patch = self.sigma_g2_ax.axvspan(
            snapped_lower,
            snapped_upper,
            color=self._span_color,
            alpha=0.18,
            label="_nolegend_",
        )
        self.confirm_button.disabled = False
        self._set_status(
            f"Preview: {count} successful lags, range "
            f"{snapped_lower:.4g} to {snapped_upper:.4g}.",
            kind="info",
        )
        self.figure.canvas.draw_idle()

    def _confirm(self, _: widgets.Button) -> None:
        if self._candidate_mask is None:
            self._set_status(
                "Drag a stable lag range before confirming.",
                kind="error",
            )
            return

        self._confirmed_mask = self._candidate_mask.copy()
        self._alpha_mean = float(np.mean(self.alpha[self._confirmed_mask]))
        self._sigma_g2_mean = float(np.mean(self.sigma_g2[self._confirmed_mask]))
        lower, upper = (
            float(np.min(self.lag[self._confirmed_mask])),
            float(np.max(self.lag[self._confirmed_mask])),
        )

        self.selector.clear()
        self.selector.set_active(False)
        _remove_artist(self._candidate_sigma_patch)
        self._candidate_sigma_patch = None
        self._confirmed_patches = [
            self.alpha_ax.axvspan(
                lower,
                upper,
                color=self._span_color,
                alpha=0.18,
                label="stable interval",
            ),
            self.sigma_g2_ax.axvspan(
                lower,
                upper,
                color=self._span_color,
                alpha=0.18,
                label="stable interval",
            ),
        ]
        self._mean_lines = [
            self.alpha_ax.axhline(
                self._alpha_mean,
                color=self._mean_color,
                lw=1.5,
                ls="--",
                label="MOM_B stable mean",
            ),
            self.sigma_g2_ax.axhline(
                self._sigma_g2_mean,
                color=self._mean_color,
                lw=1.5,
                ls="--",
                label="MOM_B stable mean",
            ),
        ]
        self._candidate_mask = None
        self.confirm_button.disabled = True
        self.reset_button.disabled = False
        self._refresh_legends()
        self._set_status(
            f"Confirmed {int(np.count_nonzero(self._confirmed_mask))} lags: "
            f"mean alpha = {self._alpha_mean:.4g}, "
            f"mean sigmaG^2 = {self._sigma_g2_mean:.4g}.",
            kind="success",
        )
        self.figure.canvas.draw_idle()

    def _reset(self, _: widgets.Button) -> None:
        self._confirmed_mask = None
        self._alpha_mean = None
        self._sigma_g2_mean = None
        for artist in self._confirmed_patches:
            _remove_artist(artist)
        for artist in self._mean_lines:
            _remove_artist(artist)
        self._confirmed_patches = []
        self._mean_lines = []
        self.selector.set_active(True)
        self.selector.clear()
        self.confirm_button.disabled = True
        self.reset_button.disabled = True
        self._refresh_legends()
        self._set_status(
            "Stable range cleared. Drag a new range on the alpha panel.",
            kind="info",
        )
        self.figure.canvas.draw_idle()

    def _clear_candidate(self) -> None:
        self._candidate_mask = None
        _remove_artist(self._candidate_sigma_patch)
        self._candidate_sigma_patch = None
        self.confirm_button.disabled = True
        self.selector.clear()
        self.figure.canvas.draw_idle()

    def _refresh_legends(self) -> None:
        _remove_artist(self._legend)
        self._legend = None
        if not self.is_complete:
            return

        unique: dict[str, Any] = {}
        for ax in (self.alpha_ax, self.sigma_g2_ax):
            handles, labels = ax.get_legend_handles_labels()
            for handle, label in zip(handles, labels):
                if label and not label.startswith("_"):
                    unique.setdefault(label, handle)
        if not unique:
            return

        if self._legend_ax is None:
            self._legend = self.figure.legend(
                unique.values(),
                unique.keys(),
                loc="outside lower center",
                ncols=min(self._legend_ncols, len(unique)),
            )
        else:
            self._legend = self._legend_ax.legend(
                unique.values(),
                unique.keys(),
                loc="center",
                ncols=min(self._legend_ncols, len(unique)),
            )

    def _set_status(self, message: str, *, kind: str) -> None:
        self.status.value = _status_markup(message, kind=kind)


class GSGMixStableLagSelector:

    def __init__(
        self,
        alpha_axes: Sequence[Axes],
        sigma_g2_axes: Sequence[Axes],
        lag: Sequence[np.ndarray],
        alpha: Sequence[np.ndarray],
        sigma_g2: Sequence[np.ndarray],
        *,
        fit_success: Sequence[np.ndarray | None] | None = None,
        alpha_reference: Sequence[float] | None = None,
        min_successful_lags: int = 2,
        mode_labels: Sequence[str] = ("Mode 1", "Mode 2"),
        span_colors: Sequence[str] = ("tab:blue", "tab:orange"),
        mean_color: str = "black",
        legend_axes: Sequence[Axes | None] | None = None,
        legend_ncols: int = 4,
    ) -> None:
        alpha_axes_values = self._pair(alpha_axes, label="alpha_axes")
        sigma_axes_values = self._pair(sigma_g2_axes, label="sigma_g2_axes")
        lag_values = self._pair(lag, label="lag")
        alpha_values = self._pair(alpha, label="alpha")
        sigma_values = self._pair(sigma_g2, label="sigma_g2")
        label_values = self._pair(mode_labels, label="mode_labels")
        if any(not isinstance(value, str) for value in label_values):
            raise ValueError("mode_labels must contain two non-empty strings")
        labels = tuple(value.strip() for value in label_values)
        colors = tuple(str(value).strip() for value in self._pair(
            span_colors,
            label="span_colors",
        ))
        if any(not label for label in labels):
            raise ValueError("mode_labels must contain two non-empty labels")
        if any(not color for color in colors):
            raise ValueError("span_colors must contain two non-empty colors")
        if fit_success is None:
            success_values: tuple[np.ndarray | None, np.ndarray | None] = (
                None,
                None,
            )
        else:
            success_values = self._pair(fit_success, label="fit_success")
        if alpha_reference is None:
            reference_values: tuple[float | None, float | None] = (None, None)
        else:
            reference_values = self._pair(
                alpha_reference,
                label="alpha_reference",
            )
        if legend_axes is None:
            legend_axes_values: tuple[Axes | None, Axes | None] = (None, None)
        else:
            legend_axes_values = self._pair(legend_axes, label="legend_axes")

        self.mode_1 = StableLagSelector(
            alpha_axes_values[0],
            sigma_axes_values[0],
            lag_values[0],
            alpha_values[0],
            sigma_values[0],
            fit_success=success_values[0],
            alpha_reference=reference_values[0],
            min_successful_lags=min_successful_lags,
            span_color=colors[0],
            mean_color=mean_color,
            legend_ax=legend_axes_values[0],
            legend_ncols=legend_ncols,
        )
        try:
            self.mode_2 = StableLagSelector(
                alpha_axes_values[1],
                sigma_axes_values[1],
                lag_values[1],
                alpha_values[1],
                sigma_values[1],
                fit_success=success_values[1],
                alpha_reference=reference_values[1],
                min_successful_lags=min_successful_lags,
                span_color=colors[1],
                mean_color=mean_color,
                legend_ax=legend_axes_values[1],
                legend_ncols=legend_ncols,
            )
        except Exception:
            self.mode_1.close()
            raise
        if self.mode_1.figure is not self.mode_2.figure:
            self.mode_1.close()
            self.mode_2.close()
            raise ValueError("all MIX stable-lag axes must belong to the same figure")

        self.figure = self.mode_1.figure
        self.widget = widgets.VBox(
            [
                widgets.HTML(f"<b>{escape(labels[0])}</b>"),
                self.mode_1.widget,
                widgets.HTML(f"<b>{escape(labels[1])}</b>"),
                self.mode_2.widget,
            ]
        )
        self._closed = False

    @staticmethod
    def _pair(values: Sequence[Any], *, label: str) -> tuple[Any, Any]:
        if isinstance(values, (str, bytes)):
            raise ValueError(f"{label} must contain exactly two entries")
        try:
            pair = tuple(values)
        except TypeError as exc:
            raise ValueError(
                f"{label} must contain exactly two entries"
            ) from exc
        if len(pair) != 2:
            raise ValueError(f"{label} must contain exactly two entries")
        return pair[0], pair[1]

    @property
    def selectors(self) -> tuple[StableLagSelector, StableLagSelector]:
        return self.mode_1, self.mode_2

    @property
    def is_complete(self) -> bool:
        return all(selector.is_complete for selector in self.selectors)

    @property
    def selected_masks(self) -> tuple[np.ndarray, np.ndarray]:
        return tuple(
            selector.selected_mask for selector in self.selectors
        )

    @property
    def selected_lags(self) -> tuple[np.ndarray, np.ndarray]:
        return tuple(
            selector.selected_lags
            for selector in self.selectors
        )

    @property
    def lag_bounds(
        self,
    ) -> tuple[tuple[float, float], tuple[float, float]]:
        return tuple(selector.lag_bounds for selector in self.selectors)

    @property
    def alpha_means(self) -> tuple[float, float]:
        return tuple(selector.alpha_mean for selector in self.selectors)

    @property
    def sigma_g2_means(self) -> tuple[float, float]:
        return tuple(selector.sigma_g2_mean for selector in self.selectors)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for selector in self.selectors:
            selector.close()
        self.widget.close()
