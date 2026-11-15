"""Sequential Bayesian classification for GSG-MIX."""

from __future__ import annotations

from dataclasses import dataclass
import math

from numba import njit
import numpy as np


GSG_ALPHA_MAX = 1.99
MAX_CLASSIFIER_REPS = 1000
CLASSIFIER_PARAMETER_COLUMNS = (
    "p",
    "mu1",
    "mu2",
    "alpha1",
    "alpha2",
    "sigmaG1",
    "sigmaG2",
)
CLASSIFIER_DIAGNOSTIC_COLUMNS = (
    "rep",
    "p",
    "n1",
    "n2",
    "mu1",
    "mu2",
    "m2_1",
    "m2_2",
    "m4_1",
    "m4_2",
    "ratio1",
    "ratio2",
    "alpha1",
    "alpha2",
    "sigmaG1",
    "sigmaG2",
    "fallback1",
    "fallback2",
    "n_changed",
)
TERMINATION_CONVERGED = "converged"
TERMINATION_MODE_COLLAPSE = "mode_collapse"
TERMINATION_MAX_REPS = "max_reps"
CLASSIFIER_TERMINATION_STATUSES = frozenset(
    {
        TERMINATION_CONVERGED,
        TERMINATION_MODE_COLLAPSE,
        TERMINATION_MAX_REPS,
    }
)
_SQRT_TWO = math.sqrt(2.0)
_SQRT_TWO_PI = math.sqrt(2.0 * math.pi)


@dataclass(frozen=True)
class ClassificationBackendResult:

    preliminary_parameters: np.ndarray
    preliminary_diagnostics: np.ndarray
    parameters: np.ndarray
    diagnostics: np.ndarray
    indicator: np.ndarray
    converged: bool
    n_reps: int
    termination_status: str


@njit(cache=True, inline="always")
def _update_raw_moments(
    raw_moments: np.ndarray,
    mode_index: int,
    value: float,
    sign: float,
) -> None:
    square = value * value
    raw_moments[mode_index, 0] += sign
    raw_moments[mode_index, 1] += sign * value
    raw_moments[mode_index, 2] += sign * square
    raw_moments[mode_index, 3] += sign * square * value
    raw_moments[mode_index, 4] += sign * square * square


@njit(cache=True, inline="always")
def _mom_a_parameters(
    raw: np.ndarray,
) -> tuple[float, float, float, float, float, float, float]:
    """Return mean, M2, M4, ratio, alpha, sigmaG, and fallback from one mode's
    raw moment sums.
    """
    count = raw[0]
    if count < 2.0:
        return math.nan, math.nan, math.nan, math.nan, math.nan, math.nan, 1.0

    mean_value = raw[1] / count
    variance_population = raw[2] / count - mean_value * mean_value
    variance = variance_population * count / (count - 1.0)
    fourth_population = (
        raw[4] / count
        - 4.0 * mean_value * raw[3] / count
        + 6.0 * mean_value * mean_value * raw[2] / count
        - 3.0 * mean_value**4
    )
    if (
        not math.isfinite(mean_value)
        or not math.isfinite(variance)
        or variance <= 0.0
        or not math.isfinite(variance_population)
        or variance_population <= 0.0
        or not math.isfinite(fourth_population)
        or fourth_population <= 0.0
    ):
        return mean_value, variance, math.nan, math.nan, math.nan, math.nan, 1.0

    biased_kurtosis = fourth_population / (variance_population * variance_population)
    fourth_moment = biased_kurtosis * variance * variance
    ratio = fourth_moment / (3.0 * variance * variance)
    if (
        not math.isfinite(fourth_moment)
        or fourth_moment <= 0.0
        or not math.isfinite(ratio)
        or ratio <= 0.0
    ):
        return mean_value, variance, math.nan, math.nan, math.nan, math.nan, 1.0

    fallback = math.log(ratio) <= 0.0
    if fallback:
        alpha = GSG_ALPHA_MAX
    else:
        alpha = 2.0 - 0.5 * math.sqrt(math.log(ratio))
        if not math.isfinite(alpha) or alpha <= 0.0:
            return mean_value, variance, fourth_moment, ratio, math.nan, math.nan, 1.0
        alpha = min(alpha, GSG_ALPHA_MAX)
    sigma_g_squared = variance * math.exp(-2.0 * (2.0 - alpha) ** 2)
    if not math.isfinite(sigma_g_squared) or sigma_g_squared <= 0.0:
        return mean_value, variance, fourth_moment, ratio, alpha, math.nan, 1.0
    sigma_g = math.sqrt(sigma_g_squared)
    return (
        mean_value,
        variance,
        fourth_moment,
        ratio,
        alpha,
        sigma_g,
        1.0 if fallback else 0.0,
    )


@njit(cache=True, inline="always")
def _valid_mom_a_parameters(parameters: tuple) -> bool:
    return (
        math.isfinite(parameters[0])
        and math.isfinite(parameters[1])
        and parameters[1] > 0.0
        and math.isfinite(parameters[2])
        and parameters[2] > 0.0
        and math.isfinite(parameters[3])
        and parameters[3] > 0.0
        and math.isfinite(parameters[4])
        and parameters[4] > 0.0
        and parameters[4] <= GSG_ALPHA_MAX
        and math.isfinite(parameters[5])
        and parameters[5] > 0.0
    )


@njit(cache=True, inline="always")
def _gsg_pdf(
    value: float,
    mean_value: float,
    alpha: float,
    sigma_g: float,
    gh_nodes: np.ndarray,
    gh_weights: np.ndarray,
    pdf_floor: float,
) -> float:
    beta = 2.0 - alpha
    if (
        not math.isfinite(mean_value)
        or not math.isfinite(alpha)
        or alpha <= 0.0
        or alpha > GSG_ALPHA_MAX
        or not math.isfinite(sigma_g)
        or sigma_g <= 0.0
        or gh_nodes.size == 0
        or gh_nodes.size != gh_weights.size
    ):
        return pdf_floor
    total = 0.0
    for node_index in range(gh_nodes.size):
        sigma = sigma_g * math.exp(_SQRT_TWO * beta * gh_nodes[node_index])
        standardized = (value - mean_value) / sigma
        total += (
            gh_weights[node_index]
            * math.exp(-0.5 * standardized * standardized)
            / (_SQRT_TWO_PI * sigma)
        )
    density = total
    return pdf_floor if not math.isfinite(density) or density < pdf_floor else density


@njit(cache=True)
def _initialize_raw_moments(values: np.ndarray, labels: np.ndarray) -> np.ndarray:
    raw_moments = np.zeros((2, 5), dtype=np.float64)
    for index in range(values.size):
        label = labels[index]
        if label == 1:
            _update_raw_moments(raw_moments, 0, values[index], 1.0)
        elif label == 2:
            _update_raw_moments(raw_moments, 1, values[index], 1.0)
    return raw_moments


@njit(cache=True)
def _complete_preliminary_classification(
    values: np.ndarray,
    labels: np.ndarray,
    raw_moments: np.ndarray,
    gh_nodes: np.ndarray,
    gh_weights: np.ndarray,
    pdf_floor: float,
) -> None:
    if raw_moments[0, 0] < 2.0 or raw_moments[1, 0] < 2.0:
        raise ValueError("each seed mode must contain at least two observations")
    parameters_1 = _mom_a_parameters(raw_moments[0])
    parameters_2 = _mom_a_parameters(raw_moments[1])
    if not _valid_mom_a_parameters(parameters_1):
        raise ValueError(
            "Mode 1 seeds do not support a valid MOM_A parameter estimate"
        )
    if not _valid_mom_a_parameters(parameters_2):
        raise ValueError(
            "Mode 2 seeds do not support a valid MOM_A parameter estimate"
        )
    for index in range(values.size):
        if labels[index] != 0:
            continue
        density_1 = _gsg_pdf(
            values[index],
            parameters_1[0],
            parameters_1[4],
            parameters_1[5],
            gh_nodes,
            gh_weights,
            pdf_floor,
        )
        density_2 = _gsg_pdf(
            values[index],
            parameters_2[0],
            parameters_2[4],
            parameters_2[5],
            gh_nodes,
            gh_weights,
            pdf_floor,
        )
        new_label = 1 if density_1 >= density_2 else 2
        labels[index] = new_label
        _update_raw_moments(
            raw_moments,
            new_label - 1,
            values[index],
            1.0,
        )


@njit(cache=True)
def _classification_repetition(
    values: np.ndarray,
    labels: np.ndarray,
    raw_moments: np.ndarray,
    path: np.ndarray,
    gh_nodes: np.ndarray,
    gh_weights: np.ndarray,
    pdf_floor: float,
) -> tuple[int, bool]:
    n_changed = 0
    mode_collapsed = False
    for path_position in range(path.size):
        index = path[path_position]
        parameters_1 = _mom_a_parameters(raw_moments[0])
        parameters_2 = _mom_a_parameters(raw_moments[1])
        if (
            not _valid_mom_a_parameters(parameters_1)
            or not _valid_mom_a_parameters(parameters_2)
        ):
            mode_collapsed = True
            break
        proportion = raw_moments[0, 0] / values.size
        score_1 = proportion * _gsg_pdf(
            values[index],
            parameters_1[0],
            parameters_1[4],
            parameters_1[5],
            gh_nodes,
            gh_weights,
            pdf_floor,
        )
        score_2 = (1.0 - proportion) * _gsg_pdf(
            values[index],
            parameters_2[0],
            parameters_2[4],
            parameters_2[5],
            gh_nodes,
            gh_weights,
            pdf_floor,
        )
        new_label = 1 if score_1 >= score_2 else 2
        old_label = labels[index]
        if new_label == old_label:
            continue
        _update_raw_moments(raw_moments, old_label - 1, values[index], -1.0)
        _update_raw_moments(raw_moments, new_label - 1, values[index], 1.0)
        labels[index] = new_label
        n_changed += 1
        if raw_moments[0, 0] < 2.0 or raw_moments[1, 0] < 2.0:
            mode_collapsed = True
            break
        updated_parameters_1 = _mom_a_parameters(raw_moments[0])
        updated_parameters_2 = _mom_a_parameters(raw_moments[1])
        if (
            not _valid_mom_a_parameters(updated_parameters_1)
            or not _valid_mom_a_parameters(updated_parameters_2)
        ):
            mode_collapsed = True
            break
    return n_changed, mode_collapsed


def _parameter_vector(raw_moments: np.ndarray) -> tuple[np.ndarray, tuple, tuple]:
    parameters_1 = _mom_a_parameters(raw_moments[0])
    parameters_2 = _mom_a_parameters(raw_moments[1])
    proportion = float(raw_moments[0, 0] / np.sum(raw_moments[:, 0]))
    vector = np.asarray(
        [
            proportion,
            parameters_1[0],
            parameters_2[0],
            parameters_1[4],
            parameters_2[4],
            parameters_1[5],
            parameters_2[5],
        ],
        dtype=np.float64,
    )
    return vector, parameters_1, parameters_2


def _diagnostic_vector(
    repetition: int,
    raw_moments: np.ndarray,
    parameters_1: tuple,
    parameters_2: tuple,
    n_changed: float,
) -> np.ndarray:
    total = float(np.sum(raw_moments[:, 0]))
    proportion = float(raw_moments[0, 0] / total)
    return np.asarray(
        [
            repetition,
            proportion,
            raw_moments[0, 0],
            raw_moments[1, 0],
            parameters_1[0],
            parameters_2[0],
            parameters_1[1],
            parameters_2[1],
            parameters_1[2],
            parameters_2[2],
            parameters_1[3],
            parameters_2[3],
            parameters_1[4],
            parameters_2[4],
            parameters_1[5],
            parameters_2[5],
            parameters_1[6],
            parameters_2[6],
            n_changed,
        ],
        dtype=np.float64,
    )


def classify_gsg_mix_values(
    values: np.ndarray,
    mask_1_seed: np.ndarray,
    mask_2_seed: np.ndarray,
    *,
    max_reps: int = 100,
    random_seed: int = 1234,
    gh_nodes: np.ndarray,
    gh_weights: np.ndarray,
    pdf_floor: float = 1e-300,
    verbose: bool = False,
) -> ClassificationBackendResult:
    """Seed masks defining the initial observation sets must follow observation
    order, must not overlap, and must select at least two observations per
    mode.

    Convergence requires a complete pass without label changes; termination
    is converged, mode_collapse, or max_reps.
    """
    observations = np.asarray(values, dtype=np.float64).ravel()
    seed_1 = np.asarray(mask_1_seed, dtype=np.bool_).ravel()
    seed_2 = np.asarray(mask_2_seed, dtype=np.bool_).ravel()
    if observations.size < 4 or not np.all(np.isfinite(observations)):
        raise ValueError("values must contain at least four finite observations")
    if seed_1.size != observations.size or seed_2.size != observations.size:
        raise ValueError("both seed masks must have the same length as values")
    if np.any(seed_1 & seed_2):
        raise ValueError("Mode 1 and Mode 2 seed masks must not overlap")
    if int(np.sum(seed_1)) < 2 or int(np.sum(seed_2)) < 2:
        raise ValueError("each seed mode must contain at least two observations")
    if isinstance(max_reps, bool) or not isinstance(max_reps, (int, np.integer)):
        raise ValueError("max_reps must be an integer")
    repetitions = int(max_reps)
    if not 1 <= repetitions <= MAX_CLASSIFIER_REPS:
        raise ValueError(
            f"max_reps must be between 1 and {MAX_CLASSIFIER_REPS}"
        )
    if isinstance(random_seed, bool) or not isinstance(random_seed, (int, np.integer)):
        raise ValueError("random_seed must be an integer")
    nodes = np.ascontiguousarray(np.asarray(gh_nodes, dtype=np.float64).ravel())
    weights = np.ascontiguousarray(np.asarray(gh_weights, dtype=np.float64).ravel())
    if (
        nodes.size == 0
        or nodes.size != weights.size
        or not np.all(np.isfinite(nodes))
        or not np.all(np.isfinite(weights))
    ):
        raise ValueError(
            "Gauss-Hermite nodes and weights must be finite and equally sized"
        )
    floor = float(pdf_floor)
    if not np.isfinite(floor) or floor <= 0.0:
        raise ValueError("pdf_floor must be positive and finite")

    observations = np.ascontiguousarray(observations)
    labels = np.zeros(observations.size, dtype=np.uint8)
    labels[seed_1] = 1
    labels[seed_2] = 2
    raw_moments = _initialize_raw_moments(observations, labels)
    _complete_preliminary_classification(
        observations,
        labels,
        raw_moments,
        nodes,
        weights,
        floor,
    )
    preliminary_parameters, parameters_1, parameters_2 = _parameter_vector(raw_moments)
    preliminary_diagnostics = _diagnostic_vector(
        0,
        raw_moments,
        parameters_1,
        parameters_2,
        math.nan,
    )
    if verbose:
        print(
            "GSG-MIX preliminary classification "
            f"p={preliminary_parameters[0]:.4g} "
            f"alpha1={parameters_1[4]:.4g} sigmaG1_squared={parameters_1[5] ** 2:.4g} "
            f"fallback1={bool(parameters_1[6])} "
            f"alpha2={parameters_2[4]:.4g} sigmaG2_squared={parameters_2[5] ** 2:.4g} "
            f"fallback2={bool(parameters_2[6])}"
        )

    parameter_history = np.full(
        (repetitions, len(CLASSIFIER_PARAMETER_COLUMNS)),
        np.nan,
        dtype=np.float64,
    )
    diagnostic_history = np.full(
        (repetitions, len(CLASSIFIER_DIAGNOSTIC_COLUMNS)),
        np.nan,
        dtype=np.float64,
    )
    rng = np.random.default_rng(int(random_seed))
    converged = False
    completed_reps = 0
    termination_status = TERMINATION_MAX_REPS
    for repetition in range(1, repetitions + 1):
        path = np.ascontiguousarray(rng.permutation(observations.size), dtype=np.int64)
        n_changed, mode_collapsed = _classification_repetition(
            observations,
            labels,
            raw_moments,
            path,
            nodes,
            weights,
            floor,
        )
        parameter_vector, parameters_1, parameters_2 = _parameter_vector(raw_moments)
        parameter_history[repetition - 1] = parameter_vector
        diagnostic_history[repetition - 1] = _diagnostic_vector(
            repetition,
            raw_moments,
            parameters_1,
            parameters_2,
            float(n_changed),
        )
        completed_reps = repetition
        if verbose:
            print(
                f"GSG-MIX repetition={repetition} p={parameter_vector[0]:.4g} "
                f"alpha1={parameters_1[4]:.4g} "
                f"sigmaG1_squared={parameters_1[5] ** 2:.4g} "
                f"fallback1={bool(parameters_1[6])} "
                f"alpha2={parameters_2[4]:.4g} "
                f"sigmaG2_squared={parameters_2[5] ** 2:.4g} "
                f"fallback2={bool(parameters_2[6])} changed={n_changed}"
            )
        if mode_collapsed:
            termination_status = TERMINATION_MODE_COLLAPSE
            break
        if n_changed == 0:
            converged = True
            termination_status = TERMINATION_CONVERGED
            break

    return ClassificationBackendResult(
        preliminary_parameters=preliminary_parameters,
        preliminary_diagnostics=preliminary_diagnostics,
        parameters=parameter_history[:completed_reps].copy(),
        diagnostics=diagnostic_history[:completed_reps].copy(),
        indicator=np.asarray(labels == 1, dtype=np.uint8),
        converged=converged,
        n_reps=completed_reps,
        termination_status=termination_status,
    )
