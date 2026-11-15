"""Helpers for sample, Gaussian-reference, and model PDFs."""

import numpy as np
import pandas as pd


def histogram_pdf(values, *, bins, min_count):
    """Return bin centers, densities, counts, the minimum-count mask, and
    edges. All observations determine density normalization; min_count only
    controls the plotting mask.
    """
    values = np.asarray(values, dtype=float).ravel()
    counts, edges = np.histogram(values, bins=bins)
    centers = 0.5 * (edges[:-1] + edges[1:])
    density = counts / (values.size * np.diff(edges))
    return centers, density, counts, counts >= min_count, edges


def gaussian_reference_pdf(x, sample):
    """Evaluate a Gaussian using the sample mean and population variance;
    return NaN when the variance is invalid or zero.
    """
    sample = np.asarray(sample, dtype=float).ravel()
    mean = float(np.mean(sample))
    variance = float(np.mean((sample - mean) ** 2))
    if not np.isfinite(variance) or variance <= 0.0:
        return np.full_like(np.asarray(x, dtype=float), np.nan)
    return np.exp(-0.5 * (np.asarray(x) - mean) ** 2 / variance) / np.sqrt(
        2.0 * np.pi * variance
    )


def pdf_curve_table(
    label, centers, density, counts, keep, x_model, model_pdf, *,
    gaussian_pdf_values=None, lag=np.nan, lag_mean=np.nan,
):
    empirical = pd.DataFrame({
        "label": label,
        "lag": lag,
        "lag_mean": lag_mean,
        "curve": "sample",
        "x": np.asarray(centers, dtype=float),
        "pdf": np.asarray(density, dtype=float),
        "count": np.asarray(counts, dtype=int),
        "used_for_plot": np.asarray(keep, dtype=bool),
    })
    curves = [empirical]
    if model_pdf is not None:
        curves.append(pd.DataFrame({
            "label": label,
            "lag": lag,
            "lag_mean": lag_mean,
            "curve": "model",
            "x": np.asarray(x_model, dtype=float),
            "pdf": np.asarray(model_pdf, dtype=float),
            "count": np.nan,
            "used_for_plot": True,
        }))
    if gaussian_pdf_values is not None:
        curves.append(pd.DataFrame({
            "label": label,
            "lag": lag,
            "lag_mean": lag_mean,
            "curve": "gaussian",
            "x": np.asarray(x_model, dtype=float),
            "pdf": np.asarray(gaussian_pdf_values, dtype=float),
            "count": np.nan,
            "used_for_plot": True,
        }))
    return pd.concat(curves, ignore_index=True)
