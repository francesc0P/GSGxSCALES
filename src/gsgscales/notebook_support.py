"""Additional helpers for the guided notebooks."""

import pandas as pd
from IPython.display import display

from .pdf_tables import gaussian_reference_pdf, histogram_pdf, pdf_curve_table

__all__ = [
    "format_float",
    "display_table",
    "histogram_pdf",
    "gaussian_reference_pdf",
    "pdf_curve_table",
]


def format_float(value, significant_digits=4):
    if pd.isna(value):
        return "-"
    value = float(value)
    if value == 0.0:
        return "0"
    return f"{value:.{significant_digits}g}"


def display_table(table, rows=5, significant_digits=4, columns=None):
    view = table.loc[:, columns] if columns is not None else table
    if rows is not None:
        view = view.head(rows)
    formatted = view.copy()
    for column in formatted.columns:
        if pd.api.types.is_float_dtype(formatted[column]):
            formatted[column] = formatted[column].map(
                lambda value: format_float(value, significant_digits)
            )
    display(formatted)
