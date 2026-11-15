"""Static notebook checks and focused tests of lag lookup and model finalization."""

import ast
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from gsgscales.notebook_ui import resolve_available_values


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_DIRECTORY = REPOSITORY_ROOT / "notebooks"
NOTEBOOK_NAMES = (
    "GSG_1D.ipynb",
    "GSG_2D.ipynb",
    "GSG_MIX_1D.ipynb",
    "GSG_MIX_2D.ipynb",
)
GSG_MIX_NOTEBOOK_NAMES = (
    "GSG_MIX_1D.ipynb",
    "GSG_MIX_2D.ipynb",
)


@pytest.fixture(params=NOTEBOOK_NAMES)
def notebook(request) -> tuple[Path, dict]:
    path = NOTEBOOK_DIRECTORY / request.param
    with path.open("r", encoding="utf-8") as stream:
        return path, json.load(stream)


def test_notebook_is_saved_without_execution_state(notebook) -> None:
    _, document = notebook
    code_cells = [
        cell for cell in document["cells"] if cell.get("cell_type") == "code"
    ]

    assert all(cell.get("execution_count") is None for cell in code_cells)
    assert all(cell.get("outputs") == [] for cell in code_cells)


def test_notebook_contains_package_api_import(notebook) -> None:
    _, document = notebook
    source = "".join(
        "".join(cell.get("source", []))
        for cell in document["cells"]
        if cell.get("cell_type") == "code"
    )

    assert "from gsgscales import " in source


def test_notebook_imports_shared_helpers_without_redefining_them(notebook) -> None:
    _, document = notebook
    helpers = {
        "format_float", "display_table", "histogram_pdf",
        "gaussian_reference_pdf", "pdf_curve_table",
    }
    imported = set()
    sources = [
        "".join(cell.get("source", [])) for cell in document["cells"]
        if cell.get("cell_type") == "code"
    ]
    for source in sources:
        for helper in helpers:
            assert f"def {helper}(" not in source
        if "from gsgscales.notebook_support import" in source:
            for node in ast.walk(ast.parse(source)):
                if (
                    isinstance(node, ast.ImportFrom)
                    and node.module == "gsgscales.notebook_support"
                ):
                    imported.update(alias.name for alias in node.names)
    assert imported == helpers
    assert any("def find_repository_root(" in source for source in sources)
    assert any("def save_figure(" in source for source in sources)


def test_notebook_contains_no_obsolete_names_or_personal_paths(notebook) -> None:
    _, document = notebook
    serialized = json.dumps(document)

    assert "ENVISION" not in serialized
    assert "GSGSCALES" not in serialized
    assert "/Users/" not in serialized
    assert "C:\\\\Users\\\\" not in serialized


def test_notebook_kernelspec_is_absent_or_portable(notebook) -> None:
    _, document = notebook
    kernelspec = document.get("metadata", {}).get("kernelspec")

    if kernelspec is None:
        return
    assert kernelspec.get("name") == "python3"
    assert "env" not in kernelspec.get("display_name", "").lower()


@pytest.mark.parametrize(
    ("notebook_name", "expected_wording"),
    (
        ("GSG_1D.ipynb", "underlying Gaussian variance"),
        ("GSG_2D.ipynb", "underlying Gaussian variance"),
        ("GSG_MIX_1D.ipynb", "of the underlying Gaussian field $G_m$"),
        ("GSG_MIX_2D.ipynb", "of the underlying Gaussian field $G_m$"),
    ),
)
def test_notebook_uses_underlying_gaussian_variance_terminology(
    notebook_name: str,
    expected_wording: str,
) -> None:
    path = NOTEBOOK_DIRECTORY / notebook_name
    document = json.loads(path.read_text(encoding="utf-8"))
    serialized = json.dumps(document)
    markdown = " ".join(
        "".join(cell.get("source", []))
        for cell in document["cells"]
        if cell.get("cell_type") == "markdown"
    )
    normalized_markdown = " ".join(markdown.split())

    assert expected_wording in normalized_markdown
    assert "Latent Gaussian variances" not in serialized
    assert "scale parameter" not in serialized.lower()


@pytest.mark.parametrize("notebook_name", GSG_MIX_NOTEBOOK_NAMES)
def test_gsg_mix_increment_pdf_respects_backend_model_availability(
    notebook_name: str,
) -> None:
    path = NOTEBOOK_DIRECTORY / notebook_name
    with path.open("r", encoding="utf-8") as stream:
        document = json.load(stream)
    source = "".join(
        "".join(cell.get("source", []))
        for cell in document["cells"]
        if cell.get("cell_type") == "code"
    )

    assert "bimodal_model_available = bool(" in source
    assert ".model_available)" in source
    assert '"bimodal": (\n            bimodal_model_available,' in source


def _evaluate_lookup(document: dict, name: str, namespace: dict):
    """Evaluate one notebook assignment, without running a plotting cell."""
    expressions = []
    for cell in document["cells"]:
        if cell.get("cell_type") != "code":
            continue
        source = "".join(cell.get("source", []))
        if not any(
            line.lstrip().startswith(f"{name} =") for line in source.splitlines()
        ):
            continue
        for node in ast.walk(ast.parse(source)):
            if isinstance(node, ast.Assign) and any(
                isinstance(target, ast.Name) and target.id == name
                for target in node.targets
            ):
                expressions.append(node.value)
    assert len(expressions) == 1, f"expected one assignment to {name}"
    expression = ast.Expression(body=expressions[0])
    return eval(compile(expression, "<notebook lookup>", "eval"), namespace)


@pytest.mark.parametrize("lags", [(1e-9, 2e-9, 3e-9), (1.0, 1.000001, 2.0)])
def test_notebook_pdf_lookup_keeps_close_lags_distinct(notebook, lags) -> None:
    path, document = notebook
    lag, = resolve_available_values(
        (lags[1] * (1.0 + 1e-12),), lags, name="PLOT_LAGS",
    )
    assert lag == lags[1]
    if path.name in GSG_MIX_NOTEBOOK_NAMES:
        full_row = "row_full" if path.name == "GSG_MIX_2D.ipynb" else "full_row"
        lookups = (
            ("mode_1_lag_summary_df", "mode_1_rows_by_lag", "row_1"),
            ("mode_2_lag_summary_df", "mode_2_rows_by_lag", "row_2"),
            ("full_lag_summary_df", "full_rows_by_lag", full_row),
            ("indicator_lag_summary_df", "indicator_rows_by_lag", "indicator_row"),
        )
    else:
        lookups = (("lag_plot_df", "rows_by_lag", "lag_row"),)

    for table_name, index_name, row_name in lookups:
        table = pd.DataFrame({"lag": lags, "rhoG": [0.9, 0.5, 0.1]})
        namespace = {"np": np, "lag": lag, table_name: table}
        namespace[index_name] = _evaluate_lookup(document, index_name, namespace)
        row = _evaluate_lookup(document, row_name, namespace)
        assert row["lag"] == lag
        assert row["rhoG"] == 0.5
        stored_increments = {lag: np.array([-2.0, 2.0])}
        np.testing.assert_array_equal(stored_increments[float(row["lag"])], [-2, 2])


def test_notebook_structure_lookup_keeps_close_orders_distinct(notebook) -> None:
    _, document = notebook
    table = pd.DataFrame({
        "q": [1.0, 1.000001, 1.0, 1.000001],
        "lag": [1.0, 1.0, 2.0, 2.0],
        "model_Sq": [10.0, 20.0, 30.0, 40.0],
    })
    order, = resolve_available_values(
        (1.000001,), table["q"].unique(), name="PLOT_Q_ORDER",
    )
    rows = _evaluate_lookup(document, "rows", {
        "np": np, "order": order, "structure_functions_df": table,
    })
    assert rows["q"].tolist() == [order, order]
    assert rows["lag"].tolist() == [1.0, 2.0]
    assert rows["model_Sq"].tolist() == [20.0, 40.0]


@pytest.mark.parametrize("confirmed", [None, False, True])
def test_notebook_mom_a_finalizes_with_optional_windows(notebook, confirmed) -> None:
    path, document = notebook
    source, = [
        "".join(cell["source"])
        for cell in document["cells"]
        if cell.get("cell_type") == "code"
        and ".finalize(" in "".join(cell["source"])
    ]
    tree = ast.parse("\n".join(
        line for line in source.splitlines()
        if not line.lstrip().startswith("%")
    ))
    mix = path.name in GSG_MIX_NOTEBOOK_NAMES
    result_name = "gsg_mix_result" if mix else "gsg_result"
    assignments = [
        node for node in tree.body
        if isinstance(node, ast.Assign) and (
            any(isinstance(target, ast.Name) and target.id == result_name
                for target in node.targets)
            or (mix and isinstance(node.targets[0], ast.Tuple))
        )
    ]
    assert len(assignments) == (2 if mix else 1)

    class Selector:
        is_complete = confirmed

        @property
        def selected_lags(self):
            assert self.is_complete, "unconfirmed ranges must not be read"
            return (1.0, 2.0)

    selector = (
        None if confirmed is None else
        SimpleNamespace(selectors=(Selector(), Selector())) if mix else Selector()
    )
    namespace = {
        "FINAL_PARAMETER_METHOD": "mom_a",
        "gsg_mix_analysis" if mix else "gsg_analysis": SimpleNamespace(
            finalize=lambda **kwargs: kwargs,
        ),
        "mix_stable_lag_selector" if mix else "stable_lag_selector": selector,
    }
    exec(compile(ast.Module(body=assignments, type_ignores=[]),
                 str(path), "exec"), namespace)
    arguments = namespace[result_name]
    expected = (1.0, 2.0) if confirmed else None
    assert arguments["parameter_method"] == "mom_a"
    for name in (
        ("mode_1_stable_lags", "mode_2_stable_lags") if mix else ("stable_lags",)
    ):
        assert arguments[name] == expected
