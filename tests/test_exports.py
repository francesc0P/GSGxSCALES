"""Tests for JSON and CSV result export helpers."""

import json

import numpy as np
import pandas as pd
import pytest

from gsgscales import models


def test_metadata_export_writes_strict_json(tmp_path) -> None:
    output = tmp_path / "nested" / "analysis_metadata.json"
    metadata = {
        "software": {"name": "gsgscales", "version": "1.0"},
        "lags": np.asarray([1.0, 2.0]),
        "count": np.int64(2),
    }

    returned = models._export_result_metadata(metadata, output, overwrite=True)

    assert returned == output
    assert json.loads(output.read_text(encoding="utf-8")) == {
        "software": {"name": "gsgscales", "version": "1.0"},
        "lags": [1.0, 2.0],
        "count": 2,
    }


def test_metadata_export_rejects_nan_before_writing(tmp_path) -> None:
    output = tmp_path / "analysis_metadata.json"

    with pytest.raises(ValueError, match="non-finite"):
        models._export_result_metadata(
            {"invalid": np.nan},
            output,
            overwrite=True,
        )

    assert not output.exists()


def test_metadata_export_honors_overwrite_flag(tmp_path) -> None:
    output = tmp_path / "analysis_metadata.json"
    output.write_text("existing\n", encoding="utf-8")

    with pytest.raises(FileExistsError, match="already exists"):
        models._export_result_metadata({}, output, overwrite=False)

    assert output.read_text(encoding="utf-8") == "existing\n"


def test_table_export_writes_named_csv_files_and_honors_overwrite(tmp_path) -> None:
    tables = {
        "first": pd.DataFrame({"lag": [1.0, 2.0], "value": [3.0, 4.0]}),
        "second": pd.DataFrame({"component": ["mode_1"], "N": [5]}),
    }

    paths = models._export_result_tables(tables, tmp_path, overwrite=True)

    assert set(paths) == set(tables)
    for name, expected in tables.items():
        pd.testing.assert_frame_equal(pd.read_csv(paths[name]), expected)

    with pytest.raises(FileExistsError, match="already exists"):
        models._export_result_tables(tables, tmp_path, overwrite=False)
