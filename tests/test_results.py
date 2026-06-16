from __future__ import annotations

import pandas as pd
import pytest

from chip_focus_qc.results import load_focus_scores
from chip_focus_qc.schema import CSV_COLUMNS


def test_loading_focus_scores_csv(tmp_path) -> None:
    path = tmp_path / "focus_scores.csv"
    pd.DataFrame([{column: 0 for column in CSV_COLUMNS}]).to_csv(path, index=False)

    table = load_focus_scores(path)

    assert list(table.columns) == CSV_COLUMNS


def test_loading_malformed_focus_scores_csv(tmp_path) -> None:
    path = tmp_path / "focus_scores.csv"
    pd.DataFrame([{"file_name": "x.nd2"}]).to_csv(path, index=False)

    with pytest.raises(ValueError):
        load_focus_scores(path)
