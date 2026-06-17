from __future__ import annotations

import pytest

from chip_focus_qc import PROJECT_NAME, __version__


def test_project_name_constant() -> None:
    assert PROJECT_NAME == "Microscopy-Focus-QC"
    assert __version__


def test_gui_window_title_uses_project_name() -> None:
    pytest.importorskip("PySide6")
    from chip_focus_qc.gui.main_window import WINDOW_TITLE

    assert PROJECT_NAME in WINDOW_TITLE
