"""Results of this session: one row per measured chip, with its charts.

Opened from the main window. Selecting a row shows the Directionality chart, the thickness
overlay or the chip split of that image; double-click (or "Open in new window") keeps a
chart open in its own window, so results of several images can be compared side by side.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from chip_focus_qc.focus_images import (
    EPSILON_TABLE, EXCEL_NAME, GENERAL_TABLE, THICKNESS_TABLE, load_summary, load_table, output_dir_for,
)
from chip_focus_qc.gui.qt_compat import (
    QAbstractItemView, QButtonGroup, QDialog, QHBoxLayout, QHeaderView, QLabel, QPushButton, QSplitter, QStyleFactory, Qt,
    QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget,
)
from chip_focus_qc.gui.widgets import ImageView

VIEWS = ("Directionality", "Thickness", "Nuclei & area", "Chips")
COLUMNS = ["File", "Field", "Chip", "Nuclei", "Nuclei/mm²", "Positive area", "Fusion index", "ε", "Angle (°)",
           "Fit R²", "ε area", "Myotubes", "Mean thickness", "Median thickness"]


def session_table(output_root: Path, files: set[str]) -> pd.DataFrame:
    """One row per (file, field, chip) measured in this session."""

    eps = load_table(output_root, EPSILON_TABLE)
    thick = load_table(output_root, THICKNESS_TABLE)
    keys = ["File", "Field", "Chip"]
    parts = []
    gen = load_table(output_root, GENERAL_TABLE)
    if not gen.empty:
        g = gen[gen["File"].isin(files)].copy()

        def _pct(col: str) -> pd.Series | str:
            if col not in g.columns:
                return ""
            return g[col].map(lambda v: f"{v} %" if str(v) not in ("", "nan") else "")

        g["Nuclei"] = g["Nuclei"] if "Nuclei" in g.columns else ""
        g["Nuclei/mm²"] = g["Nuclei per mm²"] if "Nuclei per mm²" in g.columns else ""
        g["Positive area"] = _pct("Positive area (%)")
        g["Fusion index"] = _pct("Fusion index (%)")
        parts.append(g[keys + ["Nuclei", "Nuclei/mm²", "Positive area", "Fusion index"]])
    if not eps.empty:
        e = eps[eps["File"].isin(files)].copy()
        e = e.rename(columns={"Epsilon": "ε", "Preferred angle (deg)": "Angle (°)", "Fit R2": "Fit R²",
                              "Area": "ε area"})
        parts.append(e[[c for c in keys + ["ε", "Angle (°)", "Fit R²", "ε area"] if c in e.columns]])
    if not thick.empty:
        t = thick[thick["File"].isin(files)].copy()
        mean_col = next((c for c in t.columns if c.startswith("Mean thickness")), None)
        med_col = next((c for c in t.columns if c.startswith("Median thickness")), None)
        unit = mean_col[mean_col.find("(") + 1:-1] if mean_col and "(" in mean_col else ""
        t["Myotubes"] = t.get("Myotubes measured", "")
        t["Mean thickness"] = (t[mean_col].astype(str) + f" {unit}") if mean_col else ""
        t["Median thickness"] = (t[med_col].astype(str) + f" {unit}") if med_col else ""
        parts.append(t[keys + ["Myotubes", "Mean thickness", "Median thickness"]])
    if not parts:
        return pd.DataFrame(columns=COLUMNS)
    table = parts[0]
    for extra in parts[1:]:
        table = table.merge(extra, on=keys, how="outer")
    for c in COLUMNS:
        if c not in table.columns:
            table[c] = ""
    return table[COLUMNS].fillna("")


class ChartWindow(QDialog):
    """A single chart/overlay kept open for comparison."""

    def __init__(self, path: Path, title: str, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle(title)
        self.resize(900, 650)
        layout = QVBoxLayout(self)
        view = ImageView()
        layout.addWidget(view)
        view.load_image(path)
        self.setModal(False)


class SessionResultsWindow(QDialog):
    def __init__(self, output_root: Path, parent=None) -> None:
        super().__init__(parent)
        self.output_root = Path(output_root)
        self.files: set[str] = set()
        self._windows: list[ChartWindow] = []
        self.setWindowTitle("Results of this session")
        self.resize(1300, 800)
        self.setModal(False)

        layout = QVBoxLayout(self)
        top = QHBoxLayout()
        self.info = QLabel("")
        top.addWidget(self.info, stretch=1)
        b = QPushButton("Open " + EXCEL_NAME)
        b.clicked.connect(self._open_excel)
        top.addWidget(b)
        layout.addLayout(top)

        split = QSplitter(Qt.Orientation.Vertical)
        self.table = QTableWidget(0, len(COLUMNS))
        self.table.setHorizontalHeaderLabels(COLUMNS)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        # Windows 11 style draws its selection marker on every cell of a row; Fusion does not.
        fusion = QStyleFactory.create("Fusion")
        if fusion is not None:
            self._table_style = fusion  # keep a reference: the widget does not own it
            self.table.setStyle(fusion)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.table.itemSelectionChanged.connect(self._show_selected)
        self.table.cellDoubleClicked.connect(lambda *_: self._open_in_window())
        split.addWidget(self.table)

        lower = QWidget()
        lv = QVBoxLayout(lower)
        lv.setContentsMargins(0, 0, 0, 0)
        bar = QHBoxLayout()
        bar.addWidget(QLabel("Show:"))
        self.view_group = QButtonGroup(self)
        self.view_group.setExclusive(True)
        for i, name in enumerate(VIEWS):
            btn = QPushButton(name)
            btn.setCheckable(True)
            btn.setChecked(i == 0)
            self.view_group.addButton(btn)
            bar.addWidget(btn)
        self.view_group.buttonClicked.connect(lambda *_: self._show_selected())
        bar.addStretch(1)
        nw = QPushButton("Open in new window")
        nw.setToolTip("Keep this chart open in its own window to compare images side by side "
                      "(or double-click a row).")
        nw.clicked.connect(self._open_in_window)
        bar.addWidget(nw)
        lv.addLayout(bar)
        self.viewer = ImageView()
        self.viewer.setStyleSheet("background:#111;")
        self.viewer.clear_image("Select a row")
        lv.addWidget(self.viewer, stretch=1)
        self.caption = QLabel("")
        self.caption.setStyleSheet("color:#57606a;")
        lv.addWidget(self.caption)
        split.addWidget(lower)
        split.setSizes([300, 500])
        layout.addWidget(split, stretch=1)
        self._rows: list[dict] = []

    # ------------------------------------------------------------------
    def add_files(self, names) -> None:
        self.files.update(n for n in names if n)
        self.refresh()

    def set_output_root(self, root: Path) -> None:
        self.output_root = Path(root)
        self.refresh()

    def refresh(self) -> None:
        table = session_table(self.output_root, self.files) if self.files else pd.DataFrame(columns=COLUMNS)
        selected = self._selected_key()
        self._rows = table.to_dict("records")
        self.table.setRowCount(len(self._rows))
        for r, row in enumerate(self._rows):
            for c, col in enumerate(COLUMNS):
                self.table.setItem(r, c, QTableWidgetItem(str(row.get(col, ""))))
        self.info.setText(f"{len(self.files)} image file(s) measured in this session, {len(self._rows)} chip(s). "
                          "Select a row to see its charts.")
        if selected is not None:
            for r, row in enumerate(self._rows):
                if (row["File"], str(row["Field"]), str(row["Chip"])) == selected:
                    self.table.selectRow(r)
                    break
        elif self._rows:
            self.table.selectRow(len(self._rows) - 1)

    def _selected_key(self):
        rows = self.table.selectionModel().selectedRows() if self.table.selectionModel() else []
        if not rows or rows[0].row() >= len(self._rows):
            return None
        row = self._rows[rows[0].row()]
        return row["File"], str(row["Field"]), str(row["Chip"])

    def _current_path(self) -> tuple[Path | None, str]:
        key = self._selected_key()
        if key is None:
            return None, ""
        file, field, chip = key
        summary = load_summary(self.output_root)
        hit = summary[(summary["File"] == file) & (summary["Field"].astype(str) == field)]
        if hit.empty:
            hit = summary[summary["File"] == file]
        if hit.empty:
            return None, ""
        row = hit.iloc[0].to_dict()
        view = self.view_group.checkedButton().text() if self.view_group.checkedButton() else VIEWS[0]
        col = {"Directionality": "directionality_png", "Thickness": "thickness_png",
               "Nuclei & area": "general_png", "Chips": "chips_overlay_png"}[view]
        path = row.get(col) or ""
        return (Path(path) if path else None), f"{view} · {file}" + (f" · {field}" if field not in ("-", "") else "")

    def _show_selected(self) -> None:
        path, caption = self._current_path()
        if path is None or not path.exists():
            self.viewer.clear_image("No chart for this view (was it measured?)")
            self.caption.setText("")
            return
        self.viewer.load_image(path)
        self.caption.setText(caption)

    def _open_in_window(self) -> None:
        path, caption = self._current_path()
        if path is None or not path.exists():
            return
        w = ChartWindow(path, caption, self.parent())
        w.show()
        self._windows.append(w)

    def _open_excel(self) -> None:
        from chip_focus_qc.gui.simple_window import _open_path

        path = output_dir_for(self.output_root) / EXCEL_NAME
        if path.exists():
            _open_path(path)
        else:
            self.info.setText(f"{EXCEL_NAME} does not exist yet: measure some images first.")
