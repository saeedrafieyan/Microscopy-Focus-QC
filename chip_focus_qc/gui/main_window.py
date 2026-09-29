from __future__ import annotations

import tempfile
import webbrowser
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from chip_focus_qc.gui.qt_compat import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QTextEdit,
    Qt,
    QVBoxLayout,
    QWidget,
)

from chip_focus_qc import PROJECT_NAME, __version__
from chip_focus_qc.config import FocusQCConfig
from chip_focus_qc.gui.app_settings import default_output_for, load_settings, save_settings
from chip_focus_qc.gui.controllers import QCController
from chip_focus_qc.gui.widgets import ImageView, LabelPanel, ParameterPanel
from chip_focus_qc.fusion_pipeline import FUSION_COLUMNS
from chip_focus_qc.labels import HumanLabel, LabelStore
from chip_focus_qc.results import (
    best_z_reference_path_for_row,
    confidence_png_path_for_row,
    fused_preview_path_for_row,
    z_map_png_path_for_row,
)

WINDOW_TITLE = f"{PROJECT_NAME} - Focus Fusion QC"
SIMPLE_MODES = ["auto", "fast_preview", "balanced", "quality", "baseline"]

_ALGO_DESCRIPTIONS = {
    "best_z": "Best single z-plane — the sharpest original plane, no fusion.",
    "patch": "Overlapping patch fusion — each region takes its sharpest z-plane, blended with feathered overlaps.",
    "hard_patch_best_plane": "Hard best-plane patches — each patch copies its single sharpest z-plane (no cross-plane averaging), feathered only at seams.",
    "max_focus": "Per-pixel max-focus projection — each pixel takes its sharpest z (fast; noise-prone).",
    "pyramid": "Multi-scale Laplacian pyramid fusion (experimental).",
}


def _g(row: pd.Series, key: str, default: str = "—") -> str:
    if key in row and not pd.isna(row[key]):
        return str(row[key])
    return default


def _fnum(row: pd.Series, key: str) -> str:
    try:
        return f"{float(row[key]):+.3f}"
    except (KeyError, TypeError, ValueError):
        return "—"


class MainWindow(QMainWindow):
    """Single shared dataset, file-based + incremental processing, tabbed review."""

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle(WINDOW_TITLE)
        self.resize(1650, 980)
        self.config = FocusQCConfig()
        self.controller = QCController()
        self._rows: list[dict] = []
        self.table = pd.DataFrame(columns=FUSION_COLUMNS)
        self._panel_paths: dict[int, object] = {}

        settings = load_settings()
        self.dataset_root = settings.get("dataset_root", "")
        self.output_root = settings.get("output_root", "") or (
            str(default_output_for(self.dataset_root)) if self.dataset_root else "outputs"
        )

        self._build_ui()
        self._connect_signals()
        self._refresh_file_list()

    # ---- UI ----------------------------------------------------------------

    def _build_ui(self) -> None:
        central = QWidget()
        root = QVBoxLayout(central)
        root.setContentsMargins(8, 8, 8, 8)
        root.setSpacing(6)
        root.addWidget(self._build_control_bar())

        self.main_splitter = QSplitter(Qt.Orientation.Horizontal)
        self.main_splitter.addWidget(self._build_left_pane())
        self.main_splitter.addWidget(self._build_tabs())
        self.main_splitter.addWidget(self._build_advanced_pane())
        self.main_splitter.setStretchFactor(1, 1)
        self.main_splitter.setSizes([360, 1020, 0])
        root.addWidget(self.main_splitter, stretch=1)
        self.setCentralWidget(central)

    def _build_control_bar(self) -> QWidget:
        bar = QWidget()
        outer = QVBoxLayout(bar)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(4)
        outer.addWidget(QLabel(
            f"<b>{PROJECT_NAME}</b> &mdash; all-in-focus fusion QC <span style='color:#888'>v{__version__}</span>"
        ))

        folders = QHBoxLayout()
        folders.addWidget(QLabel("Dataset:"))
        self.dataset_label = QLabel(self.dataset_root or "(not set — click Change)")
        self.dataset_label.setStyleSheet("color:#1a4d80;")
        folders.addWidget(self.dataset_label, stretch=2)
        ds_btn = QPushButton("Change…")
        ds_btn.clicked.connect(self._change_dataset)
        folders.addWidget(ds_btn)
        folders.addSpacing(16)
        folders.addWidget(QLabel("Output:"))
        self.output_label = QLabel(self.output_root)
        self.output_label.setStyleSheet("color:#555;")
        folders.addWidget(self.output_label, stretch=2)
        out_btn = QPushButton("Change…")
        out_btn.clicked.connect(self._change_output)
        folders.addWidget(out_btn)
        outer.addLayout(folders)

        actions = QHBoxLayout()
        actions.addWidget(QLabel("Mode:"))
        self.mode_combo = QComboBox()
        self.mode_combo.addItems(SIMPLE_MODES)
        actions.addWidget(self.mode_combo)
        actions.addWidget(QLabel("Algorithm:"))
        self.algorithm_combo = QComboBox()
        for text, value in (
            ("Auto", "auto"),
            ("Patch overlap-add", "patch"),
            ("Full patch (best plane)", "hard_patch_best_plane"),
            ("Max-focus (per-pixel)", "max_focus"),
            ("Best-z (no fusion)", "best_z"),
            ("Pyramid (experimental)", "pyramid"),
        ):
            self.algorithm_combo.addItem(text, value)
        actions.addWidget(self.algorithm_combo)
        self.postproc_check = QCheckBox("Post-process")
        actions.addWidget(self.postproc_check)
        self.run_selected_button = QPushButton("▶ Run selected")
        self.run_selected_button.setStyleSheet("font-weight:bold;")
        actions.addWidget(self.run_selected_button)
        self.run_all_button = QPushButton("▶▶ Run all")
        actions.addWidget(self.run_all_button)
        self.load_button = QPushButton("Load existing")
        actions.addWidget(self.load_button)
        self.clear_workflow_button = QPushButton("Clear workflow")
        self.clear_workflow_button.setToolTip("Clear loaded results and review panes without deleting output files")
        actions.addWidget(self.clear_workflow_button)
        self.overlay_button = QPushButton("Show accepted patches")
        self.overlay_button.setCheckable(True)
        actions.addWidget(self.overlay_button)
        self.advanced_button = QPushButton("⚙ Advanced")
        self.advanced_button.setCheckable(True)
        actions.addWidget(self.advanced_button)
        actions.addStretch(1)
        self.progress = QProgressBar()
        self.progress.setRange(0, 0)
        self.progress.setVisible(False)
        self.progress.setMaximumWidth(160)
        actions.addWidget(self.progress)
        self.status_label = QLabel("Ready")
        actions.addWidget(self.status_label)
        outer.addLayout(actions)

        line = QFrame()
        line.setFrameShape(QFrame.Shape.HLine)
        line.setStyleSheet("color:#ddd;")
        outer.addWidget(line)
        return bar

    def _build_left_pane(self) -> QWidget:
        pane = QWidget()
        layout = QVBoxLayout(pane)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)

        layout.addWidget(QLabel("<b>Dataset files</b> (check to process)"))
        self.file_list = QListWidget()
        layout.addWidget(self.file_list, stretch=3)
        sel_row = QHBoxLayout()
        for text, fn in (("Select all", self._select_all_files), ("Clear", self._clear_files),
                         ("Refresh", self._refresh_file_list)):
            b = QPushButton(text)
            b.clicked.connect(fn)
            sel_row.addWidget(b)
        layout.addLayout(sel_row)

        layout.addWidget(QLabel("<b>Results</b> (appear as each finishes)"))
        self.series_columns = ["File", "QC", "Recommended", "ROI Δ"]
        self.series_table = QTableWidget(0, len(self.series_columns))
        self.series_table.setHorizontalHeaderLabels(self.series_columns)
        self.series_table.verticalHeader().setVisible(False)
        self.series_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.series_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.series_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        layout.addWidget(self.series_table, stretch=3)
        return pane

    def _captioned_view(self, caption: str) -> tuple[QWidget, ImageView]:
        wrap = QWidget()
        v = QVBoxLayout(wrap)
        v.setContentsMargins(2, 2, 2, 2)
        v.setSpacing(2)
        header = QHBoxLayout()
        cap = QLabel(caption)
        cap.setStyleSheet("font-weight:bold; color:#333;")
        header.addWidget(cap, stretch=1)
        mx = QPushButton("⤢")
        mx.setFixedWidth(28)
        mx.setToolTip("Open full screen")
        header.addWidget(mx)
        view = ImageView()
        view.setMinimumSize(240, 220)
        v.addLayout(header)
        v.addWidget(view, stretch=1)
        wrap.setStyleSheet("QWidget { border:1px solid #e2e2e2; border-radius:6px; }")
        mx.clicked.connect(lambda _=False, vw=view, t=caption: self._maximize_view(vw, t))
        return wrap, view

    def _build_tabs(self) -> QWidget:
        self.tabs = QTabWidget()

        # Tab 1: Result (the recommended best image + description).
        result = QWidget()
        rl = QVBoxLayout(result)
        rwrap, self.result_view = self._captioned_view("Recommended image")
        rl.addWidget(rwrap, stretch=3)
        self.result_desc = QTextEdit()
        self.result_desc.setReadOnly(True)
        self.result_desc.setMaximumHeight(190)
        rl.addWidget(self.result_desc)
        self.label_panel = LabelPanel()
        rl.addWidget(self.label_panel, stretch=2)
        self.tabs.addTab(result, "Result")

        # Tab 2: Compare (best-z vs ungated vs gated).
        compare = QWidget()
        cg = QGridLayout(compare)
        bz, self.best_single_view = self._captioned_view("Best-z reference")
        un, self.ungated_view = self._captioned_view("Ungated fusion candidate")
        ga, self.fused_view = self._captioned_view("Gated recommended output")
        cg.addWidget(bz, 0, 0)
        cg.addWidget(un, 0, 1)
        cg.addWidget(ga, 0, 2)
        self.tabs.addTab(compare, "Compare")

        # Tab 3: Diagnostics.
        diag = QWidget()
        dg = QGridLayout(diag)
        zm, self.z_map_view = self._captioned_view("Selected z-map")
        cf, self.confidence_view = self._captioned_view("Confidence map")
        rm, self.replacement_view = self._captioned_view("Replacement mask (white=fused)")
        im, self.improvement_view = self._captioned_view("Improvement vs best-z")
        pp, self.postprocessed_view = self._captioned_view("Post-processed (optional)")
        for i, cell in enumerate([zm, cf, rm, im, pp]):
            dg.addWidget(cell, i // 3, i % 3)
        self.tabs.addTab(diag, "Diagnostics")

        # Reports buttons.
        bottom = QWidget()
        bl = QHBoxLayout(bottom)
        self.open_report_button = QPushButton("Open HTML report")
        self.open_contact_button = QPushButton("Open contact sheet")
        bl.addWidget(self.open_report_button)
        bl.addWidget(self.open_contact_button)
        bl.addStretch(1)
        container = QWidget()
        cl = QVBoxLayout(container)
        cl.setContentsMargins(0, 0, 0, 0)
        cl.addWidget(self.tabs, stretch=1)
        cl.addWidget(bottom)
        return container

    def _build_advanced_pane(self) -> QWidget:
        self.parameter_panel = ParameterPanel(self.config)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(self.parameter_panel)
        scroll.setMinimumWidth(320)
        scroll.setVisible(False)
        self.advanced_pane = scroll
        return scroll

    # ---- signals -----------------------------------------------------------

    def _connect_signals(self) -> None:
        self.run_selected_button.clicked.connect(self._run_selected)
        self.run_all_button.clicked.connect(self._run_all)
        self.load_button.clicked.connect(self._load_results)
        self.clear_workflow_button.clicked.connect(self._clear_workflow)
        self.advanced_button.toggled.connect(self._toggle_advanced)
        self.overlay_button.toggled.connect(self._show_selected_series)
        self.series_table.itemSelectionChanged.connect(self._show_selected_series)
        self.open_report_button.clicked.connect(self._open_report)
        self.open_contact_button.clicked.connect(self._open_contact_sheet)
        self.label_panel.save_button.clicked.connect(self._save_label)
        self.label_panel.export_button.clicked.connect(self._export_labels)
        self.controller.file_done.connect(self._on_file_done)
        self.controller.run_finished.connect(self._run_finished)
        self.controller.run_failed.connect(self._show_error)
        self.controller.status.connect(self.status_label.setText)
        self.controller.table_loaded.connect(self._set_full_table)

    def _toggle_advanced(self, checked: bool) -> None:
        self.advanced_pane.setVisible(checked)
        if checked:
            self.main_splitter.setSizes([340, 940, 340])

    # ---- dataset / files ---------------------------------------------------

    def _change_dataset(self) -> None:
        value = QFileDialog.getExistingDirectory(self, "Select dataset folder (drive)", self.dataset_root or "")
        if not value:
            return
        self.dataset_root = value
        self.output_root = str(default_output_for(value))
        save_settings({"dataset_root": self.dataset_root, "output_root": self.output_root})
        self.dataset_label.setText(self.dataset_root)
        self.output_label.setText(self.output_root)
        self._clear_review_state("Dataset changed; previous results cleared.", clear_file_checks=True)
        self._refresh_file_list()

    def _change_output(self) -> None:
        value = QFileDialog.getExistingDirectory(self, "Select output folder", self.output_root or "")
        if value:
            self.output_root = value
            save_settings({"output_root": value})
            self.output_label.setText(value)
            self._clear_review_state("Output folder changed; previous results cleared.")

    def _refresh_file_list(self) -> None:
        self.file_list.clear()
        if not self.dataset_root or not Path(self.dataset_root).is_dir():
            self.status_label.setText("Set a dataset folder to begin.")
            return
        files = sorted(Path(self.dataset_root).glob("*.nd2"))
        for f in files:
            item = QListWidgetItem(f.name)
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Unchecked)
            item.setData(Qt.ItemDataRole.UserRole, str(f))
            self.file_list.addItem(item)
        self.status_label.setText(f"{len(files)} ND2 files in dataset")

    def _select_all_files(self) -> None:
        for i in range(self.file_list.count()):
            self.file_list.item(i).setCheckState(Qt.CheckState.Checked)

    def _clear_files(self) -> None:
        for i in range(self.file_list.count()):
            self.file_list.item(i).setCheckState(Qt.CheckState.Unchecked)

    def _clear_workflow(self) -> None:
        self._clear_review_state(
            "Workflow cleared. Select files, then run selected/run all, or load existing results.",
            clear_file_checks=True,
        )

    def _clear_review_state(self, message: str = "Workflow cleared.", clear_file_checks: bool = False) -> None:
        """Forget loaded results and reset all review-only widgets.

        This clears GUI state only. It does not delete generated files in the output folder.
        """
        self._rows = []
        self.table = pd.DataFrame(columns=FUSION_COLUMNS)
        self.series_table.clearSelection()
        self.series_table.setRowCount(0)
        self._panel_paths = {}
        for view, label in (
            (self.result_view, "No result loaded"),
            (self.best_single_view, "No best-z loaded"),
            (self.ungated_view, "No ungated fusion loaded"),
            (self.fused_view, "No gated output loaded"),
            (self.z_map_view, "No z-map loaded"),
            (self.confidence_view, "No confidence map loaded"),
            (self.replacement_view, "No replacement mask loaded"),
            (self.improvement_view, "No improvement map loaded"),
            (self.postprocessed_view, "No post-processed image loaded"),
        ):
            view.clear_image(label)
        self.result_desc.clear()
        self.label_panel.label.setCurrentIndex(0)
        self.label_panel.accept_recommended_z.setChecked(True)
        self.label_panel.manual_best_z.setValue(0)
        self.label_panel.rejected.setChecked(False)
        self.label_panel.approved_for_segmentation.setChecked(False)
        self.label_panel.comments.clear()
        if clear_file_checks:
            self._clear_files()
        self.status_label.setText(message)

    def _checked_files(self) -> list[Path]:
        out = []
        for i in range(self.file_list.count()):
            item = self.file_list.item(i)
            if item.checkState() == Qt.CheckState.Checked:
                out.append(Path(item.data(Qt.ItemDataRole.UserRole)))
        return out

    def _all_files(self) -> list[Path]:
        return [Path(self.file_list.item(i).data(Qt.ItemDataRole.UserRole))
                for i in range(self.file_list.count())]

    # ---- running -----------------------------------------------------------

    def _run_selected(self) -> None:
        files = self._checked_files()
        if not files:
            self._show_error("Check one or more files to process (or use Run all).")
            return
        self._run(files)

    def _run_all(self) -> None:
        files = self._all_files()
        if not files:
            self._show_error("No ND2 files in the dataset folder.")
            return
        self._run(files)

    def _run(self, files: list[Path]) -> None:
        overrides = self.parameter_panel.to_config_overrides()
        overrides["mode"] = self.mode_combo.currentText()
        overrides["algorithm"] = self.algorithm_combo.currentData()
        overrides["save_ungated_candidate"] = True
        overrides["enable_postprocessing"] = self.postproc_check.isChecked()
        if self.postproc_check.isChecked():
            overrides["postprocess_method"] = "classical"
        overrides["input"] = Path(self.dataset_root or ".")
        overrides["output"] = Path(self.output_root)
        self.config = self.config.merged_with_cli(overrides)
        # reset results for incremental display
        self._clear_review_state("Starting new run.")
        self.progress.setVisible(True)
        self.run_selected_button.setEnabled(False)
        self.run_all_button.setEnabled(False)
        self.status_label.setText(f"Processing {len(files)} file(s)…")
        self.controller.rerun_qc(self.config, files=files)

    def _on_file_done(self, rows: list, name: str) -> None:
        self._append_rows(rows)
        self.status_label.setText(f"Finished {name} ({len(self._rows)} series so far)")
        if self.series_table.rowCount() and not self.series_table.selectedItems():
            self.series_table.selectRow(0)

    def _append_rows(self, rows: list) -> None:
        for row in rows:
            self._rows.append(row)
            r = self.series_table.rowCount()
            self.series_table.insertRow(r)
            roi = row.get("biological_roi_focus_improvement")
            try:
                roi = f"{float(roi):+.3f}"
            except (TypeError, ValueError):
                roi = "—"
            rec = str(row.get("recommended_output_type", "—"))
            cells = [str(row.get("file_name", "—")), str(row.get("auto_qc_status", "—")), rec, roi]
            for c, val in enumerate(cells):
                item = QTableWidgetItem(val)
                if c == 2 and rec == "fused_image":
                    item.setForeground(Qt.GlobalColor.darkGreen)
                self.series_table.setItem(r, c, item)
        self.table = pd.DataFrame(self._rows, columns=FUSION_COLUMNS)

    def _run_finished(self, table: pd.DataFrame) -> None:
        self.progress.setVisible(False)
        self.run_selected_button.setEnabled(True)
        self.run_all_button.setEnabled(True)
        if table is not None and len(table):
            self._set_full_table(table)
        else:
            self._clear_review_state("Run finished with no result rows.")

    def _set_full_table(self, table: pd.DataFrame) -> None:
        self.table = table.reset_index(drop=True)
        self._rows = self.table.to_dict("records")
        self.series_table.setRowCount(0)
        self._append_rows([])  # rebuild header state
        for row in self._rows:
            r = self.series_table.rowCount()
            self.series_table.insertRow(r)
            roi = row.get("biological_roi_focus_improvement")
            try:
                roi = f"{float(roi):+.3f}"
            except (TypeError, ValueError):
                roi = "—"
            cells = [str(row.get("file_name", "—")), str(row.get("auto_qc_status", "—")),
                     str(row.get("recommended_output_type", "—")), roi]
            for c, val in enumerate(cells):
                self.series_table.setItem(r, c, QTableWidgetItem(val))
        self.status_label.setText(f"Loaded {len(self.table)} series")
        if len(self.table):
            self.series_table.selectRow(0)
        else:
            self._clear_review_state("No result rows found in this output folder.")

    # ---- review ------------------------------------------------------------

    def _current_row(self):
        sel = self.series_table.selectionModel()
        if sel is None or self.table.empty:
            return None
        rows = sel.selectedRows()
        idx = rows[0].row() if rows else self.series_table.currentRow()
        if idx is None or idx < 0 or idx >= len(self.table):
            return None
        return self.table.iloc[idx]

    def _png_sibling(self, raw):
        if raw is None or isinstance(raw, float) or str(raw) in ("", "nan"):
            return None
        return Path(str(raw)).with_suffix(".png")

    def _show_selected_series(self) -> None:
        row = self._current_row()
        if row is None:
            return
        best_png = best_z_reference_path_for_row(row)
        gated_png = fused_preview_path_for_row(row)
        rec_type = _g(row, "recommended_output_type")
        recommended_png = gated_png if rec_type == "fused_image" else best_png

        overlay_on = self.overlay_button.isChecked()
        arrays_raw = _g(row, "arrays_path", None)
        arrays_npz = Path(str(arrays_raw)) if arrays_raw and str(arrays_raw) not in ("", "nan") else None

        result_target = recommended_png
        best_target = best_png
        if overlay_on and arrays_npz and arrays_npz.exists():
            if recommended_png.exists():
                comp, n = self._composite_overlay(recommended_png, arrays_npz, row)
                result_target = comp or recommended_png
                self.status_label.setText(f"Accepted fused patches (green): {n}")
            if best_png.exists():
                comp_b, _ = self._composite_overlay(best_png, arrays_npz, row)
                best_target = comp_b or best_png

        panels = [
            (self.result_view, result_target, "recommended image"),
            (self.best_single_view, best_target, "best-z"),
            (self.ungated_view, self._png_sibling(_g(row, "ungated_fusion_candidate_path", None)), "ungated candidate"),
            (self.fused_view, gated_png, "gated output"),
            (self.z_map_view, z_map_png_path_for_row(row), "z-map"),
            (self.confidence_view, confidence_png_path_for_row(row), "confidence"),
            (self.replacement_view, self._png_sibling(_g(row, "replacement_mask_path", None)), "replacement mask"),
            (self.improvement_view, self._png_sibling(_g(row, "improvement_heatmap_path", None)), "improvement"),
            (self.postprocessed_view, self._png_sibling(_g(row, "postprocessed_image_path", None)), "post-processed (not enabled)"),
        ]
        for view, path, label in panels:
            self._panel_paths[id(view)] = path if path is not None else None
            if path is not None and Path(path).exists():
                view.load_image(Path(path))
            else:
                view.clear_image(f"Missing {label}")
        self.result_desc.setHtml(self._result_description(row))

    def _result_description(self, row: pd.Series) -> str:
        rec = _g(row, "recommended_output_type")
        rec_color = "#1a7f37" if rec == "fused_image" else "#9a6700"
        algo = _g(row, "selected_algorithm")
        how = _ALGO_DESCRIPTIONS.get(algo, f"Generated by {algo}.")
        if rec == "best_z_reference":
            how_line = ("Showing the <b>best single z-plane</b> (best-z) because fusion did not safely "
                        f"improve the biological region. (Fusion candidate was made by: {how})")
        else:
            how_line = f"Showing the <b>fused all-in-focus image</b>. {how}"
        return f"""
        <div style='font-size:12px;'>
          <p style='margin:2px 0;'><b>{_g(row, 'file_name')}</b>
             <span style='color:#888'>num_z={_g(row, 'num_z')}</span></p>
          <p style='margin:2px 0;'>Recommended: <b style='color:{rec_color}'>{rec}</b>
             ({_g(row, 'fusion_benefit_status')})</p>
          <p style='margin:2px 0;'>{how_line}</p>
          <p style='margin:2px 0; color:#555'>{_g(row, 'recommended_output_reason', '')}</p>
          <table cellspacing='0' cellpadding='2'>
            <tr><td>Mode / algorithm</td><td>{_g(row, 'auto_config_mode')} / {algo} ({_g(row, 'selected_algorithm_status')})</td></tr>
            <tr><td>Biological ROI focus Δ</td><td>{_fnum(row, 'biological_roi_focus_improvement')}</td></tr>
            <tr><td>Cell-texture focus Δ</td><td>{_fnum(row, 'cell_texture_focus_improvement')}</td></tr>
            <tr><td>Segmentation SNR Δ</td><td>{_fnum(row, 'seg_snr_improvement')}</td></tr>
            <tr><td>Gate kept fused</td><td>{_fnum(row, 'fused_region_fraction')}</td></tr>
            <tr><td>Mean confidence</td><td>{_g(row, 'mean_fusion_confidence')}</td></tr>
            <tr><td>Backend</td><td>{_g(row, 'backend')}</td></tr>
          </table>
        </div>"""

    def _composite_overlay(self, base_png: Path, arrays_npz: Path, row: pd.Series):
        try:
            from PIL import ImageDraw

            from chip_focus_qc.fusion import overlapping_patch_grid

            base = Image.open(base_png).convert("RGBA")
            with np.load(arrays_npz) as data:
                replacement = data["replacement_mask"].astype(bool)
            h, w = replacement.shape
            if (base.height, base.width) != (h, w):
                base = base.resize((w, h))
            try:
                ps, st = int(row["patch_size"]), int(row["patch_stride"])
            except (KeyError, TypeError, ValueError):
                ps, st = 96, 48
            grid = overlapping_patch_grid(h, w, max(8, ps), max(4, st))
            overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
            draw = ImageDraw.Draw(overlay)
            line = max(2, w // 500)
            accepted = 0
            for y0 in grid.y_positions:
                for x0 in grid.x_positions:
                    patch = replacement[y0:y0 + grid.patch_size, x0:x0 + grid.patch_size]
                    if patch.size and float(patch.mean()) > 0.5:
                        accepted += 1
                        draw.rectangle([x0, y0, x0 + grid.patch_size - 1, y0 + grid.patch_size - 1],
                                       outline=(40, 220, 40, 255), width=line, fill=(40, 220, 40, 55))
            out = Image.alpha_composite(base, overlay).convert("RGB")
            tmp = Path(tempfile.gettempdir()) / f"_mfqc_overlay_{base_png.stem}.png"
            out.save(tmp)
            return tmp, accepted
        except Exception:
            return None, 0

    def _maximize_view(self, view: ImageView, title: str) -> None:
        path = self._panel_paths.get(id(view))
        dlg = QDialog(self)
        dlg.setWindowTitle(title)
        dlg.resize(1200, 900)
        layout = QVBoxLayout(dlg)
        big = ImageView()
        layout.addWidget(big)
        if path and Path(path).exists():
            big.load_image(Path(path))
        else:
            big.clear_image(f"Missing {title}")
        dlg.showMaximized()

    def _load_results(self) -> None:
        self._clear_review_state(f"Loading results from {self.output_root}...")
        self.controller.load_existing_results(Path(self.output_root))

    def _open_report(self) -> None:
        report = Path(self.output_root) / "reports" / "fusion_report.html"
        if report.exists():
            webbrowser.open(report.resolve().as_uri())
        else:
            self._show_error(f"Report not found yet:\n{report}")

    def _open_contact_sheet(self) -> None:
        row = self._current_row()
        if row is None:
            self.status_label.setText("Select a row first.")
            return
        path = Path(str(_g(row, "contact_sheet_path", "")))
        if path.exists():
            webbrowser.open(path.resolve().as_uri())
        else:
            self._show_error(f"Contact sheet not found:\n{path}")

    # ---- labels ------------------------------------------------------------

    def _labels_dir(self) -> Path:
        d = Path(self.output_root) / "labels"
        d.mkdir(parents=True, exist_ok=True)
        return d

    def _save_label(self) -> None:
        row = self._current_row()
        if row is None:
            self._show_error("Select an image before saving a label.")
            return
        accepted = self.label_panel.accept_recommended_z.isChecked()
        try:
            LabelStore(self._labels_dir() / "qc_labels.sqlite").save_human_label(
                HumanLabel(
                    file_name=str(row["file_name"]),
                    file_path=str(row["file_path"]),
                    channel=int(row["channel"]),
                    time_index=int(row["time_index"]),
                    position_index=None if pd.isna(row["position_index"]) else int(row["position_index"]),
                    label=self.label_panel.label.currentText(),
                    accepted_recommended_z=accepted,
                    manual_best_z=None if accepted else int(self.label_panel.manual_best_z.value()),
                    comments=self.label_panel.comments.toPlainText(),
                    rejected=self.label_panel.rejected.isChecked(),
                    approved_for_downstream_segmentation=self.label_panel.approved_for_segmentation.isChecked(),
                )
            )
            self.status_label.setText(f"Saved label for {row['file_name']}")
        except Exception as exc:
            self._show_error(f"Could not save label: {exc}")

    def _export_labels(self) -> None:
        try:
            table = LabelStore(self._labels_dir() / "qc_labels.sqlite").export_labels(self._labels_dir())
            self.status_label.setText(f"Exported {len(table)} labels to {self._labels_dir()}")
        except Exception as exc:
            self._show_error(f"Could not export labels: {exc}")

    def _show_error(self, message: str) -> None:
        self.progress.setVisible(False)
        self.run_selected_button.setEnabled(True)
        self.run_all_button.setEnabled(True)
        QMessageBox.critical(self, WINDOW_TITLE, message)
        self.status_label.setText(message)


def launch() -> int:
    app = QApplication([])
    window = MainWindow()
    window.show()
    return app.exec()
