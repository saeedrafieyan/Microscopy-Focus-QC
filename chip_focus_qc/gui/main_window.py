from __future__ import annotations

import tempfile
import webbrowser
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from chip_focus_qc.gui.qt_compat import (
    QApplication,
    QComboBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTextEdit,
    Qt,
    QVBoxLayout,
    QWidget,
)

from chip_focus_qc import PROJECT_NAME, __version__
from chip_focus_qc.config import FocusQCConfig
from chip_focus_qc.gui.controllers import QCController
from chip_focus_qc.gui.models import infer_review_paths
from chip_focus_qc.gui.widgets import ImageView, LabelPanel, ParameterPanel
from chip_focus_qc.labels import HumanLabel, LabelStore
from chip_focus_qc.results import (
    best_z_reference_path_for_row,
    confidence_png_path_for_row,
    fused_preview_path_for_row,
    z_map_png_path_for_row,
)

WINDOW_TITLE = f"{PROJECT_NAME} - Focus Fusion QC"
SIMPLE_MODES = ["auto", "fast_preview", "balanced", "quality", "baseline"]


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
    """Single-page focus-fusion workspace: run, review, and label in one view."""

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle(WINDOW_TITLE)
        self.resize(1600, 950)
        self.config = FocusQCConfig()
        self.controller = QCController()
        self.table = pd.DataFrame()
        self._build_ui()
        self._connect_signals()

    # ---- UI construction -------------------------------------------------

    def _build_ui(self) -> None:
        central = QWidget()
        root = QVBoxLayout(central)
        root.setContentsMargins(8, 8, 8, 8)
        root.setSpacing(6)
        root.addWidget(self._build_control_bar())

        self.main_splitter = QSplitter(Qt.Orientation.Horizontal)
        self.main_splitter.addWidget(self._build_left_pane())
        self.main_splitter.addWidget(self._build_image_grid())
        self.main_splitter.addWidget(self._build_advanced_pane())
        self.main_splitter.setStretchFactor(0, 0)
        self.main_splitter.setStretchFactor(1, 1)
        self.main_splitter.setStretchFactor(2, 0)
        self.main_splitter.setSizes([360, 980, 0])
        root.addWidget(self.main_splitter, stretch=1)
        self.setCentralWidget(central)

    def _build_control_bar(self) -> QWidget:
        bar = QWidget()
        outer = QVBoxLayout(bar)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(4)

        title = QLabel(f"<b>{PROJECT_NAME}</b> &mdash; all-in-focus fusion QC <span style='color:#888'>v{__version__}</span>")
        outer.addWidget(title)

        # Row 1: folders
        self.input_dir_edit = QLineEdit(str(self.config.input))
        self.output_dir_edit = QLineEdit(str(self.config.output))
        folders = QHBoxLayout()
        folders.addWidget(QLabel("Input ND2:"))
        folders.addWidget(self.input_dir_edit, stretch=2)
        in_browse = QPushButton("Browse…")
        in_browse.clicked.connect(lambda: self._browse_folder(self.input_dir_edit))
        folders.addWidget(in_browse)
        folders.addSpacing(12)
        folders.addWidget(QLabel("Output:"))
        folders.addWidget(self.output_dir_edit, stretch=2)
        out_browse = QPushButton("Browse…")
        out_browse.clicked.connect(lambda: self._browse_folder(self.output_dir_edit))
        folders.addWidget(out_browse)
        outer.addLayout(folders)

        # Row 2: mode + actions + status
        actions = QHBoxLayout()
        actions.addWidget(QLabel("Mode:"))
        self.mode_combo = QComboBox()
        self.mode_combo.addItems(SIMPLE_MODES)
        self.mode_combo.setCurrentText(self.config.mode if self.config.mode in SIMPLE_MODES else "auto")
        actions.addWidget(self.mode_combo)
        self.rerun_button = QPushButton("▶  Run fusion")
        self.rerun_button.setStyleSheet("font-weight:bold;")
        actions.addWidget(self.rerun_button)
        self.load_button = QPushButton("Load existing results")
        actions.addWidget(self.load_button)
        self.advanced_button = QPushButton("⚙ Advanced ▸")
        self.advanced_button.setCheckable(True)
        actions.addWidget(self.advanced_button)
        self.overlay_button = QPushButton("Show accepted fused patches")
        self.overlay_button.setCheckable(True)
        self.overlay_button.setToolTip(
            "Overlay green where the gate accepted fused content over best-z, so you can see "
            "whether the gate hid real improvements."
        )
        actions.addWidget(self.overlay_button)
        actions.addStretch(1)
        self.progress = QProgressBar()
        self.progress.setRange(0, 0)
        self.progress.setVisible(False)
        self.progress.setMaximumWidth(180)
        actions.addWidget(self.progress)
        self.status_label = QLabel("Ready")
        self.status_label.setStyleSheet("color:#444;")
        actions.addWidget(self.status_label)
        outer.addLayout(actions)

        hint = QLabel(
            "Pick a Mode, choose folders, press Run. Click a row to review its images. "
            "GPU is detected but not used (CPU only). Human QA is optional."
        )
        hint.setStyleSheet("color:#888; font-size:11px;")
        outer.addWidget(hint)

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

        self.series_columns = ["File", "QC", "Recommended", "ROI Δ", "Conf."]
        self.series_table = QTableWidget(0, len(self.series_columns))
        self.series_table.setHorizontalHeaderLabels(self.series_columns)
        self.series_table.verticalHeader().setVisible(False)
        self.series_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.series_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        header = self.series_table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        for c in range(1, len(self.series_columns)):
            header.setSectionResizeMode(c, QHeaderView.ResizeMode.ResizeToContents)
        layout.addWidget(QLabel("<b>Results</b>"))
        layout.addWidget(self.series_table, stretch=3)

        details_box = QGroupBox("Selected image")
        d = QVBoxLayout(details_box)
        self.details_text = QTextEdit()
        self.details_text.setReadOnly(True)
        self.details_text.setMinimumHeight(170)
        d.addWidget(self.details_text)
        report_row = QHBoxLayout()
        self.open_report_button = QPushButton("Open HTML report")
        self.open_contact_button = QPushButton("Open contact sheet")
        report_row.addWidget(self.open_report_button)
        report_row.addWidget(self.open_contact_button)
        d.addLayout(report_row)
        layout.addWidget(details_box, stretch=2)

        self.label_panel = LabelPanel()
        layout.addWidget(self.label_panel, stretch=2)
        return pane

    def _captioned_view(self, caption: str) -> tuple[QWidget, ImageView]:
        wrap = QWidget()
        v = QVBoxLayout(wrap)
        v.setContentsMargins(2, 2, 2, 2)
        v.setSpacing(2)
        cap = QLabel(caption)
        cap.setStyleSheet("font-weight:bold; color:#333;")
        cap.setAlignment(Qt.AlignmentFlag.AlignCenter)
        view = ImageView()
        view.setMinimumSize(280, 240)
        v.addWidget(cap)
        v.addWidget(view, stretch=1)
        wrap.setStyleSheet("QWidget { border:1px solid #e2e2e2; border-radius:6px; }")
        return wrap, view

    def _build_image_grid(self) -> QWidget:
        grid_widget = QWidget()
        grid = QGridLayout(grid_widget)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setSpacing(6)
        bz, self.best_single_view = self._captioned_view("1. Best-z reference")
        un, self.ungated_view = self._captioned_view("2. Ungated fusion candidate")
        ga, self.fused_view = self._captioned_view("3. Gated recommended output")
        pp, self.postprocessed_view = self._captioned_view("4. Post-processed (optional)")
        rm, self.replacement_view = self._captioned_view("5. Replacement mask (white=fused kept)")
        im, self.improvement_view = self._captioned_view("6. Improvement vs best-z (green>0)")
        zm, self.z_map_view = self._captioned_view("7. Selected z-map")
        cf, self.confidence_view = self._captioned_view("8. Confidence map")
        cells = [bz, un, ga, pp, rm, im, zm, cf]
        for i, cell in enumerate(cells):
            grid.addWidget(cell, i // 4, i % 4)
        for r in (0, 1):
            grid.setRowStretch(r, 1)
        for c in range(4):
            grid.setColumnStretch(c, 1)
        return grid_widget

    def _build_advanced_pane(self) -> QWidget:
        self.parameter_panel = ParameterPanel(self.config)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(self.parameter_panel)
        scroll.setMinimumWidth(320)
        self.advanced_pane = scroll
        scroll.setVisible(False)
        return scroll

    # ---- signals ---------------------------------------------------------

    def _connect_signals(self) -> None:
        self.load_button.clicked.connect(self._load_results)
        self.rerun_button.clicked.connect(self._run_fusion)
        self.advanced_button.toggled.connect(self._toggle_advanced)
        self.overlay_button.toggled.connect(self._show_selected_series)
        self.series_table.itemSelectionChanged.connect(self._show_selected_series)
        self.open_report_button.clicked.connect(self._open_report)
        self.open_contact_button.clicked.connect(self._open_contact_sheet)
        self.label_panel.save_button.clicked.connect(self._save_label)
        self.label_panel.export_button.clicked.connect(self._export_labels)
        self.controller.table_loaded.connect(self._set_table)
        self.controller.run_finished.connect(self._run_finished)
        self.controller.run_failed.connect(self._show_error)
        self.controller.status.connect(self.status_label.setText)

    def _toggle_advanced(self, checked: bool) -> None:
        self.advanced_pane.setVisible(checked)
        self.advanced_button.setText("⚙ Advanced ◂" if checked else "⚙ Advanced ▸")
        if checked:
            self.main_splitter.setSizes([340, 880, 340])

    # ---- actions ---------------------------------------------------------

    def _browse_folder(self, edit: QLineEdit) -> None:
        value = QFileDialog.getExistingDirectory(self, "Select folder", edit.text())
        if value:
            edit.setText(value)

    def _review_paths(self):
        return infer_review_paths(Path(self.input_dir_edit.text()), Path(self.output_dir_edit.text()))

    def _load_results(self) -> None:
        self.controller.load_existing_results(self._review_paths().output_dir)

    def _run_fusion(self) -> None:
        overrides = self.parameter_panel.to_config_overrides()
        overrides["mode"] = self.mode_combo.currentText()  # top-level mode wins
        overrides["input"] = Path(self.input_dir_edit.text())
        overrides["output"] = Path(self.output_dir_edit.text())
        self.config = self.config.merged_with_cli(overrides)
        self.progress.setVisible(True)
        self.rerun_button.setEnabled(False)
        self.controller.rerun_qc(self.config)

    def _run_finished(self, table: pd.DataFrame) -> None:
        self.progress.setVisible(False)
        self.rerun_button.setEnabled(True)
        self._set_table(table)

    def _set_table(self, table: pd.DataFrame) -> None:
        self.table = table
        self.series_table.setRowCount(len(table))
        for idx, row in table.iterrows():
            roi = _fnum(row, "biological_roi_focus_improvement")
            try:
                conf = f"{float(row['mean_fusion_confidence']):.2f}"
            except (KeyError, TypeError, ValueError):
                conf = "—"
            cells = [_g(row, "file_name"), _g(row, "auto_qc_status"),
                     _g(row, "recommended_output_type"), roi, conf]
            for col, value in enumerate(cells):
                item = QTableWidgetItem(value)
                if col == 2 and value == "fused_image":
                    item.setForeground(Qt.GlobalColor.darkGreen)
                self.series_table.setItem(idx, col, item)
        n = len(table)
        multi = int((~table["is_single_z"].astype(bool)).sum()) if "is_single_z" in table else n
        self.status_label.setText(f"Loaded {n} series ({multi} true multi-z)")
        if n and self.series_table.selectedItems() == []:
            self.series_table.selectRow(0)

    def _png_sibling(self, raw) -> Path | None:
        if raw is None or (isinstance(raw, float)) or str(raw) in ("", "nan"):
            return None
        return Path(str(raw)).with_suffix(".png")

    def _composite_overlay(self, base_png: Path, mask_npy: Path) -> Path | None:
        """Return a temp PNG of base with green where the gate accepted fused content."""
        try:
            base = np.asarray(Image.open(base_png).convert("RGB")).astype(np.float32)
            mask = np.load(mask_npy).astype(bool)
            if mask.shape != base.shape[:2]:
                m = Image.fromarray((mask * 255).astype("uint8")).resize(
                    (base.shape[1], base.shape[0]))
                mask = np.asarray(m) > 127
            green = np.array([40.0, 220.0, 40.0], dtype=np.float32)
            out = base.copy()
            out[mask] = 0.55 * base[mask] + 0.45 * green
            tmp = Path(tempfile.gettempdir()) / f"_mfqc_overlay_{base_png.stem}.png"
            Image.fromarray(out.astype("uint8")).save(tmp)
            return tmp
        except Exception:
            return None

    def _show_selected_series(self) -> None:
        row = self._current_row()
        if row is None:
            return
        best_png = best_z_reference_path_for_row(row)
        gated_png = fused_preview_path_for_row(row)
        overlay_on = self.overlay_button.isChecked()
        mask_npy = self._png_sibling(_g(row, "replacement_mask_path", None))
        mask_npy = mask_npy.with_suffix(".npy") if mask_npy else None

        best_target = best_png
        gated_target = gated_png
        if overlay_on and mask_npy and mask_npy.exists():
            if best_png.exists():
                best_target = self._composite_overlay(best_png, mask_npy) or best_png
            if gated_png.exists():
                gated_target = self._composite_overlay(gated_png, mask_npy) or gated_png

        panels = [
            (self.best_single_view, best_target, "best-z reference"),
            (self.ungated_view, self._png_sibling(_g(row, "ungated_fusion_candidate_path", None)), "ungated candidate (not saved)"),
            (self.fused_view, gated_target, "gated output"),
            (self.postprocessed_view, self._png_sibling(_g(row, "postprocessed_image_path", None)), "post-processed (not enabled)"),
            (self.replacement_view, self._png_sibling(_g(row, "replacement_mask_path", None)), "replacement mask"),
            (self.improvement_view, self._png_sibling(_g(row, "improvement_heatmap_path", None)), "improvement heatmap"),
            (self.z_map_view, z_map_png_path_for_row(row), "z-map"),
            (self.confidence_view, confidence_png_path_for_row(row), "confidence map"),
        ]
        for view, path, label in panels:
            if path is not None and Path(path).exists():
                view.load_image(Path(path))
            else:
                view.clear_image(f"Missing {label}")
        self.details_text.setHtml(self._details_html(row))

    def _details_html(self, row: pd.Series) -> str:
        rec = _g(row, "recommended_output_type")
        rec_color = "#1a7f37" if rec == "fused_image" else "#9a6700"
        return f"""
        <div style='font-size:12px;'>
          <p style='margin:2px 0;'><b>{_g(row, 'file_name')}</b>
             &nbsp;<span style='color:#888'>num_z={_g(row, 'num_z')}</span></p>
          <p style='margin:2px 0;'>Recommended:
             <b style='color:{rec_color}'>{rec}</b> &nbsp;({_g(row, 'fusion_benefit_status')})</p>
          <p style='margin:2px 0; color:#555'>{_g(row, 'recommended_output_reason', '')}</p>
          <hr>
          <table cellspacing='0' cellpadding='2'>
            <tr><td>Mode / algorithm</td><td><b>{_g(row, 'auto_config_mode')}</b> / {_g(row, 'selected_algorithm')}
                ({_g(row, 'selected_algorithm_status')})</td></tr>
            <tr><td>Auto QC</td><td>{_g(row, 'auto_qc_status')}</td></tr>
            <tr><td>Biological ROI focus Δ</td><td>{_fnum(row, 'biological_roi_focus_improvement')}</td></tr>
            <tr><td>Cell-texture focus Δ</td><td>{_fnum(row, 'cell_texture_focus_improvement')}</td></tr>
            <tr><td>Confidence-weighted Δ</td><td>{_fnum(row, 'confidence_weighted_focus_improvement')}</td></tr>
            <tr><td>Mean confidence</td><td>{_g(row, 'mean_fusion_confidence')}</td></tr>
            <tr><td>Patch size / stride</td><td>{_g(row, 'patch_size')} / {_g(row, 'patch_stride')}</td></tr>
            <tr><td>Do-no-harm gate</td><td>{_g(row, 'do_no_harm_gate_used')}
                (fused area {_g(row, 'fused_region_fraction')})</td></tr>
            <tr><td>Backend</td><td>{_g(row, 'backend')}</td></tr>
          </table>
          <p style='margin:4px 0; color:#9a6700'>{_g(row, 'warning_flags', '')}</p>
          <p style='margin:2px 0; color:#888'>QC: {_g(row, 'auto_qc_reasons', '')}</p>
        </div>
        """

    def _open_report(self) -> None:
        report = self._review_paths().output_dir / "reports" / "fusion_report.html"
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

    def _current_row(self) -> pd.Series | None:
        selected = self.series_table.selectionModel()
        if selected is None or self.table.empty:
            return None
        rows = self.series_table.selectionModel().selectedRows()
        idx = rows[0].row() if rows else (self.series_table.currentRow())
        if idx is None or idx < 0 or idx >= len(self.table):
            return None
        return self.table.iloc[idx]

    def _save_label(self) -> None:
        row = self._current_row()
        if row is None:
            self._show_error("Select an image before saving a label.")
            return
        store = LabelStore(self._review_paths().labels_dir / "qc_labels.sqlite")
        store.save_human_label(
            HumanLabel(
                file_name=str(row["file_name"]),
                file_path=str(row["file_path"]),
                channel=int(row["channel"]),
                time_index=int(row["time_index"]),
                position_index=None if pd.isna(row["position_index"]) else int(row["position_index"]),
                label=self.label_panel.label.currentText(),
                accepted_recommended_z=True,
                manual_best_z=None,
                comments=self.label_panel.comments.toPlainText(),
                rejected=self.label_panel.rejected.isChecked(),
                approved_for_downstream_segmentation=self.label_panel.approved_for_segmentation.isChecked(),
            )
        )
        self.status_label.setText("Saved human label")

    def _export_labels(self) -> None:
        store = LabelStore(self._review_paths().labels_dir / "qc_labels.sqlite")
        table = store.export_labels(self._review_paths().labels_dir)
        self.status_label.setText(f"Exported {len(table)} labels")

    def _show_error(self, message: str) -> None:
        self.progress.setVisible(False)
        self.rerun_button.setEnabled(True)
        QMessageBox.critical(self, WINDOW_TITLE, message)
        self.status_label.setText(message)


def launch() -> int:
    app = QApplication([])
    window = MainWindow()
    window.show()
    return app.exec()
