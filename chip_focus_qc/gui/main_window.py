from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from chip_focus_qc.gui.qt_compat import (
    QApplication,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QProgressBar,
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
from chip_focus_qc.gui.controllers import QCController
from chip_focus_qc.gui.models import infer_review_paths
from chip_focus_qc.gui.widgets import ImageView, LabelPanel, OverlayTogglePanel, ParameterPanel
from chip_focus_qc.labels import HumanLabel, LabelStore
from chip_focus_qc.results import (
    best_z_reference_path_for_row,
    confidence_png_path_for_row,
    fused_preview_path_for_row,
    z_map_png_path_for_row,
)

WINDOW_TITLE = f"{PROJECT_NAME} - Focus Fusion QC"


class MainWindow(QMainWindow):
    """Main window for focus-fusion review, tuning, and human labels."""

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle(WINDOW_TITLE)
        self.resize(1500, 900)
        self.config = FocusQCConfig()
        self.controller = QCController()
        self.table = pd.DataFrame()
        self._build_ui()
        self._connect_signals()

    def _build_ui(self) -> None:
        self.input_dir_edit = QLineEdit(str(self.config.input))
        self.output_dir_edit = QLineEdit(str(self.config.output))
        self.load_button = QPushButton("Review existing fusion results")
        self.rerun_button = QPushButton("Run fusion")
        self.progress = QProgressBar()
        self.progress.setRange(0, 0)
        self.progress.setVisible(False)
        self.status_label = QLabel("Ready")

        self.header_label = QLabel(f"<b>{PROJECT_NAME}</b> &mdash; all-in-focus fusion QC (v{__version__})")
        self.qa_note_label = QLabel(
            "Human QA is optional. Review and labels are not required to produce fused outputs."
        )
        self.qa_note_label.setStyleSheet("color: #555;")
        self.backend_label = QLabel("Backend: CPU (numpy). GPU is detected for future use only; no GPU acceleration is active.")
        self.backend_label.setStyleSheet("color: #555;")

        input_tab = QWidget()
        input_layout = QVBoxLayout()
        input_layout.addWidget(self.header_label)
        for label, edit in (
            ("Input ND2 folder", self.input_dir_edit),
            ("Output folder", self.output_dir_edit),
        ):
            row = QHBoxLayout()
            row.addWidget(QLabel(label))
            row.addWidget(edit)
            browse = QPushButton("Browse")
            browse.clicked.connect(lambda _=False, e=edit: self._browse_folder(e))
            row.addWidget(browse)
            input_layout.addLayout(row)
        input_layout.addWidget(self.load_button)
        input_layout.addWidget(self.rerun_button)
        input_layout.addWidget(self.progress)
        input_layout.addWidget(self.status_label)
        input_layout.addWidget(self.backend_label)
        input_layout.addWidget(self.qa_note_label)
        input_tab.setLayout(input_layout)

        self.series_columns = [
            "File",
            "Mode",
            "Algorithm",
            "QC",
            "Recommended",
            "Benefit",
            "ROI focus Δ",
            "Mean conf.",
            "Warnings",
        ]
        self.series_table = QTableWidget(0, len(self.series_columns))
        self.series_table.setHorizontalHeaderLabels(self.series_columns)
        self.series_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)

        self.fused_view = ImageView()
        self.best_single_view = ImageView()
        self.z_map_view = ImageView()
        self.confidence_view = ImageView()
        self.report_text = QTextEdit()
        self.report_text.setReadOnly(True)
        self.metadata_text = QTextEdit()
        self.metadata_text.setReadOnly(True)
        self.parameter_panel = ParameterPanel(self.config)
        self.label_panel = LabelPanel()
        self.overlay_panel = OverlayTogglePanel()

        fused_tab = QSplitter(Qt.Orientation.Horizontal)
        fused_tab.addWidget(self.best_single_view)
        fused_tab.addWidget(self.fused_view)
        fused_tab.setSizes([600, 600])

        z_conf_tab = QSplitter(Qt.Orientation.Horizontal)
        z_conf_tab.addWidget(self.z_map_view)
        z_conf_tab.addWidget(self.confidence_view)
        z_conf_tab.setSizes([600, 600])

        parameters_tab = QWidget()
        parameters_layout = QVBoxLayout()
        parameters_layout.addWidget(self.parameter_panel)
        parameters_layout.addWidget(self.overlay_panel)
        parameters_tab.setLayout(parameters_layout)

        reports_tab = QWidget()
        reports_layout = QVBoxLayout()
        reports_layout.addWidget(self.report_text)
        reports_layout.addWidget(self.metadata_text)
        reports_tab.setLayout(reports_layout)

        tabs = QTabWidget()
        tabs.addTab(input_tab, "Input/Run")
        tabs.addTab(fused_tab, "Fused Image Review")
        tabs.addTab(z_conf_tab, "Z-map / Confidence")
        tabs.addTab(parameters_tab, "Parameters")
        tabs.addTab(self.label_panel, "Human Labels")
        tabs.addTab(reports_tab, "Reports")

        left = QWidget()
        left_layout = QVBoxLayout()
        left_layout.addWidget(QLabel("Fused images"))
        left_layout.addWidget(self.series_table)
        left.setLayout(left_layout)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.addWidget(left)
        splitter.addWidget(tabs)
        splitter.setSizes([420, 1000])
        self.setCentralWidget(splitter)

    def _connect_signals(self) -> None:
        self.load_button.clicked.connect(self._load_results)
        self.rerun_button.clicked.connect(self._run_fusion)
        self.series_table.itemSelectionChanged.connect(self._show_selected_series)
        self.label_panel.save_button.clicked.connect(self._save_label)
        self.label_panel.export_button.clicked.connect(self._export_labels)
        self.controller.table_loaded.connect(self._set_table)
        self.controller.run_finished.connect(self._run_finished)
        self.controller.run_failed.connect(self._show_error)
        self.controller.status.connect(self.status_label.setText)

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
        overrides["input"] = Path(self.input_dir_edit.text())
        overrides["output"] = Path(self.output_dir_edit.text())
        self.config = self.config.merged_with_cli(overrides)
        self.progress.setVisible(True)
        self.controller.rerun_qc(self.config)

    def _run_finished(self, table: pd.DataFrame) -> None:
        self.progress.setVisible(False)
        self._set_table(table)

    def _set_table(self, table: pd.DataFrame) -> None:
        self.table = table
        self.series_table.setRowCount(len(table))

        def _cell(name: str, default: str = "") -> str:
            if name in row and not pd.isna(row[name]):
                return str(row[name])
            return default

        for idx, row in table.iterrows():
            improvement = _cell("biological_roi_focus_improvement")
            try:
                improvement = f"{float(improvement):+.3f}"
            except ValueError:
                pass
            values = [
                _cell("file_name"),
                _cell("auto_config_mode"),
                _cell("selected_algorithm"),
                _cell("auto_qc_status"),
                _cell("recommended_output_type"),
                _cell("fusion_benefit_status"),
                improvement,
                f"{float(row['mean_fusion_confidence']):.3f}",
                _cell("warning_flags"),
            ]
            for col, value in enumerate(values):
                self.series_table.setItem(idx, col, QTableWidgetItem(value))
        self.status_label.setText(f"Loaded {len(table)} fused series")
        self._load_report_text()

    def _load_report_text(self) -> None:
        report = self._review_paths().output_dir / "reports" / "fusion_report.html"
        if report.exists():
            self.report_text.setPlainText(report.read_text(encoding="utf-8"))
        else:
            self.report_text.setPlainText(f"Missing fusion report:\n{report}")

    def _show_selected_series(self) -> None:
        selected = self.series_table.selectedItems()
        if not selected or self.table.empty:
            return
        row = self.table.iloc[selected[0].row()]
        fused_preview = fused_preview_path_for_row(row)
        z_map = z_map_png_path_for_row(row)
        confidence = confidence_png_path_for_row(row)
        reference = best_z_reference_path_for_row(row)

        for view, path, label in (
            (self.fused_view, fused_preview, "fused image"),
            (self.best_single_view, reference, "best single z reference"),
            (self.z_map_view, z_map, "z-map"),
            (self.confidence_view, confidence, "confidence map"),
        ):
            if path.exists():
                view.load_image(path)
            else:
                view.clear_image(f"Missing {label}:\n{path}")
        self._load_metadata(row)

    def _load_metadata(self, row: pd.Series) -> None:
        pos = "none" if pd.isna(row["position_index"]) else str(int(row["position_index"]))
        label = f"{Path(str(row['file_name'])).stem}_T{int(row['time_index'])}_C{int(row['channel'])}_P{pos}"
        path = self._review_paths().metadata_dir / f"{label}_metadata.json"
        if path.exists():
            try:
                self.metadata_text.setPlainText(
                    json.dumps(json.loads(path.read_text(encoding="utf-8")), indent=2)
                )
            except Exception as exc:
                self.metadata_text.setPlainText(f"Could not read metadata: {exc}")
        else:
            self.metadata_text.setPlainText(f"Missing metadata:\n{path}")

    def _current_row(self) -> pd.Series | None:
        selected = self.series_table.selectedItems()
        if not selected or self.table.empty:
            return None
        return self.table.iloc[selected[0].row()]

    def _save_label(self) -> None:
        row = self._current_row()
        if row is None:
            self._show_error("Select a fused image before saving a label.")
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
        self.status_label.setText("Saved human fusion label")

    def _export_labels(self) -> None:
        store = LabelStore(self._review_paths().labels_dir / "qc_labels.sqlite")
        table = store.export_labels(self._review_paths().labels_dir)
        self.status_label.setText(f"Exported {len(table)} labels")

    def _show_error(self, message: str) -> None:
        self.progress.setVisible(False)
        QMessageBox.critical(self, WINDOW_TITLE, message)
        self.status_label.setText(message)


def launch() -> int:
    app = QApplication([])
    window = MainWindow()
    window.show()
    return app.exec()
