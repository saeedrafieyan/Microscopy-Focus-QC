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

from chip_focus_qc.config import FocusQCConfig
from chip_focus_qc.gui.controllers import QCController
from chip_focus_qc.gui.widgets import ImageView, LabelPanel, OverlayTogglePanel, ParameterPanel
from chip_focus_qc.labels import HumanLabel, LabelStore
from chip_focus_qc.results import (
    center_weight_path_for_row,
    defocused_mask_path_for_row,
    focus_curve_path_for_row,
    heatmap_path_for_row,
    metadata_path_for_row,
    preview_path_for_row,
)


class MainWindow(QMainWindow):
    """Main PyQt window for interactive focus QC review and parameter tuning."""

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Chip Focus QC")
        self.resize(1500, 900)
        self.config = FocusQCConfig()
        self.controller = QCController()
        self.table = pd.DataFrame()
        self.output_dir = self.config.output

        self._build_ui()
        self._connect_signals()

    def _build_ui(self) -> None:
        self.input_dir_edit = QLineEdit(str(self.config.input))
        self.output_dir_edit = QLineEdit(str(self.config.output))
        self.csv_edit = QLineEdit(str(self.config.output / "focus_scores.csv"))
        self.metadata_dir_edit = QLineEdit(str(self.config.output / "metadata"))
        self.previews_dir_edit = QLineEdit(str(self.config.output / "previews"))
        self.heatmaps_dir_edit = QLineEdit(str(self.config.output / "heatmaps"))

        self.load_button = QPushButton("Review existing results")
        self.rerun_button = QPushButton("Re-run QC")
        self.progress = QProgressBar()
        self.progress.setRange(0, 0)
        self.progress.setVisible(False)
        self.status_label = QLabel("Ready")

        path_panel = QWidget()
        path_layout = QVBoxLayout()
        for label, edit, directory in (
            ("Input ND2 folder", self.input_dir_edit, True),
            ("Output folder", self.output_dir_edit, True),
            ("focus_scores.csv", self.csv_edit, False),
            ("Metadata folder", self.metadata_dir_edit, True),
            ("Previews folder", self.previews_dir_edit, True),
            ("Heatmaps folder", self.heatmaps_dir_edit, True),
        ):
            row = QHBoxLayout()
            row.addWidget(QLabel(label))
            row.addWidget(edit)
            browse = QPushButton("Browse")
            browse.clicked.connect(lambda _=False, e=edit, d=directory: self._browse(e, d))
            row.addWidget(browse)
            path_layout.addLayout(row)
        path_layout.addWidget(self.load_button)
        path_layout.addWidget(self.rerun_button)
        path_layout.addWidget(self.progress)
        path_layout.addWidget(self.status_label)
        path_panel.setLayout(path_layout)

        self.series_table = QTableWidget(0, 5)
        self.series_table.setHorizontalHeaderLabels(
            ["File", "Center score", "Best z", "Recommended", "Warnings"]
        )
        self.series_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)

        self.preview_view = ImageView()
        self.heatmap_view = ImageView()
        self.mask_view = ImageView()
        self.center_weight_view = ImageView()
        self.metadata_text = QTextEdit()
        self.metadata_text.setReadOnly(True)
        self.focus_curve_text = QTextEdit()
        self.focus_curve_text.setReadOnly(True)

        self.parameter_panel = ParameterPanel(self.config)
        self.label_panel = LabelPanel()
        self.overlay_panel = OverlayTogglePanel()

        left = QWidget()
        left_layout = QVBoxLayout()
        left_layout.addWidget(path_panel)
        left_layout.addWidget(QLabel("Files / series"))
        left_layout.addWidget(self.series_table)
        left.setLayout(left_layout)

        center_tabs = QTabWidget()
        center_tabs.addTab(self.preview_view, "Preview / raw plane")
        center_tabs.addTab(self.focus_curve_text, "Per-z focus curve")

        right_tabs = QTabWidget()
        right_tabs.addTab(self.heatmap_view, "Focus heatmap")
        right_tabs.addTab(self.mask_view, "Defocused mask")
        right_tabs.addTab(self.center_weight_view, "Center-weight map")
        right_tabs.addTab(self.metadata_text, "Metadata")

        right = QWidget()
        right_layout = QVBoxLayout()
        right_layout.addWidget(right_tabs)
        right_layout.addWidget(self.overlay_panel)
        right_layout.addWidget(self.parameter_panel)
        right_layout.addWidget(self.label_panel)
        right.setLayout(right_layout)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.addWidget(left)
        splitter.addWidget(center_tabs)
        splitter.addWidget(right)
        splitter.setSizes([420, 620, 460])
        self.setCentralWidget(splitter)

    def _connect_signals(self) -> None:
        self.load_button.clicked.connect(self._load_results)
        self.rerun_button.clicked.connect(self._rerun_qc)
        self.series_table.itemSelectionChanged.connect(self._show_selected_series)
        self.label_panel.save_button.clicked.connect(self._save_label)
        self.label_panel.export_button.clicked.connect(self._export_labels)
        self.controller.table_loaded.connect(self._set_table)
        self.controller.run_finished.connect(self._run_finished)
        self.controller.run_failed.connect(self._show_error)
        self.controller.status.connect(self.status_label.setText)

    def _browse(self, edit: QLineEdit, directory: bool) -> None:
        if directory:
            value = QFileDialog.getExistingDirectory(self, "Select folder", edit.text())
        else:
            value, _ = QFileDialog.getOpenFileName(self, "Select file", edit.text(), "CSV (*.csv)")
        if value:
            edit.setText(value)

    def _load_results(self) -> None:
        self.output_dir = Path(self.output_dir_edit.text())
        self.controller.load_existing_results(Path(self.csv_edit.text()))

    def _rerun_qc(self) -> None:
        overrides = self.parameter_panel.to_config_overrides()
        overrides["input"] = Path(self.input_dir_edit.text())
        overrides["output"] = Path(self.output_dir_edit.text())
        self.config = self.config.merged_with_cli(overrides)
        self.output_dir = self.config.output
        self.progress.setVisible(True)
        self.controller.rerun_qc(self.config)

    def _run_finished(self, table: pd.DataFrame) -> None:
        self.progress.setVisible(False)
        self._set_table(table)

    def _set_table(self, table: pd.DataFrame) -> None:
        self.table = table
        self.series_table.setRowCount(len(table))
        for idx, row in table.iterrows():
            values = [
                row["file_name"],
                f"{float(row['center_focus_score']):.3f}",
                str(row["best_z_center"]),
                str(bool(row["recommended_for_downstream_analysis"])),
                str(row["warning_flags"] or ""),
            ]
            for col, value in enumerate(values):
                self.series_table.setItem(idx, col, QTableWidgetItem(value))
        self.status_label.setText(f"Loaded {len(table)} series")

    def _show_selected_series(self) -> None:
        selected = self.series_table.selectedItems()
        if not selected or self.table.empty:
            return
        row_index = selected[0].row()
        row = self.table.iloc[row_index]
        preview_path = preview_path_for_row(Path(self.output_dir_edit.text()), row)
        heatmap_path = heatmap_path_for_row(Path(self.output_dir_edit.text()), row)
        metadata_path = metadata_path_for_row(Path(self.output_dir_edit.text()), row)
        mask_path = defocused_mask_path_for_row(Path(self.output_dir_edit.text()), row)
        center_weight_path = center_weight_path_for_row(Path(self.output_dir_edit.text()), row)
        curve_path = focus_curve_path_for_row(Path(self.output_dir_edit.text()), row)

        if preview_path.exists():
            self.preview_view.load_image(preview_path)
        else:
            self.preview_view.clear_image(f"Missing preview:\n{preview_path}")
        if heatmap_path.exists():
            self.heatmap_view.load_image(heatmap_path)
        else:
            self.heatmap_view.clear_image(f"Missing heatmap:\n{heatmap_path}")
        if mask_path.exists():
            self.mask_view.load_image(mask_path)
        else:
            self.mask_view.clear_image(f"Missing defocused mask:\n{mask_path}")
        if center_weight_path.exists():
            self.center_weight_view.load_image(center_weight_path)
        else:
            self.center_weight_view.clear_image(f"Missing center-weight map:\n{center_weight_path}")
        if metadata_path.exists():
            try:
                self.metadata_text.setPlainText(
                    json.dumps(json.loads(metadata_path.read_text(encoding="utf-8")), indent=2)
                )
            except Exception as exc:
                self.metadata_text.setPlainText(f"Could not read metadata: {exc}")
        else:
            self.metadata_text.setPlainText(f"Missing metadata:\n{metadata_path}")

        curve_text = [
            f"best_z_global: {row['best_z_global']}",
            f"best_z_center: {row['best_z_center']}",
            f"center_focus_score: {row['center_focus_score']}",
            f"global_focus_score: {row['global_focus_score']}",
            f"defocused_area_fraction: {row['defocused_area_fraction']}",
            f"z_consistency_score: {row['z_consistency_score']}",
            "",
        ]
        if curve_path.exists():
            curve = json.loads(curve_path.read_text(encoding="utf-8"))
            curve_text.append("z, global_focus_score, center_focus_score")
            for z, global_score, center_score in zip(
                curve["z"], curve["global_focus_score"], curve["center_focus_score"]
            ):
                curve_text.append(f"{z}, {global_score:.4f}, {center_score:.4f}")
        else:
            curve_text.append(f"Missing focus curve:\n{curve_path}")
        self.focus_curve_text.setPlainText("\n".join(curve_text))
        self.label_panel.manual_best_z.setValue(int(row["best_z_center"]))

    def _current_row(self) -> pd.Series | None:
        selected = self.series_table.selectedItems()
        if not selected or self.table.empty:
            return None
        return self.table.iloc[selected[0].row()]

    def _save_label(self) -> None:
        row = self._current_row()
        if row is None:
            self._show_error("Select a file/series before saving a label.")
            return
        manual_z = None
        if not self.label_panel.accept_recommended_z.isChecked():
            manual_z = int(self.label_panel.manual_best_z.value())
        store = LabelStore(Path(self.output_dir_edit.text()) / "qc_labels.sqlite")
        store.save_human_label(
            HumanLabel(
                file_name=str(row["file_name"]),
                file_path=str(row["file_path"]),
                channel=int(row["channel"]),
                time_index=int(row["time_index"]),
                position_index=None
                if pd.isna(row["position_index"])
                else int(row["position_index"]),
                label=self.label_panel.label.currentText(),
                accepted_recommended_z=self.label_panel.accept_recommended_z.isChecked(),
                manual_best_z=manual_z,
                comments=self.label_panel.comments.toPlainText(),
                rejected=self.label_panel.rejected.isChecked(),
                approved_for_downstream_segmentation=self.label_panel.approved_for_segmentation.isChecked(),
            )
        )
        self.status_label.setText("Saved human label")

    def _export_labels(self) -> None:
        store = LabelStore(Path(self.output_dir_edit.text()) / "qc_labels.sqlite")
        table = store.export_labels(Path(self.output_dir_edit.text()))
        self.status_label.setText(f"Exported {len(table)} labels")

    def _show_error(self, message: str) -> None:
        self.progress.setVisible(False)
        QMessageBox.critical(self, "Chip Focus QC", message)
        self.status_label.setText(message)


def launch() -> int:
    app = QApplication([])
    window = MainWindow()
    window.show()
    return app.exec()
