"""Simple main window: pick files, press one button, look at sharp images.

Designed for non-technical users. Everything diagnostic lives behind "Advanced…",
which opens the full fusion-QC window.
"""

from __future__ import annotations

import csv
import json
import logging
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import pandas as pd

from chip_focus_qc import PROJECT_NAME, __version__
from chip_focus_qc.analysis.pipeline import AnalysisSettings
from chip_focus_qc.focus_images import (
    DETAIL_LEVELS,
    load_summary,
    output_dir_for,
    run_focus_images,
)
from chip_focus_qc.gui.app_settings import load_settings, save_settings
from chip_focus_qc.gui.qt_compat import (
    QAbstractItemView,
    QButtonGroup,
    QCheckBox,
    QColor,
    QComboBox,
    QDialog,
    QFileDialog,
    QFont,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QObject,
    QProgressBar,
    QPushButton,
    QSplitter,
    Qt,
    QThread,
    QVBoxLayout,
    QWidget,
    Signal,
)
from chip_focus_qc.gui.widgets import ImageView
from chip_focus_qc.nd2_io import is_already_focused

LOGGER = logging.getLogger(__name__)

WINDOW_TITLE = f"{PROJECT_NAME} - Focused Images"
QUALITY_STYLE = {
    "Good": ("#1a7f37", "✔ Good"),
    "Check": ("#9a6700", "⚠ Check"),
    "Could not read": ("#cf222e", "✖ Could not read"),
    "Single plane": ("#57606a", "● Single plane"),
}
COMPOSITE = "Composite"
CHIPS_VIEW = "Chips"
IMAGE_PATTERNS = ("*.nd2", "*.tif", "*.tiff")
CHIP_CHOICES = [("Automatic", None), ("1 (no splitting)", 1), ("2", 2), ("3", 3), ("4", 4), ("5", 5), ("6", 6)]


class FocusWorker(QObject):
    file_done = Signal(object, str, int, int)
    finished = Signal(object)
    failed = Signal(str)

    def __init__(self, files: list[Path], results_root: Path, detail: str, analysis: AnalysisSettings) -> None:
        super().__init__()
        self.files, self.results_root, self.detail, self.analysis = files, results_root, detail, analysis
        self._stop = False

    def stop(self) -> None:
        self._stop = True

    def run(self) -> None:
        try:
            table = run_focus_images(
                self.files, self.results_root, detail=self.detail,
                on_file_done=lambda rows, name, i, n: self.file_done.emit(rows, name, i, n),
                should_stop=lambda: self._stop, analysis=self.analysis,
                # The window decides which Nikon-focused files to include (only ticked ones).
                skip_already_focused=False,
            )
            self.finished.emit(table)
        except Exception as exc:  # surfaced to the user, never a silent freeze
            LOGGER.exception("Focus run failed")
            self.failed.emit(str(exc))


def _open_path(path: Path) -> None:
    if sys.platform.startswith("win"):
        os.startfile(str(path))  # type: ignore[attr-defined]
    elif sys.platform == "darwin":
        subprocess.Popen(["open", str(path)])
    else:
        subprocess.Popen(["xdg-open", str(path)])


class SimpleWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle(WINDOW_TITLE)
        self.resize(1500, 950)
        settings = load_settings()
        self.dataset_root = settings.get("dataset_root", "")
        self.results_root = settings.get("results_root", "") or self.dataset_root
        self.summary = pd.DataFrame()
        self._thread: QThread | None = None
        self._worker: FocusWorker | None = None
        self._advanced = None
        self._current_rows: list[dict] = []
        try:
            self.analysis = AnalysisSettings.from_dict(json.loads(settings.get("analysis") or "{}"))
        except (ValueError, TypeError):
            self.analysis = AnalysisSettings()
        self._build_ui()
        self.detail_combo.setCurrentIndex(max(0, list(DETAIL_LEVELS).index(settings.get("detail", "standard"))
                                              if settings.get("detail") in DETAIL_LEVELS else 0))
        self._reload_summary()
        self._refresh_files()

    # ------------------------------------------------------------------ layout

    def _build_ui(self) -> None:
        central = QWidget()
        root = QVBoxLayout(central)
        root.setContentsMargins(12, 10, 12, 10)
        root.setSpacing(8)

        header = QHBoxLayout()
        title = QLabel(f"<span style='font-size:18px; font-weight:600'>{PROJECT_NAME}</span>"
                       f"&nbsp;&nbsp;<span style='color:#57606a'>Sharp, all-in-focus images from your "
                       f"z-stacks</span>")
        header.addWidget(title, stretch=1)
        self.advanced_button = QPushButton("Advanced…")
        self.advanced_button.setToolTip("Open the detailed fusion-QC window (diagnostics, parameters).")
        self.advanced_button.clicked.connect(self._open_advanced)
        header.addWidget(self.advanced_button)
        root.addLayout(header)

        folders = QHBoxLayout()
        folders.addWidget(QLabel("<b>Images folder:</b>"))
        self.dataset_label = QLabel()
        self.dataset_label.setStyleSheet("color:#0969da;")
        folders.addWidget(self.dataset_label, stretch=1)
        b = QPushButton("Change…")
        b.clicked.connect(self._change_dataset)
        folders.addWidget(b)
        folders.addSpacing(20)
        folders.addWidget(QLabel("<b>Results saved in:</b>"))
        self.results_label = QLabel()
        self.results_label.setStyleSheet("color:#57606a;")
        folders.addWidget(self.results_label, stretch=1)
        b = QPushButton("Change…")
        b.clicked.connect(self._change_results)
        folders.addWidget(b)
        self.open_folder_button = QPushButton("📂 Open results folder")
        self.open_folder_button.clicked.connect(self._open_results_folder)
        folders.addWidget(self.open_folder_button)
        root.addLayout(folders)

        split = QSplitter(Qt.Orientation.Horizontal)
        split.addWidget(self._build_left())
        split.addWidget(self._build_viewer())
        split.setStretchFactor(1, 1)
        split.setSizes([400, 1100])
        root.addWidget(split, stretch=1)
        self.setCentralWidget(central)
        self._update_folder_labels()

    def _build_left(self) -> QWidget:
        pane = QWidget()
        v = QVBoxLayout(pane)
        v.setContentsMargins(0, 0, 6, 0)
        v.addWidget(QLabel("<b>1.</b> Tick the files to process (or process all)"))
        self.file_list = QListWidget()
        self.file_list.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.file_list.currentItemChanged.connect(lambda *_: self._show_current_file())
        v.addWidget(self.file_list, stretch=1)
        row = QHBoxLayout()
        for text, fn in (("Select all", lambda: self._set_all_checks(True)),
                         ("Select none", lambda: self._set_all_checks(False)),
                         ("Refresh", self._refresh_files)):
            b = QPushButton(text)
            b.clicked.connect(fn)
            row.addWidget(b)
        v.addLayout(row)

        v.addSpacing(6)
        v.addWidget(QLabel("<b>2.</b> Choose options and start"))
        detail_row = QHBoxLayout()
        detail_row.addWidget(QLabel("Detail:"))
        self.detail_combo = QComboBox()
        for key, text in DETAIL_LEVELS.items():
            self.detail_combo.addItem(text, key)
        self.detail_combo.setToolTip(
            "Standard: best for most images.\n"
            "Maximum detail: follows very fine structures more closely; can show a little more noise."
        )
        detail_row.addWidget(self.detail_combo, stretch=1)
        v.addLayout(detail_row)

        v.addSpacing(4)
        self.measure_check = QCheckBox("Also measure orientation (\u03b5) and myotube thickness")
        self.measure_check.setChecked(self.analysis.enabled)
        self.measure_check.setToolTip(
            "After focusing: split chips, run Directionality on the myosin channel, fit \u03b5, and measure "
            "myotube thickness. Results: epsilon_summary.csv and myotube_thickness_*.csv."
        )
        self.measure_check.toggled.connect(self._analysis_changed)
        v.addWidget(self.measure_check)
        chips_row = QHBoxLayout()
        chips_row.addWidget(QLabel("Chips per image:"))
        self.chips_combo = QComboBox()
        for text, value in CHIP_CHOICES:
            self.chips_combo.addItem(text, value)
        self.chips_combo.setCurrentIndex(max(0, self.chips_combo.findData(self.analysis.expected_chips)))
        self.chips_combo.setToolTip("If you know how many chips each image shows, choose it: the split is "
                                    "more reliable. 'Automatic' finds separate tissue regions.")
        self.chips_combo.currentIndexChanged.connect(lambda *_: self._analysis_changed())
        chips_row.addWidget(self.chips_combo, stretch=1)
        self.analysis_settings_button = QPushButton("Settings\u2026")
        self.analysis_settings_button.clicked.connect(self._open_analysis_settings)
        chips_row.addWidget(self.analysis_settings_button)
        v.addLayout(chips_row)
        self._analysis_changed(save=False)

        self.run_button = QPushButton("Make focused images")
        self.run_button.setMinimumHeight(44)
        f = QFont()
        f.setPointSize(11)
        f.setBold(True)
        self.run_button.setFont(f)
        self.run_button.setStyleSheet(
            "QPushButton{background:#1f883d;color:white;border-radius:6px;}"
            "QPushButton:disabled{background:#94d3a2;}"
        )
        self.run_button.clicked.connect(self._start)
        v.addWidget(self.run_button)
        self.stop_button = QPushButton("Stop after current file")
        self.stop_button.setVisible(False)
        self.stop_button.clicked.connect(self._stop)
        v.addWidget(self.stop_button)
        self.progress = QProgressBar()
        self.progress.setVisible(False)
        v.addWidget(self.progress)
        self.status_label = QLabel("")
        self.status_label.setWordWrap(True)
        self.status_label.setStyleSheet("color:#57606a;")
        v.addWidget(self.status_label)
        return pane

    def _build_viewer(self) -> QWidget:
        pane = QWidget()
        v = QVBoxLayout(pane)
        v.setContentsMargins(6, 0, 0, 0)

        top = QHBoxLayout()
        self.image_title = QLabel("<span style='color:#57606a'>Select a file on the left</span>")
        self.image_title.setStyleSheet("font-size:14px; font-weight:600;")
        top.addWidget(self.image_title, stretch=1)
        self.field_label = QLabel("Position:")
        self.field_label.setVisible(False)
        top.addWidget(self.field_label)
        self.field_combo = QComboBox()
        self.field_combo.setVisible(False)
        self.field_combo.setToolTip("This file contains several positions (different spots on the chip "
                                    "imaged in the same run). Pick one to view it.")
        self.field_combo.currentIndexChanged.connect(lambda *_: self._show_row())
        top.addWidget(self.field_combo)
        self.quality_badge = QLabel("")
        self.quality_badge.setStyleSheet("font-size:14px; font-weight:600;")
        top.addWidget(self.quality_badge)
        v.addLayout(top)

        self.note_label = QLabel("")
        self.note_label.setWordWrap(True)
        v.addWidget(self.note_label)

        bar = QHBoxLayout()
        bar.addWidget(QLabel("Show:"))
        self.channel_bar = QHBoxLayout()
        self.channel_group = QButtonGroup(self)
        self.channel_group.setExclusive(True)
        self.channel_group.buttonClicked.connect(lambda *_: self._show_image())
        bar.addLayout(self.channel_bar)
        bar.addSpacing(16)
        self.before_button = QPushButton("◐ Compare: best single plane")
        self.before_button.setCheckable(True)
        self.before_button.setToolTip(
            "Toggle to see the sharpest single plane from the stack (what you would get "
            "without combining). The view keeps its zoom so you can compare the same spot."
        )
        self.before_button.toggled.connect(lambda *_: self._show_image())
        bar.addWidget(self.before_button)
        bar.addStretch(1)
        fit = QPushButton("Fit")
        fit.clicked.connect(lambda: self.viewer.reset_view())
        bar.addWidget(fit)
        full = QPushButton("⤢ Full screen")
        full.clicked.connect(self._full_screen)
        bar.addWidget(full)
        v.addLayout(bar)

        self.viewer = ImageView()
        self.viewer.setMinimumSize(500, 400)
        self.viewer.setStyleSheet("background:#111;")
        self.viewer.clear_image("No image yet")
        v.addWidget(self.viewer, stretch=1)
        self.viewer_caption = QLabel("")
        self.viewer_caption.setStyleSheet("color:#57606a;")
        v.addWidget(self.viewer_caption)

        line = QFrame()
        line.setFrameShape(QFrame.Shape.HLine)
        v.addWidget(line)
        fb = QHBoxLayout()
        fb.addWidget(QLabel("Is this image good?"))
        self.good_button = QPushButton("👍 Good")
        self.bad_button = QPushButton("👎 Not good")
        for b, rating in ((self.good_button, "good"), (self.bad_button, "not good")):
            b.clicked.connect(lambda _=False, r=rating: self._save_feedback(r))
            fb.addWidget(b)
        self.feedback_note = QLineEdit()
        self.feedback_note.setPlaceholderText("Optional note (e.g. 'left side blurry')")
        fb.addWidget(self.feedback_note, stretch=1)
        v.addLayout(fb)
        return pane

    # ------------------------------------------------------------------ folders & files

    def _update_folder_labels(self) -> None:
        self.dataset_label.setText(self.dataset_root or "(not set — click Change…)")
        self.results_label.setText(
            str(output_dir_for(Path(self.results_root))) if self.results_root else "(set an images folder first)"
        )

    def _change_dataset(self) -> None:
        value = QFileDialog.getExistingDirectory(self, "Select the folder with your ND2 or TIFF files", self.dataset_root)
        if not value:
            return
        follow = not self.results_root or self.results_root == self.dataset_root
        self.dataset_root = value
        if follow:
            self.results_root = value
        save_settings({"dataset_root": self.dataset_root, "results_root": self.results_root})
        self._update_folder_labels()
        self._reload_summary()
        self._refresh_files()

    def _change_results(self) -> None:
        value = QFileDialog.getExistingDirectory(self, "Select where results are saved", self.results_root)
        if value:
            self.results_root = value
            save_settings({"results_root": value})
            self._update_folder_labels()
            self._reload_summary()
            self._refresh_files()

    def _open_results_folder(self) -> None:
        if not self.results_root:
            return
        path = output_dir_for(Path(self.results_root))
        path.mkdir(parents=True, exist_ok=True)
        _open_path(path)

    def _reload_summary(self) -> None:
        try:
            self.summary = load_summary(Path(self.results_root)) if self.results_root else pd.DataFrame()
        except Exception as exc:
            LOGGER.warning("Could not read summary: %s", exc)
            self.summary = pd.DataFrame()

    def _rows_for(self, path: str) -> list[dict]:
        """Result rows for a dataset file (full-path match, else same file name)."""

        if self.summary.empty:
            return []
        key = os.path.normcase(str(Path(path).resolve()))
        paths = self.summary["file_path"].map(lambda p: os.path.normcase(str(Path(p).resolve())) if p else "")
        hits = self.summary[paths == key]
        if hits.empty:
            hits = self.summary[self.summary["File"] == Path(path).name]
        return hits.to_dict("records")

    def _refresh_files(self) -> None:
        checked = {p for p in self._checked_files()}
        current = self.file_list.currentItem().data(Qt.ItemDataRole.UserRole) if self.file_list.currentItem() else None
        self.file_list.clear()
        if not self.dataset_root or not Path(self.dataset_root).is_dir():
            self.status_label.setText("Choose the folder that contains your ND2 or TIFF files (Change… at the top).")
            return
        root = Path(self.dataset_root)
        found = {f.resolve() for pat in IMAGE_PATTERNS for f in root.glob(pat) if f.is_file()}
        files = sorted(found, key=lambda p: p.name.lower())
        todo = 0
        for f in files:
            item = QListWidgetItem()
            item.setData(Qt.ItemDataRole.UserRole, str(f))
            if is_already_focused(f):
                rows = self._rows_for(str(f))
                item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
                item.setCheckState(Qt.CheckState.Checked if str(f) in checked else Qt.CheckState.Unchecked)
                if rows:
                    self._decorate(item, f.name, rows)
                else:
                    item.setText(f"{f.name}   (already focused by Nikon)")
                    item.setToolTip("Already an all-in-focus image made by Nikon NIS: it is not refocused.\n"
                                    "Tick it only if you want it measured (chips, \u03b5, thickness).")
                item.setForeground(QColor("#8c959f"))
            else:
                todo += 1
                rows = self._rows_for(str(f))
                item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
                item.setCheckState(Qt.CheckState.Checked if str(f) in checked else Qt.CheckState.Unchecked)
                self._decorate(item, f.name, rows)
            self.file_list.addItem(item)
            if current and str(f) == current:
                self.file_list.setCurrentItem(item)
        done = sum(1 for i in range(self.file_list.count()) if self._rows_for(self.file_list.item(i).data(Qt.ItemDataRole.UserRole)))
        self.status_label.setText(f"{todo} files to process, {done} already done, "
                                  f"{len(files) - todo} already focused by Nikon.")

    def _decorate(self, item: QListWidgetItem, name: str, rows: list[dict]) -> None:
        if not rows:
            item.setText(name)
            item.setToolTip("Not processed yet")
            return
        order = {"Could not read": 3, "Check": 2, "Good": 1, "Single plane": 0}
        worst = max(rows, key=lambda r: order.get(r.get("Quality", ""), 0))
        color, text = QUALITY_STYLE.get(worst.get("Quality", ""), ("#57606a", worst.get("Quality", "")))
        item.setText(f"{text.split()[0]}  {name}")
        item.setForeground(QColor(color))
        item.setToolTip(f"{worst.get('Quality')}: {worst.get('Note')}")

    def _set_all_checks(self, on: bool) -> None:
        for i in range(self.file_list.count()):
            item = self.file_list.item(i)
            if item.flags() & Qt.ItemFlag.ItemIsUserCheckable:
                item.setCheckState(Qt.CheckState.Checked if on else Qt.CheckState.Unchecked)

    def _checked_files(self) -> list[str]:
        out = []
        for i in range(self.file_list.count()):
            item = self.file_list.item(i)
            if item.flags() & Qt.ItemFlag.ItemIsUserCheckable and item.checkState() == Qt.CheckState.Checked:
                out.append(item.data(Qt.ItemDataRole.UserRole))
        return out

    def _processable_files(self) -> list[str]:
        """'Process all' = every file except Nikon's already-focused ones (tick those explicitly)."""

        out = []
        for i in range(self.file_list.count()):
            path = self.file_list.item(i).data(Qt.ItemDataRole.UserRole)
            if not is_already_focused(Path(path)):
                out.append(path)
        return out

    # ------------------------------------------------------------------ running

    def _start(self) -> None:
        if self._thread is not None:
            return
        files = self._checked_files()
        if not files:
            all_files = self._processable_files()
            if not all_files:
                self._message("There are no ND2 or TIFF files to process in this folder.")
                return
            answer = QMessageBox.question(self, WINDOW_TITLE,
                                          f"No files are ticked. Process all {len(all_files)} files?")
            if answer != QMessageBox.StandardButton.Yes:
                return
            files = all_files
        detail = self.detail_combo.currentData()
        save_settings({"detail": detail})
        self.run_button.setEnabled(False)
        self.stop_button.setVisible(True)
        self.stop_button.setEnabled(True)
        self.progress.setVisible(True)
        self.progress.setRange(0, len(files))
        self.progress.setValue(0)
        self.status_label.setText(f"Working on {len(files)} file(s)… results appear as each one finishes.")
        self._run_started = time.monotonic()

        self._thread = QThread()
        self._worker = FocusWorker([Path(f) for f in files], Path(self.results_root), detail, self.analysis)
        self._worker.moveToThread(self._thread)
        self._thread.started.connect(self._worker.run)
        self._worker.file_done.connect(self._on_file_done)
        self._worker.finished.connect(self._on_finished)
        self._worker.failed.connect(self._on_failed)
        self._worker.finished.connect(self._thread.quit)
        self._worker.failed.connect(self._thread.quit)
        self._thread.finished.connect(self._cleanup_thread)
        self._thread.start()

    def _stop(self) -> None:
        if self._worker is not None:
            self._worker.stop()
            self.stop_button.setEnabled(False)
            self.status_label.setText("Stopping after the current file…")

    def _on_file_done(self, rows: list, name: str, i: int, total: int) -> None:
        self.progress.setValue(i)
        self.status_label.setText(f"Finished {i} of {total}: {name}")
        new = pd.DataFrame(rows).astype(str)
        if not self.summary.empty:
            self.summary = self.summary[~self.summary["file_path"].isin(new["file_path"])]
            self.summary = pd.concat([self.summary, new], ignore_index=True)
        else:
            self.summary = new
        for idx in range(self.file_list.count()):
            item = self.file_list.item(idx)
            if Path(item.data(Qt.ItemDataRole.UserRole)).name == rows[0]["File"]:
                self._decorate(item, Path(rows[0]["file_path"]).name, self._rows_for(rows[0]["file_path"]))
                current = self.file_list.currentItem()
                if current is None or current is item or i == 1:
                    self.file_list.setCurrentItem(item)
                    self._show_current_file()
                break

    def _on_finished(self, table) -> None:
        elapsed = time.monotonic() - getattr(self, "_run_started", time.monotonic())
        self._reload_summary()
        self.status_label.setText(f"Done in {elapsed:.0f} s. Images are in the results folder "
                                  "(📂 Open results folder).")
        self._end_run()

    def _on_failed(self, message: str) -> None:
        self._end_run()
        self._message(f"Something went wrong:\n{message}")

    def _end_run(self) -> None:
        self.run_button.setEnabled(True)
        self.stop_button.setVisible(False)
        self.progress.setVisible(False)
        self._refresh_files()

    def _cleanup_thread(self) -> None:
        if self._thread is not None:
            self._thread.deleteLater()
        self._thread = None
        self._worker = None

    # ------------------------------------------------------------------ viewing

    def _show_current_file(self) -> None:
        item = self.file_list.currentItem()
        self._current_rows = []
        self.field_combo.blockSignals(True)
        self.field_combo.clear()
        self.field_combo.blockSignals(False)
        if item is None:
            return
        path = item.data(Qt.ItemDataRole.UserRole)
        name = Path(path).name
        rows = self._rows_for(path)
        if is_already_focused(Path(path)) and not rows:
            self._show_message_state(name, "This file is already an all-in-focus image made by Nikon NIS, "
                                           "so it is not refocused. Tick it if you want it measured "
                                           "(chips, \u03b5, thickness).")
            return
        if not rows:
            self._show_message_state(name, "Not processed yet. Tick it and press “Make focused images”.")
            return
        self._current_rows = rows
        if len(rows) > 1:
            self.field_combo.blockSignals(True)
            for r in rows:
                # Show "Position 2 of 3" without repeating the "Position" caption.
                self.field_combo.addItem(str(r.get("Field", "-")).replace("Position ", "", 1))
            self.field_combo.blockSignals(False)
        self.field_combo.setVisible(len(rows) > 1)
        multi_pos = len(rows) > 1 and all(str(r.get("Field", "")).startswith("Position") for r in rows)
        self.field_label.setText("Position:" if multi_pos else "Part:")
        self.field_label.setVisible(len(rows) > 1)
        self._show_row()

    def _show_message_state(self, title: str, message: str) -> None:
        self.image_title.setText(title)
        self.field_combo.setVisible(False)
        self.field_label.setVisible(False)
        self.before_button.setEnabled(False)
        self.quality_badge.setText("")
        self.note_label.setText(message)
        self._set_channels([])
        self.viewer.clear_image("")
        self.viewer_caption.setText("")

    def _row(self) -> dict | None:
        if not self._current_rows:
            return None
        idx = max(0, self.field_combo.currentIndex()) if len(self._current_rows) > 1 else 0
        return self._current_rows[min(idx, len(self._current_rows) - 1)]

    def _show_row(self) -> None:
        row = self._row()
        if row is None:
            return
        quality = row.get("Quality", "")
        color, text = QUALITY_STYLE.get(quality, ("#57606a", quality))
        self.image_title.setText(str(row.get("File")))
        self.quality_badge.setText(f"<span style='color:{color}'>{text}</span>")
        try:
            planes = int(float(row.get("Planes") or 0))
        except ValueError:
            planes = 0
        plane_text = f"{planes} plane" + ("" if planes == 1 else "s")
        analysis = str(row.get("Analysis") or "").strip()
        analysis_html = (f"<br><b>Measurements:</b> {analysis.replace(' | ', ' &nbsp;|&nbsp; ')}"
                         if analysis else "")
        self.note_label.setText(f"<b>{row.get('Result')}</b> · {plane_text} · "
                                f"{row.get('Channels')}<br>{row.get('Note')}{analysis_html}")
        # Nothing to compare against when only one plane was recorded.
        self.before_button.setEnabled(planes > 1)
        if planes <= 1 and self.before_button.isChecked():
            self.before_button.setChecked(False)
        channels = list(_json(row.get("channel_pngs")).keys())
        self._set_channels(([COMPOSITE] if row.get("composite_png") else []) + channels
                           + ([CHIPS_VIEW] if row.get("chips_overlay_png") else []))
        self._show_image(reset=True)

    def _set_channels(self, names: list[str]) -> None:
        previous = self.channel_group.checkedButton().text() if self.channel_group.checkedButton() else None
        for b in list(self.channel_group.buttons()):
            self.channel_group.removeButton(b)
            b.deleteLater()
        for name in names:
            b = QPushButton(name)
            b.setCheckable(True)
            self.channel_group.addButton(b)
            self.channel_bar.addWidget(b)
        buttons = self.channel_group.buttons()
        if buttons:
            match = [b for b in buttons if b.text() == previous]
            (match[0] if match else buttons[0]).setChecked(True)

    def _image_path(self) -> tuple[Path | None, str]:
        row = self._row()
        button = self.channel_group.checkedButton()
        if row is None or button is None:
            return None, ""
        name = button.text()
        before = self.before_button.isChecked()
        if name == CHIPS_VIEW:
            overlay = row.get("chips_overlay_png")
            return (Path(overlay) if overlay else None), "Chips found in this image (numbered as in the tables)"
        if name == COMPOSITE:
            path = row.get("best_plane_composite_png") if before else row.get("composite_png")
        else:
            path = _json(row.get("best_plane_pngs" if before else "channel_pngs")).get(name)
        what = "Best single plane (before)" if before else "Focused image"
        return (Path(path) if path else None), f"{what} · {name}"

    def _show_image(self, reset: bool = False) -> None:
        path, caption = self._image_path()
        if path is None or not path.exists():
            self.viewer.clear_image("Image file not found — try processing this file again.")
            self.viewer_caption.setText("")
            return
        self.viewer.load_image(path, keep_view=not reset)
        self.viewer_caption.setText(f"{caption}   ·   scroll to zoom, drag to move   ·   {path.name}")

    def _full_screen(self) -> None:
        path, caption = self._image_path()
        if path is None or not path.exists():
            return
        dlg = QDialog(self)
        dlg.setWindowTitle(caption)
        layout = QVBoxLayout(dlg)
        big = ImageView()
        layout.addWidget(big)
        big.load_image(path)
        dlg.showMaximized()

    # ------------------------------------------------------------------ feedback

    def _save_feedback(self, rating: str) -> None:
        row = self._row()
        if row is None:
            self._message("Select a processed image first.")
            return
        path = output_dir_for(Path(self.results_root)) / "feedback.csv"
        new = not path.exists()
        try:
            with path.open("a", newline="", encoding="utf-8") as fh:
                w = csv.writer(fh)
                if new:
                    w.writerow(["time", "file", "field", "rating", "note", "quality_shown", "software_version"])
                w.writerow([datetime.now().isoformat(timespec="seconds"), row.get("File"), row.get("Field"),
                            rating, self.feedback_note.text().strip(), row.get("Quality"), __version__])
            self.feedback_note.clear()
            self.status_label.setText(f"Thanks — saved “{rating}” for {row.get('File')}.")
        except OSError as exc:
            self._message(f"Could not save feedback:\n{exc}")

    # ------------------------------------------------------------------ misc

    def _analysis_changed(self, *_args, save: bool = True) -> None:
        self.analysis.enabled = self.measure_check.isChecked()
        self.analysis.expected_chips = self.chips_combo.currentData()
        self.chips_combo.setEnabled(self.analysis.enabled and self.analysis.split_chips)
        self.analysis_settings_button.setEnabled(self.analysis.enabled)
        if save:
            save_settings({"analysis": json.dumps(self.analysis.as_dict())})

    def _open_analysis_settings(self) -> None:
        from chip_focus_qc.gui.analysis_dialog import AnalysisDialog

        row = self._row()
        channels = [c.strip() for c in str(row.get("Channels", "")).split(",") if c.strip()] if row else []
        dlg = AnalysisDialog(self.analysis, channels, self)
        if dlg.exec():
            self.analysis = dlg.result_settings(self.analysis)
            self._analysis_changed()

    def _open_advanced(self) -> None:
        from chip_focus_qc.gui.main_window import MainWindow

        if self._advanced is None:
            self._advanced = MainWindow()
        self._advanced.show()
        self._advanced.raise_()

    def _message(self, text: str) -> None:
        QMessageBox.information(self, WINDOW_TITLE, text)

    def closeEvent(self, event) -> None:  # type: ignore[no-untyped-def]
        if self._thread is not None:
            answer = QMessageBox.question(self, WINDOW_TITLE,
                                          "Images are still being processed. Stop after the current file and close?")
            if answer != QMessageBox.StandardButton.Yes:
                event.ignore()
                return
            self._stop()
            self._thread.quit()
            self._thread.wait(120000)
        event.accept()


def _json(value) -> dict:
    try:
        data = json.loads(value) if value else {}
        return data if isinstance(data, dict) else {}
    except (TypeError, ValueError):
        return {}


def launch() -> int:
    from chip_focus_qc.gui.qt_compat import QApplication

    app = QApplication.instance() or QApplication([])
    window = SimpleWindow()
    window.show()
    return app.exec()
