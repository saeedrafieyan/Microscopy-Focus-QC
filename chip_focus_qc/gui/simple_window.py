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
    EXCEL_NAME,
    FLUORESCENCE_METHODS,
    image_base,
    load_areas,
    load_rotations,
    load_summary,
    output_dir_for,
    remeasure,
    run_focus_images,
    save_area,
    save_rotation,
)
from chip_focus_qc.gui.app_settings import load_settings, save_settings
from chip_focus_qc.gui.qt_compat import (
    QAbstractItemView,
    QButtonGroup,
    QCheckBox,
    QColor,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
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
    QScrollArea,
    QSizePolicy,
    QSplitter,
    Qt,
    QThread,
    QVBoxLayout,
    QWidget,
    Signal,
)
from chip_focus_qc.gui.widgets import FlowLayout, ImageView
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
DIRECTIONALITY_VIEW = "Directionality"
THICKNESS_VIEW = "Thickness"
GENERAL_VIEW = "Nuclei & area"
#: views whose PNG is not at full image resolution (areas cannot be drawn / shown on them)
REDUCED_VIEWS = (CHIPS_VIEW, DIRECTIONALITY_VIEW)
IMAGE_PATTERNS = ("*.nd2", "*.tif", "*.tiff", "*.png", "*.jpg", "*.jpeg")
#: views drawn from the focused images (shown turned by the image's rotation); the measurement
#: views are made from the turned image already
SOURCE_VIEWS_EXCLUDED = (CHIPS_VIEW, DIRECTIONALITY_VIEW, THICKNESS_VIEW, GENERAL_VIEW)
PROGRESS_STEPS = 1000
CHIP_CHOICES = [("Automatic", None), ("1 (no splitting)", 1), ("2", 2), ("3", 3), ("4", 4), ("5", 5), ("6", 6)]


class FocusWorker(QObject):
    file_done = Signal(object, str, int, int)
    progress = Signal(float, str)
    finished = Signal(object)
    failed = Signal(str)

    def __init__(self, files: list[Path], results_root: Path, detail: str, analysis: AnalysisSettings,
                 fluorescence: str = "max", plain_pictures: bool = False) -> None:
        super().__init__()
        self.files, self.results_root, self.detail, self.analysis = files, results_root, detail, analysis
        self.fluorescence, self.plain_pictures = fluorescence, plain_pictures
        self._stop = False

    def stop(self) -> None:
        self._stop = True

    def _progress(self, fraction: float, text: str) -> None:
        # Throttled: per-plane updates arrive faster than anyone can read them.
        now = time.monotonic()
        if fraction < 1.0 and now - getattr(self, "_last_emit", 0.0) < 0.15:
            return
        self._last_emit = now
        self.progress.emit(float(fraction), text)

    def run(self) -> None:
        try:
            table = run_focus_images(
                self.files, self.results_root, detail=self.detail,
                on_file_done=lambda rows, name, i, n: self.file_done.emit(rows, name, i, n),
                should_stop=lambda: self._stop, analysis=self.analysis,
                # The window decides which Nikon-focused files to include (only ticked ones).
                skip_already_focused=False, fluorescence=self.fluorescence,
                on_progress=self._progress, plain_pictures=self.plain_pictures,
            )
            self.finished.emit(table)
        except Exception as exc:  # surfaced to the user, never a silent freeze
            LOGGER.exception("Focus run failed")
            self.failed.emit(str(exc))


class RemeasureWorker(QObject):
    """Measurements only (no refocusing), e.g. after drawing an area of interest."""

    finished = Signal(object)
    failed = Signal(str)

    def __init__(self, results_root: Path, rows: list[dict], analysis: AnalysisSettings,
                 plain_pictures: bool = False) -> None:
        super().__init__()
        self.results_root, self.rows, self.analysis = results_root, rows, analysis
        self.plain_pictures = plain_pictures

    def run(self) -> None:
        try:
            self.finished.emit(remeasure(self.results_root, self.rows, self.analysis, self.plain_pictures))
        except Exception as exc:
            LOGGER.exception("Re-measuring failed")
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
        self._fit_to_screen()
        settings = load_settings()
        self.dataset_root = settings.get("dataset_root", "")
        self.results_root = settings.get("results_root", "") or self.dataset_root
        self.summary = pd.DataFrame()
        self._thread: QThread | None = None
        self._worker: FocusWorker | None = None
        self._advanced = None
        self._results_window = None
        self._session_files: set[str] = set()
        self._current_rows: list[dict] = []
        try:
            # New users: measuring is on (it only takes seconds per image).
            self.analysis = AnalysisSettings.from_dict(json.loads(settings.get("analysis") or '{"enabled": true}'))
        except (ValueError, TypeError):
            self.analysis = AnalysisSettings()
        self._build_ui()
        self.detail_combo.setCurrentIndex(max(0, list(DETAIL_LEVELS).index(settings.get("detail", "maximum"))
                                              if settings.get("detail") in DETAIL_LEVELS else 0))
        fl = settings.get("fluorescence", "max")
        self.fluor_combo.setCurrentIndex(max(0, self.fluor_combo.findData(fl if fl in FLUORESCENCE_METHODS else "max")))
        self._reload_summary()
        self._refresh_files()

    # ------------------------------------------------------------------ layout

    def _fit_to_screen(self) -> None:
        """Open at 1500 x 950, or smaller on small (laptop) screens."""

        from chip_focus_qc.gui.qt_compat import QApplication

        screen = QApplication.primaryScreen() if QApplication.instance() else None
        if screen is None:
            self.resize(1500, 950)
            return
        avail = screen.availableGeometry()
        w, h = min(1500, int(avail.width() * 0.95)), min(950, int(avail.height() * 0.92))
        self.resize(w, h)
        if w < 1500 or h < 950:
            self.move(avail.x() + (avail.width() - w) // 2, avail.y() + max(0, (avail.height() - h) // 3))

    @staticmethod
    def _shrinkable(label: QLabel) -> QLabel:
        """A label that may be cut off instead of forcing the window wider (long paths, titles)."""

        label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        label.setMinimumWidth(40)
        return label

    def _build_ui(self) -> None:
        central = QWidget()
        root = QVBoxLayout(central)
        root.setContentsMargins(12, 10, 12, 10)
        root.setSpacing(8)

        header = QHBoxLayout()
        title = QLabel(f"<span style='font-size:18px; font-weight:600'>{PROJECT_NAME}</span>"
                       f"&nbsp;&nbsp;<span style='color:#57606a'>Sharp, all-in-focus images from your "
                       f"z-stacks</span>")
        header.addWidget(self._shrinkable(title), stretch=1)
        self.results_button = QPushButton("\U0001F4CA Results of this session")
        self.results_button.setToolTip("Table and charts (\u03b5, thickness) of every image measured since the "
                                       "program was started; charts can be opened in separate windows.")
        self.results_button.clicked.connect(self._open_results_window)
        header.addWidget(self.results_button)
        self.advanced_button = QPushButton("Advanced…")
        self.advanced_button.setToolTip("Open the detailed fusion-QC window (diagnostics, parameters).")
        self.advanced_button.clicked.connect(self._open_advanced)
        header.addWidget(self.advanced_button)
        root.addLayout(header)

        # Two lines (images / results): long paths are cut off instead of widening the window.
        folders = QHBoxLayout()
        folders.addWidget(QLabel("<b>Images folder:</b>"))
        self.dataset_label = self._shrinkable(QLabel())
        self.dataset_label.setStyleSheet("color:#0969da;")
        folders.addWidget(self.dataset_label, stretch=1)
        b = QPushButton("Change…")
        b.clicked.connect(self._change_dataset)
        folders.addWidget(b)
        root.addLayout(folders)
        results = QHBoxLayout()
        results.addWidget(QLabel("<b>Results saved in:</b>"))
        self.results_label = self._shrinkable(QLabel())
        self.results_label.setStyleSheet("color:#57606a;")
        results.addWidget(self.results_label, stretch=1)
        b = QPushButton("Change…")
        b.clicked.connect(self._change_results)
        results.addWidget(b)
        self.open_folder_button = QPushButton("📂 Open results folder")
        self.open_folder_button.clicked.connect(self._open_results_folder)
        results.addWidget(self.open_folder_button)
        root.addLayout(results)

        split = QSplitter(Qt.Orientation.Horizontal)
        split.addWidget(self._build_left())
        split.addWidget(self._build_viewer())
        split.setStretchFactor(1, 1)
        split.setChildrenCollapsible(False)
        left = max(self._left_scroll.minimumWidth(), 400 if self.width() >= 1300 else 0)
        split.setSizes([left, max(400, self.width() - left - 30)])
        root.addWidget(split, stretch=1)
        self.setCentralWidget(central)
        self._update_folder_labels()

    def _build_left(self) -> QWidget:
        pane = QWidget()
        v = QVBoxLayout(pane)
        v.setContentsMargins(0, 0, 6, 0)
        scroll = QScrollArea()  # on small screens the options scroll instead of being squeezed
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setWidget(pane)
        self._left_scroll = scroll
        step1 = QLabel("<b>1.</b> Tick the files to process (or process all)")
        step1.setWordWrap(True)
        v.addWidget(step1)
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
        self.detail_combo = self._compact(QComboBox())
        for key, text in DETAIL_LEVELS.items():
            self.detail_combo.addItem(text, key)
        self.detail_combo.setToolTip(
            "Maximum detail (recommended): follows fine structures such as thin myotubes closely.\n"
            "Standard: a little faster, slightly smoother."
        )
        detail_row.addWidget(self.detail_combo, stretch=1)
        v.addLayout(detail_row)
        fluor_row = QHBoxLayout()
        fluor_row.addWidget(QLabel("Fluorescence:"))
        self.fluor_combo = self._compact(QComboBox())
        for key, text in FLUORESCENCE_METHODS.items():
            self.fluor_combo.addItem(text, key)
        self.fluor_combo.setToolTip(
            "How fluorescence z-stacks are combined (brightfield always uses the sharpest plane).\n"
            "Brightest plane per pixel = Fiji's Z Project > Max Intensity: no dark holes inside bright\n"
            "myotubes; best for confocal images.\n"
            "Sharpest plane per pixel: the all-in-focus method used for brightfield."
        )
        fluor_row.addWidget(self.fluor_combo, stretch=1)
        v.addLayout(fluor_row)
        self.plain_check = QCheckBox("Also save pictures without scale bar")
        self.plain_check.setToolTip(
            "Every picture (PNG) gets a scale bar. Tick to also save a copy of each picture without it,\n"
            "in the sub-folder \u201cWithout scale bar\u201d next to the pictures (e.g. for figures).\n"
            "The TIFF files never have a scale bar.")
        self.plain_check.setChecked(str(load_settings().get("plain_pictures")) == "True")
        self.plain_check.toggled.connect(lambda on: save_settings({"plain_pictures": bool(on)}))
        v.addWidget(self.plain_check)

        v.addSpacing(4)
        self.measure_check = QCheckBox("Also measure (nuclei, area, \u03b5, thickness)")
        self.measure_check.setChecked(self.analysis.enabled)
        self.measure_check.setToolTip(
            "After focusing: count nuclei and measure the stained (myosin) area and fusion index;\n"
            "run Directionality on the myosin channel, fit \u03b5, and measure myotube thickness.\n"
            "Channels are recognised from the file (nuclear stain, fluorescence, brightfield). "
            "Results: Measurements.xlsx in the results folder."
        )
        self.measure_check.toggled.connect(self._analysis_changed)
        v.addWidget(self.measure_check)
        self.split_check = QCheckBox("The images show chips (split them)")
        self.split_check.setChecked(self.analysis.split_chips)
        self.split_check.setToolTip(
            "Tick when each image shows one or more chips: every chip is saved as its own file and\n"
            "measured separately, and \u03b5 is measured in the central channel of each chip.\n"
            "Leave unticked for other samples: the whole image is measured.")
        self.split_check.toggled.connect(lambda *_: self._analysis_changed())
        v.addWidget(self.split_check)
        chips_row = QHBoxLayout()
        chips_row.addSpacing(18)
        chips_row.addWidget(QLabel("Chips per image:"))
        self.chips_combo = self._compact(QComboBox())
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
        v.addStretch(1)
        # Never narrower than its content (otherwise buttons are cut off on the right).
        bar = scroll.verticalScrollBar().sizeHint().width()
        scroll.setMinimumWidth(pane.minimumSizeHint().width() + bar + 4)
        return scroll

    @staticmethod
    def _compact(combo: QComboBox) -> QComboBox:
        """A combo box whose width does not follow its longest entry."""

        combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        combo.setMinimumContentsLength(6)
        return combo

    def _build_viewer(self) -> QWidget:
        pane = QWidget()
        v = QVBoxLayout(pane)
        v.setContentsMargins(6, 0, 0, 0)

        top = QHBoxLayout()
        self.image_title = QLabel("<span style='color:#57606a'>Select a file on the left</span>")
        self.image_title.setStyleSheet("font-size:14px; font-weight:600;")
        top.addWidget(self._shrinkable(self.image_title), stretch=1)
        self.field_label = QLabel("Position:")
        self.field_label.setVisible(False)
        top.addWidget(self.field_label)
        self.field_combo = self._compact(QComboBox())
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

        # Wraps onto a second line when the window is narrow.
        bar_widget = QWidget()
        bar = FlowLayout(bar_widget)
        bar.addWidget(QLabel("Show:"))
        self.channel_bar = bar
        self._bar_fixed = 1  # widgets before the view buttons
        self.channel_group = QButtonGroup(self)
        self.channel_group.setExclusive(True)
        self.channel_group.buttonClicked.connect(lambda *_: self._show_image())
        self.before_button = QPushButton("◐ Compare: best single plane")
        self.before_button.setCheckable(True)
        self.before_button.setToolTip(
            "Toggle to see the sharpest single plane from the stack (what you would get "
            "without combining). The view keeps its zoom so you can compare the same spot."
        )
        self.before_button.toggled.connect(lambda *_: self._show_image())
        bar.addWidget(self.before_button)
        fit = QPushButton("Fit")
        fit.clicked.connect(lambda: self.viewer.reset_view())
        bar.addWidget(fit)
        full = QPushButton("⤢ Full screen")
        full.clicked.connect(self._full_screen)
        bar.addWidget(full)
        v.addWidget(bar_widget)

        self.viewer = ImageView()
        self.viewer.setMinimumSize(300, 160)
        self.viewer.setStyleSheet("background:#111;")
        self.viewer.clear_image("No image yet")
        self.viewer.on_rect_drawn = self._area_drawn
        v.addWidget(self.viewer, stretch=1)
        self.viewer_caption = QLabel("")
        self.viewer_caption.setStyleSheet("color:#57606a;")
        v.addWidget(self._shrinkable(self.viewer_caption))

        area_widget = QWidget()
        area = FlowLayout(area_widget)
        self.area_label = QLabel("<b>\u03b5 area:</b>")
        area.addWidget(self.area_label)
        self.draw_button = QPushButton("\u25ad Draw area")
        self.draw_button.setCheckable(True)
        self.draw_button.setToolTip(
            "Drag a rectangle on the image to choose where orientation (\u03b5) is measured, e.g. the channel "
            "between the wells.\nDraw one rectangle per chip. Then press \u201cMeasure again\u201d.\n"
            "Without a drawn area the central channel of each chip is found automatically.")
        self.draw_button.toggled.connect(self._toggle_draw)
        area.addWidget(self.draw_button)
        self.clear_area_button = QPushButton("Clear drawn areas")
        self.clear_area_button.clicked.connect(self._clear_areas)
        area.addWidget(self.clear_area_button)
        self.remeasure_button = QPushButton("\u21bb Measure again")
        self.remeasure_button.setToolTip("Repeat the measurements of this image with the current areas and "
                                         "settings (the focused images are reused, nothing is refocused).")
        self.remeasure_button.clicked.connect(self._remeasure)
        area.addWidget(self.remeasure_button)
        self.rotate_label = QLabel("Rotate:")
        area.addWidget(self.rotate_label)
        self.rotate_spin = QDoubleSpinBox()
        self.rotate_spin.setRange(-45.0, 45.0)
        self.rotate_spin.setSingleStep(0.5)
        self.rotate_spin.setDecimals(1)
        self.rotate_spin.setSuffix("\u00b0")
        self.rotate_spin.setKeyboardTracking(False)
        self.rotate_spin.setToolTip(
            "Turn this image a little (degrees; + = clockwise) before measuring, e.g. so the channel or\n"
            "the myotubes are straight. The picture turns as you change it; press \u201cMeasure again\u201d to "
            "measure the turned image.\nThe focused image files are not changed.")
        self.rotate_spin.valueChanged.connect(self._rotation_changed)
        area.addWidget(self.rotate_spin)
        self.area_info = QLabel("")
        self.area_info.setStyleSheet("color:#57606a;")
        area.addWidget(self.area_info)
        v.addWidget(area_widget)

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
        self.feedback_note.setMinimumWidth(80)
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
        value = QFileDialog.getExistingDirectory(self, "Select the folder with your ND2, TIFF or PNG files", self.dataset_root)
        if not value:
            return
        follow = not self.results_root or self.results_root == self.dataset_root
        self.dataset_root = value
        if follow:
            self.results_root = value
        save_settings({"dataset_root": self.dataset_root, "results_root": self.results_root})
        self._update_folder_labels()
        if self._results_window is not None:
            self._results_window.set_output_root(Path(self.results_root))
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
            self.status_label.setText("Choose the folder that contains your ND2, TIFF or PNG files (Change… at the top).")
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
                self._message("There are no ND2, TIFF or PNG files to process in this folder.")
                return
            answer = QMessageBox.question(self, WINDOW_TITLE,
                                          f"No files are ticked. Process all {len(all_files)} files?")
            if answer != QMessageBox.StandardButton.Yes:
                return
            files = all_files
        detail = self.detail_combo.currentData()
        fluorescence = self.fluor_combo.currentData()
        save_settings({"detail": detail, "fluorescence": fluorescence})
        self.run_button.setEnabled(False)
        self.stop_button.setVisible(True)
        self.stop_button.setEnabled(True)
        self.progress.setVisible(True)
        self.progress.setRange(0, PROGRESS_STEPS)
        self.progress.setValue(0)
        self.progress.setFormat("%p%")
        self.status_label.setText(f"Working on {len(files)} file(s)… results appear as each one finishes.")
        self._run_started = time.monotonic()

        self._thread = QThread()
        self._worker = FocusWorker([Path(f) for f in files], Path(self.results_root), detail, self.analysis,
                                   fluorescence, self.plain_check.isChecked())
        self._worker.moveToThread(self._thread)
        self._thread.started.connect(self._worker.run)
        self._worker.file_done.connect(self._on_file_done)
        self._worker.progress.connect(self._on_progress)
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

    def _on_progress(self, fraction: float, text: str) -> None:
        self.progress.setValue(int(round(fraction * PROGRESS_STEPS)))
        elapsed = time.monotonic() - getattr(self, "_run_started", time.monotonic())
        eta = ""
        if 0.05 < fraction < 1.0 and elapsed > 10:
            left = elapsed * (1.0 - fraction) / fraction
            eta = f"  ·  about {left / 60:.0f} min left" if left >= 90 else f"  ·  about {left:.0f} s left"
        self.status_label.setText(f"{text}{eta}")

    def _on_file_done(self, rows: list, name: str, i: int, total: int) -> None:
        self.progress.setValue(int(round(PROGRESS_STEPS * i / max(total, 1))))
        if any(r.get("Analysis") for r in rows):
            self._session_files.add(rows[0]["File"])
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
        if self._results_window is not None:
            self._results_window.add_files(self._session_files)
        self.status_label.setText(f"Done in {elapsed:.0f} s. Images are in the results folder "
                                  "(📂 Open results folder).")
        self._end_run()

    def _on_failed(self, message: str) -> None:
        self._end_run()
        self._message(f"Something went wrong:\n{message}")

    def _end_run(self) -> None:
        self.remeasure_button.setEnabled(True)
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
        self._update_area_tools()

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
                           + ([CHIPS_VIEW] if row.get("chips_overlay_png") else [])
                           + ([DIRECTIONALITY_VIEW] if row.get("directionality_png") else [])
                           + ([THICKNESS_VIEW] if row.get("thickness_png") else [])
                           + ([GENERAL_VIEW] if row.get("general_png") else []))
        self._show_image(reset=True)
        self._update_area_tools()

    def _set_channels(self, names: list[str]) -> None:
        previous = self.channel_group.checkedButton().text() if self.channel_group.checkedButton() else None
        for b in list(self.channel_group.buttons()):
            self.channel_group.removeButton(b)
            self.channel_bar.removeWidget(b)
            b.deleteLater()
        for i, name in enumerate(names):
            b = QPushButton(name)
            b.setCheckable(True)
            self.channel_group.addButton(b)
            self.channel_bar.insertWidget(self._bar_fixed + i, b)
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
            return (Path(overlay) if overlay else None), ("Chips found in this image (numbered as in the tables); "
                                                          "cyan: area used for \u03b5")
        if name == DIRECTIONALITY_VIEW:
            png = row.get("directionality_png")
            return (Path(png) if png else None), "Directionality histogram and CODF fit (\u03b5) per chip"
        if name == THICKNESS_VIEW:
            png = row.get("thickness_png")
            return (Path(png) if png else None), ("Thickness: green = myotube outline, magenta = measured "
                                                  "centre lines")
        if name == GENERAL_VIEW:
            png = row.get("general_png")
            return (Path(png) if png else None), ("Nuclei and stained area: yellow = positive area, "
                                                  "magenta dots = nuclei inside it, white = nuclei outside")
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
        turned = self._current_view() not in SOURCE_VIEWS_EXCLUDED
        self.viewer.set_rotation(self._current_rotation() if turned else 0.0)
        self.viewer.load_image(path, keep_view=not reset)
        self.viewer_caption.setText(f"{caption}   ·   scroll to zoom, drag to move   ·   {path.name}")
        self._show_area_boxes()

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

    # ------------------------------------------------------------------ areas of interest

    def _current_view(self) -> str:
        b = self.channel_group.checkedButton()
        return b.text() if b else ""

    def _current_rotation(self) -> float:
        row = self._row()
        if row is None or not self.results_root:
            return 0.0
        return load_rotations(Path(self.results_root)).get(image_base(row), 0.0)

    def _rotation_changed(self, value: float) -> None:
        row = self._row()
        if row is None or not self.results_root:
            return
        if abs(value - self._current_rotation()) < 1e-6:
            return
        save_rotation(Path(self.results_root), image_base(row), value)
        cleared = ""
        if self._drawn_areas():
            # Drawn areas belong to the previous turn of the image.
            save_area(Path(self.results_root), image_base(row), None)
            cleared = " The drawn areas were removed (draw them again on the turned image)."
        if self._current_view() not in SOURCE_VIEWS_EXCLUDED:
            self.viewer.set_rotation(value)
        self._show_area_boxes()
        self._update_area_tools()
        self.status_label.setText(f"Rotation set to {value:g}°. Press “Measure again” to measure "
                                  f"the turned image.{cleared}")

    def _drawn_areas(self) -> list:
        row = self._row()
        if row is None or not self.results_root:
            return []
        return load_areas(Path(self.results_root)).get(image_base(row), [])

    def _show_area_boxes(self) -> None:
        if self._current_view() in REDUCED_VIEWS:
            self.viewer.set_boxes([])
        else:
            self.viewer.set_boxes(self._drawn_areas())

    def _update_area_tools(self) -> None:
        row = self._row()
        measured = row is not None and bool(row.get("channel_tifs")) and self.analysis.enabled
        for w in (self.area_label, self.draw_button, self.clear_area_button, self.remeasure_button, self.area_info,
                  self.rotate_label, self.rotate_spin):
            w.setVisible(measured)
        self.rotate_spin.blockSignals(True)
        self.rotate_spin.setValue(self._current_rotation() if measured else 0.0)
        self.rotate_spin.blockSignals(False)
        if not measured:
            if self.draw_button.isChecked():
                self.draw_button.setChecked(False)
            return
        n = len(self._drawn_areas())
        self.clear_area_button.setEnabled(n > 0)
        if n:
            text = f"ε: {n} drawn area(s) (cyan)"
        elif not self.analysis.split_chips:
            text = "ε: whole image"
        elif self.analysis.orientation_area == "channel":
            text = "ε: central channel of each chip (automatic)"
        else:
            text = "ε: whole chip"
        self.area_info.setText(text)

    def _toggle_draw(self, on: bool) -> None:
        if on and self._current_view() in REDUCED_VIEWS:
            # Draw on a full-resolution image (the composite, else the first channel).
            buttons = [b for b in self.channel_group.buttons() if b.text() not in REDUCED_VIEWS]
            if buttons:
                buttons[0].setChecked(True)
                self._show_image()
        self.viewer.set_draw_mode(on)
        if on:
            self.status_label.setText("Drag a rectangle over the area to measure (one per chip).")

    def _area_drawn(self, x0: int, y0: int, x1: int, y1: int) -> None:
        row = self._row()
        if row is None:
            return
        base = image_base(row)
        boxes = self._drawn_areas()
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        chips = _json(row.get("chip_files"))
        # Replace a previous area of the same chip (the chip whose box contains the new centre).
        chip_boxes = self._chip_boxes(row)
        boxes = [b for b in boxes if not same_chip(b, (cx, cy), chip_boxes)]
        boxes.append([x0, y0, x1, y1])
        save_area(Path(self.results_root), base, boxes)
        self.draw_button.setChecked(False)
        self._show_area_boxes()
        self._update_area_tools()
        hint = " per chip" if len(chips) > 1 else ""
        self.status_label.setText(f"Area saved{hint}. Press \u201cMeasure again\u201d to update \u03b5.")

    def _chip_boxes(self, row) -> list[tuple[int, int, int, int]]:
        """Chip boxes (x0, y0, x1, y1) of the shown image, from the measurement tables."""

        from chip_focus_qc.focus_images import EPSILON_TABLE, THICKNESS_TABLE, load_table

        for name in (EPSILON_TABLE, THICKNESS_TABLE):
            t = load_table(Path(self.results_root), name)
            if t.empty or "chip_box_xyxy" not in t.columns:
                continue
            t = t[(t["File"] == row.get("File")) & (t["Field"].astype(str) == str(row.get("Field")))]
            out = []
            for v in t["chip_box_xyxy"]:
                try:
                    out.append(tuple(int(x) for x in str(v).split(",")))
                except ValueError:
                    pass
            if out:
                return out
        return []

    def _clear_areas(self) -> None:
        row = self._row()
        if row is None:
            return
        save_area(Path(self.results_root), image_base(row), None)
        self._show_area_boxes()
        self._update_area_tools()
        self.status_label.setText("Drawn areas removed. Press \u201cMeasure again\u201d to update \u03b5.")

    def _remeasure(self) -> None:
        if self._thread is not None or not self._current_rows:
            return
        rows = [dict(r) for r in self._current_rows]
        self.remeasure_button.setEnabled(False)
        self.run_button.setEnabled(False)
        self.status_label.setText(f"Measuring {rows[0].get('File')} again\u2026")
        self._thread = QThread()
        self._worker = RemeasureWorker(Path(self.results_root), rows, self.analysis, self.plain_check.isChecked())
        self._worker.moveToThread(self._thread)
        self._thread.started.connect(self._worker.run)
        self._worker.finished.connect(self._on_remeasured)
        self._worker.failed.connect(self._on_failed)
        self._worker.finished.connect(self._thread.quit)
        self._worker.failed.connect(self._thread.quit)
        self._thread.finished.connect(self._cleanup_thread)
        self._thread.start()

    def _on_remeasured(self, rows) -> None:
        self._reload_summary()
        if rows:
            self._session_files.add(str(rows[0].get("File")))
        self.remeasure_button.setEnabled(True)
        self.run_button.setEnabled(True)
        self._show_current_file()
        self.status_label.setText("Measured again. " + str(rows[0].get("Analysis", "")) if rows else "")
        if self._results_window is not None:
            self._results_window.add_files(self._session_files)

    def _open_results_window(self) -> None:
        from chip_focus_qc.gui.results_window import SessionResultsWindow

        if not self.results_root:
            return
        if self._results_window is None:
            self._results_window = SessionResultsWindow(Path(self.results_root), self)
        self._results_window.add_files(self._session_files)
        self._results_window.show()
        self._results_window.raise_()

    # ------------------------------------------------------------------ misc

    def _analysis_changed(self, *_args, save: bool = True) -> None:
        self.analysis.enabled = self.measure_check.isChecked()
        self.analysis.split_chips = self.split_check.isChecked()
        self.analysis.expected_chips = self.chips_combo.currentData()
        self.split_check.setEnabled(self.analysis.enabled)
        self.chips_combo.setEnabled(self.analysis.enabled and self.analysis.split_chips)
        self.analysis_settings_button.setEnabled(self.analysis.enabled)
        if hasattr(self, "draw_button"):
            self._update_area_tools()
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


def same_chip(box, centre, chip_boxes) -> bool:
    """True when ``box`` and the point ``centre`` fall in the same chip (with one chip, or
    unknown chips, a new area always replaces the old one)."""

    if len(chip_boxes) <= 1:
        return True
    bx, by = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    for x0, y0, x1, y1 in chip_boxes:
        if x0 <= bx < x1 and y0 <= by < y1 and x0 <= centre[0] < x1 and y0 <= centre[1] < y1:
            return True
    return False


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
