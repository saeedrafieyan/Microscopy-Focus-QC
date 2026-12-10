"""Settings dialog for the measurements (chip splitting, orientation/epsilon, thickness)."""

from __future__ import annotations

from chip_focus_qc.analysis.pipeline import AREA_CHOICES, AnalysisSettings
from chip_focus_qc.analysis.preprocess import PreprocessSettings
from chip_focus_qc.gui.qt_compat import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QFrame,
    QLabel,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)


class AnalysisDialog(QDialog):
    def __init__(self, settings: AnalysisSettings, channels: list[str], parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Measurement settings")
        self.setMinimumWidth(460)
        s, p = settings, settings.preprocess
        outer = QVBoxLayout(self)
        content = QWidget()
        root = QVBoxLayout(content)
        root.setContentsMargins(0, 0, 0, 0)
        scroll = QScrollArea()  # small laptop screens: the settings scroll, the buttons stay visible
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setWidget(content)
        outer.addWidget(scroll)

        what = QGroupBox("What to measure")
        f = QFormLayout(what)
        self.general = QCheckBox("Nuclei and stained area (count, density, % area, fusion index)")
        self.general.setChecked(s.general)
        self.general.setToolTip("Counts nuclei in the nuclear stain (DAPI / Hoechst) and measures the share of the "
                                "area covered by the myosin (or other) stain\nand the share of nuclei inside it "
                                "(fusion index). Channels are recognised from the file's metadata.")
        f.addRow(self.general)
        self.orientation = QCheckBox("Orientation of myotubes (Directionality → ε)")
        self.orientation.setChecked(s.orientation)
        f.addRow(self.orientation)
        self.area = QComboBox()
        for key, text in AREA_CHOICES.items():
            self.area.addItem(text, key)
        self.area.setCurrentIndex(max(0, self.area.findData(s.orientation_area)))
        self.area.setToolTip("Where \u03b5 is measured in each chip (only when \u201cThe images show chips\u201d is "
                             "ticked; otherwise the whole image is used).\nThe central channel is the narrow part "
                             "between the two wells;\nif a chip has no clear narrowing, the whole chip is used. "
                             "A rectangle drawn on the image (\u25ad Draw area) always wins.")
        f.addRow("   Area for \u03b5:", self.area)
        self.orientation.toggled.connect(self.area.setEnabled)
        self.area.setEnabled(s.orientation)
        self.thickness = QCheckBox("Myotube thickness (µm)")
        self.thickness.setChecked(s.thickness)
        f.addRow(self.thickness)
        self.thickness_bf = QCheckBox("   Also on brightfield-only images")
        self.thickness_bf.setChecked(s.thickness_brightfield)
        self.thickness_bf.setToolTip("Thickness is designed for fluorescence (myosin) images. On brightfield "
                                     "images it may count many objects that are not myotubes.\n"
                                     "Untick to skip thickness when an image has only brightfield.")
        f.addRow(self.thickness_bf)
        self.thickness.toggled.connect(self.thickness_bf.setEnabled)
        self.thickness_bf.setEnabled(s.thickness)
        self.channel = QComboBox()
        self.channel.addItem("Automatic (myosin / FITC)", "auto")
        for name in channels:
            self.channel.addItem(name, name)
        idx = self.channel.findData(s.analysis_channel)
        self.channel.setCurrentIndex(max(0, idx))
        f.addRow("Measure on channel:", self.channel)
        self.pixel = self._spin(s.pixel_size_um, 0, 100, " µm", 4)
        self.pixel.setSpecialValueText("unknown")
        self.pixel.setToolTip("Only for pictures (PNG/JPEG) that do not record their pixel size: the size of one "
                              "pixel in µm.\nNeeded for thickness in µm, nuclei per mm² and the scale "
                              "bar. Files that record it (ND2, TIFF, pictures saved by this program) use their own.")
        f.addRow("Pixel size of pictures:", self.pixel)
        root.addWidget(what)

        pre = QGroupBox("Steps before Directionality (same as Fiji)")
        g = QFormLayout(pre)
        self.bandpass = QCheckBox("Bandpass filter (Process › FFT › Bandpass)")
        self.bandpass.setChecked(p.bandpass)
        g.addRow(self.bandpass)
        self.large = self._spin(p.bandpass_large_px, 1, 2000, " px")
        g.addRow("   Filter large structures down to:", self.large)
        self.small = self._spin(p.bandpass_small_px, 0, 200, " px")
        g.addRow("   Filter small structures up to:", self.small)
        self.equalize = QCheckBox("Enhance contrast: Equalize histogram")
        self.equalize.setChecked(p.equalize)
        g.addRow(self.equalize)
        self.saturated = self._spin(p.saturated_percent, 0, 10, " %", 2)
        self.saturated.setToolTip("Recorded for your records. In Fiji this value has no effect when "
                                  "'Equalize histogram' is ticked, so it does not change the result here either.")
        g.addRow("   Saturated pixels:", self.saturated)
        g.addRow(QLabel("<span style='color:#57606a'>Then: Type › 8-bit › Directionality "
                        "(Fourier components, 90 bins). Always on.</span>"))
        root.addWidget(pre)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        outer.addWidget(buttons)
        self.bandpass.toggled.connect(self.large.setEnabled)
        self.bandpass.toggled.connect(self.small.setEnabled)
        self.large.setEnabled(p.bandpass)
        self.small.setEnabled(p.bandpass)
        self._fit_height(content)

    def _fit_height(self, content) -> None:
        from chip_focus_qc.gui.qt_compat import QApplication

        screen = QApplication.primaryScreen()
        want = content.sizeHint().height() + 70
        if screen is not None:
            want = min(want, int(screen.availableGeometry().height() * 0.9))
        self.resize(max(self.minimumWidth(), content.sizeHint().width() + 40), want)

    @staticmethod
    def _spin(value: float, lo: float, hi: float, suffix: str, decimals: int = 1) -> QDoubleSpinBox:
        sp = QDoubleSpinBox()
        sp.setRange(lo, hi)
        sp.setDecimals(decimals)
        sp.setValue(float(value))
        sp.setSuffix(suffix)
        return sp

    def result_settings(self, current: AnalysisSettings) -> AnalysisSettings:
        pre = PreprocessSettings(
            bandpass=self.bandpass.isChecked(), bandpass_large_px=self.large.value(),
            bandpass_small_px=self.small.value(), equalize=self.equalize.isChecked(),
            saturated_percent=self.saturated.value(),
        )
        return AnalysisSettings(
            enabled=current.enabled, split_chips=current.split_chips, pixel_size_um=self.pixel.value(),
            expected_chips=current.expected_chips, orientation=self.orientation.isChecked(),
            orientation_area=self.area.currentData(),
            thickness=self.thickness.isChecked(), thickness_brightfield=self.thickness_bf.isChecked(),
            general=self.general.isChecked(),
            analysis_channel=self.channel.currentData(),
            preprocess=pre,
        )
