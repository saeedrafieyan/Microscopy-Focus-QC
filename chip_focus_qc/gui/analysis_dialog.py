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
    QLabel,
    QVBoxLayout,
)


class AnalysisDialog(QDialog):
    def __init__(self, settings: AnalysisSettings, channels: list[str], parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Measurement settings")
        self.setMinimumWidth(460)
        s, p = settings, settings.preprocess
        root = QVBoxLayout(self)

        what = QGroupBox("What to measure")
        f = QFormLayout(what)
        self.split = QCheckBox("Split images that contain several chips")
        self.split.setChecked(s.split_chips)
        self.split.setToolTip("Each chip is saved as its own file (…_chip1_FITC.tif) and measured separately.")
        f.addRow(self.split)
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
        self.area.setToolTip("Where \u03b5 is measured in each chip. The central channel is the narrow part "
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
        root.addWidget(buttons)
        self.bandpass.toggled.connect(self.large.setEnabled)
        self.bandpass.toggled.connect(self.small.setEnabled)
        self.large.setEnabled(p.bandpass)
        self.small.setEnabled(p.bandpass)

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
            enabled=current.enabled, split_chips=self.split.isChecked(),
            expected_chips=current.expected_chips, orientation=self.orientation.isChecked(),
            orientation_area=self.area.currentData(),
            thickness=self.thickness.isChecked(), thickness_brightfield=self.thickness_bf.isChecked(),
            general=self.general.isChecked(),
            analysis_channel=self.channel.currentData(),
            preprocess=pre,
        )
