from __future__ import annotations

from pathlib import Path

from chip_focus_qc.gui.qt_compat import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QGraphicsPixmapItem,
    QGraphicsScene,
    QGraphicsView,
    QGroupBox,
    QLabel,
    QPushButton,
    QSpinBox,
    QTextEdit,
    QVBoxLayout,
    QWidget,
    QPixmap,
    Qt,
)

from chip_focus_qc.config import FocusQCConfig
from chip_focus_qc.labels import REVIEW_LABELS


class ImageView(QGraphicsView):
    """Zoomable and pannable image view for previews and heatmaps."""

    def __init__(self) -> None:
        super().__init__()
        self._scene = QGraphicsScene(self)
        self._pixmap_item = QGraphicsPixmapItem()
        self._scene.addItem(self._pixmap_item)
        self.setScene(self._scene)
        self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)

    def load_image(self, path: Path, keep_view: bool = False) -> None:
        """Show an image. ``keep_view`` keeps zoom/position when the new image has the
        same size (used for before/after and channel switching)."""

        pixmap = QPixmap(str(path))
        same_size = (
            keep_view
            and not self._pixmap_item.pixmap().isNull()
            and self._pixmap_item.pixmap().size() == pixmap.size()
        )
        self._pixmap_item.setPixmap(pixmap)
        self._scene.setSceneRect(self._pixmap_item.boundingRect())
        if not same_size:
            self.reset_view()

    def clear_image(self, message: str = "No image") -> None:
        self._scene.clear()
        self._pixmap_item = QGraphicsPixmapItem()
        self._scene.addItem(self._pixmap_item)
        self._scene.addText(message)

    def wheelEvent(self, event) -> None:  # type: ignore[no-untyped-def]
        factor = 1.25 if event.angleDelta().y() > 0 else 0.8
        self.scale(factor, factor)

    def reset_view(self) -> None:
        self.resetTransform()
        self.fitInView(self._scene.sceneRect(), Qt.AspectRatioMode.KeepAspectRatio)


class ParameterPanel(QGroupBox):
    """Editable QC parameter controls shared by review and re-run modes."""

    def __init__(self, config: FocusQCConfig) -> None:
        super().__init__("QC parameters")
        self.mode = QComboBox()
        self.mode.addItems(["auto", "fast_preview", "balanced", "quality", "baseline"])
        self.mode.setCurrentText(config.mode if config.mode in
                                ("auto", "fast_preview", "balanced", "quality", "baseline") else "auto")
        self.device = QComboBox()
        self.device.addItems(["auto", "cpu", "cuda"])
        self.device.setCurrentText(config.device)
        self.algorithm = QComboBox()
        self.algorithm.addItems(["auto", "patch", "pyramid", "wavelet", "max_focus", "best_z", "deep_edof"])
        self.algorithm.setCurrentText(config.algorithm)
        self.patch_size = QSpinBox()
        self.patch_size.setRange(16, 1024)
        self.patch_size.setValue(config.patch_size)
        self.patch_stride = QSpinBox()
        self.patch_stride.setRange(1, 1024)
        self.patch_stride.setValue(config.patch_stride)

        self.fusion_window_type = QComboBox()
        self.fusion_window_type.addItems(["hann", "gaussian", "cosine", "uniform"])
        self.fusion_window_type.setCurrentText(config.fusion_window_type)

        self.z_smoothing_enabled = QCheckBox("Enable z-map smoothing")
        self.z_smoothing_enabled.setChecked(config.z_smoothing_enabled)
        self.z_smoothing_strength = self._threshold_box(config.z_smoothing_strength)

        self.registration_enabled = QCheckBox("Enable registration")
        self.registration_enabled.setChecked(config.registration_enabled)
        self.registration_method = QComboBox()
        self.registration_method.addItems(["none", "phase_cross_correlation"])
        self.registration_method.setCurrentText(config.registration_method)

        self.center_weight = QDoubleSpinBox()
        self.center_weight.setRange(0.0, 1.0)
        self.center_weight.setSingleStep(0.05)
        self.center_weight.setValue(config.center_weight)

        self.center_sigma = QDoubleSpinBox()
        self.center_sigma.setRange(0.05, 2.0)
        self.center_sigma.setSingleStep(0.05)
        self.center_sigma.setValue(config.center_sigma)

        self.defocus_threshold_mode = QComboBox()
        self.defocus_threshold_mode.addItems(["quantile", "absolute"])
        self.defocus_threshold_mode.setCurrentText(config.defocus_threshold_mode)

        self.defocus_threshold_value = QDoubleSpinBox()
        self.defocus_threshold_value.setRange(0.0, 1.0)
        self.defocus_threshold_value.setSingleStep(0.05)
        self.defocus_threshold_value.setValue(config.defocus_threshold_value)

        self.laplacian_weight = self._weight_box(config.laplacian_weight)
        self.tenengrad_weight = self._weight_box(config.tenengrad_weight)
        self.high_frequency_weight = self._weight_box(config.high_frequency_weight)
        self.local_contrast_weight = self._weight_box(config.local_contrast_weight)
        self.blur_effect_weight = self._weight_box(config.blur_effect_weight)
        self.z_consistency_penalty = self._weight_box(config.z_inconsistency_penalty)
        self.min_fusion_confidence = self._threshold_box(config.min_fusion_confidence)
        self.max_unresolved_patch_fraction = self._threshold_box(
            config.max_unresolved_patch_fraction
        )
        self.output_dtype = QComboBox()
        self.output_dtype.addItems(["uint16", "uint8", "float32"])
        self.output_dtype.setCurrentText(config.output_dtype)
        self.save_tiff = QCheckBox("Save TIFF")
        self.save_tiff.setChecked(config.save_tiff)
        self.save_png_preview = QCheckBox("Save PNG preview")
        self.save_png_preview.setChecked(config.save_png_preview)

        self.min_center_focus_score = self._threshold_box(config.min_center_focus_score)
        self.max_defocused_area_fraction = self._threshold_box(config.max_defocused_area_fraction)
        self.min_z_consistency_score = self._threshold_box(config.min_z_consistency_score)

        # Simple controls: end users mainly choose the mode (auto-selects the rest).
        simple = QFormLayout()
        simple.addRow("Mode", self.mode)
        simple.addRow(QLabel("In auto/balanced/quality the other parameters are selected\n"
                             "automatically per z-stack. Open Advanced only to override."))

        # Advanced controls: hidden/disabled by default, for power users.
        self.advanced_group = QGroupBox("Advanced parameters (override auto-selection)")
        self.advanced_group.setCheckable(True)
        self.advanced_group.setChecked(False)
        adv = QFormLayout()
        adv.addRow("Device", self.device)
        adv.addRow("Algorithm", self.algorithm)
        adv.addRow("Patch size", self.patch_size)
        adv.addRow("Patch stride", self.patch_stride)
        adv.addRow("Fusion window", self.fusion_window_type)
        adv.addRow("Center weight", self.center_weight)
        adv.addRow("Center sigma", self.center_sigma)
        adv.addRow("Defocus threshold mode", self.defocus_threshold_mode)
        adv.addRow("Defocus threshold value", self.defocus_threshold_value)
        adv.addRow("Laplacian weight", self.laplacian_weight)
        adv.addRow("Tenengrad/Sobel weight", self.tenengrad_weight)
        adv.addRow("High-frequency weight", self.high_frequency_weight)
        adv.addRow("Local contrast weight", self.local_contrast_weight)
        adv.addRow("Blur-effect weight", self.blur_effect_weight)
        adv.addRow(self.z_smoothing_enabled)
        adv.addRow("Z smoothing strength", self.z_smoothing_strength)
        adv.addRow(self.registration_enabled)
        adv.addRow("Registration method", self.registration_method)
        adv.addRow("Min fusion confidence", self.min_fusion_confidence)
        adv.addRow("Max unresolved fraction", self.max_unresolved_patch_fraction)
        adv.addRow("Output dtype", self.output_dtype)
        adv.addRow(self.save_tiff)
        adv.addRow(self.save_png_preview)
        adv.addRow("Z consistency penalty", self.z_consistency_penalty)
        adv.addRow("Min center focus", self.min_center_focus_score)
        adv.addRow("Max defocused fraction", self.max_defocused_area_fraction)
        adv.addRow("Min z consistency", self.min_z_consistency_score)
        self.advanced_group.setLayout(adv)

        layout = QVBoxLayout()
        wrapper = QWidget()
        wrapper.setLayout(simple)
        layout.addWidget(wrapper)
        layout.addWidget(self.advanced_group)
        self.setLayout(layout)

    def _weight_box(self, value: float) -> QDoubleSpinBox:
        box = QDoubleSpinBox()
        box.setRange(0.0, 10.0)
        box.setDecimals(3)
        box.setSingleStep(0.1)
        box.setValue(value)
        return box

    def _threshold_box(self, value: float) -> QDoubleSpinBox:
        box = QDoubleSpinBox()
        box.setRange(0.0, 1.0)
        box.setDecimals(3)
        box.setSingleStep(0.05)
        box.setValue(value)
        return box

    def to_config_overrides(self) -> dict[str, object]:
        # Advanced unchecked => keep adaptive auto-selection; checked => use manual values.
        advanced = self.advanced_group.isChecked()
        return {
            "auto_parameters": not advanced,
            "patch_size": self.patch_size.value(),
            "mode": self.mode.currentText(),
            "device": self.device.currentText(),
            "algorithm": self.algorithm.currentText(),
            "patch_stride": self.patch_stride.value(),
            "fusion_window_type": self.fusion_window_type.currentText(),
            "center_weight": self.center_weight.value(),
            "center_sigma": self.center_sigma.value(),
            "defocus_threshold_mode": self.defocus_threshold_mode.currentText(),
            "defocus_threshold_value": self.defocus_threshold_value.value(),
            "laplacian_weight": self.laplacian_weight.value(),
            "tenengrad_weight": self.tenengrad_weight.value(),
            "high_frequency_weight": self.high_frequency_weight.value(),
            "local_contrast_weight": self.local_contrast_weight.value(),
            "blur_effect_weight": self.blur_effect_weight.value(),
            "z_smoothing_enabled": self.z_smoothing_enabled.isChecked(),
            "z_smoothing_strength": self.z_smoothing_strength.value(),
            "registration_enabled": self.registration_enabled.isChecked(),
            "registration_method": self.registration_method.currentText(),
            "min_fusion_confidence": self.min_fusion_confidence.value(),
            "max_unresolved_patch_fraction": self.max_unresolved_patch_fraction.value(),
            "output_dtype": self.output_dtype.currentText(),
            "save_tiff": self.save_tiff.isChecked(),
            "save_png_preview": self.save_png_preview.isChecked(),
            "z_inconsistency_penalty": self.z_consistency_penalty.value(),
            "min_center_focus_score": self.min_center_focus_score.value(),
            "max_defocused_area_fraction": self.max_defocused_area_fraction.value(),
            "min_z_consistency_score": self.min_z_consistency_score.value(),
            "include_blur_effect": self.blur_effect_weight.value() > 0.0,
        }


class LabelPanel(QGroupBox):
    """Human-in-the-loop focus QC label controls."""

    def __init__(self) -> None:
        super().__init__("Human review")
        self.label = QComboBox()
        self.label.addItems(REVIEW_LABELS)
        self.accept_recommended_z = QCheckBox("Accept recommended best z")
        self.accept_recommended_z.setChecked(True)
        self.manual_best_z = QSpinBox()
        self.manual_best_z.setRange(0, 9999)
        self.rejected = QCheckBox("Rejected")
        self.approved_for_segmentation = QCheckBox("Approved for downstream segmentation")
        self.comments = QTextEdit()
        self.comments.setPlaceholderText("Reviewer comments")
        self.save_button = QPushButton("Save label")
        self.export_button = QPushButton("Export labels")

        layout = QVBoxLayout()
        layout.addWidget(QLabel("Label"))
        layout.addWidget(self.label)
        layout.addWidget(self.accept_recommended_z)
        layout.addWidget(QLabel("Manual best z override"))
        layout.addWidget(self.manual_best_z)
        layout.addWidget(self.rejected)
        layout.addWidget(self.approved_for_segmentation)
        layout.addWidget(self.comments)
        layout.addWidget(self.save_button)
        layout.addWidget(self.export_button)
        self.setLayout(layout)


class OverlayTogglePanel(QGroupBox):
    def __init__(self) -> None:
        super().__init__("Visual overlays")
        self.patch_grid = QCheckBox("Patch grid")
        self.center_weight_contour = QCheckBox("Center-weight contour")
        self.defocused_patches = QCheckBox("Defocused patches")
        self.central_region = QCheckBox("Selected central region")
        layout = QVBoxLayout()
        for widget in (
            self.patch_grid,
            self.center_weight_contour,
            self.defocused_patches,
            self.central_region,
        ):
            layout.addWidget(widget)
        self.setLayout(layout)
