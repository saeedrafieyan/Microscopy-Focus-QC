from __future__ import annotations

import logging
import time
from pathlib import Path

from chip_focus_qc.gui.qt_compat import QObject, QThread, Signal

from chip_focus_qc.config import FocusQCConfig
from chip_focus_qc.fusion_pipeline import run_fusion_pipeline
from chip_focus_qc.results import load_fusion_scores

LOGGER = logging.getLogger(__name__)


class PipelineWorker(QObject):
    finished = Signal(object)
    failed = Signal(str)
    status = Signal(str)
    file_done = Signal(object, str)  # (rows: list[dict], file_name) per completed file

    def __init__(self, config: FocusQCConfig, files: list[Path] | None = None) -> None:
        super().__init__()
        self.config = config
        self.files = files

    def run(self) -> None:
        started = time.monotonic()
        try:
            self.status.emit("Running focus fusion...")

            def _on_file(rows, name):
                self.file_done.emit(rows, name)

            table = run_fusion_pipeline(self.config, files=self.files, on_file_done=_on_file)
            elapsed = time.monotonic() - started
            self.status.emit(f"Finished {len(table)} series in {elapsed:.1f}s")
            self.finished.emit(table)
        except Exception as exc:
            LOGGER.exception("GUI pipeline run failed")
            self.failed.emit(str(exc))


class QCController(QObject):
    table_loaded = Signal(object)
    run_finished = Signal(object)
    run_failed = Signal(str)
    status = Signal(str)
    file_done = Signal(object, str)  # forwarded incremental results

    def __init__(self) -> None:
        super().__init__()
        self._thread: QThread | None = None
        self._worker: PipelineWorker | None = None

    def load_existing_results(self, output_dir: Path) -> None:
        try:
            self.table_loaded.emit(load_fusion_scores(output_dir))
            self.status.emit(f"Loaded results from {output_dir}")
        except Exception as exc:
            self.run_failed.emit(str(exc))

    def rerun_qc(self, config: FocusQCConfig, files: list[Path] | None = None) -> None:
        if self._thread is not None and self._thread.isRunning():
            self.run_failed.emit("Processing is already running.")
            return
        self._thread = QThread()
        self._worker = PipelineWorker(config, files=files)
        self._worker.moveToThread(self._thread)
        self._thread.started.connect(self._worker.run)
        self._worker.finished.connect(self.run_finished.emit)
        self._worker.failed.connect(self.run_failed.emit)
        self._worker.status.connect(self.status.emit)
        self._worker.file_done.connect(self.file_done.emit)
        self._worker.finished.connect(self._thread.quit)
        self._worker.failed.connect(self._thread.quit)
        self._thread.finished.connect(self._thread.deleteLater)
        self._thread.start()
