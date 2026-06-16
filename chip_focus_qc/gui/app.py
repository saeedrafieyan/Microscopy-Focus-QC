from __future__ import annotations

import logging

from chip_focus_qc.gui.main_window import launch


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    return launch()
