"""Entry point for the packaged Windows app (PyInstaller)."""

import multiprocessing
import sys

if __name__ == "__main__":
    # Required for the process pool used by the advanced workflow in frozen builds.
    multiprocessing.freeze_support()
    from chip_focus_qc.gui.app import main

    sys.exit(main())
