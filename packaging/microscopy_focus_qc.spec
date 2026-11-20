# PyInstaller spec for the Windows app (CPU build, no PyTorch).
# Build with packaging/build.ps1, which runs:
#   pyinstaller packaging/microscopy_focus_qc.spec --distpath <build>/dist --workpath <build>/work
from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files, collect_submodules

ROOT = Path(SPECPATH).parent  # noqa: F821  (SPECPATH is provided by PyInstaller)

hiddenimports = (collect_submodules("chip_focus_qc") + collect_submodules("nd2")
                 + ["skimage.morphology", "skimage.morphology._skeletonize"]
                 + collect_submodules("openpyxl"))
datas = collect_data_files("nd2")

a = Analysis(  # noqa: F821
    [str(ROOT / "packaging" / "launcher.py")],
    pathex=[str(ROOT)],
    datas=datas,
    hiddenimports=hiddenimports,
    excludes=[
        # GPU engine is optional; the installed app uses the SciPy CPU engine.
        "torch", "torchvision", "cupy",
        # Development / optional extras not needed at runtime.
        "pytest", "IPython", "jupyter", "notebook", "tkinter",
        "PyQt5", "PyQt6", "PySide2",
    ],
    noarchive=False,
)
pyz = PYZ(a.pure)  # noqa: F821
exe = EXE(  # noqa: F821
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="Microscopy-Focus-QC",
    console=False,
    upx=False,
)
coll = COLLECT(  # noqa: F821
    exe,
    a.binaries,
    a.datas,
    upx=False,
    name="Microscopy-Focus-QC",
)
