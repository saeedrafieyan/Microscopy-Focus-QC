from __future__ import annotations

import logging
import sys
from pathlib import Path


def _selftest(out_dir: Path) -> int:
    """Headless check used to verify packaged builds: engine, saving, ND2 reader, Qt."""

    import numpy as np

    from chip_focus_qc import __version__
    from chip_focus_qc.core.depth_edf import depth_map_edf, max_projection, select_backend
    from chip_focus_qc.focus_images import _save_png, _save_tiff, judge

    out_dir.mkdir(parents=True, exist_ok=True)
    lines = [f"version {__version__}"]
    try:
        import dask.array  # noqa: F401  (lazy ND2 reading)
        import nd2  # noqa: F401
        import resource_backed_dask_array  # noqa: F401
        from scipy import ndimage

        from chip_focus_qc.gui.qt_compat import QApplication  # noqa: F401

        rng = np.random.default_rng(0)
        tex = ndimage.gaussian_filter(rng.random((128, 128)).astype(np.float32), 1.0) * 4000 + 1000
        blur = ndimage.gaussian_filter(tex, 3.0)
        a, b = blur.copy(), blur.copy()
        a[:, :64], b[:, 64:] = tex[:, :64], tex[:, 64:]
        stack = np.stack([blur, a, blur, b, blur])
        ops = select_backend("auto")
        r = depth_map_edf(stack, ops=ops)
        _save_tiff(r.image, out_dir / "selftest.tif", "uint16", 0.74)
        _save_png(np.clip((r.image - 1000) / 4000, 0, 1), out_dir / "selftest.png")
        lines += [f"backend {ops.name}", f"gain {r.sharpness_gain:+.3f}", f"verdict {judge(r, 5).quality}"]
        m = max_projection(stack, ops=ops)
        lines.append(f"max projection best plane {m.best_plane_index + 1}")

        # Measurements: Directionality -> epsilon, and thickness (needs scikit-image).
        from chip_focus_qc.analysis.directionality import directionality
        from chip_focus_qc.analysis.epsilon import fit_epsilon
        from chip_focus_qc.analysis.preprocess import PreprocessSettings, preprocess
        from chip_focus_qc.analysis.thickness import measure_thickness

        yy, xx = np.mgrid[0:300, 0:400]
        lines_img = ((np.abs(((-np.sin(0.5) * xx - np.cos(0.5) * yy) % 20) - 10) < 4) * 3000 + 500).astype(np.uint16)
        d = directionality(preprocess(lines_img, PreprocessSettings()))
        e = fit_epsilon(d.directions_deg, d.histogram)
        t = measure_thickness(lines_img.astype(np.float32), 0.74).summary()
        import openpyxl  # noqa: F401  (Measurements.xlsx)
        import pandas as pd

        pd.DataFrame({"epsilon": [e.epsilon]}).to_excel(out_dir / "selftest.xlsx", index=False)
        lines += [f"epsilon {e.epsilon:.3f} angle {e.preferred_angle_deg:.1f}",
                  f"thickness {t['mean']:.2f} um n={t['n_myotubes']}", "excel OK", "OK"]
        code = 0
    except Exception as exc:  # report, do not crash silently
        lines.append(f"FAILED {type(exc).__name__}: {exc}")
        code = 1
    (out_dir / "selftest.txt").write_text("\n".join(lines), encoding="utf-8")
    return code


def main(argv: list[str] | None = None) -> int:
    """Start the simple window; ``--advanced`` opens the full fusion-QC window instead."""

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    args = sys.argv[1:] if argv is None else argv
    if "--selftest" in args:
        idx = args.index("--selftest")
        return _selftest(Path(args[idx + 1]) if idx + 1 < len(args) else Path.cwd())
    if "--advanced" in args:
        from chip_focus_qc.gui.main_window import launch
    else:
        from chip_focus_qc.gui.simple_window import launch
    return launch()
