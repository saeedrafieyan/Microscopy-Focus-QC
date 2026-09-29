"""Compare our all-in-focus images with Nikon NIS EDF documents from the same stacks.

Usage (Anaconda runtime):
    python scripts/compare_with_nikon.py --input newpics --output outputs_nikon_comparison

For every raw z-stack that has a Nikon "Focused EDF Document"/"FocusedDoc" twin in the
folder, this writes a side-by-side crop (best single plane | ours | Nikon) per channel and
a table of tissue sharpness relative to Nikon (1.00 = as sharp as Nikon). Each image is
normalised to its own 1-99 % intensity range first, so different intensity scaling in the
Nikon export cannot bias the comparison.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from chip_focus_qc.core.depth_edf import depth_map_edf, select_backend  # noqa: E402
from chip_focus_qc.focus_images import judge  # noqa: E402
from chip_focus_qc.nd2_io import is_already_focused, iter_nd2_fields  # noqa: E402

_MARKER = re.compile(r"\s*-?\s*focused(\s+edf\s+document|doc)?\s*$", re.IGNORECASE)


def raw_twin(nikon: Path) -> Path | None:
    stem = _MARKER.sub("", nikon.stem)
    if stem.lower().endswith(".nd2"):
        stem = stem[:-4]
    candidate = nikon.with_name(stem + ".nd2")
    return candidate if candidate.exists() and candidate != nikon else None


def _norm(img: np.ndarray, mask: np.ndarray) -> np.ndarray:
    lo, hi = np.percentile(img[mask], [1, 99])
    return (img - lo) / max(hi - lo, 1e-6)


def _sharpness(img: np.ndarray, mask: np.ndarray) -> float:
    from scipy import ndimage

    gy, gx = np.gradient(ndimage.gaussian_filter(img, 1.0))
    return float(np.mean((gy * gy + gx * gx)[mask]))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--crop", type=int, default=700)
    args = ap.parse_args()

    from PIL import Image, ImageDraw
    from scipy import ndimage

    args.output.mkdir(parents=True, exist_ok=True)
    ops = select_backend("auto")
    rows = []
    for nikon in sorted(p for p in args.input.glob("*.nd2") if is_already_focused(p)):
        raw = raw_twin(nikon)
        if raw is None:
            print(f"(no raw stack found for {nikon.name})")
            continue
        ref_field = next(iter_nd2_fields(nikon))
        refs = {n: ref_field.load_channel(c)[0] for c, n in enumerate(ref_field.channel_names)}
        field = next(iter_nd2_fields(raw))
        for c, name in enumerate(field.channel_names):
            if name not in refs:
                continue
            stack = field.load_channel(c)
            r = depth_map_edf(stack, pixel_size_um=field.pixel_size_um, ops=ops)
            ours = r.image if judge(r, stack.shape[0]).use_edf else r.best_plane
            ref = refs[name]
            if ref.shape != ours.shape:
                continue
            fm = ndimage.gaussian_filter(ndimage.laplace(ndimage.gaussian_filter(ref, 1.0)) ** 2, 8.0)
            mask = fm > np.percentile(fm, 50)
            s_ref = _sharpness(_norm(ref, mask), mask)
            row = {
                "stack": raw.name, "channel": name, "planes": stack.shape[0],
                "best_plane_vs_nikon": _sharpness(_norm(r.best_plane, mask), mask) / s_ref,
                "ours_vs_nikon": _sharpness(_norm(ours, mask), mask) / s_ref,
            }
            rows.append(row)
            print(f"{raw.name[:45]:45s} {name:10s} best plane {row['best_plane_vs_nikon']:.2f} | "
                  f"ours {row['ours_vs_nikon']:.2f} | Nikon 1.00", flush=True)

            h, w = ours.shape
            k = min(args.crop, h, w)
            ys, xs = slice(h // 2 - k // 2, h // 2 + k // 2), slice(w // 2 - k // 2, w // 2 + k // 2)
            tiles = []
            for title, img in (("Best single plane", r.best_plane), ("Ours", ours), ("Nikon EDF", ref)):
                n = _norm(img, mask)[ys, xs]
                n = np.clip((n - np.percentile(n, 0.5)) / max(np.percentile(n, 99.8) - np.percentile(n, 0.5), 1e-6), 0, 1)
                tile = Image.fromarray((n * 255).astype(np.uint8)).convert("RGB")
                d = ImageDraw.Draw(tile)
                d.rectangle([0, 0, 170, 20], fill=(0, 0, 0))
                d.text((5, 4), title, fill=(255, 255, 0))
                tiles.append(tile)
            sheet = Image.new("RGB", (k * 3 + 20, k), (255, 255, 255))
            for i, t in enumerate(tiles):
                sheet.paste(t, (i * (k + 10), 0))
            safe = re.sub(r"[^A-Za-z0-9._-]+", "_", f"{raw.stem}_{name}")
            sheet.save(args.output / f"{safe}.png")

    if rows:
        import pandas as pd

        table = pd.DataFrame(rows)
        table.to_csv(args.output / "nikon_comparison.csv", index=False)
        print("\nmean best plane vs Nikon: %.2f | mean ours vs Nikon: %.2f"
              % (table["best_plane_vs_nikon"].mean(), table["ours_vs_nikon"].mean()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
