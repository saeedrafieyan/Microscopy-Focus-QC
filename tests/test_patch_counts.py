from __future__ import annotations

import numpy as np

from chip_focus_qc.config import FocusQCConfig
from chip_focus_qc.nd2_io import PlaneSeries
from chip_focus_qc.pipeline import analyze_series


def test_patch_count_calculation(tmp_path) -> None:
    planes = [np.zeros((192, 288), dtype=np.float32), np.ones((192, 288), dtype=np.float32)]
    series = PlaneSeries(
        file_path=tmp_path / "example.nd2",
        channel=0,
        time_index=0,
        position_index=None,
        extra_indices={},
        z_indices=[0, 1],
        planes=planes,
        metadata={"sizes": {"Z": 2, "C": 1, "T": 1, "Y": 192, "X": 288}},
    )

    record, *_ = analyze_series(series, FocusQCConfig(patch_size=96))

    assert record.image_height == 192
    assert record.image_width == 288
    assert record.patch_rows == 2
    assert record.patch_cols == 3
    assert record.patches_per_plane == 6
    assert record.total_patches_analyzed == 12
