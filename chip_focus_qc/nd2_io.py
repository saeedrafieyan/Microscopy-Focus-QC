from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from pathlib import Path
from typing import Any, Iterator

import numpy as np


POSITION_AXES = ("P", "V", "M")
NON_PLANE_AXES = ("T", "C", "Z", *POSITION_AXES)


@dataclass(slots=True)
class PlaneSeries:
    file_path: Path
    channel: int
    time_index: int
    position_index: int | None
    extra_indices: dict[str, int]
    z_indices: list[int]
    planes: list[np.ndarray]
    metadata: dict[str, Any]

    @property
    def label(self) -> str:
        pos = "none" if self.position_index is None else str(self.position_index)
        extra = "_".join(f"{k}{v}" for k, v in sorted(self.extra_indices.items()))
        suffix = f"_extra_{extra}" if extra else ""
        return f"{self.file_path.stem}_T{self.time_index}_C{self.channel}_P{pos}{suffix}"


def _axis_order_from_sizes(sizes: dict[str, int]) -> list[str]:
    return list(sizes.keys())


def _selected_indices(axis: str, size: int, requested: list[int] | None) -> list[int]:
    if requested is None:
        return list(range(size))
    bad = [idx for idx in requested if idx < 0 or idx >= size]
    if bad:
        raise IndexError(f"Requested {axis} index outside 0..{size - 1}: {bad}")
    return list(requested)


def _metadata_dict(nd2_file: Any) -> dict[str, Any]:
    metadata: dict[str, Any] = {}
    for attr in ("metadata", "attributes", "experiment", "text_info", "voxel_size"):
        try:
            value = getattr(nd2_file, attr)
            metadata[attr] = repr(value)
        except Exception:
            continue
    return metadata


def _as_lazy_array(nd2_file: Any) -> Any:
    try:
        return nd2_file.to_dask()
    except Exception:
        return nd2_file.asarray()


def _compute_plane(array: Any) -> np.ndarray:
    if hasattr(array, "compute"):
        array = array.compute()
    return np.squeeze(np.asarray(array))


def iter_nd2_plane_series(
    file_path: Path,
    channels: list[int] | None = None,
    time_indices: list[int] | None = None,
    positions: list[int] | None = None,
) -> Iterator[PlaneSeries]:
    """Yield z-stacks grouped by file, channel, time, and position.

    The nd2 package exposes axis sizes from the file itself. This function uses
    those labels to build selectors, so it does not assume the array order is
    ZCYX, TCZYX, or any other fixed convention.
    """

    import nd2

    with nd2.ND2File(file_path) as nd2_file:
        sizes = dict(nd2_file.sizes)
        axes = _axis_order_from_sizes(sizes)
        data = _as_lazy_array(nd2_file)
        metadata = _metadata_dict(nd2_file)
        metadata["sizes"] = sizes
        metadata["axes"] = axes

        t_values = _selected_indices("T", sizes.get("T", 1), time_indices)
        c_values = _selected_indices("C", sizes.get("C", 1), channels)
        pos_axis = next((axis for axis in POSITION_AXES if axis in sizes), None)
        p_values = _selected_indices(pos_axis or "position", sizes.get(pos_axis, 1), positions)
        z_values = list(range(sizes.get("Z", 1)))

        extra_axes = [
            axis for axis in axes if axis not in NON_PLANE_AXES and axis not in ("Y", "X", "S")
        ]
        extra_ranges = [range(sizes[axis]) for axis in extra_axes]

        for t, c, p, extra_values in product(t_values, c_values, p_values, product(*extra_ranges)):
            extra_indices = dict(zip(extra_axes, extra_values))
            planes: list[np.ndarray] = []
            for z in z_values:
                selector: list[Any] = []
                for axis in axes:
                    if axis == "T":
                        selector.append(t)
                    elif axis == "C":
                        selector.append(c)
                    elif axis == "Z":
                        selector.append(z)
                    elif axis == pos_axis:
                        selector.append(p)
                    elif axis in extra_indices:
                        selector.append(extra_indices[axis])
                    elif axis in ("Y", "X", "S"):
                        selector.append(slice(None))
                    else:
                        selector.append(0)
                plane = _compute_plane(data[tuple(selector)])
                if plane.ndim > 2:
                    while plane.ndim > 2:
                        plane = plane.mean(axis=0)
                planes.append(plane.astype(np.float32, copy=False))

            yield PlaneSeries(
                file_path=file_path,
                channel=c,
                time_index=t,
                position_index=p if pos_axis is not None else None,
                extra_indices=extra_indices,
                z_indices=z_values,
                planes=planes,
                metadata=metadata,
            )
