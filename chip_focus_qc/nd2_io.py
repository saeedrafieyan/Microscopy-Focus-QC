from __future__ import annotations

import re
from dataclasses import dataclass, field as _field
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


#: Nikon NIS already-focused outputs: "... - Focused EDF Document", "... - FocusedDoc",
#: "... focused". The look-behind keeps words like "unfocused" from matching.
_ALREADY_FOCUSED_RE = re.compile(r"(?<![a-z])focused", re.IGNORECASE)


def is_already_focused(path: Path) -> bool:
    """True for Nikon NIS 'Focused EDF Document' / 'FocusedDoc' outputs (already fused)."""

    return bool(_ALREADY_FOCUSED_RE.search(Path(path).name))


@dataclass(slots=True)
class ND2Field:
    """One field of view (time point / position) with all its channels.

    ``load_channel(c)`` returns a [Z, Y, X] stack in the file's dtype (float32 for RGB); it is only valid while
    the generator that produced this field has not advanced.
    """

    file_path: Path
    time_index: int
    position_index: int | None
    extra_indices: dict[str, int]
    channel_names: list[str]
    num_z: int
    pixel_size_um: float | None
    source_dtype: str
    multi_time: bool
    multi_position: bool
    num_times: int = 1
    num_positions: int = 1
    _loader: Any = None
    #: What each channel is (name -> channels.ChannelInfo), read from the file's metadata.
    channel_info: dict = _field(default_factory=dict)

    def load_channel(self, c: int, progress=None) -> np.ndarray:
        """``progress(done, total)`` is called per plane read (when the loader supports it)."""

        if progress is not None:
            import inspect

            if "progress" in inspect.signature(self._loader).parameters:
                return self._loader(c, progress=progress)
        return self._loader(c)

    @property
    def base_name(self) -> str:
        parts = [self.file_path.stem.strip()]
        # 1-based, spelled out: users read "Pos2" as "the second position".
        if self.multi_time:
            parts.append(f"Time{self.time_index + 1}")
        if self.multi_position:
            parts.append(f"Pos{(self.position_index or 0) + 1}")
        for k, v in sorted(self.extra_indices.items()):
            parts.append(f"{k}{v}")
        return "_".join(parts)


def _channel_names(nd2_file: Any, count: int) -> list[str]:
    names: list[str] = []
    try:
        for ch in nd2_file.metadata.channels or []:
            names.append(str(ch.channel.name).strip() or f"C{len(names)}")
    except Exception:
        names = []
    if len(names) != count:
        names = [f"C{i}" for i in range(count)]
    # Keep names unique so output files never collide.
    seen: dict[str, int] = {}
    unique = []
    for n in names:
        seen[n] = seen.get(n, 0) + 1
        unique.append(n if seen[n] == 1 else f"{n}{seen[n]}")
    return unique


def iter_nd2_fields(file_path: Path) -> Iterator[ND2Field]:
    """Yield every field of view in an ND2 file with channels grouped together."""

    import nd2

    with nd2.ND2File(file_path) as nd2_file:
        sizes = dict(nd2_file.sizes)
        axes = list(sizes.keys())
        data = _as_lazy_array(nd2_file)
        n_c = sizes.get("C", 1)
        names = _channel_names(nd2_file, n_c)
        from chip_focus_qc.channels import nd2_channel_info

        info = nd2_channel_info(nd2_file, names)
        try:
            pixel = float(nd2_file.voxel_size().x) or None
        except Exception:
            pixel = None
        pos_axis = next((axis for axis in POSITION_AXES if axis in sizes), None)
        extra_axes = [a for a in axes if a not in NON_PLANE_AXES and a not in ("Y", "X", "S")]
        n_z = sizes.get("Z", 1)

        for t in range(sizes.get("T", 1)):
            for p in range(sizes.get(pos_axis, 1) if pos_axis else 1):
                for extra_values in product(*[range(sizes[a]) for a in extra_axes]):
                    extra = dict(zip(extra_axes, extra_values))

                    def _load(c: int, progress=None, t=t, p=p, extra=extra) -> np.ndarray:
                        planes = []
                        for z in range(n_z):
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
                                elif axis in extra:
                                    selector.append(extra[axis])
                                elif axis in ("Y", "X", "S"):
                                    selector.append(slice(None))
                                else:
                                    selector.append(0)
                            plane = _compute_plane(data[tuple(selector)])
                            while plane.ndim > 2:  # RGB 'S' axis -> luminance
                                plane = plane.mean(axis=-1 if plane.shape[-1] <= 4 else 0, dtype=np.float32)
                            planes.append(plane)
                            if progress is not None:
                                progress(z + 1, n_z)
                        # Native dtype (uint16): half the memory of float32 for large stacks.
                        return np.stack(planes, axis=0)

                    yield ND2Field(
                        file_path=Path(file_path), time_index=t,
                        position_index=p if pos_axis else None, extra_indices=extra,
                        channel_names=names, channel_info=info, num_z=n_z, pixel_size_um=pixel,
                        source_dtype=str(nd2_file.dtype), multi_time=sizes.get("T", 1) > 1,
                        multi_position=bool(pos_axis) and sizes.get(pos_axis, 1) > 1,
                        num_times=sizes.get("T", 1), num_positions=sizes.get(pos_axis, 1) if pos_axis else 1,
                        _loader=_load,
                    )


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
