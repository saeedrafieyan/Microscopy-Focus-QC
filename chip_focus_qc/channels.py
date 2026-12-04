"""What each channel is, read from the file's own metadata.

For every channel: transmitted light (brightfield / phase / DIC) or fluorescence, the colour it
is shown in, and whether it is a nuclear stain (DAPI / Hoechst). The microscope stores this in
the file (ND2: modality, colour, excitation/emission wavelengths; OME-TIFF: illumination,
contrast method, colour, wavelengths; ImageJ TIFF: channel colours). The channel *name* is used
only when the file says nothing, so any naming (``TRTC_SD_Chips``, ``C1``, ``Myo``) works.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

# Name fallbacks (only when the file has no metadata for a channel).
_NAME_COLORS = (
    (("dapi", "hoechst", "blue", "405", "bfp"), (0.0, 0.35, 1.0)),
    (("fitc", "gfp", "488", "myosin", "green", "alexa 488", "af488", "yfp"), (0.0, 1.0, 0.0)),
    (("tritc", "trtc", "cy3", "rfp", "mcherry", "561", "568", "594", "red", "texas", "tdtomato"), (1.0, 0.0, 0.0)),
    (("cy5", "647", "far red", "640", "far-red"), (1.0, 0.0, 1.0)),
)
_NUCLEAR_KEYS = ("dapi", "hoechst", "nuc", "405")
_TRANSMITTED_MODES = ("brightfield", "phasecontrast", "phase", "dic", "diascopic", "darkfield",
                      "transmitted", "hoffman", "oblique")


@dataclass(frozen=True)
class ChannelInfo:
    transmitted: bool
    color: tuple[float, float, float] | None  # None = grey
    nuclear: bool = False
    excitation_nm: float | None = None
    emission_nm: float | None = None
    source: str = "name"  # "file" when the microscope metadata decided

    def as_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "ChannelInfo":
        c = d.get("color")
        return cls(transmitted=bool(d.get("transmitted")), color=tuple(c) if c else None,
                   nuclear=bool(d.get("nuclear")), excitation_nm=d.get("excitation_nm"),
                   emission_nm=d.get("emission_nm"), source=str(d.get("source", "file")))


def from_name(name: str) -> ChannelInfo:
    n = name.lower()
    color = None
    for keys, rgb in _NAME_COLORS:
        if any(k in n for k in keys):
            color = rgb
            break
    return ChannelInfo(transmitted=color is None, color=color,
                       nuclear=color is not None and any(k in n for k in _NUCLEAR_KEYS))


def wavelength_color(emission_nm: float | None) -> tuple[float, float, float] | None:
    if not emission_nm:
        return None
    if emission_nm < 490:
        return (0.0, 0.35, 1.0)
    if emission_nm < 560:
        return (0.0, 1.0, 0.0)
    if emission_nm < 650:
        return (1.0, 0.0, 0.0)
    return (1.0, 0.0, 1.0)


def _normalise_color(rgb) -> tuple[float, float, float] | None:
    """0..255 or 0..1 RGB -> 0..1 with the brightest component at 1; None for black/white/grey."""

    try:
        v = np.asarray(rgb, dtype=np.float64)[:3]
    except Exception:
        return None
    if v.size < 3 or v.max() <= 0:
        return None
    v = v / v.max()
    if v.max() - v.min() < 0.15:
        return None
    return tuple(float(x) for x in v)


def _nuclear(excitation_nm, emission_nm, name: str) -> bool:
    if excitation_nm or emission_nm:
        # DAPI / Hoechst: UV excitation (~350-405 nm), blue emission (~440-470 nm).
        return bool((excitation_nm and excitation_nm <= 410) or (emission_nm and emission_nm <= 475))
    return any(k in name.lower() for k in _NUCLEAR_KEYS)


def _make(name: str, transmitted: bool | None, color, ex, em) -> ChannelInfo:
    fallback = from_name(name)
    if transmitted is None:
        if color is not None or ex or em:
            transmitted = False
        else:
            return fallback
    if transmitted:
        return ChannelInfo(True, None, False, ex, em, "file")
    color = color or wavelength_color(em) or wavelength_color(ex and ex + 25) or fallback.color or (0.0, 1.0, 0.0)
    return ChannelInfo(False, color, _nuclear(ex, em, name), ex, em, "file")


def _num(v) -> float | None:
    try:
        f = float(v)
        return f if f > 0 else None
    except (TypeError, ValueError):
        return None


# --------------------------------------------------------------------------- ND2


def nd2_channel_info(nd2_file: Any, names: list[str]) -> dict[str, ChannelInfo]:
    try:
        chans = list(nd2_file.metadata.channels or [])
    except Exception:
        chans = []
    if len(chans) != len(names):
        return {n: from_name(n) for n in names}
    out = {}
    for name, ch in zip(names, chans):
        transmitted = None
        try:
            flags = [str(f).lower() for f in (ch.microscope.modalityFlags or [])]
            if any("fluorescence" in f for f in flags):
                transmitted = False
            elif any(any(m in f for m in _TRANSMITTED_MODES) for f in flags):
                transmitted = True
        except Exception:
            pass
        color = ex = em = None
        try:
            c = ch.channel.color
            color = _normalise_color((c.r, c.g, c.b))
        except Exception:
            pass
        try:
            ex, em = _num(ch.channel.excitationLambdaNm), _num(ch.channel.emissionLambdaNm)
        except Exception:
            pass
        out[name] = _make(name, transmitted, color, ex, em)
    return out


# --------------------------------------------------------------------------- TIFF


def _ome_color(value) -> tuple[float, float, float] | None:
    try:
        v = int(value) & 0xFFFFFFFF  # signed RGBA integer
    except (TypeError, ValueError):
        return None
    return _normalise_color(((v >> 24) & 255, (v >> 16) & 255, (v >> 8) & 255))


def tiff_channel_info(tif: Any, names: list[str], rgb: bool) -> dict[str, ChannelInfo]:
    if rgb and len(names) == 3:
        return {n: ChannelInfo(False, c, False, source="file")
                for n, c in zip(names, ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)))}
    out = {n: from_name(n) for n in names}
    try:
        if tif.is_ome:
            chans = re.findall(r"<(?:\w+:)?Channel\b([^>]*)>", tif.ome_metadata or "")
            if len(chans) == len(names):
                for name, attrs in zip(names, chans):
                    a = dict(re.findall(r'(\w+)="([^"]*)"', attrs))
                    mode = (a.get("IlluminationType", "") + " " + a.get("ContrastMethod", "")).lower()
                    transmitted = None
                    if "epifluorescence" in mode or "fluorescence" in mode:
                        transmitted = False
                    elif "transmitted" in mode or any(m in mode for m in _TRANSMITTED_MODES):
                        transmitted = True
                    color = _ome_color(a["Color"]) if "Color" in a else None
                    ex, em = _num(a.get("ExcitationWavelength")), _num(a.get("EmissionWavelength"))
                    out[name] = _make(name, transmitted, color, ex, em)
                return out
    except Exception:
        pass
    try:
        luts = (tif.imagej_metadata or {}).get("LUTs")
        if luts is not None and len(luts) == len(names):
            colors = [_normalise_color(np.asarray(lut)[:, -1]) for lut in luts]
            if any(c is not None for c in colors):
                for name, c in zip(names, colors):
                    # Grey next to coloured channels = brightfield, as in Fiji's Merge Channels.
                    out[name] = (ChannelInfo(False, c, _nuclear(None, None, name), source="file") if c
                                 else ChannelInfo(True, None, False, source="file"))
    except Exception:
        pass
    return out


# --------------------------------------------------------------------------- lookups


def info_for(name: str, infos: dict | None = None) -> ChannelInfo:
    if infos and name in infos:
        i = infos[name]
        return i if isinstance(i, ChannelInfo) else ChannelInfo.from_dict(i)
    return from_name(name)


def infos_to_json(infos: dict[str, ChannelInfo]) -> dict:
    return {n: i.as_dict() for n, i in (infos or {}).items()}


def infos_from_json(data: dict | None) -> dict[str, ChannelInfo]:
    out = {}
    for n, d in (data or {}).items():
        try:
            out[n] = ChannelInfo.from_dict(d)
        except Exception:
            continue
    return out
