"""RGB composites and brightness temperature difference maps from a level 1.5 cutout.

The Ash RGB follows the EUMETSAT recipe for SEVIRI:
    red   = BT12.0 - BT10.8   over -4 .. +2 K
    green = BT10.8 - BT8.7    over -4 .. +5 K
    blue  = BT10.8            over 243 .. 303 K   (all with gamma 1)
Ash appears red/magenta, SO2 bright green (SO2 absorbs at 8.7 um, raising BT10.8 - BT8.7),
thick ice cloud dark brown/black, thin cirrus dark blue, clear land/sea pale blue/pink.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import xarray as xr
from PIL import Image

from . import geo
from .features import brightness_temperature, platform_of

ASH_RGB = (
    ("IR_120", "IR_108", -4.0, 2.0),  # red: BT12.0 - BT10.8
    ("IR_108", "IR_087", -4.0, 5.0),  # green: BT10.8 - BT8.7
    ("IR_108", None, 243.0, 303.0),  # blue: BT10.8
)


def brightness_temperatures(nc_path: Path, sat: dict[str, Any]) -> dict[str, Any]:
    """BTs of the thermal channels plus lat/lon, with north at the top of the arrays."""
    with xr.open_dataset(nc_path, decode_times=False) as ds:
        ds.load()
        platform = platform_of(ds)
        lat, lon, _ = geo.geolocate(ds)
        inv = {v: k for k, v in sat["variable_map"].items()}
        bt = {}
        for ch in ("WV_062", "WV_073", "IR_087", "IR_097", "IR_108", "IR_120", "IR_134"):
            var = inv.get(ch)
            if var in ds.variables:
                bt[ch] = brightness_temperature(np.asarray(ds[var].values, float), platform, ch)
    flip = np.nanmean(lat[0]) < np.nanmean(lat[-1])
    if flip:
        lat, lon = lat[::-1], lon[::-1]
        bt = {k: v[::-1] for k, v in bt.items()}
    return {"bt": bt, "lat": lat, "lon": lon, "platform": platform}


def ash_rgb(bt: dict[str, np.ndarray]) -> np.ndarray:
    """(rows, cols, 3) uint8 Ash RGB; pixels missing any input are dark grey."""
    planes = []
    for a, b, lo, hi in ASH_RGB:
        v = bt[a] - bt[b] if b else bt[a]
        planes.append(np.clip((v - lo) / (hi - lo), 0.0, 1.0))
    rgb = np.stack(planes, axis=-1)
    bad = ~np.all(np.isfinite(rgb), axis=-1)
    out = (np.nan_to_num(rgb) * 255).round().astype(np.uint8)
    out[bad] = (60, 60, 60)
    return out


def diverging(values: np.ndarray, vmin: float, vmax: float) -> np.ndarray:
    """Blue - white - red map for a difference field centred on zero (NaN dark grey)."""
    v = np.asarray(values, float)
    nan = ~np.isfinite(v)
    v = np.nan_to_num(v)
    t = np.where(v >= 0, np.clip(v / vmax, 0, 1), -np.clip(v / vmin, 0, 1))
    rgb = np.empty(v.shape + (3,))
    pos, neg = t >= 0, t < 0
    rgb[pos] = np.stack([np.ones(pos.sum()), 1 - t[pos], 1 - t[pos]], -1)  # white -> red
    rgb[neg] = np.stack([1 + t[neg], 1 + t[neg], np.ones(neg.sum())], -1)  # white -> blue
    out = (rgb * 255).round().astype(np.uint8)
    out[nan] = (60, 60, 60)
    return out


def grey(values: np.ndarray, vmin: float, vmax: float) -> np.ndarray:
    """Greyscale, cold = white (the usual IR convention)."""
    v = np.clip((vmax - np.asarray(values, float)) / (vmax - vmin), 0, 1)
    nan = ~np.isfinite(v)
    out = np.repeat((np.nan_to_num(v) * 255).round().astype(np.uint8)[..., None], 3, -1)
    out[nan] = (60, 60, 60)
    return out


def nearest_pixel(lat: np.ndarray, lon: np.ndarray, plat: float, plon: float):
    d = (lat - plat) ** 2 + ((lon - plon) * np.cos(np.radians(plat))) ** 2
    d = np.where(np.isfinite(d), d, np.inf)
    return np.unravel_index(int(np.argmin(d)), d.shape)


def save(rgb: np.ndarray, path: Path, scale: int = 4, mark: tuple[int, int] | None = None):
    """Upscale (nearest) and write a PNG, with an optional hollow magenta ring at `mark`."""
    img = Image.fromarray(rgb, mode="RGB").resize(
        (rgb.shape[1] * scale, rgb.shape[0] * scale), Image.NEAREST
    )
    if mark is not None:
        from PIL import ImageDraw

        r, c = mark
        cx, cy = (c + 0.5) * scale, (r + 0.5) * scale
        ImageDraw.Draw(img).ellipse(
            (cx - 3 * scale, cy - 3 * scale, cx + 3 * scale, cy + 3 * scale),
            outline=(255, 0, 255),
            width=2,
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path, optimize=True)
    return path


def render_all(
    nc_path: Path,
    sat: dict[str, Any],
    out_dir: Path,
    mark_latlon: tuple[float, float] | None,
    reference_nc: Path | None = None,
) -> dict[str, Path]:
    """Ash RGB, BT10.8 - BT8.7, BT12.0 - BT10.8 and BT7.3 PNGs; returns {name: path}.

    BT10.8 - BT8.7 is also drawn on a sequential 2 to 10 K scale ("so2"): at the large
    view angles over Iceland the clear-sky difference is already about 4 K, which
    saturates the standard scale. With `reference_nc` (the same scene at a quiet time
    on the same grid), the change in BT10.8 - BT8.7 against it is drawn too.
    """
    d = brightness_temperatures(nc_path, sat)
    bt = d["bt"]
    from . import render

    btd = bt["IR_108"] - bt["IR_087"]
    extra = {"btd_108_087_so2": render.colormap((btd - 2.0) / 8.0)}
    if reference_nc is not None:
        ref = brightness_temperatures(reference_nc, sat)["bt"]
        if ref["IR_108"].shape == btd.shape:
            extra["dbtd_108_087_vs_ref"] = diverging(
                btd - (ref["IR_108"] - ref["IR_087"]), -6.0, 6.0
            )
    mark = nearest_pixel(d["lat"], d["lon"], *mark_latlon) if mark_latlon else None
    out = {
        "ash_rgb": save(ash_rgb(bt), out_dir / "ash_rgb.png", mark=mark),
        "btd_108_087": save(
            diverging(bt["IR_108"] - bt["IR_087"], -5.0, 5.0),
            out_dir / "btd_108_087.png",
            mark=mark,
        ),
        "btd_120_108": save(
            diverging(bt["IR_120"] - bt["IR_108"], -3.0, 3.0),
            out_dir / "btd_120_108.png",
            mark=mark,
        ),
        "bt_073": save(grey(bt["WV_073"], 225.0, 260.0), out_dir / "bt_073.png", mark=mark),
    }
    for name, rgb in extra.items():
        out[name] = save(rgb, out_dir / f"{name}.png", mark=mark)
    return out


def summary(nc_path: Path, sat: dict[str, Any], box: tuple[float, float, float, float]):
    """Mean and extreme BT differences inside a lat/lon box (N, S, W, E), for the log."""
    d = brightness_temperatures(nc_path, sat)
    bt, lat, lon = d["bt"], d["lat"], d["lon"]
    n, s, w, e = box
    m = (lat <= n) & (lat >= s) & (lon >= w) & (lon <= e)
    out = {"n_pixels": int(m.sum())}
    for name, v in {
        "btd_108_087": bt["IR_108"] - bt["IR_087"],
        "btd_120_108": bt["IR_120"] - bt["IR_108"],
        "bt_108": bt["IR_108"],
        "bt_073": bt["WV_073"],
    }.items():
        x = v[m & np.isfinite(v)]
        out[name] = (
            {
                "mean": round(float(x.mean()), 2),
                "min": round(float(x.min()), 2),
                "max": round(float(x.max()), 2),
            }
            if x.size
            else None
        )
    return out
