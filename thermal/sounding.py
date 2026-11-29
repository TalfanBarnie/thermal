"""Radiosonde profiles (University of Wyoming upper-air archive, CSV) as RTTOV columns.

The archive's CSV has one row per reported level with pressure (hPa), geopotential
height (m), temperature and dew point (C), mixing ratio (g/kg) and wind. Example:
https://weather.uwyo.edu/wsgi/sounding?datetime=2024-11-21%2000:00:00&id=04018&type=TEXT:CSV
(Keflavik, WMO 04018).
"""

from __future__ import annotations

import csv
import io

import numpy as np

from .so2_rt import M_AIR, M_H2O, Atmosphere, subarctic_winter

WYOMING_URL = (
    "https://weather.uwyo.edu/wsgi/sounding?datetime={date}%20{hour:02d}:00:00"
    "&id={station}&src=UNKNOWN&type=TEXT:CSV"
)


def _num(value: str) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def parse_wyoming_csv(text: str) -> dict[str, np.ndarray]:
    """Columns as arrays, ordered by decreasing pressure, duplicates and gaps removed."""
    reader = csv.DictReader(io.StringIO(text))
    cols = {"p": [], "z": [], "t": [], "w": [], "wdir": [], "wspd": [], "lat": [], "lon": []}
    names = {
        "p": "pressure_hPa",
        "z": "geopotential height_m",
        "t": "temperature_C",
        "w": "mixing ratio_g/kg",
        "wdir": "wind direction_degree",
        "wspd": "wind speed_m/s",
        "lat": "latitude",
        "lon": "longitude",
    }
    for row in reader:
        row = {(k or "").strip(): (v or "").strip() for k, v in row.items()}
        for key, name in names.items():
            cols[key].append(_num(row.get(name)))
    out = {k: np.asarray(v, float) for k, v in cols.items()}
    good = np.isfinite(out["p"]) & np.isfinite(out["t"]) & np.isfinite(out["w"])
    out = {k: v[good] for k, v in out.items()}
    order = np.argsort(-out["p"], kind="stable")
    out = {k: v[order] for k, v in out.items()}
    keep = np.concatenate([[True], np.diff(out["p"]) < 0])  # strictly decreasing pressure
    return {k: v[keep] for k, v in out.items()}


def to_atmosphere(sonde: dict[str, np.ndarray], t_skin: float) -> Atmosphere:
    """An RTTOV column from a sounding: half-levels every 10 hPa from the surface to 100
    hPa, 5 hPa to the sounding top, then log-spaced to 0.005 hPa with climatological
    temperature (blended to the sounding's top value) and a 3 ppmv water floor."""
    p, t = sonde["p"], sonde["t"] + 273.15
    w = sonde["w"] / 1000.0  # kg/kg dry
    q = w / (1.0 + w)  # specific humidity
    p_sfc, p_top = float(p[0]), float(p[-1])
    upper = np.geomspace(0.005, p_top, 16)[:-1]
    middle = np.arange(np.ceil(p_top / 5.0) * 5.0, 100.0, 5.0)
    lower = np.arange(100.0, p_sfc, 10.0)
    p_half = np.concatenate([upper, [p_top], middle[middle > p_top], lower[lower > middle[-1]]])
    p_half = np.unique(np.append(p_half[p_half < p_sfc - 2.0], p_sfc))
    p_full = np.sqrt(p_half[:-1] * p_half[1:])

    logp = np.log(p[::-1])  # increasing for np.interp
    t_lay = np.interp(np.log(p_full), logp, t[::-1])
    q_lay = np.interp(np.log(p_full), logp, q[::-1])
    above = p_full < p_top
    if above.any():
        clim = subarctic_winter()
        t_clim = np.interp(np.log(p_full), np.log(clim.p_full), clim.t)
        t_clim_top = float(np.interp(np.log(p_top), np.log(clim.p_full), clim.t))
        blend = np.sqrt(p_full / p_top)  # 1 at the sounding top, -> 0 aloft
        t_lay[above] = (t_clim + (t[-1] - t_clim_top) * blend)[above]
    q_floor = 3e-6 * M_H2O / M_AIR
    q_lay = np.maximum(q_lay, q_floor)
    return Atmosphere(
        p_half=p_half,
        t=t_lay,
        q=q_lay,
        t_skin=t_skin,
        t2m=float(t[0]),
        q2m=float(q[0]),
        lat=float(np.nanmean(sonde["lat"][:10])) if np.isfinite(sonde["lat"][:10]).any() else 63.97,
        lon=float(np.nanmean(sonde["lon"][:10])) if np.isfinite(sonde["lon"][:10]).any() else -22.6,
        meta={"source": "radiosonde", "p_top_hpa": p_top, "n_levels": int(p.size)},
    )


def wind_profile(sonde: dict[str, np.ndarray], heights_m: np.ndarray) -> dict[str, np.ndarray]:
    """Wind direction (from, degrees) and speed interpolated to the given heights, using
    vector averaging so that directions near north interpolate correctly."""
    z, d, s = sonde["z"], np.radians(sonde["wdir"]), sonde["wspd"]
    ok = np.isfinite(z) & np.isfinite(d) & np.isfinite(s)
    u, v = -s[ok] * np.sin(d[ok]), -s[ok] * np.cos(d[ok])
    zi = np.asarray(heights_m, float)
    ui, vi = np.interp(zi, z[ok], u), np.interp(zi, z[ok], v)
    return {
        "height_m": zi,
        "from_deg": (np.degrees(np.arctan2(-ui, -vi)) + 360.0) % 360.0,
        "speed": np.hypot(ui, vi),
    }
