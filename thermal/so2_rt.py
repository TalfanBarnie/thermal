"""Radiative transfer for the SO2 plume work, using RTTOV through its Python wrapper.

RTTOV (EUMETSAT NWP SAF) is licensed separately and is never part of this repository
(SPEC section 20): `pyrttov` is only importable on a workflow runner that has built
RTTOV from the private bucket. Everything here except `simulate` is plain numpy, so the
unit conversions and profile construction are tested without RTTOV.

Interface as documented in the public RTTOV v14 Python wrapper guide (NWPSAF-MO-UD-057):
`Profiles(nprofiles, nlevels, nsurfaces)` with pressure half-levels `PHalf`
[nprofiles][nlevels] and layer variables `T`, `Q`, `SO2` [nprofiles][nlayers];
`Angles` (satzen, satazi, sunzen, sunazi); `NearSurface` [nprofiles][nsurfaces][5];
`Skin` [nprofiles][nsurfaces][9]; `SurfType` [nprofiles][nsurfaces][2];
`SurfGeom` (lat, lon, elevation km); `DateTimes` [nprofiles][6].
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

G = 9.80665  # m s-2
M_AIR = 0.0289644  # kg mol-1
M_H2O = 0.01801528  # kg mol-1
AVOGADRO = 6.02214076e23
DU = 2.6867e20  # molecules m-2 per Dobson unit

# Central wavelengths (um) of the SEVIRI thermal channels, matched to the coefficient
# file's channel wavenumbers at run time rather than assuming a channel numbering.
SEVIRI_IR = {
    "IR_039": 3.92,
    "WV_062": 6.25,
    "WV_073": 7.35,
    "IR_087": 8.70,
    "IR_097": 9.66,
    "IR_108": 10.8,
    "IR_120": 12.0,
    "IR_134": 13.4,
}


def layer_air_column(p_half_hpa: np.ndarray) -> np.ndarray:
    """Molecules of air per m2 in each layer between consecutive half-levels (hPa)."""
    dp = np.diff(np.asarray(p_half_hpa, float)) * 100.0  # Pa, positive downwards
    return dp / (G * M_AIR) * AVOGADRO


def du_to_ppmv(column_du: float, p_half_hpa: np.ndarray, layers: np.ndarray) -> np.ndarray:
    """Layer SO2 mixing ratios (ppmv) that put `column_du` Dobson units, evenly mixed,
    into the layers flagged True in `layers` (other layers get zero)."""
    air = layer_air_column(p_half_hpa)
    layers = np.asarray(layers, bool)
    if not layers.any():
        raise ValueError("no plume layers selected")
    ratio = column_du * DU / air[layers].sum()  # molecules SO2 per molecule air
    out = np.zeros(air.shape)
    out[layers] = ratio * 1e6
    return out


def ppmv_to_du(ppmv: np.ndarray, p_half_hpa: np.ndarray) -> float:
    """Total column (DU) of a layer mixing-ratio profile (ppmv)."""
    return float((np.asarray(ppmv) * 1e-6 * layer_air_column(p_half_hpa)).sum() / DU)


def q_kgkg_to_ppmv(q: np.ndarray) -> np.ndarray:
    """Specific humidity (kg/kg, moist air) to ppmv over moist air."""
    q = np.asarray(q, float)
    return q * (M_AIR / M_H2O) * 1e6 / (1.0 + q * (M_AIR / M_H2O - 1.0))


@dataclass
class Atmosphere:
    """A single column: half-level pressures (hPa, top first), layer T (K) and q (kg/kg)."""

    p_half: np.ndarray
    t: np.ndarray
    q: np.ndarray
    t_skin: float
    t2m: float
    q2m: float
    lat: float = 63.6
    lon: float = -22.6
    surface: str = "sea"
    meta: dict = field(default_factory=dict)

    @property
    def p_full(self) -> np.ndarray:
        return np.sqrt(self.p_half[:-1] * self.p_half[1:])

    def layer_height_km(self) -> np.ndarray:
        """Approximate layer heights (km) from the hypsometric equation."""
        rd = 287.05
        tv = self.t * (1 + 0.61 * self.q)
        dz = rd * tv / G * np.log(self.p_half[1:] / self.p_half[:-1])  # m, per layer
        z_half = np.concatenate([np.cumsum(dz[::-1])[::-1], [0.0]])  # height of half-levels
        return 0.5 * (z_half[:-1] + z_half[1:]) / 1000.0


def subarctic_winter(
    t_surface: float = 276.0, t_skin: float = 279.0, rh_surface: float = 0.8
) -> Atmosphere:
    """A smooth subarctic-winter-like column over the sea off Reykjanes (for testing).

    Temperature falls at 6 K/km to a 220 K tropopause near 9 km, is isothermal to 20 km
    and warms slowly above; water vapour follows the given surface relative humidity with a
    2 km scale height, floored at 3 ppmv. The sea is warmer than the air, as in November.
    """
    # log-spaced above 100 hPa, 25 hPa steps below (about 200-250 m near the surface)
    p_half = np.concatenate([np.geomspace(0.005, 100.0, 30)[:-1], np.arange(100.0, 1000.0, 25.0)])
    p_half = np.append(p_half, 1013.0)
    p_full = np.sqrt(p_half[:-1] * p_half[1:])
    z = 7.0 * np.log(1013.0 / p_full)  # km, scale height 7 km
    t = np.where(z < 9.0, t_surface - 6.0 * z, 220.0)
    t = np.where(z > 20.0, np.minimum(220.0 + 1.5 * (z - 20.0), 270.0), t)
    es = 6.112 * np.exp(17.67 * (t - 273.15) / (t - 29.65))  # hPa, over water
    e = rh_surface * es * np.exp(-z / 2.0)
    q = 0.622 * e / (p_full - 0.378 * e)
    q = np.maximum(q, 3e-6 * M_H2O / M_AIR)
    es0 = 6.112 * np.exp(17.67 * (t_surface - 273.15) / (t_surface - 29.65))
    q2m = 0.622 * rh_surface * es0 / (1013.0 - 0.378 * rh_surface * es0)
    return Atmosphere(p_half, t, q, t_skin=t_skin, t2m=t_surface, q2m=q2m)


@dataclass
class Case:
    """One simulated scene: SO2 (DU), sulphate droplets (OPAC SUSO, kg/kg) and/or liquid
    water cloud (kg/kg, effective diameter um, full cover) in the plume layer."""

    name: str
    so2_du: float = 0.0
    plume_hpa: tuple[float, float] = (850.0, 800.0)  # bottom, top of the plume layer
    satzen: float = 76.5
    satazi: float = 0.0
    suso_kgkg: float = 0.0
    clw_kgkg: float = 0.0
    clw_deff_um: float = 10.0
    t_skin: float | None = None  # override the column's skin temperature
    reference: str | None = None  # case to difference against (default: first clear case)


def plume_layers(atm: Atmosphere, bottom_hpa: float, top_hpa: float) -> np.ndarray:
    return (atm.p_full <= bottom_hpa) & (atm.p_full >= top_hpa)


CHANNEL_ORDER = ("IR_039", "WV_062", "WV_073", "IR_087", "IR_097", "IR_108", "IR_120", "IR_134")


def simulate(
    atm: Atmosphere,
    cases: list[Case],
    coef_file: str,
    aer_file: str | None = None,
    hydro_file: str | None = None,
    apply_reg_limits: bool = True,
    verbose: bool = False,
) -> dict:
    """Run RTTOV for each case; returns BTs (K) by SEVIRI channel name and, per case, the
    change against its reference case.

    Needs pyrttov (only on a runner that built RTTOV). Gas units are ppmv over moist air,
    aerosol and cloud amounts are mass mixing ratios (kg/kg); RTTOV provides the IR sea
    surface emissivity. Aerosol and cloud scattering are switched on only when a case
    needs them (and the optical property file is given)."""
    import pyrttov
    from pyrttov.rttype import gasUnitType

    want_aer = any(c.suso_kgkg > 0 for c in cases)
    want_hydro = any(c.clw_kgkg > 0 for c in cases)
    if want_aer and not aer_file:
        raise ValueError("sulphate cases need the aertable file")
    if want_hydro and not hydro_file:
        raise ValueError("cloud cases need the hydrotable file")

    rt = pyrttov.Rttov()
    rt.FileCoef = coef_file
    if want_aer:
        rt.FileAertable = aer_file
    if want_hydro:
        rt.FileHydrotable = hydro_file
    rt.Options.SO2Data = True
    rt.Options.Aerosols = want_aer
    rt.Options.Hydrometeors = want_hydro
    rt.Options.ApplyRegLimits = apply_reg_limits
    rt.Options.Verbose = verbose
    rt.Options.VerboseWrapper = verbose
    rt.Options.NprofsPerCall = len(cases)
    rt.Options.StoreEmisRefl = True
    rt.loadInst()
    wl = 1e4 / np.asarray(rt.WaveNumbers, float)  # um
    channels = {name: int(np.argmin(abs(wl - w))) for name, w in SEVIRI_IR.items()}

    n, nlev = len(cases), atm.p_half.size
    nlay = nlev - 1
    prof = pyrttov.Profiles(n, nlev, 1)
    prof.GasUnits = gasUnitType("ppmv_wet")
    prof.PHalf = np.tile(atm.p_half, (n, 1))
    prof.T = np.tile(atm.t, (n, 1))
    prof.Q = np.tile(q_kgkg_to_ppmv(atm.q), (n, 1))
    so2 = np.zeros((n, nlay))
    suso = np.zeros((n, nlay))
    clw = np.zeros((n, nlay))
    for i, c in enumerate(cases):
        layers = plume_layers(atm, *c.plume_hpa)
        if c.so2_du > 0:
            so2[i] = du_to_ppmv(c.so2_du, atm.p_half, layers)
        suso[i, layers] = c.suso_kgkg
        clw[i, layers] = c.clw_kgkg
    prof.SO2 = np.maximum(so2, 1e-6)  # tiny background
    if want_aer:
        prof.MmrAer = True
        prof.Suso = suso
    if want_hydro:
        prof.MmrHydro = True
        prof.Clwd = clw
        prof.ClwDeff = np.where(clw > 0, np.array([[c.clw_deff_um] for c in cases]), 0.0)
        prof.HydroFrac = (clw > 0).astype(float)
    prof.Angles = np.array([[c.satzen, c.satazi, 120.0, 0.0] for c in cases])  # night
    q2m_ppmv = float(q_kgkg_to_ppmv(np.array([atm.q2m]))[0])
    prof.NearSurface = np.tile([[[atm.t2m, q2m_ppmv, 5.0, 0.0, 100000.0]]], (n, 1, 1))
    tskin = [c.t_skin if c.t_skin is not None else atm.t_skin for c in cases]
    prof.Skin = np.array([[[ts, 35.0, 0.0, 0.0, 3.0, 5.0, 15.0, 0.1, 0.3]] for ts in tskin])
    surftype = 1 if atm.surface == "sea" else 0  # surftype_sea, ocean water
    prof.SurfType = np.tile([[[surftype, 1]]], (n, 1, 1)).astype(np.int32)
    prof.SurfGeom = np.tile([atm.lat, atm.lon, 0.0], (n, 1))
    prof.DateTimes = np.tile([2024, 11, 21, 3, 5, 0], (n, 1)).astype(np.int32)
    rt.Profiles = prof
    rt.runDirect()
    bt = np.asarray(rt.BtRefl)
    emis = np.asarray(rt.SurfEmis) if hasattr(rt, "SurfEmis") else None
    major = getattr(rt, "RttovMajorVersion", "?")
    minor = getattr(rt, "RttovMinorVersion", "?")
    out = {
        "rttov_version": f"{major}.{minor}",
        "apply_reg_limits": apply_reg_limits,
        "nchannels": int(rt.Nchannels),
        "channel_wavelength_um": {k: round(float(wl[v]), 3) for k, v in channels.items()},
        "cases": [],
    }
    for i, c in enumerate(cases):
        row = {
            "name": c.name,
            "so2_du": c.so2_du,
            "so2_du_check": round(ppmv_to_du(so2[i], atm.p_half), 3),
            "suso_kgkg": c.suso_kgkg,
            "clw_kgkg": c.clw_kgkg,
            "plume_hpa": list(c.plume_hpa),
            "satzen": c.satzen,
            "t_skin": tskin[i],
            "bt": {k: round(float(bt[i, v]), 3) for k, v in channels.items()},
        }
        if emis is not None:
            e = emis.reshape(n, -1)  # one surface
            row["sea_emissivity"] = {k: round(float(e[i, v]), 4) for k, v in channels.items()}
        row["btd_108_087"] = round(row["bt"]["IR_108"] - row["bt"]["IR_087"], 3)
        row["btd_120_108"] = round(row["bt"]["IR_120"] - row["bt"]["IR_108"], 3)
        out["cases"].append(row)
    by_name = {r["name"]: r for r in out["cases"]}
    for c, row in zip(cases, out["cases"], strict=True):
        ref_name = c.reference or next(
            (
                x.name
                for x in cases
                if x.so2_du == 0
                and x.suso_kgkg == 0
                and x.clw_kgkg == 0
                and x.satzen == c.satzen
                and (x.t_skin or atm.t_skin) == (c.t_skin or atm.t_skin)
            ),
            None,
        )
        ref = by_name.get(ref_name)
        if ref is not None:
            row["reference"] = ref_name
            row["dbt"] = {k: round(row["bt"][k] - ref["bt"][k], 3) for k in row["bt"]}
    return out


def summary_table(result: dict) -> str:
    """Plain-text table: per case, BT10.8 - BT8.7, BT12.0 - BT10.8 and the change at
    each thermal channel against the case's reference (K)."""
    cols = ("IR_039", "WV_073", "IR_087", "IR_108", "IR_120", "IR_134")
    head = f"{'case':>26} {'10.8-8.7':>8} {'12-10.8':>8} " + " ".join(f"{c:>7}" for c in cols)
    lines = [f"apply_reg_limits={result['apply_reg_limits']}  (change vs reference, K)", head]
    for row in result["cases"]:
        d = row.get("dbt", {})
        lines.append(
            f"{row['name']:>26} {row['btd_108_087']:8.2f} {row['btd_120_108']:8.2f} "
            + " ".join(f"{d.get(k, float('nan')):7.2f}" for k in cols)
        )
    return "\n".join(lines)


def test_cases() -> list[Case]:
    """No SO2 and 1 to 50 DU at 850-800 hPa (about 1.3-1.9 km) from the RSS view, plus
    the same at 0 deg view and a higher plume (700-600 hPa) for comparison."""
    cases = [Case(f"rss_{du}DU", du) for du in (0, 1, 2, 5, 10, 20, 50)]
    cases += [Case(f"0deg_{du}DU", du, satzen=74.3) for du in (0, 10)]
    cases += [Case(f"rss_high_{du}DU", du, plume_hpa=(700.0, 600.0)) for du in (10,)]
    return cases


def sounding_cases() -> list[Case]:
    """Scenarios for the Keflavik 21 Nov 2024 00 UTC column, RSS view (76.5 deg):
    SO2 at three heights (inside the moist boundary layer 900-850 hPa, about 0.9-1.4 km;
    just above the inversion 820-780 hPa, 1.7-2.1 km; 750-700 hPa, 2.4-2.9 km), sulphate
    droplets and thin liquid water cloud in the boundary-layer plume, one mixture, and
    sea skin temperatures 277 and 281 K around the 279 K default."""
    low, mid, high = (900.0, 850.0), (820.0, 780.0), (750.0, 700.0)
    cases = [Case("clear")]
    cases += [Case(f"so2_low_{du}DU", du, low) for du in (5, 10, 20, 50, 100, 200, 500)]
    cases += [Case(f"so2_mid_{du}DU", du, mid) for du in (10, 50, 200)]
    cases += [Case(f"so2_high_{du}DU", du, high) for du in (10, 50, 200)]
    cases += [Case(f"suso_low_{m:.0e}", 0.0, low, suso_kgkg=m) for m in (1e-8, 1e-7, 1e-6, 1e-5)]
    cases += [Case(f"clw_low_{m:.0e}", 0.0, low, clw_kgkg=m) for m in (1e-6, 1e-5, 1e-4)]
    cases += [Case("so2_50DU+suso_1e-6", 50.0, low, suso_kgkg=1e-6)]
    cases += [Case(f"clear_tskin_{t:.0f}", t_skin=t) for t in (277.0, 281.0)]
    cases += [Case(f"so2_low_50DU_tskin_{t:.0f}", 50.0, low, t_skin=t) for t in (277.0, 281.0)]
    return cases


def run_experiments(sonde_csv: str, coef_dir: str, t_skin: float = 279.0) -> dict:
    """The SO2 / sulphate / cloud experiments on a sounding column (RSS view), with the
    regression-limit clipping on and off, plus wind against height. Needs pyrttov."""
    import os

    from . import sounding

    sonde = sounding.parse_wyoming_csv(sonde_csv)
    atm = sounding.to_atmosphere(sonde, t_skin=t_skin)
    coef = os.path.join(coef_dir, "rttov13pred54L", "rtcoef_msg_4_seviri_7gas.dat")
    aer = os.path.join(coef_dir, "aertable_visir", "rttov_aertable_msg_4_seviri_opac.dat")
    hydro = os.path.join(coef_dir, "hydrotable_visir", "rttov_hydrotable_msg_4_seviri.dat")
    cases = sounding_cases()
    runs = [simulate(atm, cases, coef, aer, hydro, apply_reg_limits=a) for a in (True, False)]
    z = atm.layer_height_km()
    layers = {}
    for name, (bottom, top) in {
        "low": (900.0, 850.0),
        "mid": (820.0, 780.0),
        "high": (750.0, 700.0),
    }.items():
        m = plume_layers(atm, bottom, top)
        layers[name] = {
            "hpa": [bottom, top],
            "height_km": [round(float(z[m].min()), 2), round(float(z[m].max()), 2)],
            "t_k": round(float(atm.t[m].mean()), 1),
        }
    heights = np.arange(200.0, 3200.0, 200.0)
    wind = sounding.wind_profile(sonde, heights)
    return {
        "column": {
            "levels": int(atm.p_half.size),
            "t2m": round(atm.t2m, 2),
            "t_skin": atm.t_skin,
            "plume_layers": layers,
            **atm.meta,
        },
        "wind": [
            {
                "z_m": int(h),
                "from_deg": round(float(d), 0),
                "towards_deg": round(float((d + 180) % 360), 0),
                "speed": round(float(s), 1),
            }
            for h, d, s in zip(heights, wind["from_deg"], wind["speed"], strict=True)
        ],
        "runs": runs,
    }


def main(argv: list[str] | None = None) -> int:
    import argparse
    import json

    ap = argparse.ArgumentParser(description="RTTOV SO2 plume experiments on a sounding")
    ap.add_argument("--sonde", required=True, help="Wyoming CSV sounding file")
    ap.add_argument("--coef-dir", required=True, help="the rtcoef_rttov14 directory")
    ap.add_argument("--t-skin", type=float, default=279.0)
    args = ap.parse_args(argv)
    with open(args.sonde) as fh:
        result = run_experiments(fh.read(), args.coef_dir, args.t_skin)
    print(json.dumps({k: v for k, v in result.items() if k != "runs"}, indent=1))
    for run in result["runs"]:
        print(summary_table(run))
    print(json.dumps(result["runs"], indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
