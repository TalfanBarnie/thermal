import numpy as np
import pytest

from thermal import so2_rt


def test_du_round_trip_and_magnitude():
    atm = so2_rt.subarctic_winter()
    layers = so2_rt.plume_layers(atm, 850.0, 800.0)
    assert layers.sum() >= 1
    ppmv = so2_rt.du_to_ppmv(10.0, atm.p_half, layers)
    assert so2_rt.ppmv_to_du(ppmv, atm.p_half) == pytest.approx(10.0, rel=1e-9)
    # 10 DU spread over ~50 hPa is a fraction of a ppmv (~0.25 ppmv)
    assert 0.1 < ppmv[layers].max() < 1.0
    assert np.all(ppmv[~layers] == 0)


def test_whole_atmosphere_air_column():
    # about 2.15e29 molecules m-2 for a 1013 hPa surface
    p_half = np.array([0.0, 1013.25])
    assert so2_rt.layer_air_column(p_half)[0] == pytest.approx(2.15e29, rel=0.01)


def test_humidity_units():
    # 1 g/kg is about 1600 ppmv over moist air
    assert so2_rt.q_kgkg_to_ppmv(np.array([1e-3]))[0] == pytest.approx(1606, rel=0.01)


def test_subarctic_winter_profile_is_sane():
    atm = so2_rt.subarctic_winter()
    assert atm.p_half[0] < atm.p_half[-1] == 1013.0  # top first, surface last
    assert atm.t.size == atm.q.size == atm.p_half.size - 1
    z = atm.layer_height_km()
    assert z[-1] < 0.2 and 40 < z[0] < 90  # bottom layer near the surface, top layer high
    assert 260 < atm.t[-1] < 280 and atm.t.min() >= 215
    assert atm.q[-1] > 1e-3 and atm.q[0] < 1e-5
    plume = so2_rt.plume_layers(atm, 850.0, 800.0)
    assert 1.0 < z[plume].mean() < 2.2  # 850-800 hPa is roughly 1.3-1.9 km


def test_test_cases_have_a_reference_for_each_view():
    cases = so2_rt.test_cases()
    zero_views = {c.satzen for c in cases if c.so2_du == 0}
    assert {c.satzen for c in cases} <= zero_views


def test_sounding_reader_and_column(tmp_path):
    from thermal import sounding

    text = (
        "time,longitude,latitude,pressure_hPa,geopotential height_m,temperature_C,"
        "dew point temperature_C,ice point temperature_C,relative humidity_%,"
        "humidity wrt ice_%,mixing ratio_g/kg,wind direction_degree,wind speed_m/s\n"
    )
    levels = [  # p, z, T, w, wdir, wspd
        (1020.0, 40, -4.0, 1.5, 10, 6),
        (1020.0, 41, -4.0, 1.5, 10, 6),  # duplicate pressure, dropped
        (900.0, 1000, -12.0, 1.4, 355, 12),
        (850.0, 1450, -15.5, 0.8, 0, 16),
        (800.0, 1900, -15.5, 0.1, 5, 12),
        (500.0, 5300, -35.0, 0.05, 350, 18),
        (100.0, 15900, -63.0, 0.002, 320, 26),
        (30.0, 22700, -76.0, 0.002, 320, 24),
    ]
    for p, z, t, w, d, s in levels:
        text += f"2024-11-20 23:00:00,-22.61,63.97,{p},{z},{t},,,,,{w},{d},{s}\n"
    sonde = sounding.parse_wyoming_csv(text)
    assert sonde["p"].size == 7 and np.all(np.diff(sonde["p"]) < 0)
    atm = sounding.to_atmosphere(sonde, t_skin=279.0)
    assert atm.p_half[-1] == 1020.0 and atm.p_half[0] == pytest.approx(0.005)
    assert np.all(np.diff(atm.p_half) > 0)
    assert atm.t2m == pytest.approx(269.15) and atm.t_skin == 279.0
    # interpolated in log-pressure inside the sounding, blended to climatology above
    i = int(np.argmin(abs(atm.p_full - 850.0)))
    assert atm.t[i] == pytest.approx(257.65, abs=0.6)
    assert np.all(atm.t > 150) and np.all(atm.q > 0)
    wind = sounding.wind_profile(sonde, np.array([1000.0, 1450.0]))
    assert wind["from_deg"][0] == pytest.approx(355, abs=1)
    assert wind["from_deg"][1] == pytest.approx(0, abs=1) or wind["from_deg"][1] > 359


def test_sounding_cases_have_references():
    cases = so2_rt.sounding_cases()
    names = [c.name for c in cases]
    assert len(names) == len(set(names))
    assert any(c.suso_kgkg > 0 for c in cases) and any(c.clw_kgkg > 0 for c in cases)
    for c in cases:  # every case has a clear case with the same view and skin temperature
        assert (
            any(
                x.so2_du == 0 and x.suso_kgkg == 0 and x.clw_kgkg == 0 and x.t_skin == c.t_skin
                for x in cases
            )
            or c.t_skin is None
        )
