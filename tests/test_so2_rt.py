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
