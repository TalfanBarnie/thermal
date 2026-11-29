import pytest

from tests.test_backfill import FakeStorage
from thermal import licensed


def test_licensed_helpers_stay_under_the_prefix(tmp_path):
    storage = FakeStorage()
    src = tmp_path / "a.bin"
    src.write_bytes(b"coefficients")
    digest = licensed.put(storage, src, "licensed/rttov/coefs/a.bin")
    assert licensed.get(storage, "licensed/rttov/coefs/a.bin", tmp_path / "b.bin") == digest
    for bad in ("raw/x.nc", "products/a.png", "licensed/../raw/x", "index.json"):
        with pytest.raises(ValueError):
            licensed.put(storage, src, bad)
        with pytest.raises(ValueError):
            licensed.get(storage, bad, tmp_path / "c.bin")
