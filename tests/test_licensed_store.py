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


def test_licensed_cli_is_source_then_destination(tmp_path, monkeypatch):
    from thermal import cli

    storage = FakeStorage()
    monkeypatch.setattr(cli, "Storage", lambda settings: storage)
    monkeypatch.setattr(cli.config, "load_settings", lambda: None)
    src = tmp_path / "coefs.tar.xz"
    src.write_bytes(b"x")
    parser = cli.build_parser()
    args = parser.parse_args(["licensed", "put", str(src), "licensed/rttov/coefs/c.tar.xz"])
    assert args.func(args) == 0
    args = parser.parse_args(
        ["licensed", "get", "licensed/rttov/coefs/c.tar.xz", str(tmp_path / "back")]
    )
    assert args.func(args) == 0 and (tmp_path / "back").read_bytes() == b"x"
