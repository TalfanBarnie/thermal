"""Guard against committing licensed third-party software (RTTOV, NWP SAF licence).

The licence is personal and forbids redistribution, and this repository is public, so
the RTTOV archive, its coefficient files and anything built from them must never be
tracked. These checks run in CI on every push and pull request."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

# File names RTTOV and its coefficient downloads use, and archives of them.
FORBIDDEN_NAME = re.compile(
    r"(^|/)(rtcoef_|sccldcoef_|scaercoef_|mietable|mfasis)[^/]*$"
    r"|(^|/)licensed/"
    r"|(^|/)rttov[^/]*/"
    r"|rttov[^/]*\.(tar|tgz|zip|gz|xz|bz2|zst)"
    r"|\.(f90|F90|f|F|H5)$",
    re.IGNORECASE,
)
# Text found in RTTOV source and documentation headers.
FORBIDDEN_TEXT = (
    "Satellite Application Facility on Numerical Weather Prediction",
    "Copyright: EUMETSAT, All Rights Reserved",
)
MAX_BYTES = 5 * 1024 * 1024  # coefficient files are larger than anything we track


def tracked_files() -> list[str]:
    try:
        out = subprocess.run(
            ["git", "ls-files", "-z"], cwd=ROOT, capture_output=True, check=True
        ).stdout
    except (FileNotFoundError, subprocess.CalledProcessError):
        pytest.skip("not a git checkout")
    return [p for p in out.decode().split("\0") if p]


def test_no_licensed_file_names_are_tracked():
    bad = [p for p in tracked_files() if FORBIDDEN_NAME.search(p)]
    assert not bad, f"licensed (RTTOV) files must not be committed: {bad}"


def test_no_rttov_text_or_large_files_are_tracked():
    this = Path(__file__).resolve()
    bad = []
    for rel in tracked_files():
        path = ROOT / rel
        if not path.is_file() or path.resolve() == this:
            continue
        if path.stat().st_size > MAX_BYTES:
            bad.append(f"{rel} (larger than {MAX_BYTES // 2**20} MB)")
            continue
        try:
            text = path.read_text(errors="ignore")
        except OSError:
            continue
        bad += [f"{rel} (contains {t!r})" for t in FORBIDDEN_TEXT if t in text]
    assert not bad, f"possible licensed content in tracked files: {bad}"


@pytest.mark.parametrize(
    "path,forbidden",
    [
        ("licensed/rttov/rttov140.tar.xz", True),
        ("rttov14/src/main/rttov_direct.F90", True),
        ("coefs/rtcoef_msg_4_seviri_7gas.nc", True),
        ("x/scaercoef_msg_4_seviri_opac.H5", True),
        ("RTTOV140.tar.gz", True),
        ("thermal/rttov_lut.py", False),
        ("docs/SPEC.md", False),
        ("data/samples/msg-rss_eruptions_rest.csv", False),
    ],
)
def test_forbidden_name_pattern(path, forbidden):
    assert bool(FORBIDDEN_NAME.search(path)) is forbidden
