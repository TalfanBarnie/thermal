"""Moving licensed third-party files (RTTOV) to and from the private bucket.

RTTOV is used under a personal NWP SAF licence that forbids redistribution (SPEC
section 20). Its archive, coefficient files and any build live only in the private
bucket under `licensed/`, and are only ever downloaded onto throwaway workflow runners.
These helpers refuse any key outside that prefix and never touch the public bucket.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

PREFIX = "licensed/"


def _check(key: str) -> str:
    key = key.lstrip("/")
    if not key.startswith(PREFIX) or ".." in key.split("/"):
        raise ValueError(f"licensed files must stay under {PREFIX!r} in the private bucket: {key}")
    return key


def sha256(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while block := fh.read(chunk):
            h.update(block)
    return h.hexdigest()


def get(storage, key: str, dest: Path) -> str:
    """Download `key` from the private bucket to `dest`; returns its sha256."""
    key = _check(key)
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    storage.private.get_file(key, dest)
    return sha256(dest)


def put(storage, src: Path, key: str) -> str:
    """Upload `src` to `key` in the private bucket; returns its sha256."""
    key = _check(key)
    storage.private.put_file(key, Path(src), content_type="application/octet-stream")
    return sha256(Path(src))
