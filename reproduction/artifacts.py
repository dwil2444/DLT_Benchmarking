import hashlib
from pathlib import Path


def checked_path(path: Path, expected_hash: str) -> Path:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != expected_hash:
        raise ValueError(f"SHA-256 mismatch for {path}")
    return path
