from __future__ import annotations

import os

_HERE = os.path.dirname(os.path.abspath(__file__))


def _looks_like_root(path: str) -> bool:
    """Checks if a folder has data_cache/ or output/ in it."""
    return any(os.path.isdir(os.path.join(path, d)) for d in ("data_cache", "output"))


def find_root() -> str:
    """Finds the main project folder."""
    env = os.environ.get("FF_ROOT")
    if env:
        return os.path.abspath(env)
    candidates = [os.path.dirname(os.path.dirname(_HERE)), os.getcwd()]
    for c in candidates:
        if _looks_like_root(c):
            return os.path.abspath(c)
    # Uses the project folder if neither one has any data yet.
    return os.path.abspath(candidates[0])


# The folders every other file uses.
ROOT = find_root()
CACHE_DIR = os.path.join(ROOT, "data_cache")
ARTIFACT_DIR = os.path.join(CACHE_DIR, "derived")
OUT_DIR = os.path.join(ROOT, "output")
WEB_DIR = os.path.join(ROOT, "web")
PKG_DIR = _HERE


def source_files(*names: str) -> list[str]:
    """Finds the project's own code files."""
    return [os.path.join(PKG_DIR, n) for n in names]
