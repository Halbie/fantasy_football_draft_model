"""
artifacts.py: Saves anything that takes a long time to make, like the fitted models, so
we don't have to make it again every time.

It saves each one with a list of what it was made from, like the seasons, the settings,
and the code.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
from datetime import datetime, timezone

import pandas as pd
from fantasy_football_draft_model import paths

logger = logging.getLogger(__name__)

ARTIFACT_DIR = paths.ARTIFACT_DIR


def _paths(name: str, ext: str) -> tuple[str, str]:
    """Finds where a saved item and its details go."""
    os.makedirs(ARTIFACT_DIR, exist_ok=True)
    return (
        os.path.join(ARTIFACT_DIR, f"{name}{ext}"),
        os.path.join(ARTIFACT_DIR, f"{name}.meta.json"),
    )


def _write_meta(meta_path: str, key: dict, extra: dict | None = None) -> None:
    """Saves what an item was made from and when."""
    payload = {
        "key": key,
        "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        **(extra or {}),
    }
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, sort_keys=True, default=str)


def _read_meta(meta_path: str) -> dict | None:
    """Loads what an item was made from."""
    if not os.path.exists(meta_path):
        return None
    try:
        with open(meta_path, encoding="utf-8") as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError) as e:
        logger.warning("Unreadable artifact metadata at %s (%s) -- treating as absent.", meta_path, e)
        return None


def _key_matches(stored: dict | None, requested: dict | None) -> bool:
    """Checks if a saved item was made from the same things we have now."""
    if requested is None:
        return True
    if stored is None:
        return False
    enc = lambda d: json.dumps(d, sort_keys=True, default=str)
    return enc(stored) == enc(requested)


def save_frame(name: str, df: pd.DataFrame, key: dict, note: str = "") -> str:
    """Saves a table."""
    data_path, meta_path = _paths(name, ".csv")
    df.to_csv(data_path, index=False)
    _write_meta(meta_path, key, {"rows": len(df), "columns": list(df.columns), "note": note})
    logger.info("Saved artifact %s (%d rows) -> %s", name, len(df), data_path)
    return data_path


def load_frame(name: str, key: dict | None = None) -> pd.DataFrame | None:
    """Loads a table, if it's still up to date."""
    data_path, meta_path = _paths(name, ".csv")
    if not os.path.exists(data_path):
        return None
    meta = _read_meta(meta_path)
    if not _key_matches((meta or {}).get("key"), key):
        logger.info("Artifact %s is stale (inputs changed since it was built) -- ignoring it.", name)
        return None
    return pd.read_csv(data_path)


# Saves models without compressing them, because they load faster that way.
JOBLIB_COMPRESS = 0


def save_object(name: str, obj, key: dict, note: str = "") -> str:
    """Saves a model or any other object."""
    import joblib

    data_path, meta_path = _paths(name, ".joblib")
    joblib.dump(obj, data_path, compress=JOBLIB_COMPRESS)
    _write_meta(meta_path, key, {"note": note, "bytes": os.path.getsize(data_path)})
    logger.info("Saved artifact %s -> %s", name, data_path)
    return data_path


def load_object(name: str, key: dict | None = None):
    """Loads a saved object, if it's still up to date."""
    import joblib

    data_path, meta_path = _paths(name, ".joblib")
    if not os.path.exists(data_path):
        return None
    meta = _read_meta(meta_path)
    if not _key_matches((meta or {}).get("key"), key):
        logger.info("Artifact %s is stale (inputs changed since it was built) -- ignoring it.", name)
        return None
    try:
        return joblib.load(data_path)
    except Exception as e:
        # Makes it again if the file won't open.
        logger.warning("Could not load artifact %s (%s) -- will rebuild.", name, e)
        return None


def hash_files(*paths: str) -> str:
    """Turns code files into a short ID that changes whenever the code does."""
    h = hashlib.sha256()
    for p in sorted(paths):
        try:
            with open(p, "rb") as f:
                h.update(f.read())
        except OSError:
            h.update(b"<missing>")
        h.update(b"\0")
    return h.hexdigest()[:16]


def hash_frame(df: pd.DataFrame, columns: list[str] | None = None) -> str:
    """Turns a table into a short ID that changes whenever the data does."""
    cols = list(df.columns) if columns is None else list(columns)
    sub = df[cols]
    h = hashlib.sha256()
    h.update(",".join(cols).encode())
    h.update(str(sub.shape).encode())
    h.update(pd.util.hash_pandas_object(sub, index=False).to_numpy().tobytes())
    return h.hexdigest()[:16]


def status() -> list[dict]:
    """Lists everything that's saved right now."""
    if not os.path.isdir(ARTIFACT_DIR):
        return []
    rows = []
    for fn in sorted(os.listdir(ARTIFACT_DIR)):
        if fn.endswith(".meta.json"):
            continue
        name, _ = os.path.splitext(fn)
        path = os.path.join(ARTIFACT_DIR, fn)
        meta = _read_meta(os.path.join(ARTIFACT_DIR, f"{name}.meta.json")) or {}
        rows.append({
            "name": name,
            "file": fn,
            "size_kb": round(os.path.getsize(path) / 1024, 1),
            "built_at": meta.get("built_at"),
            "rows": meta.get("rows"),
            "key": meta.get("key"),
        })
    return rows
