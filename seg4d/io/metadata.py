"""Helpers for the central ``conversion_metadata.json`` artifact.

The metadata file is the authoritative description of a converted patient
dataset and is the only piece of state shared between pipeline steps.

Portable paths
--------------
File paths inside the metadata (``nifti_paths``, ``jpeg_dir``,
``seg_paths``, ...) are stored **relative to** ``data_dir`` with forward
slashes, so a dataset converted on Windows can be processed on Linux, in
Docker or on a SLURM cluster, and from any working directory.
:func:`load_metadata` turns them back into absolute paths for the current
machine; :func:`save_metadata` makes them relative again.

Files written by older versions stored paths relative to the working
directory at conversion time (often with Windows backslashes). These are
still read: each path is re-anchored on ``data_dir`` by matching the
trailing part of the path against files that exist.
"""

from __future__ import annotations

import copy
import json
import os
from typing import Any


METADATA_FILENAME = "conversion_metadata.json"

# Top-level marker written by save_metadata. Its absence means a legacy file.
PATH_BASE_KEY = "path_base"
PATH_BASE_VALUE = "data_dir"

# Keys whose values are a path, a list of paths, or a {name: path} dict.
PATH_KEYS: frozenset[str] = frozenset({
    "nifti_dir",
    "nifti_path",
    "nifti_paths",
    "jpeg_dir",
    "seg_path",
    "seg_paths",
    "organ_paths",
})


def metadata_path(data_dir: str) -> str:
    """Return the canonical path of the metadata file for a patient dataset."""
    return os.path.join(data_dir, "nifti", METADATA_FILENAME)


# ---------------------------------------------------------------------------
# Path conversion
# ---------------------------------------------------------------------------

def _split_parts(path: str) -> list[str]:
    """Split a path written on any OS into its components."""
    return [p for p in path.replace("\\", "/").split("/") if p not in ("", ".")]


def _to_portable(path: str, data_dir_abs: str) -> str:
    """Make ``path`` relative to ``data_dir`` with ``/`` separators.

    Paths outside ``data_dir`` (or on another Windows drive) stay absolute.
    """
    abs_path = os.path.abspath(path)
    try:
        rel = os.path.relpath(abs_path, data_dir_abs)
    except ValueError:  # different drive on Windows
        return abs_path.replace("\\", "/")
    if rel == ".." or rel.startswith(".." + os.sep):
        return abs_path.replace("\\", "/")
    return rel.replace(os.sep, "/")


def _resolve_current(path: str, data_dir_abs: str) -> str:
    """Resolve a path written by :func:`_to_portable`."""
    if os.path.isabs(path):
        return os.path.normpath(path)
    return os.path.normpath(os.path.join(data_dir_abs, *_split_parts(path)))


def _resolve_legacy(path: str, data_dir_abs: str) -> str:
    """Resolve a path from an old metadata file (relative to an unknown cwd).

    Tries, in order: the path as-is (absolute or relative to the current
    working directory), then ``data_dir`` joined with ever-shorter trailing
    parts of the path, keeping the first candidate that exists.
    """
    parts = _split_parts(path)
    as_is = path.replace("\\", "/")  # "/" works on Windows too
    if os.path.exists(as_is):
        return os.path.abspath(as_is)
    for i in range(len(parts)):
        candidate = os.path.join(data_dir_abs, *parts[i:])
        if os.path.exists(candidate):
            return os.path.normpath(candidate)
    # Nothing exists: fall back to the old behaviour (cwd-relative).
    return os.path.abspath(as_is)


def _map_paths(node: Any, fn) -> Any:
    """Apply ``fn`` to every path stored under a key in :data:`PATH_KEYS`."""
    if isinstance(node, dict):
        out: dict[str, Any] = {}
        for key, value in node.items():
            if key in PATH_KEYS:
                out[key] = _map_path_value(value, fn)
            else:
                out[key] = _map_paths(value, fn)
        return out
    if isinstance(node, list):
        return [_map_paths(v, fn) for v in node]
    return node


def _map_path_value(value: Any, fn) -> Any:
    if isinstance(value, str):
        return fn(value)
    if isinstance(value, list):
        return [fn(v) if isinstance(v, str) else v for v in value]
    if isinstance(value, dict):
        return {k: fn(v) if isinstance(v, str) else v for k, v in value.items()}
    return value


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def load_metadata(data_dir: str) -> dict[str, Any]:
    """Load ``conversion_metadata.json`` for ``data_dir``.

    All stored file paths are returned as absolute paths for this machine.

    Raises
    ------
    FileNotFoundError
        If the file is missing (i.e. step 1 has not been run yet).
    """
    path = metadata_path(data_dir)
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"conversion_metadata.json not found at {path}. "
            "Run `seg4d run --steps convert` first."
        )
    with open(path) as f:
        raw = json.load(f)

    data_dir_abs = os.path.abspath(data_dir)
    if raw.get(PATH_BASE_KEY) == PATH_BASE_VALUE:
        resolver = lambda p: _resolve_current(p, data_dir_abs)  # noqa: E731
    else:
        resolver = lambda p: _resolve_legacy(p, data_dir_abs)  # noqa: E731

    metadata = _map_paths(raw, resolver)
    metadata.pop(PATH_BASE_KEY, None)
    return metadata


def save_metadata(data_dir: str, metadata: dict[str, Any]) -> str:
    """Write ``metadata`` back to ``conversion_metadata.json``.

    File paths are stored relative to ``data_dir`` (see module docstring).
    ``metadata`` itself is not modified.
    """
    path = metadata_path(data_dir)
    os.makedirs(os.path.dirname(path), exist_ok=True)

    data_dir_abs = os.path.abspath(data_dir)
    portable = _map_paths(copy.deepcopy(metadata), lambda p: _to_portable(p, data_dir_abs))
    portable.pop(PATH_BASE_KEY, None)
    out = {PATH_BASE_KEY: PATH_BASE_VALUE, **portable}

    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    return path
