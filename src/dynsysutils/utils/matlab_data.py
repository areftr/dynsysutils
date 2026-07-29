from __future__ import annotations

import subprocess
from enum import Enum
from pathlib import Path
from typing import Any

import numpy as np
import scipy.io as sio
from scipy.io.matlab._mio5_params import MatlabOpaque, mat_struct


def is_mat_v73(path: Path) -> bool:
    with path.open("rb") as fh:
        header = fh.read(128)
    return b"MATLAB" in header[:20] and b"7.3" in header[:128]


def mat_struct_to_dict(obj: object) -> object:
    if isinstance(obj, mat_struct):
        out: dict[str, object] = {}
        for name in obj._fieldnames:
            out[name] = mat_struct_to_dict(getattr(obj, name))
        return out
    if isinstance(obj, np.ndarray) and obj.dtype == object and obj.size > 0:
        if obj.size == 1:
            return mat_struct_to_dict(obj.item())
        return [mat_struct_to_dict(item) for item in obj.reshape(-1)]
    if isinstance(obj, np.ndarray):
        return np.asarray(obj)
    if isinstance(obj, (str, bytes, bool, int, float, complex)):
        return obj
    if obj is None:
        return None
    return obj


def load_mat_v7(path: Path) -> dict[str, object]:
    raw = sio.loadmat(
        path,
        struct_as_record=False,
        squeeze_me=True,
    )
    out: dict[str, object] = {}
    for key, value in raw.items():
        if key.startswith("__"):
            continue
        if isinstance(value, MatlabOpaque):
            raise ValueError(
                f"MAT variable '{key}' is a MATLAB MCOS object; "
                f"export a plain struct before loading with Python ({path})"
            )
        out[key] = mat_struct_to_dict(value)
    return out


def _sidecar_path(path: Path) -> Path:
    return path.with_suffix(path.suffix + ".struct.mat")


def _project_root() -> Path:
    return Path(__file__).resolve().parents[3]


def _export_script_path() -> Path:
    return _project_root() / "validation" / "initrefac" / "matlab" / "export_robot_struct.m"


def _matlab_executable() -> str:
    return "/home/aa/Soft/MATLAB/R2024a/bin/matlab"


def _matlab_source_path() -> Path:
    return _project_root().parent / "Spherical-Robot-matlab"


def export_mcos_robot_struct(source_path: Path, out_path: Path | None = None) -> Path:
    source_path = Path(source_path).resolve()
    if out_path is None:
        out_path = _sidecar_path(source_path)
    out_path = Path(out_path).resolve()
    script = _export_script_path()
    matlab_src = _matlab_source_path()
    matlab_cmd = (
        f"addpath('{matlab_src}'); "
        f"addpath('{script.parent}'); "
        f"export_robot_struct('{source_path}', '{out_path}');"
    )
    subprocess.run(
        [_matlab_executable(), "-batch", matlab_cmd],
        check=True,
        capture_output=True,
        text=True,
    )
    return out_path


def load_mat_file(path: Path | str, mcos_export: bool = True) -> dict[str, object]:
    path = Path(path)
    needs_export = is_mat_v73(path) or _needs_mcos_export(path)
    if needs_export:
        sidecar = _sidecar_path(path)
        if mcos_export and (
            not sidecar.exists() or sidecar.stat().st_mtime < path.stat().st_mtime
        ):
            export_mcos_robot_struct(path, sidecar)
        return load_mat_v7(sidecar)
    return load_mat_v7(path)


def _needs_mcos_export(path: Path) -> bool:
    if is_mat_v73(path):
        return True
    raw = sio.loadmat(path, struct_as_record=False, squeeze_me=True)
    for key, value in raw.items():
        if key.startswith("__"):
            continue
        if isinstance(value, MatlabOpaque):
            return True
    return False


def get_nested(data: object, path: str) -> object:
    cur = data
    for part in path.split("."):
        if cur is None:
            return None
        if isinstance(cur, dict):
            if part not in cur:
                return None
            cur = cur[part]
            continue
        if isinstance(cur, mat_struct):
            if part not in cur._fieldnames:
                return None
            cur = getattr(cur, part)
            continue
        if hasattr(cur, part):
            cur = getattr(cur, part)
            continue
        return None
    return mat_struct_to_dict(cur)


def as_numpy(value: object) -> np.ndarray | None:
    if value is None:
        return None
    if isinstance(value, np.ndarray):
        return np.asarray(value)
    if isinstance(value, (int, float, bool)):
        return np.asarray(value)
    return None


def as_float(value: object) -> float | None:
    arr = as_numpy(value)
    if arr is None:
        return None
    return float(np.asarray(arr).reshape(-1)[0])


def as_int(value: object) -> int | None:
    val = as_float(value)
    if val is None:
        return None
    return int(val)


def as_str(value: object) -> str | None:
    if value is None:
        return None
    if isinstance(value, str):
        return value
    if isinstance(value, bytes):
        return value.decode()
    arr = as_numpy(value)
    if arr is None:
        return str(value)
    if arr.dtype.kind in {"U", "S"}:
        return str(arr.reshape(-1)[0])
    return str(value)


def as_bool(value: object) -> bool | None:
    val = as_float(value)
    if val is None:
        return None
    return bool(val)


def append_unavailable(unavailable: list[str], path: str) -> list[str]:
    if path not in unavailable:
        unavailable.append(path)
    return unavailable


def set_nested(obj: object, path: str, value: object) -> None:
    parts = path.split(".")
    cur = obj
    for part in parts[:-1]:
        if part.endswith("]"):
            base, idx_text = part[:-1].split("[")
            idx = int(idx_text)
            seq = getattr(cur, base)
            cur = seq[idx]
            continue
        cur = getattr(cur, part)
    leaf = parts[-1]
    if leaf.endswith("]"):
        base, idx_text = leaf[:-1].split("[")
        idx = int(idx_text)
        seq = getattr(cur, base)
        seq[idx] = value
        return
    setattr(cur, leaf, value)
