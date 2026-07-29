from __future__ import annotations

import dataclasses
from enum import Enum
from typing import Any

import numpy as np


def _is_data_member(name: str, value: object) -> bool:
    if name.startswith("_"):
        return False
    return not callable(value)


def _member_names(obj: object) -> list[str]:
    if dataclasses.is_dataclass(obj):
        return [field.name for field in dataclasses.fields(obj)]
    annotations = getattr(type(obj), "__annotations__", {})
    names = list(annotations.keys())
    for name in dir(obj):
        if name.startswith("_"):
            continue
        if name in names:
            continue
        attr = getattr(type(obj), name, None)
        if isinstance(attr, property):
            names.append(name)
    return names


def _values_equal(a: object, b: object, rtol: float, atol: float) -> bool:
    if a is b:
        return True
    if a is None or b is None:
        return a is None and b is None
    if isinstance(a, Enum) and isinstance(b, Enum):
        return a.value == b.value
    if isinstance(a, Enum):
        return a.value == b
    if isinstance(b, Enum):
        return b.value == a
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        aa = np.asarray(a)
        bb = np.asarray(b)
        if aa.shape != bb.shape:
            return False
        if aa.dtype.kind in {"U", "S", "O"} or bb.dtype.kind in {"U", "S", "O"}:
            return aa.shape == bb.shape and np.array_equal(aa, bb)
        return bool(np.allclose(aa, bb, rtol=rtol, atol=atol, equal_nan=True))
    if isinstance(a, (float, int, bool, str)) and isinstance(b, (float, int, bool, str)):
        if isinstance(a, float) or isinstance(b, float):
            return bool(np.isclose(float(a), float(b), rtol=rtol, atol=atol))
        return a == b
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        if len(a) != len(b):
            return False
        return all(_values_equal(x, y, rtol, atol) for x, y in zip(a, b))
    if dataclasses.is_dataclass(a) and dataclasses.is_dataclass(b):
        res, _ = compare_data_members(a, b, rtol=rtol, atol=atol)
        return res
    if hasattr(a, "__dict__") and hasattr(b, "__dict__") and type(a) is type(b):
        res, _ = compare_data_members(a, b, rtol=rtol, atol=atol)
        return res
    return a == b


def compare_data_members(
    a: object,
    b: object,
    prefix: str = "",
    rtol: float = 1e-7,
    atol: float = 0.0,
    skip_paths: set[str] | None = None,
) -> tuple[bool, list[str]]:
    skip_paths = skip_paths or set()
    diffs: list[str] = []

    if type(a) is not type(b):
        path = prefix or "<root>"
        if path not in skip_paths:
            diffs.append(path)
        return False, diffs

    if dataclasses.is_dataclass(a) and dataclasses.is_dataclass(b):
        names = [field.name for field in dataclasses.fields(a)]
    else:
        names = _member_names(a)

    for name in names:
        path = f"{prefix}.{name}" if prefix else name
        if path in skip_paths:
            continue
        try:
            av = getattr(a, name)
            bv = getattr(b, name)
        except AttributeError:
            diffs.append(path)
            continue
        if callable(av) or callable(bv):
            continue
        if dataclasses.is_dataclass(av) or (
            hasattr(av, "__dict__") and not isinstance(av, (np.ndarray, str, Enum))
        ):
            if dataclasses.is_dataclass(av) or hasattr(av, "__dict__"):
                res, sub = compare_data_members(
                    av, bv, prefix=path, rtol=rtol, atol=atol, skip_paths=skip_paths,
                )
                diffs.extend(sub)
                continue
        if isinstance(av, tuple) and isinstance(bv, tuple):
            if len(av) != len(bv):
                diffs.append(path)
                continue
            for i, (avi, bvi) in enumerate(zip(av, bv)):
                subpath = f"{path}[{i}]"
                if dataclasses.is_dataclass(avi) or hasattr(avi, "__dict__"):
                    _, sub = compare_data_members(
                        avi, bvi, prefix=subpath, rtol=rtol, atol=atol, skip_paths=skip_paths,
                    )
                    diffs.extend(sub)
                elif not _values_equal(avi, bvi, rtol, atol):
                    diffs.append(subpath)
            continue
        if not _values_equal(av, bv, rtol, atol):
            diffs.append(path)

    return len(diffs) == 0, diffs
