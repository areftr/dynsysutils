from enum import Enum
import math
from pathlib import Path
from typing import Any

import numpy as np


def struct_equal(
    a: Any,
    b: Any,
    *,
    ignore_attrs: frozenset[str] = frozenset(),
    _seen: set[tuple[int, int]] | None = None,
) -> bool:
    """Recursively compare two objects structurally, ignoring specified attributes."""
    if a is b:
        return True
    if a is None or b is None:
        return False

    if isinstance(a, (bool, np.bool_)) or isinstance(b, (bool, np.bool_)):
        return bool(a) == bool(b) and isinstance(a, (bool, np.bool_)) and isinstance(b, (bool, np.bool_))

    if isinstance(a, (int, float, np.integer, np.floating)) and isinstance(
        b, (int, float, np.integer, np.floating)
    ):
        fa = float(a)
        fb = float(b)
        if math.isnan(fa) and math.isnan(fb):
            return True
        return fa == fb

    if isinstance(a, (str, bytes, Path, Enum)) or isinstance(b, (str, bytes, Path, Enum)):
        return type(a) is type(b) and a == b

    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        if not (isinstance(a, np.ndarray) and isinstance(b, np.ndarray)):
            return False
        if a.shape != b.shape:
            return False
        if a.dtype == object or b.dtype == object:
            return all(
                struct_equal(x, y, ignore_attrs=ignore_attrs, _seen=_seen)
                for x, y in zip(a.flat, b.flat)
            )
        if np.issubdtype(a.dtype, np.number) and np.issubdtype(b.dtype, np.number):
            return bool(np.array_equal(a, b, equal_nan=True))
        return bool(np.array_equal(a, b))

    if isinstance(a, (list, tuple)) or isinstance(b, (list, tuple)):
        if type(a) is not type(b) or len(a) != len(b):
            return False
        return all(
            struct_equal(x, y, ignore_attrs=ignore_attrs, _seen=_seen)
            for x, y in zip(a, b)
        )

    if isinstance(a, set) or isinstance(b, set):
        if not (isinstance(a, set) and isinstance(b, set)):
            return False
        return a == b

    if isinstance(a, dict) or isinstance(b, dict):
        if not (isinstance(a, dict) and isinstance(b, dict)):
            return False
        if set(a.keys()) != set(b.keys()):
            return False
        return all(
            struct_equal(a[k], b[k], ignore_attrs=ignore_attrs, _seen=_seen)
            for k in a
        )

    if type(a) is not type(b):
        return False

    if callable(a):
        return a == b

    if _seen is None:
        _seen = set()
    pair = (id(a), id(b))
    if pair in _seen:
        return True
    _seen.add(pair)

    if hasattr(a, "__dict__") and hasattr(b, "__dict__"):
        da = {k: v for k, v in a.__dict__.items() if k not in ignore_attrs}
        db = {k: v for k, v in b.__dict__.items() if k not in ignore_attrs}
        if set(da.keys()) != set(db.keys()):
            return False
        return all(
            struct_equal(da[k], db[k], ignore_attrs=ignore_attrs, _seen=_seen)
            for k in da
        )

    return a == b
