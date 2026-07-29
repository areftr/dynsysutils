from dataclasses import fields, is_dataclass
from enum import Enum

import numpy as np


def _is_scalar_numeric(value):
    if isinstance(value, (bool, int, float, np.integer, np.floating)):
        return True
    return isinstance(value, np.ndarray) and value.ndim == 0


def _member_label(value):
    if value is None:
        return "None"
    if isinstance(value, Enum):
        return f"{type(value).__name__}.{value.name}"
    if _is_scalar_numeric(value):
        if isinstance(value, np.ndarray):
            return repr(float(value))
        return repr(value)
    return type(value).__name__


def _iter_subfields(obj):
    if is_dataclass(obj):
        return [(f.name, getattr(obj, f.name)) for f in fields(obj)]
    if hasattr(obj, "__dict__"):
        return [(k, v) for k, v in sorted(vars(obj).items()) if not k.startswith("_")]
    return []


def repr_subfields(obj):
    cls_name = type(obj).__name__
    subfields = _iter_subfields(obj)
    if not subfields:
        return cls_name
    lines = [cls_name]
    for name, value in subfields:
        lines.append(f"  {name}: {_member_label(value)}")
    return "\n".join(lines)


class SubfieldsReprMixin:
    def __repr__(self):
        return repr_subfields(self)
