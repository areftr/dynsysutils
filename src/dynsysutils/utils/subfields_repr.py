from dataclasses import fields, is_dataclass
from enum import Enum

import numpy as np


def _is_scalar_numeric(value) -> bool:
    if isinstance(value, (bool, int, float, np.integer, np.floating)):
        return True
    return isinstance(value, np.ndarray) and value.ndim == 0


def _class_name(value) -> str:
    if value is None:
        return "NoneType"
    return type(value).__name__


def _member_label(value) -> str:
    cls_name = _class_name(value)
    if value is None:
        return cls_name
    if isinstance(value, Enum):
        return f"{cls_name}.{value.name}"
    if _is_scalar_numeric(value):
        if isinstance(value, np.ndarray):
            return f"{cls_name} = {float(value)!r}"
        return f"{cls_name} = {value!r}"
    if isinstance(value, str):
        return f"{cls_name} = {value!r}"
    if isinstance(value, (list, tuple)):
        return f"{cls_name}[{len(value)}]"
    if isinstance(value, dict):
        return f"{cls_name}[{len(value)}]"
    if isinstance(value, np.ndarray):
        return f"{cls_name}{list(value.shape)}"
    return cls_name


def _iter_subfields(obj):
    if is_dataclass(obj):
        return [(f.name, getattr(obj, f.name)) for f in fields(obj)]
    if hasattr(obj, "__dict__"):
        return [(k, v) for k, v in sorted(vars(obj).items()) if not k.startswith("_")]
    return []


def repr_subfields(obj) -> str:
    cls_name = type(obj).__name__
    header = f"{cls_name}: {cls_name}"
    subfields = _iter_subfields(obj)
    if not subfields:
        return header
    lines = [header]
    for name, value in subfields:
        lines.append(f"  {name}: {_member_label(value)}")
    return "\n".join(lines)


class SubfieldsReprMixin:
    def __repr__(self) -> str:
        return repr_subfields(self)
