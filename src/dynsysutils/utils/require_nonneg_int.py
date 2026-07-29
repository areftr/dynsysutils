def require_nonneg_int(name: str, value: object) -> int:
    if value is None:
        raise ValueError(f"{name} must be a nonnegative integer, got None")
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be a nonnegative integer, got {value!r}")
    if value < 0:
        raise ValueError(f"{name} must be a nonnegative integer, got {value!r}")
    return value
