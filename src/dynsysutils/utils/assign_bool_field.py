def assign_bool_field(value: bool, obj: object) -> None:
    for name, val in vars(obj).items():
        if name.startswith("_"):
            continue
        if hasattr(val, "__dict__") and not isinstance(val, (bool, int, float, str)):
            assign_bool_field(value, val)
        elif isinstance(val, bool):
            setattr(obj, name, value)
