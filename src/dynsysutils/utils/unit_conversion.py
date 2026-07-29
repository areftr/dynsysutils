def unit_conversion_factor(from_unit: str, to_unit: str) -> float:
    if from_unit == to_unit:
        return 1.0
    if from_unit == "" or to_unit == "":
        return 1.0

    to_si = {
        "1": 1.0,
        "m": 1.0,
        "cm": 1.0e-2,
        "mm": 1.0e-3,
        "m/s": 1.0,
        "cm/s": 1.0e-2,
        "mm/s": 1.0e-3,
        "m/s^2": 1.0,
        "rad": 1.0,
        "deg": 3.141592653589793 / 180.0,
        "rad/s": 1.0,
        "deg/s": 3.141592653589793 / 180.0,
        "rad/s^2": 1.0,
        "deg/s^2": 3.141592653589793 / 180.0,
        "N": 1.0,
        "N.m": 1.0,
        "s": 1.0,
    }
    return to_si[from_unit] / to_si[to_unit]
