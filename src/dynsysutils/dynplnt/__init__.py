from dynsysutils.dynplnt.types import DynSysSpec, InitCond, PlntDynamicData

__all__ = [
    "DynFcnResult",
    "DynamicPlant",
    "DynPlntRunTime",
    "DynSysSpec",
    "InitCond",
    "MathDynPlnt",
    "PlntDynamicData",
]


def __getattr__(name: str):
    if name in ("DynamicPlant", "DynPlntRunTime"):
        from dynsysutils.dynplnt.dynplnt import DynamicPlant, DynPlntRunTime

        exports = {
            "DynamicPlant": DynamicPlant,
            "DynPlntRunTime": DynPlntRunTime,
        }
        return exports[name]
    if name in ("DynFcnResult", "MathDynPlnt"):
        from dynsysutils.dynplnt.mathematical import DynFcnResult, MathDynPlnt

        exports = {
            "DynFcnResult": DynFcnResult,
            "MathDynPlnt": MathDynPlnt,
        }
        return exports[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
