__all__ = [
    "DirectApi",
    "IntegratedIsaacEngine",
    "OdeEngine",
    "SimscapeEngine",
    "IsaacIntegratedEngine",
    "MatlabEngine",
    "PhysEngOpt",
    "PhysEngRosApi",
    "PhysEngRosClient",
    "PhysicalEngine",
    "PhysEngSolverOpt",
    "Plant",
    "RosApi",
    "RunOpt",
    "SimscapeBd",
    "SlxPlant",
]

_EXPORTS: dict[str, tuple[str, str]] = {
    "PhysicalEngine": ("dynsysutils.physeng.physeng", "PhysicalEngine"),
    "RunOpt": ("dynsysutils.physeng.runopt", "RunOpt"),
    "Plant": ("dynsysutils.plnt.plant", "Plant"),
    "SimscapeEngine": ("dynsysutils.physeng.simscape", "SimscapeEngine"),
    "MatlabEngine": ("pymatlabutils.matlabengine", "MatlabEngine"),
    "SlxPlant": (
        "dynsysutils.physeng.simscape.model.slx_plant",
        "SlxPlant",
    ),
    "DirectApi": ("dynsysutils.physeng.utils", "DirectApi"),
    "PhysEngOpt": ("dynsysutils.physeng.engopt", "PhysEngOpt"),
    "PhysEngRosApi": ("dynsysutils.physeng.utils", "PhysEngRosApi"),
    "PhysEngRosClient": ("dynsysutils.physeng.utils", "PhysEngRosClient"),
    "PhysEngSolverOpt": ("dynsysutils.physeng.engopt", "PhysEngSolverOpt"),
    "RosApi": ("dynsysutils.physeng.utils", "RosApi"),
    "SimscapeBd": ("dynsysutils.physeng.utils", "SimscapeBd"),
    "IntegratedIsaacEngine": ("dynsysutils.physeng.issacsim", "IntegratedIsaacEngine"),
    "OdeEngine": ("dynsysutils.physeng.ode", "OdeEngine"),
    "IsaacIntegratedEngine": ("dynsysutils.physeng.issacsim", "IntegratedIsaacEngine"),
}


def __getattr__(name: str):
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr = _EXPORTS[name]
    import importlib

    mod = importlib.import_module(mod_name)
    value = getattr(mod, attr)
    globals()[name] = value
    return value
