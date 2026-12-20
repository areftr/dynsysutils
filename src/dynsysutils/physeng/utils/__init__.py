__all__ = [
    "BlockDiagram",
    "DirectApi",
    "PhysEngOpt",
    "PhysEngRosApi",
    "PhysEngRosClient",
    "PhysEngSolverOpt",
    "RosApi",
    "SimscapeBd",
    "Slx",
]


def __getattr__(name: str):
    if name in ("DirectApi", "RosApi"):
        from dynsysutils.physeng.utils.api import DirectApi, RosApi

        return {"DirectApi": DirectApi, "RosApi": RosApi}[name]
    if name in ("PhysEngOpt", "PhysEngSolverOpt"):
        from dynsysutils.physeng.engopt import PhysEngOpt, PhysEngSolverOpt

        return {
            "PhysEngOpt": PhysEngOpt,
            "PhysEngSolverOpt": PhysEngSolverOpt,
        }[name]
    if name in ("PhysEngRosApi", "PhysEngRosClient"):
        from dynsysutils.physeng.utils.rosapi import PhysEngRosApi, PhysEngRosClient

        return {
            "PhysEngRosApi": PhysEngRosApi,
            "PhysEngRosClient": PhysEngRosClient,
        }[name]
    if name in ("BlockDiagram", "SimscapeBd", "Slx"):
        from pymatlabutils.simulink.blockdiagram import BlockDiagram
        from pymatlabutils.simulink.slx import Slx

        if name == "Slx" or name == "SimscapeBd":
            return Slx
        return BlockDiagram
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
