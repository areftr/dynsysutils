from dynsysutils.physeng.core import PhysicalEngine
from dynsysutils.physeng.issacsim import IsaacSimEngine, IsaacSimEngineOpt
from dynsysutils.physeng.ode import OdeEngine, OdeSolver, OdeSolverOpt

__all__ = [
    "GazeboEngine",
    "IsaacSimEngine",
    "IsaacSimEngineOpt",
    "OdeEngine",
    "OdeSolver",
    "OdeSolverOpt",
    "PhysicalEngine",
    "PhysEngRosApi",
    "PhysEngRosClient",
]


def __getattr__(name: str):
    if name == "GazeboEngine":
        from dynsysutils.physeng.gazebo import GazeboEngine

        return GazeboEngine
    if name == "PhysEngRosApi":
        from dynsysutils.physeng.rosapi import PhysEngRosApi

        return PhysEngRosApi
    if name == "PhysEngRosClient":
        from dynsysutils.physeng.rosapi import PhysEngRosClient

        return PhysEngRosClient
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
