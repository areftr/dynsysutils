__all__ = [
    "ManualSimulator",
    "OdeSolver",
    "OdeSolverOpt",
    "PhysicalEngine",
    "RunRecord",
    "RosSimulator",
    "RosSimulatorOpt",
    "TimeSeriesBus",
    "Simulator",
    "SimulatorInfo",
    "SimulatorOpt",
]


def __getattr__(name: str):
    if name == "ManualSimulator":
        from dynsysutils.simulator.manualsimulator import ManualSimulator

        return ManualSimulator
    if name in ("OdeSolver", "OdeSolverOpt"):
        from dynsysutils.physeng.ode import OdeSolver, OdeSolverOpt

        exports = {
            "OdeSolver": OdeSolver,
            "OdeSolverOpt": OdeSolverOpt,
        }
        return exports[name]
    if name == "PhysicalEngine":
        from dynsysutils.physeng.core import PhysicalEngine

        return PhysicalEngine
    if name in ("RosSimulator", "RosSimulatorOpt"):
        from dynsysutils.simulator.rossimulator import RosSimulator, RosSimulatorOpt

        exports = {
            "RosSimulator": RosSimulator,
            "RosSimulatorOpt": RosSimulatorOpt,
        }
        return exports[name]
    if name == "RunRecord":
        from dynsysutils.signals.recdata import RunRecord

        return RunRecord
    if name == "TimeSeriesBus":
        from dynsysutils.signals.timeseries import TimeSeriesBus

        return TimeSeriesBus
    if name in ("Simulator", "SimulatorInfo", "SimulatorOpt"):
        from dynsysutils.simulator.simulator import Simulator, SimulatorInfo, SimulatorOpt

        exports = {
            "Simulator": Simulator,
            "SimulatorInfo": SimulatorInfo,
            "SimulatorOpt": SimulatorOpt,
        }
        return exports[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
