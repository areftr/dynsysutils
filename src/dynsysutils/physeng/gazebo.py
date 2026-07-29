from dynsysutils.enums import PhysicalEngineType
from dynsysutils.physeng.core import PhysicalEngine
from dynsysutils.simulator.simulator import SimulatorOpt


class GazeboEngine(PhysicalEngine):
    def __init__(self) -> None:
        super().__init__(eng_type=PhysicalEngineType.Gazebo)

    def reset(self, t0: float) -> None:
        raise NotImplementedError

    def prepare(self, opt: SimulatorOpt | None = None) -> None:
        raise NotImplementedError

    def run(self) -> None:
        raise NotImplementedError
