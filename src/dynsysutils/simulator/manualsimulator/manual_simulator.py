from dynsysutils.enums import SimulatorType
from dynsysutils.physeng.core import PhysicalEngine
from dynsysutils.signals.recdata import RunRecord
from dynsysutils.simulator.simulator import SimulatorOpt, Simulator


class ManualSimulator(Simulator):
    type: SimulatorType = SimulatorType.Manual
    opt: SimulatorOpt
    engine: PhysicalEngine

    def __init__(
        self,
        engine: PhysicalEngine,
        opt: SimulatorOpt,
    ) -> None:
        super().__init__(opt=opt)
        self.engine = engine
        print(f"[ManualSimulator] type={self.type.name}")

    def prepare(self) -> None:
        self.engine.prepare(opt=self.opt)
        self.recorder = self.engine.recorder
        self.info.prepared = True
        print("[ManualSimulator] prepared")

    def step(self) -> RunRecord:
        return self.recorder

    def run(self) -> RunRecord:
        if not self.info.prepared:
            self.prepare()
        else:
            self.engine.reset(self.opt.t0)
        self.info.simulated = False
        self.engine.run()
        self.recorder = self.engine.recorder
        self.info.simulated = True
        print("[ManualSimulator] simulated")
        return self.recorder
