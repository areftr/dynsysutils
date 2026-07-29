from dynsysutils.enums import SimulatorType
from dynsysutils.physeng.rosapi import PhysEngRosClient
from dynsysutils.signals.recdata import RunRecord
from dynsysutils.simulator.simulator import SimulatorOpt, Simulator


class RosSimulatorOpt(SimulatorOpt):
    def __init__(self) -> None:
        super().__init__()


class RosSimulator(Simulator):
    type: SimulatorType = SimulatorType.Ros
    opt: RosSimulatorOpt
    client: PhysEngRosClient

    def __init__(self, client: PhysEngRosClient, opt: RosSimulatorOpt) -> None:
        super().__init__(opt=opt)
        self.client = client
        print(f"[RosSimulator] type={self.type.name}")

    def prepare(self) -> None:
        self.recorder = self.client.get_recorder()
        self.info.prepared = True
        print("[RosSimulator] prepared")

    def step(self) -> RunRecord:
        return self.recorder

    def run(self) -> RunRecord:
        if not self.info.prepared:
            self.prepare()
        self.info.simulated = False
        self.client.reset(self.opt.t0)
        self.client.run()
        self.recorder = self.client.get_recorder()
        self.info.simulated = True
        print("[RosSimulator] simulated")
        return self.recorder
