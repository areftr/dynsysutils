from abc import ABC, abstractmethod

from dynsysutils.enums import SimulatorType
from dynsysutils.signals.recdata import RunRecord
from dynsysutils.utils.subfields_repr import SubfieldsReprMixin


class SimulatorOpt(SubfieldsReprMixin):
    input_ts: float | None
    output_ts: float | None
    record_ts: float | None
    Tf: float
    t0: float

    def __init__(self) -> None:
        self.input_ts = None
        self.output_ts = None
        self.record_ts = None
        self.Tf = 5.0
        self.t0 = 0.0


class SimulatorInfo(SubfieldsReprMixin):
    prepared: bool
    simulated: bool

    def __init__(self) -> None:
        self.prepared = False
        self.simulated = False


class Simulator(ABC):
    type: SimulatorType = SimulatorType.Undefined
    recorder: RunRecord | None
    opt: SimulatorOpt
    info: SimulatorInfo

    def __init__(self, opt: SimulatorOpt) -> None:
        self.opt = opt
        self.recorder = None
        self.info = SimulatorInfo()

    @abstractmethod
    def prepare(self) -> None:
        raise NotImplementedError

    @abstractmethod
    def step(self) -> RunRecord:
        raise NotImplementedError

    @abstractmethod
    def run(self) -> RunRecord:
        raise NotImplementedError
