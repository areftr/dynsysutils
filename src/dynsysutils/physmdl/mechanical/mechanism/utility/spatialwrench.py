import numpy as np

from dynsysutils.physmdl.element import (
    ActuatableComp,
    PhysicalElementConf,
    PhysicalElementParam,
    PhysicalElementRuntime,
    SensibleComp,
)
from dynsysutils.physmdl.mechanical.mechanism.component import MechanismComponent
from dynsysutils.physmdl.mechanical.element.frame import Frame
from dynsysutils.physmdl.mechanical.sensor import WrenchBus, MechanicalSensor
from dynsysutils.physmdl.sensor import Sensor
from beartype import beartype


@beartype
class SpatialWrenchConf(PhysicalElementConf):
    sensed: bool
    frame_key: str

    def __init__(self, sensed: bool = True, frame_key: str = "") -> None:
        self.sensed = sensed
        self.frame_key = frame_key


@beartype
class SpatialWrenchParam(PhysicalElementParam):
    pass


@beartype
class SpatialWrenchRuntime(PhysicalElementRuntime):
    frc: np.ndarray
    trq: np.ndarray
    frame: Frame

    def __init__(self, frame: Frame) -> None:
        self.frc = np.zeros(3, dtype=np.float64)
        self.trq = np.zeros(3, dtype=np.float64)
        self.frame = frame


@beartype
class SpatialWrenchSensor(WrenchBus, MechanicalSensor):
    def __init__(self, N_max: int | None = None, name: str = "spatial_wrench") -> None:
        super().__init__(N_max=N_max, name=name)


@beartype
class SpatialWrench(MechanismComponent, ActuatableComp, SensibleComp):
    conf: SpatialWrenchConf
    param: SpatialWrenchParam
    runtime: SpatialWrenchRuntime

    def __init__(
        self,
        uname: str,
        frame: Frame | None = None,
        sensed: bool = True,
        conf: SpatialWrenchConf | None = None,
        param: SpatialWrenchParam | None = None,
        runtime: SpatialWrenchRuntime | None = None,
    ) -> None:
        MechanismComponent.__init__(self, uname=uname)
        fr = Frame(uname=f"{uname}_frame") if frame is None else frame
        self.conf = SpatialWrenchConf(sensed=sensed, frame_key=fr.uname) if conf is None else conf
        self.param = SpatialWrenchParam() if param is None else param
        self.runtime = SpatialWrenchRuntime(frame=fr) if runtime is None else runtime

    def gen_recdata_list(self) -> list[Sensor]:
        if not self.conf.sensed:
            return []
        sen = SpatialWrenchSensor(name=self.uname)
        sen.attach = self.uname
        return [sen]

    @property
    def nu(self) -> int:
        result = 6
        return result

    def set_wrench(self, frc: np.ndarray, trq: np.ndarray) -> None:
        self.runtime.frc = np.asarray(frc, dtype=np.float64).reshape(3).copy()
        self.runtime.trq = np.asarray(trq, dtype=np.float64).reshape(3).copy()

    def update_wrench(self) -> None:
        return None
