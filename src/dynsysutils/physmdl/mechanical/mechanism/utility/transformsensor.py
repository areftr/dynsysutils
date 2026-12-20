import numpy as np

from dynsysutils.physmdl.element import (
    PhysicalElementConf,
    PhysicalElementParam,
    PhysicalElementRuntime,
    SensibleComp,
)
from dynsysutils.physmdl.sensor import Sensor
from dynsysutils.physmdl.mechanical.mechanism.component import MechanismComponent
from dynsysutils.physmdl.mechanical.element.frame import WORLD_FRAME, Frame
from dynsysutils.physmdl.mechanical.sensor import (
    MechanicalSensor,
    RotationalKinSensor,
    TranslationalKinSensor,
)
from beartype import beartype


@beartype
class TransformSensorBus(MechanicalSensor):
    def __init__(
        self,
        N_max: int | None = None,
        name: str = "transform_sensor",
        sense_translation: bool = True,
        sense_rotation: bool = True,
        sense_deriv: bool = False,
    ) -> None:
        super().__init__(N_max=N_max, name=name)
        if sense_translation:
            self.add_bus(TranslationalKinSensor(name="lin", sense_deriv=sense_deriv))
        if sense_rotation:
            self.add_bus(RotationalKinSensor(name="rot", sense_deriv=sense_deriv))


@beartype
class TransformSensorConf(PhysicalElementConf):
    sense_translation: bool
    sense_rotation: bool
    sensed: bool
    sense_deriv: bool
    frame_B_key: str
    frame_F_key: str | None

    def __init__(
        self,
        sense_translation: bool = True,
        sense_rotation: bool = True,
        sensed: bool = True,
        sense_deriv: bool = False,
        frame_B_key: str = "world",
        frame_F_key: str | None = None,
    ) -> None:
        self.sense_translation = sense_translation
        self.sense_rotation = sense_rotation
        self.sensed = sensed
        self.sense_deriv = sense_deriv
        self.frame_B_key = frame_B_key
        self.frame_F_key = frame_F_key


@beartype
class TransformSensorParam(PhysicalElementParam):
    pass


@beartype
class TransformSensorRuntime(PhysicalElementRuntime):
    pos: np.ndarray
    quat: np.ndarray
    vel: np.ndarray
    omega: np.ndarray
    frame_B: Frame
    frame_F: Frame | None

    def __init__(
        self,
        frame_B: Frame | None = None,
        frame_F: Frame | None = None,
    ) -> None:
        self.pos = np.zeros(3, dtype=np.float64)
        self.quat = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        self.vel = np.zeros(3, dtype=np.float64)
        self.omega = np.zeros(3, dtype=np.float64)
        self.frame_B = WORLD_FRAME if frame_B is None else frame_B
        self.frame_F = frame_F


@beartype
class TransformSensor(MechanismComponent, SensibleComp):
    conf: TransformSensorConf
    param: TransformSensorParam
    runtime: TransformSensorRuntime

    def __init__(
        self,
        uname: str,
        sense_translation: bool = True,
        sense_rotation: bool = True,
        frame_B: Frame | None = None,
        frame_F: Frame | None = None,
        sense_deriv: bool = False,
        conf: TransformSensorConf | None = None,
        param: TransformSensorParam | None = None,
        runtime: TransformSensorRuntime | None = None,
    ) -> None:
        if not sense_translation and not sense_rotation:
            raise ValueError(
                f"TransformSensor {uname!r}: at least one of sense_translation/sense_rotation must be True"
            )
        MechanismComponent.__init__(self, uname=uname)
        fr_B = WORLD_FRAME if frame_B is None else frame_B
        self.conf = (
            TransformSensorConf(
                sense_translation=sense_translation,
                sense_rotation=sense_rotation,
                sensed=True,
                sense_deriv=sense_deriv,
                frame_B_key=fr_B.uname,
                frame_F_key=None if frame_F is None else frame_F.uname,
            )
            if conf is None
            else conf
        )
        self.param = TransformSensorParam() if param is None else param
        self.runtime = (
            TransformSensorRuntime(frame_B=fr_B, frame_F=frame_F)
            if runtime is None
            else runtime
        )

    def gen_recdata_list(self) -> list[Sensor]:
        if not self.conf.sensed:
            return []
        sen = TransformSensorBus(
            name=self.uname,
            sense_translation=self.conf.sense_translation,
            sense_rotation=self.conf.sense_rotation,
            sense_deriv=self.conf.sense_deriv,
        )
        sen.attach = self.uname
        return [sen]

    def connect_B(self, frame: Frame) -> None:
        self.runtime.frame_B = frame
        self.conf.frame_B_key = frame.uname

    def connect_F(self, frame: Frame) -> None:
        self.runtime.frame_F = frame
        self.conf.frame_F_key = frame.uname

    def update_from_frames(self) -> None:
        fr_F = self.runtime.frame_F
        if fr_F is None:
            raise RuntimeError(f"TransformSensor {self.uname!r}: frame_F is None")
        pos = fr_F.runtime.r_o
        vel = fr_F.runtime.v_o
        omega = fr_F.runtime.omega
        R = fr_F.runtime.R
        quat = _rotm2quat(R)
        self.runtime.pos = pos.copy()
        self.runtime.quat = quat.copy()
        self.runtime.vel = vel.copy()
        self.runtime.omega = omega.copy()


@beartype
def _rotm2quat(R: np.ndarray) -> np.ndarray:
    m = np.asarray(R, dtype=np.float64).reshape(3, 3)
    tr = float(m[0, 0] + m[1, 1] + m[2, 2])
    if tr > 0.0:
        s = np.sqrt(tr + 1.0) * 2.0
        qw = 0.25 * s
        qx = (m[2, 1] - m[1, 2]) / s
        qy = (m[0, 2] - m[2, 0]) / s
        qz = (m[1, 0] - m[0, 1]) / s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2.0
        qw = (m[2, 1] - m[1, 2]) / s
        qx = 0.25 * s
        qy = (m[0, 1] + m[1, 0]) / s
        qz = (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2.0
        qw = (m[0, 2] - m[2, 0]) / s
        qx = (m[0, 1] + m[1, 0]) / s
        qy = 0.25 * s
        qz = (m[1, 2] + m[2, 1]) / s
    else:
        s = np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2.0
        qw = (m[1, 0] - m[0, 1]) / s
        qx = (m[0, 2] + m[2, 0]) / s
        qy = (m[1, 2] + m[2, 1]) / s
        qz = 0.25 * s
    result = np.array([qw, qx, qy, qz], dtype=np.float64)
    n = float(np.linalg.norm(result))
    if n > 0.0:
        result = result / n
    return result
