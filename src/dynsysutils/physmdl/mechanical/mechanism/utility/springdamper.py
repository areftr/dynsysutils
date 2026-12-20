import numpy as np
from sciutils.linalg import cross

from dynsysutils.physmdl.element import (
    PhysicalElementConf,
    PhysicalElementParam,
    PhysicalElementRuntime,
    SensibleComp,
)
from dynsysutils.physmdl.sensor import Sensor
from dynsysutils.physmdl.mechanical.mechanism.component import MechanismComponent
from dynsysutils.physmdl.mechanical.element.frame import Frame
from dynsysutils.physmdl.mechanical.sensor import (
    MechanicalSensor,
    MechanicalSignal,
    TranslationalKinBus,
    WrenchBus,
)
from beartype import beartype


@beartype
class SpringDamperConf(PhysicalElementConf):
    sense_deriv: bool
    frame_B_key: str | None
    frame_F_key: str | None

    def __init__(
        self,
        sense_deriv: bool = False,
        frame_B_key: str | None = None,
        frame_F_key: str | None = None,
    ) -> None:
        self.sense_deriv = sense_deriv
        self.frame_B_key = frame_B_key
        self.frame_F_key = frame_F_key


@beartype
class SpringDamperParam(PhysicalElementParam):
    k: np.float64
    c: np.float64
    L0: float

    def __init__(
        self,
        k: np.float64 | float = 0.0,
        c: np.float64 | float = 0.0,
        L0: float = 0.0,
    ) -> None:
        self.k = np.float64(k)
        self.c = np.float64(c)
        self.L0 = float(L0)


@beartype
class SpringDamperRuntime(PhysicalElementRuntime):
    frc_on_B: np.ndarray
    frc_on_F: np.ndarray
    length: np.float64
    length_dot: np.float64
    frame_B: Frame | None
    frame_F: Frame | None

    def __init__(
        self,
        frame_B: Frame | None = None,
        frame_F: Frame | None = None,
    ) -> None:
        self.frc_on_B = np.zeros(3, dtype=np.float64)
        self.frc_on_F = np.zeros(3, dtype=np.float64)
        self.length = np.float64(0.0)
        self.length_dot = np.float64(0.0)
        self.frame_B = frame_B
        self.frame_F = frame_F


@beartype
class SpringDamperSensor(MechanicalSensor):
    def __init__(self, N_max: int | None = None, name: str = "spring_damper") -> None:
        super().__init__(N_max=N_max, name=name)
        self.add_bus(TranslationalKinBus(name="rel"))
        self.add_bus(WrenchBus(name="wrench"))
        self.add_sig(MechanicalSignal(name="length", unit="m"))
        self.add_sig(MechanicalSignal(name="length_dot", unit="m/s"))


@beartype
class SpringDamper(MechanismComponent, SensibleComp):
    conf: SpringDamperConf
    param: SpringDamperParam
    runtime: SpringDamperRuntime

    def __init__(
        self,
        uname: str,
        param: SpringDamperParam | None = None,
        frame_B: Frame | None = None,
        frame_F: Frame | None = None,
        k: np.float64 | float | None = None,
        c: np.float64 | float | None = None,
        L0: float = 0.0,
        sense_deriv: bool = False,
        conf: SpringDamperConf | None = None,
        runtime: SpringDamperRuntime | None = None,
    ) -> None:
        MechanismComponent.__init__(self, uname=uname)
        self.conf = (
            SpringDamperConf(
                sense_deriv=sense_deriv,
                frame_B_key=None if frame_B is None else frame_B.uname,
                frame_F_key=None if frame_F is None else frame_F.uname,
            )
            if conf is None
            else conf
        )
        self.param = SpringDamperParam(L0=L0) if param is None else param
        if k is not None:
            self.param.k = np.float64(k)
        if c is not None:
            self.param.c = np.float64(c)
        self.runtime = (
            SpringDamperRuntime(frame_B=frame_B, frame_F=frame_F)
            if runtime is None
            else runtime
        )

    def gen_recdata_list(self) -> list[Sensor]:
        if not self.conf.sense_deriv:
            return []
        sen = SpringDamperSensor(name=self.uname)
        sen.attach = self.uname
        return [sen]

    def connect_B(self, frame: Frame) -> None:
        self.runtime.frame_B = frame
        self.conf.frame_B_key = frame.uname

    def connect_F(self, frame: Frame) -> None:
        self.runtime.frame_F = frame
        self.conf.frame_F_key = frame.uname

    def force_on_B_F(
        self,
        r_B: np.ndarray,
        r_F: np.ndarray,
        v_B: np.ndarray | None = None,
        v_F: np.ndarray | None = None,
        L0: float = 0.0,
    ) -> tuple[np.ndarray, np.ndarray]:
        d = np.asarray(r_F, dtype=np.float64).reshape(3) - np.asarray(r_B, dtype=np.float64).reshape(3)
        L = float(np.linalg.norm(d))
        if L < 1e-12:
            z = np.zeros(3, dtype=np.float64)
            return z, z
        n = d / L
        f_s = float(self.param.k) * (L - float(L0))
        f_d = 0.0
        if v_B is not None and v_F is not None:
            v_rel = np.asarray(v_F, dtype=np.float64).reshape(3) - np.asarray(
                v_B, dtype=np.float64
            ).reshape(3)
            f_d = float(self.param.c) * float(np.dot(v_rel, n))
        f = (f_s + f_d) * n
        return f, -f

    def update_kinematics(self) -> None:
        fr_B = self.runtime.frame_B
        fr_F = self.runtime.frame_F
        if fr_B is None or fr_F is None:
            return None
        r_B = fr_B.runtime.r_o
        r_F = fr_F.runtime.r_o
        d = r_F - r_B
        self.runtime.length = np.float64(np.linalg.norm(d))
        v_B = fr_B.runtime.v_o
        v_F = fr_F.runtime.v_o
        if float(self.runtime.length) < 1e-12:
            self.runtime.length_dot = np.float64(0.0)
            return None
        n = d / float(self.runtime.length)
        self.runtime.length_dot = np.float64(np.dot(v_F - v_B, n))
        return None

    def update_force(self) -> None:
        fr_B = self.runtime.frame_B
        fr_F = self.runtime.frame_F
        if fr_B is None or fr_F is None:
            self.runtime.frc_on_B = np.zeros(3, dtype=np.float64)
            self.runtime.frc_on_F = np.zeros(3, dtype=np.float64)
            return None
        r_B = fr_B.runtime.r_o
        r_F = fr_F.runtime.r_o
        v_B = fr_B.runtime.v_o
        v_F = fr_F.runtime.v_o
        f_B, f_F = self.force_on_B_F(r_B, r_F, v_B, v_F, L0=self.param.L0)
        self.runtime.frc_on_B = f_B
        self.runtime.frc_on_F = f_F
        return None

    def contribute_body_wrench(self, mech, pure_dyn_dict: dict) -> None:
        self._add_end_wrench(mech, pure_dyn_dict, self.runtime.frame_B, self.runtime.frc_on_B)
        self._add_end_wrench(mech, pure_dyn_dict, self.runtime.frame_F, self.runtime.frc_on_F)

    def _add_end_wrench(
        self,
        mech,
        pure_dyn_dict: dict,
        frame: Frame | None,
        frc: np.ndarray,
    ) -> None:
        from dynsysutils.physmdl.mechanical.dynamics.common import (
            _upstream_body,
            body_com_world,
            body_key,
        )

        if frame is None:
            return None
        body = _upstream_body(mech, frame)
        if body is None:
            return None
        key = body_key(body)
        blk = pure_dyn_dict.get(key)
        if blk is None:
            return None
        r = frame.runtime.r_o - body_com_world(body)
        F = frc
        wrench = np.concatenate([F, cross(r, F)])
        blk.E = blk.E.reshape(-1) + wrench
        return None
