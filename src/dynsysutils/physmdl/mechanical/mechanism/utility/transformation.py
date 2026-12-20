import numpy as np

from dynsysutils.physmdl.element import (
    PhysicalElementConf,
    PhysicalElementParam,
    PhysicalElementRuntime,
)
from dynsysutils.physmdl.mechanical.mechanism.component import MechanismComponent
from dynsysutils.physmdl.mechanical.element.frame import Frame
from dynsysutils.physmdl.mechanical.sensor import (
    KinSensor,
    MechanicalSensor,
    MechanicalSignal,
)
from beartype import beartype


@beartype
class TransformationConf(PhysicalElementConf):
    frame_B_key: str | None
    frame_F_key: str | None

    def __init__(
        self,
        frame_B_key: str | None = None,
        frame_F_key: str | None = None,
    ) -> None:
        self.frame_B_key = frame_B_key
        self.frame_F_key = frame_F_key


@beartype
class TransformationParam(PhysicalElementParam):
    r_rel_prnt_fPrnt: np.ndarray | None
    R_rel_prnt_fPrnt: np.ndarray | None

    def __init__(
        self,
        r_rel_prnt_fPrnt: np.ndarray | None = None,
        R_rel_prnt_fPrnt: np.ndarray | None = None,
    ) -> None:
        if r_rel_prnt_fPrnt is None:
            self.r_rel_prnt_fPrnt = np.zeros((3,), dtype=np.float64)
        else:
            self.r_rel_prnt_fPrnt = np.asarray(r_rel_prnt_fPrnt, dtype=np.float64).reshape(3)
        if R_rel_prnt_fPrnt is None:
            self.R_rel_prnt_fPrnt = np.eye(3, dtype=np.float64)
        else:
            self.R_rel_prnt_fPrnt = np.asarray(R_rel_prnt_fPrnt, dtype=np.float64).reshape(3, 3)


@beartype
class TransformPoseSensor(MechanicalSensor):
    """Pose of follower frame F expressed in / relative to base frame B."""

    def __init__(
        self,
        N_max: int | None = None,
        name: str = "transform",
        sense_deriv: bool = False,
    ) -> None:
        super().__init__(N_max=N_max, name=name)
        kin = KinSensor(name="kin", sense_deriv=sense_deriv)
        self.add_bus(kin)
        self.add_sig(MechanicalSignal(name="r_F_rel_B", shape=(3,), unit="m"))
        self.add_sig(MechanicalSignal(name="R_F_rel_B", shape=(3, 3), unit="1"))

    def plot_path(self, fig=None, ax=None, label=None, windowname=None, linetype=None, title=None):
        result = self._plot_path(
            pos_key="kin.lin.pos",
            fig=fig,
            ax=ax,
            label=label,
            windowname=windowname,
            linetype=linetype,
            title=title,
        )
        return result


@beartype
class TransformationRuntime(PhysicalElementRuntime):
    frame_B: Frame | None
    frame_F: Frame | None

    def __init__(
        self,
        frame_B: Frame | None = None,
        frame_F: Frame | None = None,
    ) -> None:
        self.frame_B = frame_B
        self.frame_F = frame_F


@beartype
class Transformation(MechanismComponent):
    """Fixed pose map: frame_F is frame_B transformed by param (r, R)."""

    conf: TransformationConf
    param: TransformationParam
    runtime: TransformationRuntime

    def __init__(
        self,
        uname: str,
        param: TransformationParam | None = None,
        frame_B: Frame | None = None,
        frame_F: Frame | None = None,
        conf: TransformationConf | None = None,
        runtime: TransformationRuntime | None = None,
    ) -> None:
        super().__init__(uname=uname)
        self.conf = (
            TransformationConf(
                frame_B_key=None if frame_B is None else frame_B.uname,
                frame_F_key=None if frame_F is None else frame_F.uname,
            )
            if conf is None
            else conf
        )
        self.param = TransformationParam() if param is None else param
        self.runtime = (
            TransformationRuntime(frame_B=frame_B, frame_F=frame_F)
            if runtime is None
            else runtime
        )

    def connect_B(self, frame: Frame) -> None:
        self.runtime.frame_B = frame
        self.conf.frame_B_key = frame.uname
        frame.register_child(self.uname)
        self.register_parent(frame.uname)

    def connect_F(self, frame: Frame) -> None:
        self.runtime.frame_F = frame
        self.conf.frame_F_key = frame.uname
        if frame.conf.owner_uname is not None:
            self.register_child(frame.conf.owner_uname)
        frame.register_parent(self.uname)

    def pose_F_from_B(self, r_B: np.ndarray, R_B: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        fr_F = self.runtime.frame_F
        if fr_F is None:
            raise RuntimeError(f"Transformation {self.uname!r}: frame_F is None")
        R_rel = self.param.R_rel_prnt_fPrnt
        r_rel = self.param.r_rel_prnt_fPrnt
        R_F = R_B @ R_rel
        r_F = r_B + R_B @ r_rel
        fr_F.runtime.R = R_F
        fr_F.runtime.r_o = r_F
        return r_F, R_F

    # Legacy parent/child uname hooks (assembly migration): map to frame connects.
    def register_parent(self, prnt_uname: str) -> None:
        super().register_parent(prnt_uname)

    def register_child(self, chld_uname: str) -> None:
        super().register_child(chld_uname)
