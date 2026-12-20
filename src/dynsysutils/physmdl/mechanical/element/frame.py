import numpy as np

from beartype import beartype

from dynsysutils.physmdl.element import (
    PhysicalComp,
    PhysicalElementConf,
    PhysicalElementParam,
    PhysicalElementRuntime,
    SensibleComp,
)
from dynsysutils.physmdl.mechanical.element.element import MechanicalElement
from dynsysutils.physmdl.mechanical.sensor import MechanicalSensor, MechanicalSignal


@beartype
class FrameConf(PhysicalElementConf):
    sensed: bool
    owner_uname: str | None
    connected_to: "Frame | None"

    def __init__(
        self,
        sensed: bool = False,
        owner_uname: str | None = None,
        connected_to: "Frame | None" = None,
    ) -> None:
        self.sensed = bool(sensed)
        self.owner_uname = owner_uname
        self.connected_to = connected_to


@beartype
class FrameParam(PhysicalElementParam):
    pass


@beartype
class FrameRuntime(PhysicalElementRuntime):
    r_o: np.ndarray
    R: np.ndarray
    v_o: np.ndarray
    omega: np.ndarray
    a_o: np.ndarray
    alpha: np.ndarray

    def __init__(
        self,
        r_o: np.ndarray | None = None,
        R: np.ndarray | None = None,
        v_o: np.ndarray | None = None,
        omega: np.ndarray | None = None,
        a_o: np.ndarray | None = None,
        alpha: np.ndarray | None = None,
    ) -> None:
        self.r_o = np.zeros(3, dtype=np.float64) if r_o is None else r_o
        self.R = np.eye(3, dtype=np.float64) if R is None else R
        self.v_o = np.zeros(3, dtype=np.float64) if v_o is None else v_o
        self.omega = np.zeros(3, dtype=np.float64) if omega is None else omega
        self.a_o = np.zeros(3, dtype=np.float64) if a_o is None else a_o
        self.alpha = np.zeros(3, dtype=np.float64) if alpha is None else alpha


class FrameSensor(MechanicalSensor):
    def __init__(
        self,
        N_max: int | None = None,
        name: str = "frame",
        sense_deriv: bool = False,
    ) -> None:
        super().__init__(N_max=N_max, name=name)
        self.add_sig(MechanicalSignal(name="R", shape=(3, 3), unit="1"))
        self.add_sig(MechanicalSignal(name="omega", shape=(3,), unit="rad/s"))
        self.add_sig(MechanicalSignal(name="r_o", shape=(3,), unit="m"))
        self.add_sig(MechanicalSignal(name="v_o", shape=(3,), unit="m/s"))
        if sense_deriv:
            self.add_sig(MechanicalSignal(name="a_o", shape=(3,), unit="m/s^2"))
            self.add_sig(MechanicalSignal(name="alpha", shape=(3,), unit="rad/s^2"))


class Frame(MechanicalElement, SensibleComp):
    conf: FrameConf
    param: FrameParam
    runtime: FrameRuntime

    def __init__(
        self,
        uname: str,
        sensed: bool = False,
        conf: FrameConf | None = None,
        param: FrameParam | None = None,
        runtime: FrameRuntime | None = None,
    ) -> None:
        MechanicalElement.__init__(
            self,
            name=uname,
            conf=FrameConf(sensed=sensed) if conf is None else conf,
            param=FrameParam() if param is None else param,
            runtime=FrameRuntime() if runtime is None else runtime,
        )
        self.uname = uname
        self._chld_uname_list: list[str] = []
        self._prnt_uname_list: list[str] = []

    def register_child(self, chld_uname: str) -> None:
        self._chld_uname_list.append(chld_uname)

    def register_parent(self, prnt_uname: str) -> None:
        self._prnt_uname_list.append(prnt_uname)

    @property
    def chld_uname_list(self) -> list[str]:
        return self._chld_uname_list

    @property
    def prnt_uname_list(self) -> list[str]:
        return self._prnt_uname_list

    def __deepcopy__(self, memo: dict[int, object]) -> "Frame":
        import copy

        if self.uname == "world":
            memo[id(self)] = WORLD_FRAME
            return WORLD_FRAME
        cls = type(self)
        result = cls.__new__(cls)
        memo[id(self)] = result
        for key, val in self.__dict__.items():
            result.__dict__[key] = copy.deepcopy(val, memo)
        return result


def connect(upstream, downstream) -> Frame:
    u_f = upstream.runtime.frame_F
    d_b = downstream.runtime.frame_B
    if u_f is None and d_b is None:
        fr = Frame(uname=f"{upstream.uname}_F")
        upstream.runtime.frame_F = fr
        upstream.conf.frame_F_key = fr.uname
        downstream.runtime.frame_B = fr
        downstream.conf.frame_B_key = fr.uname
        upstream.register_child(downstream.uname)
        downstream.register_parent(upstream.uname)
        return fr
    if u_f is None:
        upstream.runtime.frame_F = d_b
        upstream.conf.frame_F_key = d_b.uname
        upstream.register_child(downstream.uname)
        downstream.register_parent(upstream.uname)
        return d_b
    if d_b is None:
        downstream.runtime.frame_B = u_f
        downstream.conf.frame_B_key = u_f.uname
        upstream.register_child(downstream.uname)
        downstream.register_parent(upstream.uname)
        return u_f
    if u_f is d_b:
        upstream.register_child(downstream.uname)
        downstream.register_parent(upstream.uname)
        return u_f
    downstream.runtime.frame_B = u_f
    downstream.conf.frame_B_key = u_f.uname
    upstream.register_child(downstream.uname)
    downstream.register_parent(upstream.uname)
    return u_f


WORLD_FRAME = Frame(uname="world")
