import numpy as np

from dynsysutils.datalib.runrec import RunRec
from dynsysutils.enums import PrintMode
from dynsysutils.physmdl.element import (
    PhysicalComp,
    PhysicalElementConf,
    PhysicalElementParam,
    PhysicalElementRuntime,
)
from dynsysutils.physmdl.iomap import ActuatorInputMapEntry
from dynsysutils.physmdl.physical import PhysicalEntity
from dynsysutils.physmdl.sensor import Sensor
from dynsysutils.physmdl.utils.opt.evlopt import EvlOpt
from dynsysutils.utils.struct_eq import struct_equal
from beartype import beartype


@beartype
class PhysicalModelConf(PhysicalElementConf):
    pass


@beartype
class PhysicalModelParam(PhysicalElementParam):
    pass


@beartype
class PhysicalModelRuntime(PhysicalElementRuntime):
    time: np.float64

    def __init__(self, time: np.float64 = np.float64(0.0)) -> None:
        self.time = np.float64(time)


@beartype
class PhysicalModel(PhysicalEntity):
    name: str
    _n: int | None
    _nu: int | None
    conf: PhysicalModelConf
    param: PhysicalModelParam
    runtime: PhysicalModelRuntime
    actuator_u_slices: list[tuple[slice, str]]
    comp_dict: dict[str, PhysicalComp]
    map_sensor_to_path: dict[str, dict[str, str]]
    map_comp_to_u: dict[str, np.ndarray]
    map_u_to_actuator: list[ActuatorInputMapEntry]
    map_comp_to_x: dict[str, np.ndarray]
    map_comp_to_qddot: dict[str, np.ndarray]
    map_comp_to_xdot: dict[str, np.ndarray]
    map_u_to_sensor: list[tuple[int, str]]
    map_x_to_sensor: list[tuple[int, str]]
    map_xdot_to_sensor: list[tuple[int, str]]

    def __init__(
        self,
        name: str = "Physical Model",
        conf: PhysicalModelConf | None = None,
        param: PhysicalModelParam | None = None,
        runtime: PhysicalModelRuntime | None = None,
    ) -> None:
        self.name = name
        self._n = None
        self._nu = None
        self.conf = PhysicalModelConf() if conf is None else conf
        self.param = PhysicalModelParam() if param is None else param
        self.runtime = PhysicalModelRuntime() if runtime is None else runtime
        self.actuator_u_slices = []
        self.comp_dict = {}
        self.map_sensor_to_path = {}
        self.map_comp_to_u = {}
        self.map_u_to_actuator = []
        self.map_comp_to_x = {}
        self.map_comp_to_qddot = {}
        self.map_comp_to_xdot = {}
        self.map_u_to_sensor = []
        self.map_x_to_sensor = []
        self.map_xdot_to_sensor = []

    def set_time(self, time: np.float64) -> None:
        self.runtime.time = time

    def register_component(self, component: PhysicalComp) -> None:
        uname = component.uname
        if uname in self.comp_dict:
            raise ValueError(f"component uname already registered: {uname!r}")
        self.comp_dict[uname] = component

    @property
    def n(self) -> int:
        if self._n is None:
            raise RuntimeError(f"{type(self).__name__}.n is not set; call configure() first")
        result = self._n
        return result

    @property
    def nu(self) -> int:
        if self._nu is None:
            raise RuntimeError(f"{type(self).__name__}.nu is not set; call configure() first")
        result = self._nu
        return result

    def is_identical(self, other: object) -> bool:
        """Return True if *other* has identical structural config/params (ignoring runtime state & IC)."""
        if type(self) is not type(other):
            return False
        assert isinstance(other, PhysicalModel)
        if self.name != other.name or self._n != other._n or self._nu != other._nu:
            return False
        if not struct_equal(self.conf, other.conf):
            return False
        if not struct_equal(self.param, other.param):
            return False
        if not struct_equal(self.map_sensor_to_path, other.map_sensor_to_path):
            return False
        if not struct_equal(self.map_u_to_actuator, other.map_u_to_actuator):
            return False
        return True

    def configure(self) -> None:
        raise NotImplementedError

    def check_state(self, x: np.ndarray, tol: float = 1e-6) -> None:
        _ = (x, tol)
        return None

    def reset(self, x0: np.ndarray | None = None) -> None:
        _ = x0

    def gen_recdata_list(self) -> list[Sensor]:
        return []

    def evaluate(
        self,
        recdata: RunRec,
        tag: str,
        evlopt: EvlOpt,
        print_mode: PrintMode,
    ) -> None:
        _ = recdata
        _ = tag
        _ = evlopt
        _ = print_mode
        raise NotImplementedError

    def plot(
        self,
        recdata_dict: dict[str, RunRec],
        visopt=None,
        runtag: str | None = None,
    ) -> list:
        _ = runtag
        raise NotImplementedError

    def animate(self, recdata_dict: dict[str, RunRec], anmopt=None):
        raise NotImplementedError

    def xdot_fcn(
        self,
        t: np.float64,
        x: np.ndarray,
        u: np.ndarray | None = None,
    ) -> np.ndarray:
        _ = t
        _ = x
        _ = u
        raise NotImplementedError

    def record(
        self,
        i_step: int,
        t: np.float64,
        x: np.ndarray | None = None,
        xdot: np.ndarray | None = None,
        u: np.ndarray | None = None,
        plnt_recdata: dict[str, Sensor] | None = None,
    ) -> None:
        _ = i_step
        _ = t
        _ = x
        _ = xdot
        _ = u
        _ = plnt_recdata
        raise NotImplementedError
