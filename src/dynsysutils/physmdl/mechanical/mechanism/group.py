import numpy as np
from sciutils.linalg import cross

from dynsysutils.physmdl.element import PhysicalElementConf, SensibleComp
from dynsysutils.physmdl.mechanical.mechanism.body.body import RigidBody
from dynsysutils.physmdl.mechanical.mechanism.component import MechanismComponent
from dynsysutils.physmdl.mechanical.sensor import TranslationalKinSensor
from dynsysutils.physmdl.sensor import Sensor
from beartype import beartype


@beartype
def cal_com_kinstates(
    components: list[MechanismComponent],
) -> tuple[np.ndarray, np.ndarray]:
    mass_tot = 0.0
    r_sum = np.zeros(3, dtype=np.float64)
    v_sum = np.zeros(3, dtype=np.float64)
    for comp in components:
        if not isinstance(comp, RigidBody):
            continue
        if comp.param.mass is None:
            continue
        m = float(comp.param.mass)
        R = comp.runtime.frame.runtime.R
        r_o = comp.runtime.frame.runtime.r_o
        v_o = comp.runtime.frame.runtime.v_o
        omega = comp.runtime.frame.runtime.omega
        r_c_rel = comp.param.r_c_rel_o_fBody
        if r_c_rel is None:
            r_c = r_o
            v_c = v_o
        else:
            r_c_a = r_c_rel
            r_c = r_o + R @ r_c_a
            v_c = v_o + cross(omega, R @ r_c_a)
        mass_tot += m
        r_sum += m * r_c
        v_sum += m * v_c
    if mass_tot <= 0.0:
        result = (np.zeros(3, dtype=np.float64), np.zeros(3, dtype=np.float64))
        return result
    result = (r_sum / mass_tot, v_sum / mass_tot)
    return result


@beartype
def cal_com_accel(components: list[MechanismComponent]) -> np.ndarray:
    mass_tot = 0.0
    a_sum = np.zeros(3, dtype=np.float64)
    for comp in components:
        if not isinstance(comp, RigidBody):
            continue
        if comp.param.mass is None:
            continue
        m = float(comp.param.mass)
        mass_tot += m
        a_c = np.zeros(3, dtype=np.float64)
        a_sum += m * a_c
    if mass_tot <= 0.0:
        result = np.zeros(3, dtype=np.float64)
        return result
    result = a_sum / mass_tot
    return result


@beartype
class MechanismGroupConf(PhysicalElementConf):
    sensed: bool
    sense_deriv: bool
    sensor_name: str

    def __init__(
        self,
        sensed: bool = False,
        sense_deriv: bool = False,
        sensor_name: str = "mech",
    ) -> None:
        self.sensed = sensed
        self.sense_deriv = sense_deriv
        self.sensor_name = sensor_name


@beartype
class MechanismGroup(MechanismComponent, SensibleComp):
    conf: MechanismGroupConf
    components: list[MechanismComponent]
    subgroups: list["MechanismGroup"]

    def __init__(
        self,
        uname: str,
        components: list[MechanismComponent] | None = None,
        subgroups: list["MechanismGroup"] | None = None,
        conf: MechanismGroupConf | None = None,
    ) -> None:
        MechanismComponent.__init__(self, uname=uname)
        self.conf = MechanismGroupConf() if conf is None else conf
        self.name = uname
        self.components = [] if components is None else list(components)
        self.subgroups = [] if subgroups is None else list(subgroups)

    def gen_recdata_list(self) -> list[Sensor]:
        if not self.conf.sensed:
            return []
        sen = TranslationalKinSensor(name=self.conf.sensor_name, sense_deriv=self.conf.sense_deriv)
        sen.attach = self.uname
        return [sen]

    def __getitem__(self, i: int) -> MechanismComponent:
        result = self.components[i]
        return result

    def cal_com_kinstates(
        self,
        components: list[MechanismComponent] | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        comps = self.components if components is None else components
        result = cal_com_kinstates(comps)
        return result

    def cal_com_accel(
        self,
        components: list[MechanismComponent] | None = None,
    ) -> np.ndarray:
        comps = self.components if components is None else components
        result = cal_com_accel(comps)
        return result
