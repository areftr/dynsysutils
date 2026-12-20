import numpy as np

from sciutils.rotation.inertia import cal_I_mat

from dynsysutils.physmdl.element import (
    PhysicalElementConf,
    PhysicalElementParam,
    PhysicalElementRuntime,
    SensibleComp,
)
from dynsysutils.physmdl.mechanical.mechanism.component import MechanismComponent
from dynsysutils.physmdl.mechanical.element.frame import Frame
from dynsysutils.physmdl.mechanical.element.geometrical import (
    Geometrical,
    GeometricalConf,
    GeometricalParam,
    GeometricalRuntime,
)
from dynsysutils.physmdl.mechanical.sensor import (
    KinSensor,
    MechanicalSensor,
    MechanicalSignalBus,
    RotationalKinBus,
    TranslationalKinBus,
)
from dynsysutils.physmdl.sensor import Sensor
from dynsysutils.physmdl.mechanical.element.geometry import Geometry
from beartype import beartype


@beartype
class BodyConf(GeometricalConf):
    sense: bool
    sense_com: bool
    sense_deriv: bool
    sensor_name: str | None
    frame_key: str
    frame_com_key: str | None
    attached_chld_jnt_keys: list[str] | None
    attached_prnt_body_keys: list[str] | None
    attached_chld_body_keys: list[str] | None
    attached_prnt_jnt_key: str | None
    attached_prnt_body_key: str | None
    prnt_jnt_chain_keys: list[str]

    def __init__(
        self,
        sense: bool = True,
        sense_com: bool = True,
        sense_deriv: bool = False,
        sensor_name: str | None = None,
        frame_key: str = "",
        frame_com_key: str | None = None,
    ) -> None:
        super().__init__(frame_key=frame_key)
        self.sense = sense
        self.sense_com = sense_com
        self.sense_deriv = sense_deriv
        self.sensor_name = sensor_name
        self.frame_com_key = frame_com_key
        self.attached_chld_jnt_keys = None
        self.attached_prnt_body_keys = None
        self.attached_chld_body_keys = None
        self.attached_prnt_jnt_key = None
        self.attached_prnt_body_key = None
        self.prnt_jnt_chain_keys = []


@beartype
class BodyParam(GeometricalParam):
    mass: np.float64 | None
    r_c_rel_o_fBody: np.ndarray | None
    I_c_prnc_fBody: np.ndarray | None
    I_c_prdc_fBody: np.ndarray | None

    def __init__(
        self,
        mass: np.float64 | None = None,
        r_c_rel_o_fBody: np.ndarray | None = None,
        I_c_prnc_fBody: np.ndarray | None = None,
        I_c_prdc_fBody: np.ndarray | None = None,
    ) -> None:
        self.mass = None if mass is None else np.float64(mass)
        self.r_c_rel_o_fBody = (
            None if r_c_rel_o_fBody is None else np.asarray(r_c_rel_o_fBody, dtype=np.float64).reshape(3)
        )
        self.I_c_prnc_fBody = (
            None if I_c_prnc_fBody is None else np.asarray(I_c_prnc_fBody, dtype=np.float64).reshape(3)
        )
        self.I_c_prdc_fBody = (
            None if I_c_prdc_fBody is None else np.asarray(I_c_prdc_fBody, dtype=np.float64).reshape(3)
        )


@beartype
class BodyRuntime(GeometricalRuntime):
    frame_com: Frame | None

    def __init__(self, frame: Frame, frame_com: Frame | None = None) -> None:
        super().__init__(frame=frame)
        self.frame_com = frame_com


@beartype
class RigidBodySensor(MechanicalSensor):
    def __init__(
        self,
        N_max: int | None = None,
        name: str = "body_sen",
        sense_org: bool = True,
        sense_com: bool = True,
        sense_deriv: bool = False,
    ) -> None:
        super().__init__(N_max=N_max, name=name)
        if sense_org:
            org = MechanicalSignalBus(name="org")
            org.add_bus(TranslationalKinBus(name="lin", sense_deriv=sense_deriv))
            org.add_bus(RotationalKinBus(name="rot", sense_deriv=sense_deriv))
            self.add_bus(org)
        if sense_com:
            self.add_bus(TranslationalKinBus(name="com", sense_deriv=sense_deriv))

    def plot_lin(self, fig=None, axis_dict=None, label=None, timespan=None, title=None, windowname=None, linetype=None):
        result = self._plot_signals(
            fig=fig,
            axis_dict=axis_dict,
            label=label,
            signames=["org.lin.pos", "org.lin.vel", "org.lin.acc"],
            timespan=timespan,
            title=title,
            windowname=windowname if windowname is not None else (title if title is not None else "Linear kinematics"),
            linetype=linetype,
        )
        return result

    def plot_rot(self, fig=None, axis_dict=None, label=None, timespan=None, title=None, windowname=None, linetype=None):
        result = self._plot_signals(
            fig=fig,
            axis_dict=axis_dict,
            label=label,
            signames=["org.rot.omega", "org.rot.alpha"],
            timespan=timespan,
            title=title,
            windowname=windowname if windowname is not None else (title if title is not None else "Rotational kinematics"),
            linetype=linetype,
        )
        return result

    def plot_path(self, fig=None, ax=None, label=None, windowname=None, linetype=None, title=None):
        result = self._plot_path(
            pos_key="org.lin.pos",
            fig=fig,
            ax=ax,
            label=label,
            windowname=windowname,
            linetype=linetype,
            title=title,
        )
        return result


@beartype
class RigidBody(MechanismComponent, Geometrical, SensibleComp):
    conf: BodyConf
    param: BodyParam
    runtime: BodyRuntime

    def __init__(
        self,
        uname: str,
        param: BodyParam,
        vis: dict | None = None,
        geo: Geometry | None = None,
        frame: Frame | None = None,
        frame_com: Frame | None = None,
        sense: bool = True,
        sense_com: bool = True,
        sense_deriv: bool = False,
        conf: BodyConf | None = None,
        runtime: BodyRuntime | None = None,
    ) -> None:
        MechanismComponent.__init__(self, uname=uname)
        Geometrical.__init__(self, uname=uname, geo=geo, frame=frame, vis=vis)
        fr = self.runtime.frame
        fr_com = frame_com
        if fr_com is None and param.r_c_rel_o_fBody is not None:
            fr_com = Frame(uname=f"f_{uname}_com")
            fr_com.conf.connected_to = fr
            if fr.conf.connected_to is None:
                fr.conf.connected_to = fr_com
        self.conf = (
            BodyConf(
                sense=sense,
                sense_com=sense_com,
                sense_deriv=sense_deriv,
                frame_key=fr.uname,
                frame_com_key=None if fr_com is None else fr_com.uname,
            )
            if conf is None
            else conf
        )
        self.param = param
        self.runtime = BodyRuntime(frame=fr, frame_com=fr_com) if runtime is None else runtime
        if self.conf.sense or self.conf.sense_com:
            if self.conf.sense:
                self.runtime.frame.conf.sensed = True
            if self.conf.sense_com and self.runtime.frame_com is not None:
                self.runtime.frame_com.conf.sensed = True

    def gen_recdata_list(self) -> list[Sensor]:
        if not (self.conf.sense or self.conf.sense_com):
            return []
        sen_name = f"{self.uname}_sen" if self.conf.sensor_name is None else self.conf.sensor_name
        sen = RigidBodySensor(
            name=sen_name,
            sense_org=self.conf.sense,
            sense_com=self.conf.sense_com,
            sense_deriv=self.conf.sense_deriv,
        )
        sen.attach = self.uname
        return [sen]
