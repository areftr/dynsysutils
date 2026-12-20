import numpy
import numpy as np

from dynsysutils.physmdl.sensor import Sensor
from sciutils.rotation.elementary import Rx, Ry, Rz

from dynsysutils.physmdl.mechanical.mechanism.joint.joint import Joint, JointParam
from dynsysutils.physmdl.mechanical.sensor import (
    MechanicalSensor,
    MechanicalSignal,
    MechanicalSignalBus,
    ScalarRotationalKinBus,
    WrenchBus,
)
from beartype import beartype


@beartype
class RevoluteJointParam(JointParam):
    free_axis_index: int
    k: np.float64 | None
    c: np.float64 | None
    q_eq: np.float64

    def __init__(
        self,
        free_axis_index: int = 3,
        k: np.float64 | None = None,
        c: np.float64 | None = None,
        q_eq: np.float64 | float = 0.0,
    ) -> None:
        self.free_axis_index = int(free_axis_index)
        self.k = None if k is None else np.float64(k)
        self.c = None if c is None else np.float64(c)
        self.q_eq = np.float64(q_eq)


@beartype
class RevoluteJointSensor(MechanicalSensor):
    def __init__(
        self,
        N_max: int | None = None,
        name: str = "",
        effort_actuated: bool = False,
        motion_actuated: bool = False,
        sense_deriv: bool = False,
    ) -> None:
        super().__init__(N_max=N_max, name=name)
        self.add_bus(ScalarRotationalKinBus(name="kin", sense_deriv=sense_deriv))
        if sense_deriv:
            self.add_bus(WrenchBus(name="con"))
            eff = MechanicalSignalBus(name="eff")
            eff.add_sig(MechanicalSignal(name="trq", unit="N.m"))
            self.add_bus(eff)
        if effort_actuated or motion_actuated:
            cmd = MechanicalSignalBus(name="cmd")
            if effort_actuated:
                cmd.add_sig(MechanicalSignal(name="trq", unit="N.m"))
            if motion_actuated:
                cmd.add_sig(MechanicalSignal(name="theta", unit="rad"))
                cmd.add_sig(MechanicalSignal(name="omega", unit="rad/s"))
                if sense_deriv:
                    cmd.add_sig(MechanicalSignal(name="alpha", unit="rad/s^2"))
            self.add_bus(cmd)

    def record_cmd(self, u_j: np.ndarray, i_step: int) -> None:
        i = 0
        if self.has_sig("cmd.trq"):
            self.get_sig("cmd.trq").data[i_step] = u_j[i]
            i += 1
        if self.has_sig("cmd.theta"):
            self.get_sig("cmd.theta").data[i_step] = u_j[i]
            self.get_sig("cmd.omega").data[i_step] = u_j[i + 1]
            if self.has_sig("cmd.alpha"):
                self.get_sig("cmd.alpha").data[i_step] = u_j[i + 2]

    def plot(self, fig=None, axis_dict=None, label=None, signames=None, timespan=None, title=None, windowname=None, linetype=None):
        if signames is None:
            signames = ["kin.theta", "kin.omega", "kin.alpha", "eff.trq"]
        result = self._plot_signals(
            fig=fig,
            axis_dict=axis_dict,
            label=label,
            signames=signames,
            timespan=timespan,
            title=title,
            windowname=windowname,
            linetype=linetype,
        )
        return result


@beartype
class RevoluteJoint(Joint):
    param: RevoluteJointParam

    def __init__(
        self,
        uname: str,
        free_axis_index: int = 3,
        motion_actuated_dof: list[int] | None = None,
        effort_actuated_dof: list[int] | None = None,
        sensed: bool = True,
        param: RevoluteJointParam | None = None,
        k: numpy.float64 | None = None,
        c: numpy.float64 | None = None,
        q_eq: numpy.float64 | float | None = None,
        sense_deriv: bool = False,
    ) -> None:
        if param is not None:
            free_axis_index = param.free_axis_index
            if k is None:
                k = param.k
            if c is None:
                c = param.c
            if q_eq is None:
                q_eq = param.q_eq
        if free_axis_index not in (3, 4, 5):
            raise ValueError("RevoluteJoint free_axis_index must be in {3,4,5}")
        if motion_actuated_dof is None:
            motion = None
        else:
            motion = motion_actuated_dof
        if effort_actuated_dof is None:
            if motion_actuated_dof is None:
                effort = [free_axis_index]
            else:
                effort = None
        else:
            effort = effort_actuated_dof
        if param is None:
            param = RevoluteJointParam(
                free_axis_index=free_axis_index,
                k=k,
                c=c,
                q_eq=0.0 if q_eq is None else q_eq,
            )
        else:
            if k is not None:
                param.k = np.float64(k)
            if c is not None:
                param.c = np.float64(c)
            if q_eq is not None:
                param.q_eq = np.float64(q_eq)
        super().__init__(
            uname=uname,
            np_val=1,
            nv_val=1,
            dof_structural=[free_axis_index],
            motion_actuated_dof=motion,
            effort_actuated_dof=effort,
            sensed=sensed,
            param=param,
            sense_deriv=sense_deriv,
        )

    def gen_recdata_list(self) -> list[Sensor]:
        if not self.conf.sensed:
            return []
        sen = RevoluteJointSensor(
            name=self.name or self.uname or "hjnt",
            effort_actuated=bool(len(self.conf.dof_effcmd) > 0),
            motion_actuated=bool(len(self.conf.dof_motcmd) > 0),
            sense_deriv=self.conf.sense_deriv,
        )
        sen.attach = self.uname
        return [self._attach_constraint_effort_sigs(sen)]

    def update_primitive(self, x: numpy.ndarray, u: numpy.ndarray) -> None:
        super().update_primitive(x, u)
        axis = int(self.param.free_axis_index) - 3
        rt = self.runtime
        mot = rt.motion
        th = float(mot.q[0])
        om = float(mot.qd[0])
        e = np.zeros(3, dtype=np.float64)
        e[axis] = 1.0
        if axis == 0:
            rt.R_rel_prnt_fPrnt = Rx(th)
        elif axis == 1:
            rt.R_rel_prnt_fPrnt = Ry(th)
        else:
            rt.R_rel_prnt_fPrnt = Rz(th)
        rt.r_rel_prnt_fPrnt = np.zeros(3, dtype=np.float64)
        rt.v_rel_prnt_fPrnt = np.zeros(3, dtype=np.float64)
        rt.omega_rel_prnt_fPrnt = e * om
        rt.a_rel_prnt_fPrnt = np.zeros(3, dtype=np.float64)
        rt.alpha_rel_prnt_fPrnt = e * float(mot.qdd[0])

    @property
    def k(self) -> numpy.float64 | None:
        result = self.param.k
        return result

    @property
    def c(self) -> numpy.float64 | None:
        result = self.param.c
        return result
