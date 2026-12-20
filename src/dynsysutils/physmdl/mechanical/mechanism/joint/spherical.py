import numpy
import numpy as np

from dynsysutils.physmdl.sensor import Sensor
from sciutils.rotation.quaternions import quat2rotm, quat_vec2mat

from dynsysutils.physmdl.mechanical.mechanism.joint.joint import Joint, JointParam
from dynsysutils.physmdl.mechanical.sensor import (
    MechanicalSensor,
    MechanicalSignal,
    MechanicalSignalBus,
    RotationalKinBus,
    WrenchBus,
)
from beartype import beartype


@beartype
class SphericalJointParam(JointParam):
    k: np.float64 | None
    c: np.float64 | None
    q_eq: np.ndarray

    def __init__(
        self,
        k: np.float64 | None = None,
        c: np.float64 | None = None,
        q_eq: np.ndarray | None = None,
    ) -> None:
        self.k = None if k is None else np.float64(k)
        self.c = None if c is None else np.float64(c)
        if q_eq is None:
            self.q_eq = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        else:
            self.q_eq = np.asarray(q_eq, dtype=np.float64).reshape(4)


@beartype
class SphericalJointSensor(MechanicalSensor):
    def __init__(
        self,
        N_max: int | None = None,
        name: str = "sjnt",
        effort_actuated: bool = False,
        motion_actuated: bool = False,
        sense_deriv: bool = False,
    ) -> None:
        super().__init__(N_max=N_max, name=name)
        self.add_bus(RotationalKinBus(name="kin", sense_deriv=sense_deriv))
        if sense_deriv:
            self.add_bus(WrenchBus(name="con"))
            if effort_actuated:
                eff = MechanicalSignalBus(name="eff")
                eff.add_sig(MechanicalSignal(name="trq", shape=(3,), unit="N.m"))
                self.add_bus(eff)
        if effort_actuated or motion_actuated:
            cmd = MechanicalSignalBus(name="cmd")
            if effort_actuated:
                cmd.add_sig(MechanicalSignal(name="trq", shape=(3,), unit="N.m"))
            if motion_actuated:
                cmd.add_sig(MechanicalSignal(name="quat", shape=(4,), unit="1"))
                cmd.add_sig(MechanicalSignal(name="omega", shape=(3,), unit="rad/s"))
                if sense_deriv:
                    cmd.add_sig(MechanicalSignal(name="alpha", shape=(3,), unit="rad/s^2"))
            self.add_bus(cmd)

    def record_cmd(self, u_j: np.ndarray, i_step: int) -> None:
        i = 0
        if self.has_sig("cmd.trq"):
            self.get_sig("cmd.trq").data[i_step, :] = u_j[i : i + 3]
            i += 3
        if self.has_sig("cmd.quat"):
            self.get_sig("cmd.quat").data[i_step, :] = u_j[i : i + 4]
            self.get_sig("cmd.omega").data[i_step, :] = u_j[i + 4 : i + 7]
            if self.has_sig("cmd.alpha"):
                self.get_sig("cmd.alpha").data[i_step, :] = u_j[i + 7 : i + 10]

    def plot(self, fig=None, axis_dict=None, label=None, signames=None, timespan=None, title=None, windowname=None, linetype=None):
        if signames is None:
            signames = ["kin.quat", "kin.omega", "kin.alpha"]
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
class SphericalJoint(Joint):
    param: SphericalJointParam

    def __init__(
        self,
        uname: str,
        sensed: bool = True,
        param: SphericalJointParam | None = None,
        k: numpy.float64 | None = None,
        c: numpy.float64 | None = None,
        q_eq: numpy.ndarray | None = None,
        motion_actuated_dof: list[int] | None = None,
        effort_actuated_dof: list[int] | None = None,
        sense_deriv: bool = False,
    ) -> None:
        if param is None:
            param = SphericalJointParam(k=k, c=c, q_eq=q_eq)
        else:
            if k is not None:
                param.k = np.float64(k)
            if c is not None:
                param.c = np.float64(c)
            if q_eq is not None:
                param.q_eq = np.asarray(q_eq, dtype=np.float64).reshape(4)
        super().__init__(
            uname=uname,
            np_val=4,
            nv_val=3,
            rot_np_when_motcmd=4,
            sensed=sensed,
            param=param,
            dof_structural=[3, 4, 5],
            motion_actuated_dof=motion_actuated_dof,
            effort_actuated_dof=effort_actuated_dof,
            sense_deriv=sense_deriv,
        )
        self.runtime.motion.q[0] = 1.0

    def gen_recdata_list(self) -> list[Sensor]:
        if not self.conf.sensed:
            return []
        sen = SphericalJointSensor(
            name=self.name or self.uname or "sjnt",
            effort_actuated=bool(len(self.conf.dof_effcmd) > 0),
            motion_actuated=bool(len(self.conf.dof_motcmd) > 0),
            sense_deriv=self.conf.sense_deriv,
        )
        sen.attach = self.uname
        return [self._attach_constraint_effort_sigs(sen)]

    def update_primitive(self, x: numpy.ndarray, u: numpy.ndarray) -> None:
        super().update_primitive(x, u)
        rt = self.runtime
        mot = rt.motion
        rt.r_rel_prnt_fPrnt = np.zeros(3, dtype=np.float64)
        rt.R_rel_prnt_fPrnt = quat2rotm(mot.q.reshape(4))
        rt.v_rel_prnt_fPrnt = np.zeros(3, dtype=np.float64)
        rt.omega_rel_prnt_fPrnt = mot.qd.reshape(3).copy()
        rt.a_rel_prnt_fPrnt = np.zeros(3, dtype=np.float64)
        rt.alpha_rel_prnt_fPrnt = mot.qdd.reshape(3).copy()

    def qdot_p_state(self) -> numpy.ndarray:
        mot = self.runtime.motion
        omega = mot.qd.reshape(3)
        quat = mot.q.reshape(4)
        quat_dot = 0.5 * quat_vec2mat(np.concatenate([[0.0], omega])) @ quat
        return quat_dot
