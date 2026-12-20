import numpy
import numpy as np

from dynsysutils.physmdl.sensor import Sensor
from sciutils.rotation.quaternions import quat2rotm, quat_vec2mat

from dynsysutils.physmdl.mechanical.mechanism.joint.joint import Joint, JointParam
from dynsysutils.physmdl.mechanical.sensor import (
    KinBus,
    MechanicalSensor,
    MechanicalSignal,
    MechanicalSignalBus,
    WrenchBus,
)
from beartype import beartype


@beartype
class FreeJointParam(JointParam):
    pass


@beartype
class FreeJointSensor(MechanicalSensor):
    def __init__(
        self,
        N_max: int | None = None,
        name: str = "fjnt",
        effort_actuated: bool = False,
        motion_actuated: bool = False,
        sense_deriv: bool = False,
    ) -> None:
        super().__init__(N_max=N_max, name=name)
        self.add_bus(KinBus(name="kin", sense_deriv=sense_deriv))
        if sense_deriv:
            self.add_bus(WrenchBus(name="con"))
            self.add_bus(WrenchBus(name="eff"))
        if effort_actuated or motion_actuated:
            cmd = MechanicalSignalBus(name="cmd")
            if effort_actuated:
                cmd.add_sig(MechanicalSignal(name="frc", shape=(3,), unit="N"))
                cmd.add_sig(MechanicalSignal(name="trq", shape=(3,), unit="N.m"))
            if motion_actuated:
                lin = MechanicalSignalBus(name="lin")
                lin.add_sig(MechanicalSignal(name="pos", shape=(3,), unit="m"))
                lin.add_sig(MechanicalSignal(name="vel", shape=(3,), unit="m/s"))
                if sense_deriv:
                    lin.add_sig(MechanicalSignal(name="acc", shape=(3,), unit="m/s^2"))
                cmd.add_bus(lin)
                rot = MechanicalSignalBus(name="rot")
                rot.add_sig(MechanicalSignal(name="quat", shape=(4,), unit="1"))
                rot.add_sig(MechanicalSignal(name="omega", shape=(3,), unit="rad/s"))
                if sense_deriv:
                    rot.add_sig(MechanicalSignal(name="alpha", shape=(3,), unit="rad/s^2"))
                cmd.add_bus(rot)
            self.add_bus(cmd)

    def record_cmd(self, u_j: np.ndarray, i_step: int) -> None:
        i = 0
        if self.has_sig("cmd.frc"):
            self.get_sig("cmd.frc").data[i_step, :] = u_j[i : i + 3]
            self.get_sig("cmd.trq").data[i_step, :] = u_j[i + 3 : i + 6]
            i += 6
        if self.has_sig("cmd.lin.pos"):
            self.get_sig("cmd.lin.pos").data[i_step, :] = u_j[i : i + 3]
            self.get_sig("cmd.lin.vel").data[i_step, :] = u_j[i + 3 : i + 6]
            if self.has_sig("cmd.lin.acc"):
                self.get_sig("cmd.lin.acc").data[i_step, :] = u_j[i + 6 : i + 9]
            self.get_sig("cmd.rot.quat").data[i_step, :] = u_j[i + 9 : i + 13]
            self.get_sig("cmd.rot.omega").data[i_step, :] = u_j[i + 13 : i + 16]
            if self.has_sig("cmd.rot.alpha"):
                self.get_sig("cmd.rot.alpha").data[i_step, :] = u_j[i + 16 : i + 19]

    def plot(self, fig=None, axis_dict=None, label=None, signames=None, timespan=None, title=None, windowname=None, linetype=None):
        if signames is None:
            signames = ["kin.lin.pos", "kin.lin.vel", "kin.lin.acc", "kin.rot.omega", "kin.rot.alpha"]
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
class FreeJoint(Joint):
    param: FreeJointParam

    def __init__(
        self,
        uname: str,
        sensed: bool = True,
        param: FreeJointParam | None = None,
        motion_actuated_dof: list[int] | None = None,
        effort_actuated_dof: list[int] | None = None,
        sense_deriv: bool = False,
    ) -> None:
        super().__init__(
            uname=uname,
            np_val=7,
            nv_val=6,
            rot_np_when_motcmd=4,
            sensed=sensed,
            param=param if param is not None else FreeJointParam(),
            dof_structural=[0, 1, 2, 3, 4, 5],
            motion_actuated_dof=motion_actuated_dof,
            effort_actuated_dof=effort_actuated_dof,
            sense_deriv=sense_deriv,
        )
        self.runtime.motion.q[3] = 1.0

    def gen_recdata_list(self) -> list[Sensor]:
        if not self.conf.sensed:
            return []
        sen = FreeJointSensor(
            name=self.name or self.uname or "fjnt",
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
        rt.r_rel_prnt_fPrnt = mot.q[0:3].copy()
        rt.R_rel_prnt_fPrnt = quat2rotm(mot.q[3:7])
        rt.v_rel_prnt_fPrnt = mot.qd[0:3].copy()
        rt.omega_rel_prnt_fPrnt = mot.qd[3:6].copy()
        rt.a_rel_prnt_fPrnt = mot.qdd[0:3].copy()
        rt.alpha_rel_prnt_fPrnt = mot.qdd[3:6].copy()

    def qdot_p_state(self) -> numpy.ndarray:
        mot = self.runtime.motion
        v = mot.qd[0:3]
        omega = mot.qd[3:6]
        quat = mot.q[3:7]
        quat_dot = 0.5 * quat_vec2mat(np.concatenate([[0.0], omega])) @ quat
        return np.concatenate([v, quat_dot])
