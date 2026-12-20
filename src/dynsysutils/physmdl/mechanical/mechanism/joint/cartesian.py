import numpy
import numpy as np

from dynsysutils.physmdl.sensor import Sensor
from dynsysutils.physmdl.mechanical.mechanism.joint.joint import Joint, JointParam
from dynsysutils.physmdl.mechanical.sensor import (
    MechanicalSensor,
    MechanicalSignal,
    MechanicalSignalBus,
    TranslationalKinBus,
    WrenchBus,
)
from beartype import beartype


@beartype
class CartesianJointParam(JointParam):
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
            self.q_eq = np.zeros(3, dtype=np.float64)
        else:
            self.q_eq = np.asarray(q_eq, dtype=np.float64).reshape(3)


@beartype
class CartesianJointSensor(MechanicalSensor):
    def __init__(
        self,
        N_max: int | None = None,
        name: str = "cjnt",
        effort_actuated: bool = False,
        motion_actuated: bool = False,
        sense_deriv: bool = False,
    ) -> None:
        super().__init__(N_max=N_max, name=name)
        self.add_bus(TranslationalKinBus(name="kin", sense_deriv=sense_deriv))
        if sense_deriv:
            self.add_bus(WrenchBus(name="con"))
            if effort_actuated:
                eff = MechanicalSignalBus(name="eff")
                eff.add_sig(MechanicalSignal(name="frc", shape=(3,), unit="N"))
                self.add_bus(eff)
        if effort_actuated or motion_actuated:
            cmd = MechanicalSignalBus(name="cmd")
            if effort_actuated:
                cmd.add_sig(MechanicalSignal(name="frc", shape=(3,), unit="N"))
            if motion_actuated:
                cmd.add_sig(MechanicalSignal(name="pos", shape=(3,), unit="m"))
                cmd.add_sig(MechanicalSignal(name="vel", shape=(3,), unit="m/s"))
                if sense_deriv:
                    cmd.add_sig(MechanicalSignal(name="acc", shape=(3,), unit="m/s^2"))
            self.add_bus(cmd)

    def record_cmd(self, u_j: np.ndarray, i_step: int) -> None:
        i = 0
        if self.has_sig("cmd.frc"):
            self.get_sig("cmd.frc").data[i_step, :] = u_j[i : i + 3]
            i += 3
        if self.has_sig("cmd.pos") and u_j.size >= i + 6:
            self.get_sig("cmd.pos").data[i_step, :] = u_j[i : i + 3]
            self.get_sig("cmd.vel").data[i_step, :] = u_j[i + 3 : i + 6]
            if self.has_sig("cmd.acc") and u_j.size >= i + 9:
                self.get_sig("cmd.acc").data[i_step, :] = u_j[i + 6 : i + 9]


@beartype
class CartesianJoint(Joint):
    param: CartesianJointParam

    def __init__(
        self,
        uname: str,
        sensed: bool = True,
        param: CartesianJointParam | None = None,
        k: numpy.float64 | None = None,
        c: numpy.float64 | None = None,
        q_eq: numpy.ndarray | None = None,
        motion_actuated_dof: list[int] | None = None,
        effort_actuated_dof: list[int] | None = None,
        sense_deriv: bool = False,
    ) -> None:
        if param is None:
            param = CartesianJointParam(k=k, c=c, q_eq=q_eq)
        else:
            if k is not None:
                param.k = np.float64(k)
            if c is not None:
                param.c = np.float64(c)
            if q_eq is not None:
                param.q_eq = np.asarray(q_eq, dtype=np.float64).reshape(3)
        super().__init__(
            uname=uname,
            np_val=3,
            nv_val=3,
            sensed=sensed,
            param=param,
            dof_structural=[0, 1, 2],
            motion_actuated_dof=motion_actuated_dof,
            effort_actuated_dof=effort_actuated_dof,
            sense_deriv=sense_deriv,
        )

    def gen_recdata_list(self) -> list[Sensor]:
        if not self.conf.sensed:
            return []
        sen = CartesianJointSensor(
            name=self.name or self.uname or "cjnt",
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
        rt.r_rel_prnt_fPrnt = mot.q.reshape(3).copy()
        rt.R_rel_prnt_fPrnt = np.eye(3, dtype=np.float64)
        rt.v_rel_prnt_fPrnt = mot.qd.reshape(3).copy()
        rt.omega_rel_prnt_fPrnt = np.zeros(3, dtype=np.float64)
        rt.alpha_rel_prnt_fPrnt = np.zeros(3, dtype=np.float64)
