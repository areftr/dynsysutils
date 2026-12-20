import numpy
import numpy as np

from dynsysutils.physmdl.sensor import Sensor
from sciutils.rotation.elementary import Rx, Ry, Rz
from sciutils.linalg import cross

from dynsysutils.physmdl.mechanical.mechanism.joint.joint import Joint, JointParam
from dynsysutils.physmdl.mechanical.sensor import (
    MechanicalSensor,
    MechanicalSignal,
    MechanicalSignalBus,
    WrenchBus,
)
from beartype import beartype


@beartype
class GimbalJointParam(JointParam):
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
class GimbalJointSensor(MechanicalSensor):
    _effort_mask: np.ndarray
    _motion_mask: np.ndarray

    def __init__(
        self,
        N_max: int | None = None,
        name: str = "gjnt",
        effort_actuated_dof: np.ndarray | None = None,
        motion_actuated_dof: np.ndarray | None = None,
        sense_deriv: bool = False,
    ) -> None:
        super().__init__(N_max=N_max, name=name)
        z3 = np.zeros(3, dtype=bool)
        if effort_actuated_dof is None:
            self._effort_mask = z3.copy()
        else:
            self._effort_mask = effort_actuated_dof[3:6].copy()
        if motion_actuated_dof is None:
            self._motion_mask = z3.copy()
        else:
            self._motion_mask = motion_actuated_dof[3:6].copy()
        kin = MechanicalSignalBus(name="kin")
        kin.add_sig(MechanicalSignal(name="theta", shape=(3,), unit="rad"))
        kin.add_sig(MechanicalSignal(name="omega", shape=(3,), unit="rad/s"))
        if sense_deriv:
            kin.add_sig(MechanicalSignal(name="alpha", shape=(3,), unit="rad/s^2"))
        self.add_bus(kin)
        if sense_deriv:
            self.add_bus(WrenchBus(name="con"))
            eff = MechanicalSignalBus(name="eff")
            eff.add_sig(MechanicalSignal(name="trq", shape=(3,), unit="N.m"))
            self.add_bus(eff)
        effort_actuated = bool(np.any(self._effort_mask))
        motion_actuated = bool(np.any(self._motion_mask))
        if effort_actuated or motion_actuated:
            cmd = MechanicalSignalBus(name="cmd")
            if effort_actuated:
                cmd.add_sig(MechanicalSignal(name="trq", shape=(3,), unit="N.m"))
            if motion_actuated:
                cmd.add_sig(MechanicalSignal(name="theta", shape=(3,), unit="rad"))
                cmd.add_sig(MechanicalSignal(name="omega", shape=(3,), unit="rad/s"))
                if sense_deriv:
                    cmd.add_sig(MechanicalSignal(name="alpha", shape=(3,), unit="rad/s^2"))
            self.add_bus(cmd)

    def record_cmd(self, u_j: np.ndarray, i_step: int) -> None:
        i = 0
        if self.has_sig("cmd.trq"):
            trq = np.full(3, np.nan, dtype=np.float64)
            for k in range(3):
                if bool(self._effort_mask[k]):
                    trq[k] = u_j[i]
                    i += 1
            self.get_sig("cmd.trq").data[i_step, :] = trq
        if self.has_sig("cmd.theta"):
            theta = np.full(3, np.nan, dtype=np.float64)
            omega = np.full(3, np.nan, dtype=np.float64)
            alpha = np.full(3, np.nan, dtype=np.float64)
            for k in range(3):
                if bool(self._motion_mask[k]):
                    theta[k] = u_j[i]
                    omega[k] = u_j[i + 1]
                    alpha[k] = u_j[i + 2]
                    i += 3
            self.get_sig("cmd.theta").data[i_step, :] = theta
            self.get_sig("cmd.omega").data[i_step, :] = omega
            if self.has_sig("cmd.alpha"):
                self.get_sig("cmd.alpha").data[i_step, :] = alpha


@beartype
class GimbalJoint(Joint):
    param: GimbalJointParam

    def __init__(
        self,
        uname: str,
        sensed: bool = True,
        param: GimbalJointParam | None = None,
        k: numpy.float64 | None = None,
        c: numpy.float64 | None = None,
        q_eq: numpy.ndarray | None = None,
        motion_actuated_dof: list[int] | None = None,
        effort_actuated_dof: list[int] | None = None,
        sense_deriv: bool = False,
    ) -> None:
        if param is None:
            param = GimbalJointParam(k=k, c=c, q_eq=q_eq)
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
            dof_structural=[3, 4, 5],
            motion_actuated_dof=motion_actuated_dof,
            effort_actuated_dof=effort_actuated_dof,
            sense_deriv=sense_deriv,
        )

    def gen_recdata_list(self) -> list[Sensor]:
        if not self.conf.sensed:
            return []
        sen = GimbalJointSensor(
            name=self.name or self.uname or "gjnt",
            effort_actuated_dof=self.effort_actuated_dof,
            motion_actuated_dof=self.motion_actuated_dof,
            sense_deriv=self.conf.sense_deriv,
        )
        sen.attach = self.uname
        return [self._attach_constraint_effort_sigs(sen)]

    def update_primitive(self, x: numpy.ndarray, u: numpy.ndarray) -> None:
        super().update_primitive(x, u)
        rt = self.runtime
        mot = rt.motion
        th = mot.q.reshape(3)
        om = mot.qd.reshape(3)
        Rx_m = Rx(float(th[0]))
        Ry_m = Ry(float(th[1]))
        Rz_m = Rz(float(th[2]))
        rt.r_rel_prnt_fPrnt = np.zeros(3, dtype=np.float64)
        rt.R_rel_prnt_fPrnt = Rx_m @ Ry_m @ Rz_m
        rt.v_rel_prnt_fPrnt = np.zeros(3, dtype=np.float64)
        om_d = mot.qdd.reshape(3)
        rt.a_rel_prnt_fPrnt = np.zeros(3, dtype=np.float64)
        s0 = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        s1 = Rx_m @ np.array([0.0, 1.0, 0.0], dtype=np.float64)
        s2 = (Rx_m @ Ry_m) @ np.array([0.0, 0.0, 1.0], dtype=np.float64)
        rt.omega_rel_prnt_fPrnt = s0 * float(om[0]) + s1 * float(om[1]) + s2 * float(om[2])
        rt.alpha_rel_prnt_fPrnt = (
            s0 * float(om_d[0]) + s1 * float(om_d[1]) + s2 * float(om_d[2])
            + float(om[0]) * float(om[1]) * cross(s0, s1)
            + float(om[0]) * float(om[2]) * cross(s0, s2)
            + float(om[1]) * float(om[2]) * cross(s1, s2)
        )
