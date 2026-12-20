from beartype import beartype
import numpy
import numpy as np

from dynsysutils.physmdl.element import (
    ActuatableComp,
    PhysicalElementConf,
    PhysicalElementParam,
    PhysicalElementRuntime,
    SensibleComp,
)
from dynsysutils.physmdl.sensor import Sensor
from dynsysutils.physmdl.mechanical.mechanism.component import MechanismComponent
from dynsysutils.physmdl.mechanical.element.frame import Frame


@beartype
class JointConf(PhysicalElementConf):
    sensed: bool
    sense_deriv: bool
    actuated: bool
    need_acc_port: bool
    np: int
    nv: int
    dof_structural: list[int]
    dof_motcmd: list[int]
    dof_motcal: list[int]
    dof_motcal_con: list[int]
    dof_motcal_uncon: list[int]
    dof_effcmd: list[int]
    np_motcmd: int
    nv_motcmd: int
    np_motcal: int
    np_motcal_con: int
    np_motcal_uncon: int
    nv_motcal: int
    nv_motcal_con: int
    nv_motcal_uncon: int
    nv_effcal: int
    constrained_dof: numpy.ndarray
    q_p_state__coor: numpy.ndarray
    q_v_state__coor: numpy.ndarray
    qdot_v_state__coor: numpy.ndarray
    q_p_motcal__coor: numpy.ndarray
    q_p_motcal_con__coor: numpy.ndarray
    q_p_motcal_uncon__coor: numpy.ndarray
    q_v_motcal__coor: numpy.ndarray
    q_v_motcal_con__coor: numpy.ndarray
    q_v_motcal_uncon__coor: numpy.ndarray
    q_v_effcal__coor: numpy.ndarray
    dof__coor_motcal: numpy.ndarray
    dof__coor_motcmd: numpy.ndarray
    q_v_motcmd__coor: numpy.ndarray
    q_v__coor: numpy.ndarray
    q_p_motion__coor: numpy.ndarray
    q_v_motion__coor: numpy.ndarray
    q_p_input_indices: numpy.ndarray
    q_v_input_indices: numpy.ndarray
    q_a_input_indices: numpy.ndarray
    u_effort_indices: numpy.ndarray
    sen_map: list[tuple[str, int, str, int]]
    frame_B_key: str | None
    frame_F_key: str | None

    def __init__(
        self,
        *,
        np_val: int = 0,
        nv_val: int = 0,
        dof_structural: list[int] | None = None,
        dof_motcmd: list[int] | None = None,
        dof_effcmd: list[int] | None = None,
        sensed: bool = False,
        sense_deriv: bool = False,
        rot_np_when_motcmd: int = 3,
        frame_B_key: str | None = None,
        frame_F_key: str | None = None,
    ) -> None:
        self.sensed = bool(sensed)
        self.sense_deriv = bool(sense_deriv)
        self.actuated = False
        self.need_acc_port = False
        self.np = int(np_val)
        self.nv = int(nv_val)
        self.dof_structural = [] if dof_structural is None else [int(i) for i in dof_structural]
        self.dof_motcmd = [] if dof_motcmd is None else [int(i) for i in dof_motcmd]
        self.dof_effcmd = [] if dof_effcmd is None else [int(i) for i in dof_effcmd]
        self.dof_motcal = [i for i in self.dof_structural if i not in self.dof_motcmd]
        n_trans = sum(1 for i in self.dof_motcmd if i in (0, 1, 2))
        n_rot = sum(1 for i in self.dof_motcmd if i in (3, 4, 5))
        self.nv_motcmd = n_trans + n_rot
        if n_rot == 3:
            self.np_motcmd = n_trans + int(rot_np_when_motcmd)
        else:
            self.np_motcmd = n_trans + n_rot
        self.np_motcal = self.np - self.np_motcmd
        self.nv_motcal = self.nv - self.nv_motcmd
        self.np_motcal_con = 0
        self.nv_motcal_con = 0
        self.np_motcal_uncon = self.np_motcal
        self.nv_motcal_uncon = self.nv_motcal
        self.nv_effcal = 0
        self.dof_motcal_con = []
        self.dof_motcal_uncon = list(self.dof_motcal)
        self.dof__coor_motcal = np.array(self.dof_motcal, dtype=np.int64)
        self.dof__coor_motcmd = np.array(self.dof_motcmd, dtype=np.int64)
        self.constrained_dof = np.zeros(6, dtype=bool)
        self.q_p_state__coor = np.zeros(0, dtype=np.int64)
        self.q_v_state__coor = np.zeros(0, dtype=np.int64)
        self.qdot_v_state__coor = np.zeros(0, dtype=np.int64)
        self.q_p_motcal__coor = np.zeros(0, dtype=np.int64)
        self.q_p_motcal_con__coor = np.zeros(0, dtype=np.int64)
        self.q_p_motcal_uncon__coor = np.zeros(0, dtype=np.int64)
        self.q_v_motcal__coor = np.zeros(0, dtype=np.int64)
        self.q_v_motcal_con__coor = np.zeros(0, dtype=np.int64)
        self.q_v_motcal_uncon__coor = np.zeros(0, dtype=np.int64)
        self.q_v_effcal__coor = np.zeros(0, dtype=np.int64)
        self.q_v_motcmd__coor = np.zeros(0, dtype=np.int64)
        self.q_v__coor = np.zeros(0, dtype=np.int64)
        self.q_p_motion__coor = np.zeros(0, dtype=np.int64)
        self.q_v_motion__coor = np.zeros(0, dtype=np.int64)
        self.q_p_input_indices = np.zeros(0, dtype=np.int64)
        self.q_v_input_indices = np.zeros(0, dtype=np.int64)
        self.q_a_input_indices = np.zeros(0, dtype=np.int64)
        self.u_effort_indices = np.zeros(0, dtype=np.int64)
        self.sen_map = []
        self.frame_B_key = frame_B_key
        self.frame_F_key = frame_F_key


@beartype
class JointParam(PhysicalElementParam):
    k: np.float64 | None = None
    c: np.float64 | None = None
    q_eq: np.float64 | np.ndarray = np.float64(0.0)


@beartype
class JointMotion:
    q: numpy.ndarray
    qd: numpy.ndarray
    qdd: numpy.ndarray

    def __init__(self, np_val: int = 0, nv_val: int = 0) -> None:
        self.q = np.zeros(np_val, dtype=np.float64)
        self.qd = np.zeros(nv_val, dtype=np.float64)
        self.qdd = np.zeros(nv_val, dtype=np.float64)


@beartype
class JointRuntime(PhysicalElementRuntime):
    motion: JointMotion
    effort: numpy.ndarray
    constraint_force: numpy.ndarray
    constraint_torque: numpy.ndarray
    r_rel_prnt_fPrnt: numpy.ndarray
    R_rel_prnt_fPrnt: numpy.ndarray
    v_rel_prnt_fPrnt: numpy.ndarray
    omega_rel_prnt_fPrnt: numpy.ndarray
    a_rel_prnt_fPrnt: numpy.ndarray
    alpha_rel_prnt_fPrnt: numpy.ndarray
    F_spring: numpy.ndarray
    T_spring: numpy.ndarray
    F_damper: numpy.ndarray
    T_damper: numpy.ndarray
    frame_B: Frame | None
    frame_F: Frame | None

    def __init__(
        self,
        np_val: int = 0,
        nv_val: int = 0,
        frame_B: Frame | None = None,
        frame_F: Frame | None = None,
    ) -> None:
        self.motion = JointMotion(np_val=np_val, nv_val=nv_val)
        self.effort = np.zeros(int(nv_val), dtype=np.float64)
        self.constraint_force = np.zeros(3, dtype=np.float64)
        self.constraint_torque = np.zeros(3, dtype=np.float64)
        self.r_rel_prnt_fPrnt = np.zeros(3, dtype=np.float64)
        self.R_rel_prnt_fPrnt = np.eye(3, dtype=np.float64)
        self.v_rel_prnt_fPrnt = np.zeros(3, dtype=np.float64)
        self.omega_rel_prnt_fPrnt = np.zeros(3, dtype=np.float64)
        self.a_rel_prnt_fPrnt = np.zeros(3, dtype=np.float64)
        self.alpha_rel_prnt_fPrnt = np.zeros(3, dtype=np.float64)
        self.F_spring = np.zeros(3, dtype=np.float64)
        self.T_spring = np.zeros(3, dtype=np.float64)
        self.F_damper = np.zeros(3, dtype=np.float64)
        self.T_damper = np.zeros(3, dtype=np.float64)
        self.frame_B = frame_B
        self.frame_F = frame_F


@beartype
class Joint(MechanismComponent, ActuatableComp, SensibleComp):
    conf: JointConf
    param: JointParam
    runtime: JointRuntime

    def __init__(
        self,
        uname: str,
        dof_structural: list[int],
        np_val: int = 0,
        nv_val: int = 0,
        rot_np_when_motcmd: int = 3,
        motion_actuated_dof: list[int] | None = None,
        effort_actuated_dof: list[int] | None = None,
        sensed: bool = False,
        param: JointParam | None = None,
        frame_B: Frame | None = None,
        frame_F: Frame | None = None,
        sense_deriv: bool = False,
        conf: JointConf | None = None,
        runtime: JointRuntime | None = None,
    ) -> None:
        MechanismComponent.__init__(self, uname=uname)
        self.name = uname
        dof_s = dof_structural
        motcmd = [] if motion_actuated_dof is None else motion_actuated_dof
        effcmd = [] if effort_actuated_dof is None else effort_actuated_dof
        for i in motcmd:
            if i not in dof_s:
                raise ValueError(
                    f"{type(self).__name__} motion_actuated_dof index {i} is outside dof_structural {dof_s}"
                )
        for i in effcmd:
            if i not in dof_s:
                raise ValueError(
                    f"{type(self).__name__} effort_actuated_dof index {i} is outside dof_structural {dof_s}"
                )
        if len(motcmd) != len(set(motcmd)):
            raise ValueError(f"{type(self).__name__} motion_actuated_dof has duplicate indices")
        if len(effcmd) != len(set(effcmd)):
            raise ValueError(f"{type(self).__name__} effort_actuated_dof has duplicate indices")
        cls_name = type(self).__name__
        if cls_name in ("SphericalJoint", "FreeJoint"):
            n_rot_m = sum(1 for i in motcmd if i in (3, 4, 5))
            if n_rot_m not in (0, 3):
                raise ValueError(
                    f"{cls_name} rotational motion actuation must be all of [3, 4, 5] or none"
                )
            n_rot_e = sum(1 for i in effcmd if i in (3, 4, 5))
            if n_rot_e not in (0, 3):
                raise ValueError(
                    f"{cls_name} rotational effort actuation must be all of [3, 4, 5] or none"
                )
        if conf is None:
            self.conf = JointConf(
                np_val=np_val,
                nv_val=nv_val,
                dof_structural=dof_s,
                dof_motcmd=motcmd,
                dof_effcmd=effcmd,
                sensed=sensed,
                sense_deriv=sense_deriv,
                rot_np_when_motcmd=rot_np_when_motcmd,
                frame_B_key=None if frame_B is None else frame_B.uname,
                frame_F_key=None if frame_F is None else frame_F.uname,
            )
        else:
            self.conf = conf
        self.param = JointParam() if param is None else param
        self.runtime = (
            JointRuntime(
                np_val=self.conf.np,
                nv_val=self.conf.nv,
                frame_B=frame_B,
                frame_F=frame_F,
            )
            if runtime is None
            else runtime
        )

    def _attach_constraint_effort_sigs(self, sen: Sensor) -> Sensor:
        from dynsysutils.physmdl.mechanical.sensor import MechanicalSignal, MechanicalSignalBus

        if not self.conf.sense_deriv:
            return sen
        need_frc = bool(np.any(self.conf.constrained_dof[0:3]))
        need_trq = bool(np.any(self.conf.constrained_dof[3:6]))
        if not need_frc and not need_trq:
            return sen
        if sen.has_sig("eff.frc") or sen.has_sig("eff.trq"):
            bus = sen.get_bus("eff")
        else:
            bus = MechanicalSignalBus(name="eff")
            sen.add_bus(bus)
        if need_frc and not sen.has_sig("eff.frc"):
            shape = () if self.conf.nv == 1 else (3,)
            bus.add_sig(MechanicalSignal(name="frc", shape=shape, unit="N"))
        if need_trq and not sen.has_sig("eff.trq"):
            shape = () if self.conf.nv == 1 else (3,)
            bus.add_sig(MechanicalSignal(name="trq", shape=shape, unit="N*m"))
        return sen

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

    @property
    def structural_dof(self) -> numpy.ndarray:
        result = np.zeros(6, dtype=bool)
        for i in self.conf.dof_structural:
            result[int(i)] = True
        return result

    def calculate_internal(self) -> tuple[numpy.ndarray, numpy.ndarray]:
        rt = self.runtime
        K = np.zeros(6, dtype=np.float64)
        D = np.zeros(6, dtype=np.float64)
        K[:3] = rt.F_spring
        K[3:] = rt.T_spring
        D[:3] = rt.F_damper
        D[3:] = rt.T_damper
        return K, D

    @property
    def motion_actuated_dof(self) -> numpy.ndarray:
        result = np.zeros(6, dtype=bool)
        for i in self.conf.dof_motcmd:
            result[int(i)] = True
        return result

    @property
    def effort_actuated_dof(self) -> numpy.ndarray:
        result = np.zeros(6, dtype=bool)
        for i in self.conf.dof_effcmd:
            result[int(i)] = True
        return result

    def _nv_motion_mask(self) -> numpy.ndarray:
        result = np.zeros(int(self.conf.nv), dtype=bool)
        for k, ax in enumerate(self.conf.dof_structural):
            if ax in self.conf.dof_motcmd:
                result[k] = True
        return result

    def _nv_effort_mask(self) -> numpy.ndarray:
        result = np.zeros(int(self.conf.nv), dtype=bool)
        for k, ax in enumerate(self.conf.dof_structural):
            if ax in self.conf.dof_effcmd:
                result[k] = True
        return result

    def set_q_indices(
        self,
        q_p_state__coor: numpy.ndarray,
        q_v_state__coor: numpy.ndarray,
        q_p_input_indices: numpy.ndarray,
        q_v_input_indices: numpy.ndarray,
        q_a_input_indices: numpy.ndarray,
        u_effort_indices: numpy.ndarray,
        qdd_cursor: int = 0,
    ) -> int:
        c = self.conf
        c.q_p_state__coor = q_p_state__coor
        c.q_v_state__coor = q_v_state__coor
        c.q_p_input_indices = q_p_input_indices
        c.q_v_input_indices = q_v_input_indices
        c.q_a_input_indices = q_a_input_indices
        c.u_effort_indices = u_effort_indices
        n_vs = q_v_state__coor.size
        c.qdot_v_state__coor = np.arange(qdd_cursor, qdd_cursor + n_vs, dtype=np.int64)
        return qdd_cursor + n_vs

    def configure(
        self,
        i_p_motcal: int = 0,
        i_v_motcal: int = 0,
        i_v_motcmd: int = 0,
        i_v_effcal: int = 0,
        i_v: int = 0,
    ) -> tuple[int, int, int, int, int]:
        c = self.conf
        c.q_p_motcal__coor = np.arange(i_p_motcal, i_p_motcal + c.np_motcal, dtype=np.int64)
        i_p_motcal += c.np_motcal
        c.q_v_motcal__coor = np.arange(i_v_motcal, i_v_motcal + c.nv_motcal, dtype=np.int64)
        i_v_motcal += c.nv_motcal
        c.q_v_motcmd__coor = np.arange(i_v_motcmd, i_v_motcmd + c.nv_motcmd, dtype=np.int64)
        i_v_motcmd += c.nv_motcmd
        c.dof__coor_motcal = np.array(c.dof_motcal, dtype=np.int64)
        c.dof__coor_motcmd = np.array(c.dof_motcmd, dtype=np.int64)
        c.q_p_motcal_uncon__coor = c.q_p_motcal__coor.copy()
        c.q_p_motcal_con__coor = np.zeros(0, dtype=np.int64)
        c.q_v_motcal_uncon__coor = c.q_v_motcal__coor.copy()
        c.q_v_motcal_con__coor = np.zeros(0, dtype=np.int64)
        c.q_v_effcal__coor = np.arange(i_v_effcal, i_v_effcal + c.nv_effcal, dtype=np.int64)
        i_v_effcal += c.nv_effcal
        c.q_v__coor = np.arange(i_v, i_v + c.nv, dtype=np.int64)
        i_v += c.nv
        c.sen_map = []
        slist = self.gen_recdata_list()
        if len(slist) == 0:
            return i_p_motcal, i_v_motcal, i_v_motcmd, i_v_effcal, i_v
        sen = slist[0]
        pairs = (
            ("kin.pos", "kin.vel", "kin.acc", 0),
            ("kin.theta", "kin.omega", "kin.alpha", 0),
            ("kin.quat", "kin.omega", "kin.alpha", 0),
            ("kin.lin.pos", "kin.lin.vel", "kin.lin.acc", 0),
            ("kin.rot.quat", "kin.rot.omega", "kin.rot.alpha", 3),
            ("cmd.pos", "cmd.vel", "cmd.acc", 0),
            ("cmd.theta", "cmd.omega", "cmd.alpha", 0),
            ("cmd.quat", "cmd.omega", "cmd.alpha", 0),
            ("cmd.lin.pos", "cmd.lin.vel", "cmd.lin.acc", 0),
            ("cmd.rot.quat", "cmd.rot.omega", "cmd.rot.alpha", 3),
        )
        for path_q, path_qd, path_qdd, i0 in pairs:
            if not sen.has_sig(path_q):
                continue
            n_sig = 1 if sen.get_sig(path_q).shape == () else int(np.prod(sen.get_sig(path_q).shape))
            n_qd = 0
            n_qdd = 0
            if sen.has_sig(path_qd):
                n_qd = 1 if sen.get_sig(path_qd).shape == () else int(np.prod(sen.get_sig(path_qd).shape))
            if sen.has_sig(path_qdd):
                n_qdd = 1 if sen.get_sig(path_qdd).shape == () else int(np.prod(sen.get_sig(path_qdd).shape))
            for i in range(n_sig):
                col = -1 if n_sig == 1 else i
                c.sen_map.append(("q", i0 + i, path_q, col))
                if i < n_qd:
                    col_v = -1 if n_qd == 1 else i
                    c.sen_map.append(("qd", i0 + i, path_qd, col_v))
                if i < n_qdd:
                    col_a = -1 if n_qdd == 1 else i
                    c.sen_map.append(("qdd", i0 + i, path_qdd, col_a))
        if sen.has_sig("con.frc"):
            n_f = 1 if sen.get_sig("con.frc").shape == () else int(np.prod(sen.get_sig("con.frc").shape))
            for i in range(n_f):
                col = -1 if n_f == 1 else i
                c.sen_map.append(("constraint", i, "con.frc", col))
        if sen.has_sig("con.trq"):
            n_t = 1 if sen.get_sig("con.trq").shape == () else int(np.prod(sen.get_sig("con.trq").shape))
            for i in range(n_t):
                col = -1 if n_t == 1 else i
                c.sen_map.append(("constraint", 3 + i, "con.trq", col))
        scalar_eff = False
        if sen.has_sig("eff.frc") and sen.get_sig("eff.frc").shape == ():
            scalar_eff = True
        if sen.has_sig("eff.trq") and sen.get_sig("eff.trq").shape == ():
            scalar_eff = True
        write_effort = (
            int(self.nu_effort) > 0
            or int(self.nu_motion) > 0
            or scalar_eff
            or bool(np.any(c.constrained_dof))
            or type(self).__name__ == "GimbalJoint"
        )
        if write_effort and sen.has_sig("eff.frc"):
            n_e = 1 if sen.get_sig("eff.frc").shape == () else int(np.prod(sen.get_sig("eff.frc").shape))
            for i in range(n_e):
                col = -1 if n_e == 1 else i
                c.sen_map.append(("effort", i, "eff.frc", col))
        if write_effort and sen.has_sig("eff.trq"):
            n_e = 1 if sen.get_sig("eff.trq").shape == () else int(np.prod(sen.get_sig("eff.trq").shape))
            i0 = 0 if not sen.has_sig("eff.frc") else 3
            for i in range(n_e):
                col = -1 if n_e == 1 else i
                c.sen_map.append(("effort", i0 + i, "eff.trq", col))
        if sen.has_sig("cmd.frc"):
            n_e = 1 if sen.get_sig("cmd.frc").shape == () else int(np.prod(sen.get_sig("cmd.frc").shape))
            for i in range(n_e):
                col = -1 if n_e == 1 else i
                c.sen_map.append(("effort", i, "cmd.frc", col))
        if sen.has_sig("cmd.trq"):
            n_e = 1 if sen.get_sig("cmd.trq").shape == () else int(np.prod(sen.get_sig("cmd.trq").shape))
            i0 = 0 if not sen.has_sig("cmd.frc") else 3
            for i in range(n_e):
                col = -1 if n_e == 1 else i
                c.sen_map.append(("effort", i0 + i, "cmd.trq", col))
        return i_p_motcal, i_v_motcal, i_v_motcmd, i_v_effcal, i_v

    def update_primitive(self, x: numpy.ndarray, u: numpy.ndarray) -> None:
        c = self.conf
        rt = self.runtime
        mot = rt.motion
        nv = c.nv
        q = mot.q.copy()
        qd = mot.qd.copy()
        qdd = mot.qdd.copy()
        eff = rt.effort.copy()
        msk_m = self._nv_motion_mask()
        msk_e = self._nv_effort_mask()
        i_s = 0
        i_m = 0
        i_e = 0
        for k in range(nv):
            if bool(msk_m[k]):
                q[k] = u[int(c.q_p_input_indices[i_m])]
                qd[k] = u[int(c.q_v_input_indices[i_m])]
                qdd[k] = u[int(c.q_a_input_indices[i_m])]
                i_m += 1
            else:
                if c.np == c.nv:
                    q[k] = x[int(c.q_p_state__coor[i_s])]
                qd[k] = x[int(c.q_v_state__coor[i_s])]
                i_s += 1
            if bool(msk_e[k]):
                eff[k] = u[int(c.u_effort_indices[i_e])]
                i_e += 1
        if c.np != c.nv and c.q_p_state__coor.size == c.np:
            q = x[c.q_p_state__coor].copy()
        mot.q = q
        mot.qd = qd
        mot.qdd = qdd
        rt.effort = eff
        F_spring = np.zeros(3, dtype=np.float64)
        T_spring = np.zeros(3, dtype=np.float64)
        F_damper = np.zeros(3, dtype=np.float64)
        T_damper = np.zeros(3, dtype=np.float64)
        k_j = np.float64(0.0) if self.param.k is None else self.param.k
        c_j = np.float64(0.0) if self.param.c is None else self.param.c
        q_eq = self.param.q_eq
        for i, ax in enumerate(c.dof_structural):
            q_eq_i = q_eq if np.ndim(q_eq) == 0 else q_eq[i]
            f_s = k_j * (q[i] - q_eq_i)
            f_d = c_j * qd[i]
            if int(ax) < 3:
                F_spring[int(ax)] = f_s
                F_damper[int(ax)] = f_d
            else:
                T_spring[int(ax) - 3] = f_s
                T_damper[int(ax) - 3] = f_d
        rt.F_spring = F_spring
        rt.T_spring = T_spring
        rt.F_damper = F_damper
        rt.T_damper = T_damper

    def update_acceleration(self, qdd_nv: numpy.ndarray) -> None:
        c = self.conf
        mot = self.runtime.motion
        msk_m = self._nv_motion_mask()
        qdd = mot.qdd.copy()
        i_s = 0
        for k in range(c.nv):
            if not bool(msk_m[k]):
                qdd[k] = qdd_nv[int(c.q_v_state__coor[i_s])]
                i_s += 1
        mot.qdd = qdd

    @property
    def nu_effort(self) -> int:
        return len(self.conf.dof_effcmd)

    @property
    def nu_motion(self) -> int:
        return self.conf.nv_motcmd

    def q_p_motion(self) -> numpy.ndarray:
        return self.runtime.motion.q

    def q_v_motion(self) -> numpy.ndarray:
        return self.runtime.motion.qd

    def qdot_p_motion(self) -> numpy.ndarray:
        return self.runtime.motion.qd

    def qdot_v_motion(self) -> numpy.ndarray:
        return self.runtime.motion.qdd

    def q_p_state(self) -> numpy.ndarray:
        mot = self.runtime.motion
        msk_m = self._nv_motion_mask()
        if self.conf.np == self.conf.nv:
            return mot.q[~msk_m]
        return mot.q

    def q_v_state(self) -> numpy.ndarray:
        mot = self.runtime.motion
        msk_m = self._nv_motion_mask()
        if msk_m.size == mot.qd.size:
            return mot.qd[~msk_m]
        return mot.qd

    def q_v_motcal(self) -> numpy.ndarray:
        return self.q_v_state()

    def qdot_v_motcal(self) -> numpy.ndarray:
        return self.qdot_v_state()

    def q_v_effcal(self) -> numpy.ndarray:
        mot = self.runtime.motion
        axes = np.flatnonzero(self.structural_dof)
        msk_e = self.effort_actuated_dof[axes]
        return mot.qd[msk_e]

    def qdot_p_state(self) -> numpy.ndarray:
        return self.q_v_state()

    def qdot_v_state(self) -> numpy.ndarray:
        mot = self.runtime.motion
        msk_m = self._nv_motion_mask()
        if msk_m.size == mot.qdd.size:
            return mot.qdd[~msk_m]
        return mot.qdd

    def apply_sol_qdot_v_motcal(self, sol_motcal: numpy.ndarray) -> None:
        mot = self.runtime.motion
        qdd = mot.qdd.copy()
        msk_m = self._nv_motion_mask()
        qdd_motcal = sol_motcal[self.conf.q_v_motcal__coor]
        i_s = 0
        for k in range(self.conf.nv):
            if not bool(msk_m[k]):
                qdd[k] = qdd_motcal[i_s]
                i_s += 1
        mot.qdd = qdd
        return None

    def apply_sol_eff_motcmd(self, sol_motcmd: numpy.ndarray) -> None:
        eff = self.runtime.effort.copy()
        msk_m = self._nv_motion_mask()
        i_m = 0
        for k in range(self.conf.nv):
            if bool(msk_m[k]):
                eff[k] = sol_motcmd[int(self.conf.q_v_motcmd__coor[i_m])]
                i_m += 1
        self.runtime.effort = eff
        return None

    def apply_sol_eff_motcal_con(self, sol_motcal_con: numpy.ndarray) -> None:
        if self.conf.q_v_motcal_con__coor.size == 0:
            return None
        if sol_motcal_con.size == 0:
            return None
        eff = self.runtime.effort.copy()
        msk_m = self._nv_motion_mask()
        axes = np.flatnonzero(self.structural_dof)
        i_c = 0
        for k in range(self.conf.nv):
            if bool(msk_m[k]):
                continue
            ax = int(axes[k])
            if bool(self.conf.constrained_dof[ax]):
                eff[k] = sol_motcal_con[i_c]
                i_c += 1
        self.runtime.effort = eff
        return None

    @property
    def nu(self) -> int:
        return self.nu_effort + 3 * self.nu_motion

    def cmd_u(self, u: numpy.ndarray) -> numpy.ndarray:
        c = self.conf
        chunks: list[numpy.ndarray] = []
        if c.u_effort_indices.size > 0:
            chunks.append(u[c.u_effort_indices])
        n_m = int(c.q_p_input_indices.size)
        for i_m in range(n_m):
            idx = np.array(
                [
                    int(c.q_p_input_indices[i_m]),
                    int(c.q_v_input_indices[i_m]),
                    int(c.q_a_input_indices[i_m]),
                ],
                dtype=np.int64,
            )
            chunks.append(u[idx])
        if len(chunks) == 0:
            return np.zeros(0, dtype=np.float64)
        return np.concatenate(chunks)
