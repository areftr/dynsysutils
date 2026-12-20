import numpy as np

from dynsysutils.datalib.runrec import RunRec
from dynsysutils.enums import PrintMode
from dynsysutils.physmdl.mechanical.dynamics.body_dyneq_pure import (
    motion_qddot_indices,
)
from dynsysutils.physmdl.mechanical.dynamics.body_dyneq_summed import calculate_summed_dyn_dict
from dynsysutils.physmdl.mechanical.dynamics.body_dyneq_pure import calculate_pure_dyn_dict
from dynsysutils.physmdl.mechanical.dynamics.equation import (
    MechanicalEquations,
    MechanicalDynEquation,
)
from dynsysutils.physmdl.mechanical.mechanism.body import RigidBody
from dynsysutils.physmdl.mechanical.mechanism.component import MechanismComponent
from dynsysutils.physmdl.mechanical.mechanism.joint.cartesian import CartesianJoint
from dynsysutils.physmdl.mechanical.mechanism.joint.free import FreeJoint
from dynsysutils.physmdl.mechanical.mechanism.joint.gimbal import GimbalJoint
from dynsysutils.physmdl.mechanical.mechanism.joint.joint import Joint
from dynsysutils.physmdl.mechanical.mechanism.joint.prismatic import PrismaticJoint
from dynsysutils.physmdl.mechanical.mechanism.joint.revolute import RevoluteJoint
from dynsysutils.physmdl.mechanical.mechanism.joint.spherical import SphericalJoint
from dynsysutils.physmdl.mechanical.mechanism.joint.weld import WeldJoint
from dynsysutils.physmdl.mechanical.mechanism.mechanism import Mechanism
from sciutils.rotation.elementary import Rx, Ry
from sciutils.linalg import cross
from dynsysutils.physmdl.mechanical.mechanism.utility.constraint.constraint import ConstraintComp
from dynsysutils.physmdl.mechanical.mechanism.utility.spatialcontact.spatialcontact import (
    SpatialContact,
    require_contact_body_sensing,
)
from dynsysutils.physmdl.mechanical.mechanism.utility.transformation import Transformation
from dynsysutils.physmdl.mechanical.mechanism.utility.transformsensor import TransformSensor
from dynsysutils.physmdl.mechanical.element.environment import MechanicalEnvironment
from dynsysutils.physmdl.mechanical.element.frame import Frame
from dynsysutils.physmdl.mechanical.basic.configure import (
    build_input_actuator_map,
    build_sen_dict,
    build_ss_index_maps,
    default_sensor_map,
    mech_components,
    u_pack_joints,
    validate_mechanism_frames,
)
from dynsysutils.physmdl.mechanical.utils.cmd import print_model_ss_maps, sensor_ss_maps
from dynsysutils.physmdl.utils.opt.anmopt import ModelAnmOpt
from dynsysutils.physmdl.mechanical.utils.evaluate import MdlEvlEqSingleStepRes, MdlEvlRes, MdlEvlSingleStepRes
from dynsysutils.physmdl.mechanical.utils.evaluate import evaluate as evaluate_mechanical
from dynsysutils.physmdl.mechanical.utils.evaluate import evaluate_eq_singlestep as evaluate_eq_singlestep_mechanical
from dynsysutils.physmdl.mechanical.utils.evaluate import evaluate_singlestep as evaluate_singlestep_mechanical
from dynsysutils.physmdl.mechanical.utils.plot import animate_model, plot_model
from dynsysutils.physmdl.utils.opt.visopt import ModelVisOpt
from dynsysutils.physmdl.mechanical.utils.record import record_mechanical
from dynsysutils.physmdl.sensor import Sensor
from dynsysutils.physmdl.model import (
    PhysicalModel,
    PhysicalModelConf,
    PhysicalModelParam,
    PhysicalModelRuntime,
)
from dynsysutils.physmdl.utils.opt.evlopt import EvlOpt
from dynsysutils.utils.struct_eq import struct_equal
from beartype import beartype


@beartype
class MechanicalModelConf(PhysicalModelConf):
    sense_deriv_dependent: bool

    def __init__(self, sense_deriv_dependent: bool = False) -> None:
        self.sense_deriv_dependent = bool(sense_deriv_dependent)


@beartype
class MechanicalModelParam(PhysicalModelParam):
    pass


@beartype
class MechanicalModelRuntime(PhysicalModelRuntime):
    equations: MechanicalEquations
    q_v_state: np.ndarray | None
    x: np.ndarray | None
    u: np.ndarray | None

    def __init__(
        self,
        time: np.float64 = np.float64(0.0),
        equations: MechanicalEquations | None = None,
        q_v_state: np.ndarray | None = None,
        x: np.ndarray | None = None,
        u: np.ndarray | None = None,
    ) -> None:
        super().__init__(time=time)
        self.equations = MechanicalEquations() if equations is None else equations
        self.q_v_state = q_v_state
        self.x = x
        self.u = u


@beartype
class MechanicalModel(PhysicalModel):
    conf: MechanicalModelConf
    param: MechanicalModelParam
    runtime: MechanicalModelRuntime
    mechanism: Mechanism
    environment: MechanicalEnvironment

    def __init__(
        self,
        name: str = "Mechanical Model",
        conf: MechanicalModelConf | None = None,
        param: MechanicalModelParam | None = None,
        runtime: MechanicalModelRuntime | None = None,
    ) -> None:
        super().__init__(
            name=name,
            conf=MechanicalModelConf() if conf is None else conf,
            param=MechanicalModelParam() if param is None else param,
            runtime=MechanicalModelRuntime() if runtime is None else runtime,
        )
        self.mechanism = Mechanism(name=name)
        self.environment = MechanicalEnvironment()

    def is_identical(self, other: object) -> bool:
        """Return True if *other* has identical mechanical config/params (ignoring runtime state & IC)."""
        if not super().is_identical(other):
            return False
        assert isinstance(other, MechanicalModel)
        if not struct_equal(self.environment, other.environment, ignore_attrs=frozenset({"runtime", "data", "run_data"})):
            return False

        m1 = self.mechanism
        m2 = other.mechanism
        if (m1 is None) != (m2 is None):
            return False
        if m1 is None:
            return True
        assert m2 is not None

        _DYNAMIC_IGNORE = frozenset({"runtime", "data", "run_data"})

        for attr in (
            "body_dict",
            "joint_dict",
            "transformation_dict",
            "transformsensor_dict",
            "springdamper_dict",
            "spatialwrench_dict",
        ):
            d1 = getattr(m1, attr)
            d2 = getattr(m2, attr)
            if list(d1.keys()) != list(d2.keys()):
                return False
            for k in d1:
                if not struct_equal(d1[k], d2[k], ignore_attrs=_DYNAMIC_IGNORE):
                    return False

        if len(m1.cntc_list) != len(m2.cntc_list):
            return False
        for c1, c2 in zip(m1.cntc_list, m2.cntc_list):
            if type(c1) is not type(c2):
                return False
            if getattr(c1, "uname", None) != getattr(c2, "uname", None):
                return False
            b1_1 = getattr(c1, "body1", None)
            b1_2 = getattr(c2, "body1", None)
            b2_1 = getattr(c1, "body2", None)
            b2_2 = getattr(c2, "body2", None)
            if (b1_1.uname if b1_1 is not None else None) != (b1_2.uname if b1_2 is not None else None):
                return False
            if (b2_1.uname if b2_1 is not None else None) != (b2_2.uname if b2_2 is not None else None):
                return False
            fm1 = getattr(c1, "forcemdl", None)
            fm2 = getattr(c2, "forcemdl", None)
            if type(fm1) is not type(fm2):
                return False
            if fm1 is not None and not struct_equal(
                getattr(fm1, "params", None), getattr(fm2, "params", None)
            ):
                return False

        c_list1 = getattr(m1, "constraint_list", [])
        c_list2 = getattr(m2, "constraint_list", [])
        if len(c_list1) != len(c_list2):
            return False
        for cn1, cn2 in zip(c_list1, c_list2):
            if type(cn1) is not type(cn2):
                return False
            if not struct_equal(cn1, cn2, ignore_attrs=_DYNAMIC_IGNORE):
                return False

        return True

    def reset(self, x0: np.ndarray | None = None) -> None:
        self.runtime.equations = MechanicalEquations()
        if x0 is not None:
            self._update_primitive(x0.copy(), np.zeros(int(self.nu), dtype=np.float64))
            self._update_external()
            self._create_equations()

    def check_state(self, x: np.ndarray, tol: float = 1e-6) -> None:
        x_arr = np.asarray(x, dtype=np.float64).reshape(-1)
        if x_arr.size != int(self.n):
            raise ValueError(f"State vector size {x_arr.size} != model.n ({self.n})")
        if self.mechanism is None:
            return None
        self._update_primitive(x_arr, np.zeros(int(self.nu), dtype=np.float64))
        self._update_external()
        for cnst in self.mechanism.constraint_list:
            cnst.check_state(tol=tol)

    def gen_recdata_list(self) -> list[Sensor]:
        return list(build_sen_dict(self.mechanism, self.mechanism.cntc_list).values())

    def configure(self, verbose: bool = True) -> None:
        mech = self.mechanism
        mech.frame_dict = mech._collect_frames()
        validate_mechanism_frames(mech)
        if len(self.map_sensor_to_path) == 0:
            self.map_sensor_to_path = default_sensor_map(mech)
        for comp in mech_components(mech):
            if comp.uname not in self.comp_dict:
                self.register_component(comp)

        map_comp_to_x, _, map_comp_to_qddot, map_comp_to_xdot, n, nu_effort = build_ss_index_maps(
            self.comp_dict,
            self.actuator_u_slices,
        )
        self.map_comp_to_x = map_comp_to_x
        self.map_comp_to_qddot = map_comp_to_qddot
        self.map_comp_to_xdot = map_comp_to_xdot
        self._n = n
        n_motion = 0
        for jnt in u_pack_joints(self.mechanism):
            n_motion += jnt.conf.nv_motcmd
        self.nu_effort = int(nu_effort)
        self._nu = int(nu_effort) + 3 * n_motion
        self.nu_motion = n_motion
        self.map_u_to_actuator = build_input_actuator_map(self.mechanism)
        idx_by_comp: dict[str, list[int]] = {}
        for e in self.map_u_to_actuator:
            if e.component not in idx_by_comp:
                idx_by_comp[e.component] = []
            idx_by_comp[e.component].append(e.u_index)
        self.map_comp_to_u = {
            name: np.array(idxs, dtype=np.int64) for name, idxs in idx_by_comp.items()
        }
        self._setup_joint_ss_indexing()
        i_p_motcal = 0
        i_v_motcal = 0
        i_v_motcmd = 0
        i_v_effcal = 0
        i_v = 0
        for jnt in u_pack_joints(self.mechanism):
            i_p_motcal, i_v_motcal, i_v_motcmd, i_v_effcal, i_v = jnt.configure(
                i_p_motcal=i_p_motcal,
                i_v_motcal=i_v_motcal,
                i_v_motcmd=i_v_motcmd,
                i_v_effcal=i_v_effcal,
                i_v=i_v,
            )
        for cnst in self.mechanism.constraint_list:
            cnst.configure()
        for jnt in self.mechanism.ordered_joints():
            if not bool(np.any(jnt.conf.constrained_dof)):
                continue
            k = jnt.param.k
            c = jnt.param.c
            if k is not None and k != np.float64(0.0):
                raise ValueError(f"{jnt.uname} is constrained and k is not zero")
            if c is not None and c != np.float64(0.0):
                raise ValueError(f"{jnt.uname} is constrained and c is not zero")
            if not self.conf.sense_deriv_dependent:
                continue
            slist = jnt.gen_recdata_list()
            if len(slist) == 0:
                raise ValueError(f"{jnt.uname} is constrained and has no effort sensor")
            sen = slist[0]
            if bool(np.any(jnt.conf.constrained_dof[0:3])) and not sen.has_sig("eff.frc"):
                raise ValueError(f"{jnt.uname} is constrained and has no effort sensor")
            if bool(np.any(jnt.conf.constrained_dof[3:6])) and not sen.has_sig("eff.trq"):
                raise ValueError(f"{jnt.uname} is constrained and has no effort sensor")
        for cntc in self.mechanism.cntc_list:
            if isinstance(cntc, SpatialContact):
                require_contact_body_sensing(cntc)
        self.__nv = 0
        for jnt in self.mechanism.ordered_joints():
            self.__nv += int(jnt.conf.q_v__coor.size)
        self.__nc = 0
        for cnst in self.mechanism.constraint_list:
            self.__nc += int(cnst.conf.n_cnst)
        q_v__coor_motcmd_parts = []
        for jnt in self.mechanism.ordered_joints():
            q_v__coor_motcmd_parts.append(jnt.conf.q_v__coor[jnt._nv_motion_mask()])
        if len(q_v__coor_motcmd_parts) > 0:
            self.__q_v__coor_motcmd = np.concatenate(q_v__coor_motcmd_parts)
        else:
            self.__q_v__coor_motcmd = np.zeros(0, dtype=np.int64)
        nps = self.np_state()
        nvs = self.nv_state()
        for cnst in self.mechanism.constraint_list:
            cnst.runtime.A_p_constraint = np.zeros((int(cnst.conf.np_constrained), nps), dtype=np.float64)
            cnst.runtime.A_v_constraint = np.zeros((int(cnst.conf.nv_constrained), nvs), dtype=np.float64)
        i_row = int(self._nv_motcal())
        for cnst in self.mechanism.constraint_list:
            n = int(cnst.conf.n_cnst)
            cnst.q_v_motcal__coor = np.arange(i_row, i_row + n, dtype=np.int64)
            i_row += n
        self._fill_body_joint_lists()
        self.map_u_to_sensor, self.map_x_to_sensor, self.map_xdot_to_sensor = sensor_ss_maps(self)
        if verbose:
            print_model_ss_maps(self)

    def _fill_body_joint_lists(self) -> None:
        from dynsysutils.physmdl.mechanical.dynamics.common import (
            _child_frames,
            _downstream_body,
            _parent_frame,
            _upstream_body,
        )

        mech = self.mechanism

        def joint_at_F(fr: Frame) -> Joint | None:
            for jnt in mech.joint_dict.values():
                if jnt.runtime.frame_F is fr or (jnt.runtime.frame_F is not None and jnt.runtime.frame_F.uname == fr.uname):
                    return jnt
            return None

        def joint_at_B(fr: Frame) -> Joint | None:
            for jnt in mech.joint_dict.values():
                if jnt.runtime.frame_B is fr or (jnt.runtime.frame_B is not None and jnt.runtime.frame_B.uname == fr.uname):
                    return jnt
            return None

        roots: list[RigidBody] = []
        for comp in self.comp_dict.values():
            if not isinstance(comp, RigidBody):
                continue
            prnt: list[str] = []
            fr = comp.runtime.frame
            seen_fr: set[int] = set()
            while fr is not None and id(fr) not in seen_fr:
                seen_fr.add(id(fr))
                hit = joint_at_F(fr)
                if hit is not None:
                    prnt.append(hit.uname)
                    fr = hit.runtime.frame_B
                    continue
                fr = _parent_frame(mech, fr)
            comp.conf.prnt_jnt_chain_keys = prnt
            comp.conf.attached_prnt_jnt_key = None if len(prnt) == 0 else prnt[0]
            if len(prnt) == 0:
                comp.conf.attached_prnt_body_key = None
            else:
                parent_jnt = mech.joint_dict[prnt[0]]
                parent_body = None if parent_jnt.runtime.frame_B is None else _upstream_body(mech, parent_jnt.runtime.frame_B)
                comp.conf.attached_prnt_body_key = None if parent_body is None else parent_body.uname
            chld: list[str] = []
            stack = _child_frames(mech, comp.runtime.frame)
            seen_c: set[int] = set()
            while len(stack) > 0:
                fr_c = stack.pop(0)
                if id(fr_c) in seen_c:
                    continue
                seen_c.add(id(fr_c))
                hit_c = joint_at_B(fr_c)
                if hit_c is not None:
                    chld.append(hit_c.uname)
                    continue
                stack.extend(_child_frames(mech, fr_c))
            comp.conf.attached_chld_jnt_keys = chld
            chld_bodies: list[str] = []
            for jnt_name in chld:
                down = _downstream_body(mech, mech.joint_dict[jnt_name].runtime.frame_F)
                if down is not None:
                    chld_bodies.append(down.uname)
            comp.conf.attached_chld_body_keys = chld_bodies
        for comp in self.comp_dict.values():
            if not isinstance(comp, RigidBody):
                continue
            prnt_bodies: list[str] = []
            cursor_name = comp.conf.attached_prnt_body_key
            seen_b: set[str] = set()
            while cursor_name is not None and cursor_name not in seen_b:
                seen_b.add(cursor_name)
                prnt_bodies.append(cursor_name)
                cursor_name = mech.body_dict[cursor_name].conf.attached_prnt_body_key
            comp.conf.attached_prnt_body_keys = prnt_bodies
            prnt_name = comp.conf.attached_prnt_body_key
            if prnt_name is None or prnt_name == "ground":
                roots.append(comp)
        mech._root_body_list = roots

    def show_assembly(self) -> None:
        print(self.mechanism.assembly_ascii())

    def _setup_joint_ss_indexing(self) -> None:
        joints = u_pack_joints(self.mechanism)
        n_p_total = 0
        for jnt in joints:
            n_p_total += jnt.conf.np_motcal
        i_p = 0
        i_v = n_p_total
        i_p_m = 0
        i_v_m = 0
        state_pack: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
        for jnt in joints:
            n_ps = jnt.conf.np_motcal
            n_vs = jnt.conf.nv_motcal
            q_p_state = np.arange(i_p, i_p + n_ps)
            q_v_state = np.arange(i_v, i_v + n_vs)
            i_p += n_ps
            i_v += n_vs
            n_pm = jnt.conf.np
            n_vm = jnt.conf.nv
            q_p_m = np.arange(i_p_m, i_p_m + n_pm, dtype=np.int64)
            q_v_m = np.arange(i_v_m, i_v_m + n_vm, dtype=np.int64)
            i_p_m += n_pm
            i_v_m += n_vm
            state_pack[jnt.uname] = (q_p_state, q_v_state, q_p_m, q_v_m)
        u_pack: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
        i_u = 0
        joints_u = u_pack_joints(self.mechanism)
        for jnt in joints_u:
            n_e = int(jnt.nu_effort)
            u_e = np.arange(i_u, i_u + n_e)
            i_u += n_e
            u_pack[jnt.uname] = (
                np.zeros(0, dtype=np.int64),
                np.zeros(0, dtype=np.int64),
                np.zeros(0, dtype=np.int64),
                u_e,
            )
        for jnt in joints_u:
            n_m = jnt.conf.nv_motcmd
            q_p_in = np.arange(i_u, i_u + 3 * n_m, 3)
            q_v_in = q_p_in + 1
            q_a_in = q_p_in + 2
            i_u += 3 * n_m
            u_e = u_pack[jnt.uname][3]
            u_pack[jnt.uname] = (q_p_in, q_v_in, q_a_in, u_e)
        qdd_cursor = 0
        for jnt in joints:
            q_p_state, q_v_state, q_p_m, q_v_m = state_pack[jnt.uname]
            jnt.conf.q_p_motion__coor = q_p_m
            jnt.conf.q_v_motion__coor = q_v_m
            q_p_in, q_v_in, q_a_in, u_e = u_pack[jnt.uname]
            qdd_cursor = jnt.set_q_indices(
                q_p_state, q_v_state, q_p_in, q_v_in, q_a_in, u_e, qdd_cursor=qdd_cursor
            )



    def _update_sub_primitive(
        self,
        comp: MechanismComponent,
        r: np.ndarray,
        R: np.ndarray,
        v: np.ndarray,
        omega: np.ndarray,
        x: np.ndarray,
        u: np.ndarray,
    ) -> None:
        r_out = r
        R_out = R
        v_out = v
        omega_out = omega
        if isinstance(comp, Joint):
            comp.update_primitive(x, u)
            r_out = r + R @ comp.runtime.r_rel_prnt_fPrnt
            R_out = R @ comp.runtime.R_rel_prnt_fPrnt
            v_out = v + R @ comp.runtime.v_rel_prnt_fPrnt
            omega_out = omega + R @ comp.runtime.omega_rel_prnt_fPrnt
            if comp.runtime.frame_F is not None:
                comp.runtime.frame_F.runtime.r_o = r_out
                comp.runtime.frame_F.runtime.R = R_out
                comp.runtime.frame_F.runtime.v_o = v_out
                comp.runtime.frame_F.runtime.omega = omega_out
                owner = comp.runtime.frame_F.conf.owner_uname
                if owner in self.comp_dict and isinstance(self.comp_dict[owner], RigidBody):
                    owned = self.comp_dict[owner]
                    if owned.runtime.frame_com is not None:
                        r_c = owned.param.r_c_rel_o_fBody
                        if r_c is None:
                            owned.runtime.frame_com.runtime.r_o = r_out.copy()
                        else:
                            owned.runtime.frame_com.runtime.r_o = r_out + R_out @ r_c
                        owned.runtime.frame_com.runtime.R = R_out.copy()
                        owned.runtime.frame_com.runtime.v_o = v_out.copy()
                        owned.runtime.frame_com.runtime.omega = omega_out.copy()
        elif isinstance(comp, RigidBody):
            field = self.environment.field
            in_dyn_field = (
                field is not None
                and bool(getattr(field, "ground_joint_motions", None))
                and any(g is comp for g in field.ground)
            )
            if in_dyn_field:
                r_out = comp.runtime.frame.runtime.r_o.copy()
                R_out = comp.runtime.frame.runtime.R.copy()
                v_out = comp.runtime.frame.runtime.v_o.copy()
                omega_out = comp.runtime.frame.runtime.omega.copy()
            else:
                comp.runtime.frame.runtime.r_o = r
                comp.runtime.frame.runtime.R = R
                comp.runtime.frame.runtime.v_o = v
                comp.runtime.frame.runtime.omega = omega
                if comp.runtime.frame_com is not None:
                    r_c = comp.param.r_c_rel_o_fBody
                    if r_c is None:
                        comp.runtime.frame_com.runtime.r_o = r.copy()
                    else:
                        comp.runtime.frame_com.runtime.r_o = r + R @ r_c
                    comp.runtime.frame_com.runtime.R = R.copy()
                    comp.runtime.frame_com.runtime.v_o = v.copy()
                    comp.runtime.frame_com.runtime.omega = omega.copy()
        elif isinstance(comp, Transformation):
            r_rel = comp.param.r_rel_prnt_fPrnt
            R_rel = comp.param.R_rel_prnt_fPrnt
            r_out = r + R @ r_rel
            R_out = R @ R_rel
            v_out = v + cross(omega, R @ r_rel)
            omega_out = omega.copy()
            if comp.runtime.frame_F is not None:
                comp.runtime.frame_F.runtime.r_o = r_out
                comp.runtime.frame_F.runtime.R = R_out
                comp.runtime.frame_F.runtime.v_o = v_out
                comp.runtime.frame_F.runtime.omega = omega_out
                owner = comp.runtime.frame_F.conf.owner_uname
                if owner in self.comp_dict and isinstance(self.comp_dict[owner], RigidBody):
                    owned = self.comp_dict[owner]
                    if owned.runtime.frame_com is not None:
                        r_c = owned.param.r_c_rel_o_fBody
                        if r_c is None:
                            owned.runtime.frame_com.runtime.r_o = r_out.copy()
                        else:
                            owned.runtime.frame_com.runtime.r_o = r_out + R_out @ r_c
                        owned.runtime.frame_com.runtime.R = R_out.copy()
                        owned.runtime.frame_com.runtime.v_o = v_out.copy()
                        owned.runtime.frame_com.runtime.omega = omega_out.copy()
        elif isinstance(comp, Frame):
            comp.runtime.r_o = r
            comp.runtime.R = R
            comp.runtime.v_o = v
            comp.runtime.omega = omega
        elif isinstance(comp, TransformSensor):
            comp.update_from_frames()
        else:
            raise TypeError(
                f"{type(comp).__name__} {comp.uname!r} is not a kinematic-tree primitive"
            )
        child_unames = list(comp.chld_uname_list)
        if isinstance(comp, RigidBody):
            child_unames.extend(comp.runtime.frame.chld_uname_list)
        for comp_uname in child_unames:
            if comp_uname not in self.comp_dict:
                continue
            child = self.comp_dict[comp_uname]
            self._update_sub_primitive(child, r_out, R_out, v_out, omega_out, x, u)

    def _update_primitive(self, x: np.ndarray, u: np.ndarray) -> None:
        self.runtime.x = np.asarray(x, dtype=np.float64).copy()
        self.runtime.u = np.asarray(u, dtype=np.float64).copy()
        world = self.mechanism.world
        r0 = np.zeros(3, dtype=np.float64)
        R0 = np.eye(3, dtype=np.float64)
        v0 = np.zeros(3, dtype=np.float64)
        w0 = np.zeros(3, dtype=np.float64)
        world.runtime.r_o = r0.copy()
        world.runtime.R = R0.copy()
        world.runtime.v_o = v0.copy()
        world.runtime.omega = w0.copy()
        for comp_uname in world.chld_uname_list:
            if comp_uname not in self.comp_dict:
                continue
            child = self.comp_dict[comp_uname]
            self._update_sub_primitive(child, r0, R0, v0, w0, x, u)
        field = self.environment.field
        if field is not None:
            field.update_kinematics(float(self.runtime.time))
        for comp in self.mechanism.component_list:
            if isinstance(comp, ConstraintComp):
                comp.update_primitive()

    def _update_external(self) -> None:
        for sd in self.mechanism.springdamper_dict.values():
            sd.update_force()
        t_now = self.runtime.time
        field = self.environment.field
        if field is not None:
            field.update_kinematics(float(t_now))
        for sc in self.mechanism.spatialcontact_dict.values():
            sc.set_time(t_now)
            sc.update_kinematics()
            sc.update_force()
        for sw in self.mechanism.spatialwrench_dict.values():
            sw.update_wrench()

    def _create_equations(self) -> None:
        mech = self.mechanism
        eqs = self.runtime.equations

        ## =====================================================================
        ## Common form of every equation built here:
        ##     A * x  =  F * u  +  B
        ## with B = E - (C+G+K+D).
        ##
        ## Shared unknown / input (all equations, only the rows differ):
        ##   x = x_aug = [ qdot_v_motcal ; λ_motcal_con ]
        ##       qdot_v_motcal  : nv_motcal = nv_motcal_uncon + nv_motcal_con
        ##       λ_motcal_con   : nv_motcal_con  (constraint effort of constrained motcal dof)
        ##       nx             = nv_motcal + nv_motcal_con
        ##   u = u_effcmd       : nu_effcmd  (effort-commanded inputs only)
        ## Motion-actuated qdot_v is known (from cmd) and is not in x.
        ## =====================================================================

        nv_motcal = self._nv_motcal()
        nv_motcal_con = self._nv_motcal_con()
        nu_effcmd = self._nu_effcmd()
        nv_motcal_aug = nv_motcal + nv_motcal_con

        ## --- pure body -------------------------------------------------------
        ## rows : 6  (spatial: fx fy fz, tx ty tz)  — all structural dof of the body
        ## x    : x_aug
        ## u    : u_effcmd
        ## A x = F u + B
        eqs.pure_dict = calculate_pure_dyn_dict(
            mech, self.environment.param.g, nv_motcal_aug, eqs.pure_dict,
        )

        ## --- summed body in parent-joint base --------------------------------
        ## rows : 6  (same spatial rows as pure)
        ## x    : x_aug     (same unknown)
        ## u    : u_effcmd  (same input)
        ## A x = F u + B
        eqs.summed_fBase_dict = calculate_summed_dyn_dict(
            mech, eqs.pure_dict, nv_motcal_aug, nu_effcmd,
            eqs.summed_fBase_dict, eqs.body_work_dict,
        )

        ## --- motcal augmented ------------------------------------------------
        ## rows : nv_motcal + nv_motcal_con
        ##        [0 : nv_motcal)                      qdot_v_motcal NE rows
        ##        [nv_motcal : nv_motcal+nv_motcal_con) constraint rows (appended below)
        ## x    : x_aug
        ## u    : u_effcmd
        ## A x = F u + B
        held_aug = eqs.motcal_aug
        if (
            held_aug is None
            or held_aug.ne != nv_motcal_aug
            or held_aug.nx != nv_motcal_aug
            or held_aug.nu != nu_effcmd
        ):
            eq_motcal_aug = MechanicalDynEquation(ne=nv_motcal_aug, nx=nv_motcal_aug, nu=nu_effcmd)
        else:
            eq_motcal_aug = held_aug
            eq_motcal_aug.M[:, :] = 0.0
            eq_motcal_aug.C[:] = 0.0
            eq_motcal_aug.G[:] = 0.0
            eq_motcal_aug.K[:] = 0.0
            eq_motcal_aug.D[:] = 0.0
            eq_motcal_aug.E[:] = 0.0
            eq_motcal_aug.F[:, :] = 0.0
        for eq_summed in eqs.summed_fBase_dict.values():
            jnt = eq_summed.joint
            eq_motcal_aug.pull(
                jnt.conf.q_v_motcal__coor,
                eq_summed,
                jnt.conf.dof__coor_motcal,
            )

        ## --- constraint rows on motcal_aug -----------------------------------
        ## --> eq_motcal_aug[nv_motcal : nv_motcal+n_eq_c, :]  <-  constraint.eq
        for con in mech.constraint_list:
            eq_con = con.create_equation(nv_motcal_aug, nu_effcmd)
            eq_motcal_aug.pull(
                con.q_v_motcal__coor,
                eq_con,
                np.arange(eq_con.ne),
            )
            eq_motcal_aug.M[np.ix_(con.q_v_constrained__coor, con.q_v_motcal__coor)] = (
                eq_motcal_aug.M[np.ix_(con.q_v_constrained__coor, con.q_v_motcal__coor)]
                - eq_con.M[:, con.q_v_constrained__coor].T
            )

        ## --- Schur split of motcal_aug ---------------------------------------
        ## sec_con  = [ qdot_v_motcal_con ; λ_motcal_con ]  eliminated
        ## sec_uncon = qdot_v_motcal_uncon                  remaining
        q_v_motcal_uncon__coor = self.q_v_motcal_uncon__coor
        q_v_motcal_con__coor = self.q_v_motcal_con__coor
        lam_coor = np.zeros(0, dtype=np.int64)
        for cnst in mech.constraint_list:
            lam_coor = np.concatenate([lam_coor, cnst.q_v_motcal__coor])
        if nv_motcal_con > 0:
            sec_uncon = q_v_motcal_uncon__coor
            sec_con = np.concatenate([q_v_motcal_con__coor, lam_coor])
            held_uncon = eqs.motcal_aug_uncon
            if held_uncon is eq_motcal_aug:
                held_uncon = None
            _eq_con_block, eq_motcal_aug_uncon = eq_motcal_aug._schur_reduce(
                sec1=sec_con,
                sec2=sec_uncon,
                eq2=held_uncon,
            )
            eq_motcal_aug_con = eq_motcal_aug.row_section(lam_coor, eqs.motcal_aug_con)
        else:
            eq_motcal_aug_uncon = eq_motcal_aug
            eq_motcal_aug_con = eq_motcal_aug

        eqs.motcal_aug = eq_motcal_aug
        eqs.motcal_aug_uncon = eq_motcal_aug_uncon
        eqs.motcal_aug_con = eq_motcal_aug_con
        eqs.con = eq_motcal_aug_con
        eqs.motcal = eq_motcal_aug
        eqs.motcmd = None
        eqs.summed_fBase = eqs.summed_fBase_dict
        eqs.summed_body_dyneq_dict = eqs.summed_fBase_dict
        eqs.pure_body_dyneq_dict = eqs.pure_dict

    def _solve_equation(self, u: np.ndarray) -> np.ndarray:
        eqs = self.runtime.equations
        
        nv_motcal = self._nv_motcal()
        nv_motcal_con = self._nv_motcal_con()
        u_effcmd = u[: eqs.motcal_aug.nu]

        ## =====================================================================
        ## Solve   A * x = F * u + B
        ##
        ## Unknowns:
        ##   x_aug           = [ qdot_v_motcal ; λ_motcal_con ]
        ##   qdot_v_motcal   = [ qdot_v_motcal_uncon ; qdot_v_motcal_con ]
        ##   λ_motcal_con    = constraint effort of constrained motcal dof
        ##   eff_motcmd      = effort of motion-commanded dof
        ##   structural wrench of each parent joint
        ## u:
        ##   u_effcmd
        ## =====================================================================

        ## --- solve x_aug -----------------------------------------------------
        q_v_motcal_uncon__coor = self.q_v_motcal_uncon__coor
        q_v_motcal_con__coor = self.q_v_motcal_con__coor
        lam_coor = np.zeros(0, dtype=np.int64)
        for cnst in self.mechanism.constraint_list:
            lam_coor = np.concatenate([lam_coor, cnst.q_v_motcal__coor])
        if nv_motcal_con > 0:
            qdot_v_motcal_uncon = eqs.motcal_aug_uncon.x(u_effcmd)
            qdot_v_motcal_con = eqs.con.x_partial(
                u_effcmd,
                qdot_v_motcal_uncon,
                q_v_motcal_uncon__coor,
                q_v_motcal_con__coor,
            )
            qdot_v_motcal = np.zeros(nv_motcal, dtype=np.float64)
            qdot_v_motcal[q_v_motcal_uncon__coor] = qdot_v_motcal_uncon
            qdot_v_motcal[q_v_motcal_con__coor] = qdot_v_motcal_con
            eq_con_dyn = eqs.motcal_aug.row_section(q_v_motcal_con__coor)
            eff_motcal_con = eq_con_dyn.x_partial(
                u_effcmd,
                qdot_v_motcal,
                np.arange(nv_motcal),
                lam_coor,
            )
            x_motcal_aug = np.zeros(nv_motcal + nv_motcal_con, dtype=np.float64)
            x_motcal_aug[:nv_motcal] = qdot_v_motcal
            x_motcal_aug[nv_motcal:] = eff_motcal_con
        else:
            x_motcal_aug = eqs.motcal.x(u_effcmd)
            qdot_v_motcal = x_motcal_aug
        eqs.x = x_motcal_aug
        xdot = np.zeros((self.n_state(),), dtype=np.float64)
        for jnt in self.mechanism.ordered_joints():
            xdot[jnt.conf.q_p_state__coor] = jnt.qdot_p_state()
            xdot[jnt.conf.q_v_state__coor] = qdot_v_motcal[jnt.conf.q_v_motcal__coor]
        return xdot

    def _sense_deriv(self, u: np.ndarray, xdot: np.ndarray) -> None:
        _ = xdot
        eqs = self.runtime.equations
        nv_motcmd = self._nv_motcmd()
        nu_effcmd = self._nu_effcmd()
        nv_motcal = self._nv_motcal()
        nv_motcal_aug = int(eqs.motcal_aug.nx)
        u_effcmd = u[: nu_effcmd]
        eq_motcmd = MechanicalDynEquation(ne=nv_motcmd, nx=nv_motcal_aug, nu=nu_effcmd)
        for eq_summed in eqs.summed_fBase_dict.values():
            jnt = eq_summed.joint
            eq_motcmd.pull(
                jnt.conf.q_v_motcmd__coor,
                eq_summed,
                jnt.conf.dof__coor_motcmd,
            )
        eqs.motcmd = eq_motcmd
        x_motcal_aug = eqs.x
        qdot_v_motcal = x_motcal_aug[:nv_motcal]
        eff_motcal_con = x_motcal_aug[nv_motcal:]
        if nv_motcmd > 0:
            eff_motcmd = eqs.motcmd.res(x_motcal_aug, u_effcmd)
        else:
            eff_motcmd = np.zeros(0, dtype=np.float64)
        for jnt in self.mechanism.ordered_joints():
            jnt.apply_sol_qdot_v_motcal(qdot_v_motcal)
            jnt.apply_sol_eff_motcal_con(eff_motcal_con)
            jnt.apply_sol_eff_motcmd(eff_motcmd)
        for eq_summed_fBase in eqs.summed_fBase_dict.values():
            jnt = eq_summed_fBase.joint
            con = eq_summed_fBase.res(x_motcal_aug, u_effcmd)
            if int(eq_summed_fBase.nu) > 0:
                con = con + (eq_summed_fBase.F @ u_effcmd).reshape(-1)
            con[jnt.structural_dof] = 0.0
            jnt.runtime.constraint_force = con[:3]
            jnt.runtime.constraint_torque = con[3:6]
        from dynsysutils.physmdl.mechanical.mechanism.utility.constraint.idealrotation import (
            IdealRotationConstraint,
        )

        for comp in self.mechanism.component_list:
            if isinstance(comp, IdealRotationConstraint) and comp.conf.enabled:
                F_cntc = comp.cartesian.runtime.effort[:3]
                comp.set_contact_force(F_cntc)
        self.update_frame_acc()

    def _update_sub_frame_acc(
        self,
        comp: MechanismComponent,
        a: np.ndarray,
        alpha: np.ndarray,
        omega: np.ndarray,
        R: np.ndarray,
    ) -> None:
        a_out = a
        alpha_out = alpha
        omega_out = omega
        R_out = R
        if isinstance(comp, Joint):
            mot = comp.runtime.motion
            if isinstance(comp, FreeJoint):
                comp.runtime.a_rel_prnt_fPrnt = mot.qdd[0:3].copy()
                comp.runtime.alpha_rel_prnt_fPrnt = mot.qdd[3:6].copy()
            elif isinstance(comp, RevoluteJoint):
                e = np.zeros(3, dtype=np.float64)
                e[int(comp.param.free_axis_index) - 3] = 1.0
                comp.runtime.a_rel_prnt_fPrnt = np.zeros(3, dtype=np.float64)
                comp.runtime.alpha_rel_prnt_fPrnt = e * float(mot.qdd[0])
            elif isinstance(comp, PrismaticJoint):
                e = np.zeros(3, dtype=np.float64)
                e[int(comp.param.free_axis_index)] = 1.0
                comp.runtime.a_rel_prnt_fPrnt = e * float(mot.qdd[0])
                comp.runtime.alpha_rel_prnt_fPrnt = np.zeros(3, dtype=np.float64)
            elif isinstance(comp, CartesianJoint):
                comp.runtime.a_rel_prnt_fPrnt = mot.qdd.reshape(3).copy()
                comp.runtime.alpha_rel_prnt_fPrnt = np.zeros(3, dtype=np.float64)
            elif isinstance(comp, SphericalJoint):
                comp.runtime.a_rel_prnt_fPrnt = np.zeros(3, dtype=np.float64)
                comp.runtime.alpha_rel_prnt_fPrnt = mot.qdd.reshape(3).copy()
            elif isinstance(comp, GimbalJoint):
                th = mot.q.reshape(3)
                om = mot.qd.reshape(3)
                om_d = mot.qdd.reshape(3)
                Rx_m = Rx(float(th[0]))
                Ry_m = Ry(float(th[1]))
                s0 = np.array([1.0, 0.0, 0.0], dtype=np.float64)
                s1 = Rx_m @ np.array([0.0, 1.0, 0.0], dtype=np.float64)
                s2 = (Rx_m @ Ry_m) @ np.array([0.0, 0.0, 1.0], dtype=np.float64)
                comp.runtime.a_rel_prnt_fPrnt = np.zeros(3, dtype=np.float64)
                comp.runtime.alpha_rel_prnt_fPrnt = (
                    s0 * float(om_d[0]) + s1 * float(om_d[1]) + s2 * float(om_d[2])
                    + float(om[0]) * float(om[1]) * cross(s0, s1)
                    + float(om[0]) * float(om[2]) * cross(s0, s2)
                    + float(om[1]) * float(om[2]) * cross(s1, s2)
                )
            elif isinstance(comp, WeldJoint):
                comp.runtime.a_rel_prnt_fPrnt = np.zeros(3, dtype=np.float64)
                comp.runtime.alpha_rel_prnt_fPrnt = np.zeros(3, dtype=np.float64)
            r_rel = R @ comp.runtime.r_rel_prnt_fPrnt
            R_out = R @ comp.runtime.R_rel_prnt_fPrnt
            v_rel_w = R @ comp.runtime.v_rel_prnt_fPrnt
            omega_rel_w = R @ comp.runtime.omega_rel_prnt_fPrnt
            omega_out = omega + omega_rel_w
            alpha_out = alpha + R @ comp.runtime.alpha_rel_prnt_fPrnt + cross(omega, omega_rel_w)
            a_out = (
                a
                + cross(alpha, r_rel)
                + cross(omega, cross(omega, r_rel))
                + R @ comp.runtime.a_rel_prnt_fPrnt
                + cross(omega_out, v_rel_w)
            )
            if comp.runtime.frame_F is not None:
                comp.runtime.frame_F.runtime.a_o = a_out
                comp.runtime.frame_F.runtime.alpha = alpha_out
        elif isinstance(comp, RigidBody):
            comp.runtime.frame.runtime.a_o = a
            comp.runtime.frame.runtime.alpha = alpha
        elif isinstance(comp, Transformation):
            r_rel = R @ comp.param.r_rel_prnt_fPrnt
            R_out = R @ comp.param.R_rel_prnt_fPrnt
            omega_out = omega.copy()
            alpha_out = alpha.copy()
            a_out = a + cross(alpha, r_rel) + cross(omega, cross(omega, r_rel))
            if comp.runtime.frame_F is not None:
                comp.runtime.frame_F.runtime.a_o = a_out
                comp.runtime.frame_F.runtime.alpha = alpha_out
        elif isinstance(comp, Frame):
            comp.runtime.a_o = a
            comp.runtime.alpha = alpha
        elif isinstance(comp, TransformSensor):
            pass
        else:
            raise TypeError(
                f"{type(comp).__name__} {comp.uname!r} is not a kinematic-tree primitive"
            )
        child_unames = list(comp.chld_uname_list)
        if isinstance(comp, RigidBody):
            child_unames.extend(comp.runtime.frame.chld_uname_list)
        for comp_uname in child_unames:
            if comp_uname not in self.comp_dict:
                continue
            child = self.comp_dict[comp_uname]
            self._update_sub_frame_acc(child, a_out, alpha_out, omega_out, R_out)

    def update_frame_acc(self) -> None:
        world = self.mechanism.world
        a0 = np.zeros(3, dtype=np.float64)
        alpha0 = np.zeros(3, dtype=np.float64)
        world.runtime.a_o = a0.copy()
        world.runtime.alpha = alpha0.copy()
        for comp_uname in world.chld_uname_list:
            if comp_uname not in self.comp_dict:
                continue
            child = self.comp_dict[comp_uname]
            self._update_sub_frame_acc(child, a0, alpha0, world.runtime.omega, world.runtime.R)

    def xdot_fcn(self, t: np.float64, x: np.ndarray, u: np.ndarray) -> np.ndarray:
        self.runtime.time = t
        self._update_primitive(x, u)
        self._update_external()
        self._create_equations()
        xdot_plnt = self._solve_equation(u)
        return xdot_plnt


    def plot(
        self,
        recdata_dict: dict[str, RunRec],
        visopt: ModelVisOpt | None = None,
        runtag: str | None = None,
    ) -> list:
        result = plot_model(
            self,
            recdata_dict,
            visopt=visopt,
            runtag=runtag,
        )
        return result

    def animate(
        self,
        recdata_dict: dict[str, RunRec],
        anmopt: ModelAnmOpt | None = None,
    ):
        result = animate_model(self, recdata_dict, anmopt=anmopt)
        return result

    def picture(
        self,
        recdata: RunRec,
        i_step: int,
        ax,
        *,
        color: str,
        label: str | None,
    ) -> np.float64:
        x_all = np.asarray(recdata.sys["x_plnt"].get_sig("x_plnt").data, dtype=np.float64)
        idx = min(i_step, int(x_all.shape[0]) - 1)
        x_i = np.asarray(x_all[idx], dtype=np.float64).reshape(-1)
        self._update_primitive(x_i, np.zeros(int(self.nu), dtype=np.float64))
        self._update_external()
        from dynsysutils.physmdl.mechanical.utils.plot import _field_vis_bodies

        bodies: list[RigidBody] = [
            b for b in self.mechanism.body_dict.values() if b.uname != "ground"
        ]
        ground_bodies: list = [
            b for b in self.mechanism.body_dict.values() if b.uname == "ground"
        ]
        g_extra, o_extra = _field_vis_bodies(self.mechanism)
        ground_bodies.extend(g_extra)
        labeled = False
        for body in bodies:
            pos = np.asarray(body.runtime.frame.runtime.r_o, dtype=np.float64).reshape(3)
            R = np.asarray(body.runtime.frame.runtime.R, dtype=np.float64).reshape(3, 3)
            body.plot_geometry(ax, pos=pos, R=R, color=color)
            if not labeled and label is not None:
                ax.plot([pos[0]], [pos[1]], [pos[2]], color=color, label=label)
                labeled = True
        for gbody in ground_bodies:
            pos = np.asarray(gbody.runtime.frame.runtime.r_o, dtype=np.float64).reshape(3)
            R = np.asarray(gbody.runtime.frame.runtime.R, dtype=np.float64).reshape(3, 3)
            gbody.plot_geometry(ax, pos=pos, R=R, color="gray")
        for obody in o_extra:
            pos = np.asarray(obody.runtime.frame.runtime.r_o, dtype=np.float64).reshape(3)
            R = np.asarray(obody.runtime.frame.runtime.R, dtype=np.float64).reshape(3, 3)
            obody.plot_geometry(ax, pos=pos, R=R, color="tab:red")
        t_show = np.float64(recdata.timespan[idx])
        return t_show

    def capture(
        self,
        recdata: RunRec,
        i_step: int,
        ax,
        *,
        color: str,
        label: str | None,
    ) -> np.float64:
        t_show = self.picture(
            recdata,
            i_step,
            ax,
            color=color,
            label=label,
        )
        return t_show

    def evaluate(
        self,
        runrec_ref: RunRec,
        tag: str,
        evlopt: EvlOpt,
        print_mode: PrintMode | None = None,
        i_eval: int | None = None,
        i_last: int | None = None,
    ) -> MdlEvlRes:
        result = evaluate_mechanical(
            mdl=self,
            runrec_ref=runrec_ref,
            tag=tag,
            evlopt=evlopt,
            print_mode=print_mode,
            i_eval=i_eval,
            i_last=i_last,
        )
        return result

    def evaluate_eq_singlestep(
        self,
        runrec_ref: RunRec,
        runrec_test: RunRec,
        i_step: int,
        print_mode: PrintMode | None = None,
        invalid_only: bool = False,
    ) -> MdlEvlEqSingleStepRes:
        result = evaluate_eq_singlestep_mechanical(
            self,
            runrec_ref,
            runrec_test,
            i_step,
            print_mode=print_mode,
            invalid_only=invalid_only,
        )
        return result

    def evaluate_singlestep(
        self,
        recdata: RunRec,
        tag: str,
        evlopt: EvlOpt,
        i_step: int,
        print_mode: PrintMode | None = None,
    ) -> MdlEvlSingleStepRes:
        result = evaluate_singlestep_mechanical(
            mdl=self,
            recdata=recdata,
            tag=tag,
            evlopt=evlopt,
            i_step=i_step,
            print_mode=print_mode,
        )
        return result

    def record(
        self,
        i_step: int,
        t: np.float64,
        x: np.ndarray | None = None,
        xdot: np.ndarray | None = None,
        u: np.ndarray | None = None,
        plnt_recdata: dict[str, Sensor] | None = None,
    ) -> None:
        record_mechanical(self, i_step, t, x=x, xdot=xdot, u=u, plnt_recdata=plnt_recdata)


    
    def neq_constraint(self) -> int:
        neq_constraint = 0
        for constraint in self.mechanism.constraint_list:
            neq_constraint += constraint.neq_constraint
        return neq_constraint
    
    def np_state(self) -> int:
        np_state = 0
        for jnt in self.mechanism.ordered_joints():
            np_state += jnt.conf.np_motcal
        return np_state
    
    def nv_state(self) -> int:
        nv_state = 0
        for jnt in self.mechanism.ordered_joints():
            nv_state += jnt.conf.nv_motcal
        return nv_state
    
    def n_state(self) -> int:
        n_state = self.np_state() + self.nv_state()
        return n_state

    def np_motion(self) -> int:
        np_motion = 0
        for jnt in self.mechanism.ordered_joints():
            np_motion += jnt.conf.np
        return np_motion
    
    def nv_motion(self) -> int:
        nv_motion = 0
        for jnt in self.mechanism.ordered_joints():
            nv_motion += jnt.conf.nv
        return nv_motion

    def nu_effort(self) -> int:
        nu_effort = 0
        for jnt in self.mechanism.ordered_joints():
            nu_effort += jnt.nu_effort
        return nu_effort
    
    def nu_motion(self) -> int:
        nu_motion = 0
        for jnt in self.mechanism.ordered_joints():
            nu_motion += jnt.nu_motion
        return nu_motion

    def _nv(self) -> int:
        return self.__nv

    def _nc(self) -> int:
        return self.__nc

    def _q_v__coor_motcmd(self) -> np.ndarray:
        return self.__q_v__coor_motcmd

    def _q_v_motcmd(self) -> np.ndarray:
        parts = []
        for jnt in self.mechanism.ordered_joints():
            parts.append(jnt.runtime.motion.qdd[jnt._nv_motion_mask()])
        if len(parts) == 0:
            q_v_motcmd = np.zeros(0, dtype=np.float64)
            return q_v_motcmd
        q_v_motcmd = np.concatenate(parts)
        return q_v_motcmd

    def nv_motcal(self) -> int:
        nv_motcal = 0
        for jnt in self.mechanism.ordered_joints():
            nv_motcal += jnt.conf.nv_motcal
        return nv_motcal

    def _nv_motcal(self) -> int:
        return self.nv_motcal()

    def _nv_motcal_con(self) -> int:
        return self.nv_motcal_con()

    def _nv_motcmd(self) -> int:
        nv_motcmd = 0
        for jnt in self.mechanism.ordered_joints():
            nv_motcmd += int(jnt.conf.q_v_motcmd__coor.size)
        return nv_motcmd

    def _nu_effcmd(self) -> int:
        nu_effcmd = 0
        for jnt in self.mechanism.ordered_joints():
            nu_effcmd += jnt.nu_effort
        return nu_effcmd

    def nv_effcal(self) -> int:
        nv_effcal = 0
        for jnt in self.mechanism.ordered_joints():
            nv_effcal += jnt.conf.nv_effcal
        return nv_effcal

    def nv_motcal_con(self) -> int:
        nv_motcal_con = self.q_v_motcal_con__coor.size
        return nv_motcal_con

    def nv_motcal_uncon(self) -> int:
        nv_motcal_uncon = self.q_v_motcal_uncon__coor.size
        return nv_motcal_uncon

    @property
    def q_v_motcal(self) -> np.ndarray:
        q_v_motcal = np.zeros((self.nv_motcal(),), dtype=np.float64)
        for jnt in self.mechanism.ordered_joints():
            q_v_motcal[jnt.conf.q_v_motcal__coor] = jnt.q_v_motcal()
        return q_v_motcal

    @property
    def q_p_motcal(self) -> np.ndarray:
        q_p_motcal = np.zeros((self.nv_motcal(),), dtype=np.float64)
        for jnt in self.mechanism.ordered_joints():
            q_p_motcal[jnt.conf.q_p_motcal__coor] = jnt.q_p_state()
        return q_p_motcal

    @property
    def q_v_effcal(self) -> np.ndarray:
        q_v_effcal = np.zeros((self.nv_effcal(),), dtype=np.float64)
        for jnt in self.mechanism.ordered_joints():
            q_v_effcal[jnt.conf.q_v_effcal__coor] = jnt.q_v_effcal()
        return q_v_effcal

    @property
    def q_v_motcal_con__coor(self) -> np.ndarray:
        q_v_motcal_con__coor = np.zeros(0, dtype=np.int64)
        for cnst in self.mechanism.constraint_list:
            q_v_motcal_con__coor = np.concatenate([q_v_motcal_con__coor, cnst.q_v_constrained__coor])
        return q_v_motcal_con__coor

    @property
    def q_v_motcal_uncon__coor(self) -> np.ndarray:
        msk = np.ones(self.nv_motcal(), dtype=bool)
        msk[self.q_v_motcal_con__coor] = False
        q_v_motcal_uncon__coor = np.flatnonzero(msk)
        return q_v_motcal_uncon__coor

    @property
    def q_p_motcal_con__coor(self) -> np.ndarray:
        q_p_motcal_con__coor = np.zeros(0, dtype=np.int64)
        for cnst in self.mechanism.constraint_list:
            q_p_motcal_con__coor = np.concatenate([q_p_motcal_con__coor, cnst.q_p_constrained__coor])
        return q_p_motcal_con__coor

    @property
    def q_p_motcal_uncon__coor(self) -> np.ndarray:
        msk = np.ones(self.nv_motcal(), dtype=bool)
        msk[self.q_p_motcal_con__coor] = False
        q_p_motcal_uncon__coor = np.flatnonzero(msk)
        return q_p_motcal_uncon__coor

    @property
    def qdot_v_motcal_con__coor(self) -> np.ndarray:
        return self.q_v_motcal_con__coor

    @property
    def qdot_v_motcal_uncon__coor(self) -> np.ndarray:
        return self.q_v_motcal_uncon__coor

    @property
    def q_p_motion(self) -> np.ndarray:
        n = self.np_motion()
        q_p_motion = np.zeros((n,), dtype=np.float64)
        for jnt in self.mechanism.ordered_joints():
            q_p_motion[jnt.conf.q_p_motion__coor] = jnt.q_p_motion()
        return q_p_motion
    
    @property
    def q_v_motion(self) -> np.ndarray:
        n = self.nv_motion()
        q_v_motion = np.zeros((n,), dtype=np.float64)
        for jnt in self.mechanism.ordered_joints():
            q_v_motion[jnt.conf.q_v_motion__coor] = jnt.q_v_motion()
        return q_v_motion

    @property
    def qdot_p_motion(self) -> np.ndarray:
        n = self.np_motion()
        qdot_p_motion = np.zeros((n,), dtype=np.float64)
        for jnt in self.mechanism.ordered_joints():
            qdot_p_motion[jnt.conf.q_p_motion__coor] = jnt.qdot_p_motion()
        return qdot_p_motion

    @property
    def qdot_v_motion(self) -> np.ndarray:
        n = self.nv_motion()
        qdot_v_motion = np.zeros((n,), dtype=np.float64)
        for jnt in self.mechanism.ordered_joints():
            qdot_v_motion[jnt.conf.q_v_motion__coor] = jnt.qdot_v_motion()
        return qdot_v_motion

    @property
    def q_p_state(self) -> np.ndarray:
        q_p_state = np.zeros((self.np_state,), dtype=np.float64)
        for jnt in self.mechanism.ordered_ss_joint:
            q_p_state[jnt.conf.q_p_state__coor] = jnt.q_p_state()
        return q_p_state

    @property
    def q_v_state(self) -> np.ndarray:
        q_v_state = np.zeros((self.np_state,), dtype=np.float64)
        for jnt in self.mechanism.ordered_ss_joint:
            q_v_state[jnt.conf.q_v_state__coor] = jnt.q_v_state()
        return q_v_state

    @property
    def qdot_p_state(self) -> np.ndarray:
        qdot_p_state = np.zeros((self.np_state,), dtype=np.float64)
        for jnt in self.mechanism.ordered_ss_joint:
            qdot_p_state[jnt.conf.q_p_state__coor] = jnt.qdot_p_state()
        return qdot_p_state

    @property
    def qdot_v_state(self) -> np.ndarray:
        qdot_v_state = np.zeros((self.np_state,), dtype=np.float64)
        for jnt in self.mechanism.ordered_ss_joint:
            qdot_v_state[jnt.conf.q_v_state__coor] = jnt.qdot_v_state()
        return qdot_v_state

    @property
    def np(self) -> int:
        np = self.np_state()
        return np

    @property
    def nv(self) -> int:
        nv = self.nv_state()
        return nv

    @property
    def n(self) -> int:
        n = self.np + self.nv
        return n
