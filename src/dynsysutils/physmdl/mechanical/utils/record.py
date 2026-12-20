import numpy as np
from numpy import float64 as np_float64

from dynsysutils.physmdl.mechanical.mechanism.body.body import RigidBody, RigidBodySensor
from dynsysutils.physmdl.mechanical.mechanism.group import MechanismGroup
from dynsysutils.physmdl.mechanical.mechanism.joint.free import FreeJoint
from dynsysutils.physmdl.mechanical.mechanism.joint.joint import Joint
from dynsysutils.physmdl.mechanical.mechanism.joint.prismatic import PrismaticJoint
from dynsysutils.physmdl.mechanical.mechanism.joint.revolute import RevoluteJoint
from dynsysutils.physmdl.mechanical.mechanism.joint.spherical import SphericalJoint
from dynsysutils.physmdl.mechanical.mechanism.mechanism import Mechanism
from dynsysutils.physmdl.mechanical.mechanism.utility.constraint.idealrotation import IdealRotationConstraint
from dynsysutils.physmdl.mechanical.mechanism.utility.spatialcontact.spatialcontact import (
    SpatialContact,
)
from dynsysutils.physmdl.mechanical.mechanism.utility.transformsensor import TransformSensor, TransformSensorBus
from dynsysutils.physmdl.mechanical.mechanism.utility.springdamper import SpringDamper
from dynsysutils.physmdl.mechanical.element.contact import Contact, ContactSensor
from dynsysutils.physmdl.mechanical.sensor import KinSensor, TranslationalKinSensor
from dynsysutils.physmdl.mechanical.dynamics.equation import BodySummedDynEquation
from dynsysutils.physmdl.mechanical.dynamics.common import (
    body_key,
    count_dof,
    joint_column_map,
    joint_damping,
    joint_input_map,
    joint_motion_subspace,
    joint_nv_mask_from_dof6,
    joint_of_body,
    joint_origin_world,
    joint_position_map,
    joint_stiffness,
    r_com_from_joint,
)
from dynsysutils.physmdl.mechanical.dynamics.body_dyneq_pure import (
    classical_joint_accel_jacobian_bias,
    coriolis_term,
)
from dynsysutils.physmdl.mechanical.element.frame import Frame, FrameSensor
from dynsysutils.physmdl.sensor import Sensor
from sciutils.rotation.quaternions import rotm2quat
from sciutils.linalg import cross

NdArray = np.ndarray

def _joint_base_R(jnt: FreeJoint | SphericalJoint | RevoluteJoint | PrismaticJoint) -> NdArray:
    fr = jnt.runtime.frame_B if jnt.runtime.frame_B is not None else jnt.runtime.frame_F
    if fr is None:
        result = np.eye(3, dtype=np.float64)
        return result
    result = fr.runtime.R
    return result


def _free_joint_lin(
    mech: Mechanism,
    xdot_arr: NdArray | None,
) -> tuple[NdArray, NdArray, NdArray] | None:
    for jnt in mech.joint_dict.values():
        if not isinstance(jnt, FreeJoint):
            continue
        mot = jnt.runtime.motion
        acc = np.zeros(3, dtype=np.float64)
        if xdot_arr is not None and jnt.conf.q_v_state__coor is not None and jnt.conf.q_v_state__coor.size >= 3:
            acc = xdot_arr[jnt.conf.q_v_state__coor[:3]]
        result = (mot.q[0:3], mot.qd[0:3], acc)
        return result
    return None


def _body_spatial_accel(
    mech: Mechanism,
    body: RigidBody,
    col_of: dict[int, int],
    nDof: int,
    qd: NdArray,
    qdd: NdArray,
) -> tuple[NdArray, NdArray, NdArray]:
    jnt = joint_of_body(mech, body)
    if jnt is None:
        z = np.zeros(3, dtype=np.float64)
        result = (z.copy(), z.copy(), z.copy())
        return result
    J, c_acc, omega = classical_joint_accel_jacobian_bias(mech, body, col_of, nDof, qd)
    spa = J @ qdd + c_acc
    a_O = spa[:3]
    alpha = spa[3:6]
    O_j = joint_origin_world(jnt)
    r_o = np.asarray(body.runtime.frame.runtime.r_o, dtype=np.float64).reshape(3)
    r_jo = r_o - O_j
    a_o = a_O + cross(alpha, r_jo) + cross(omega, cross(omega, r_jo))
    r_c_j = r_com_from_joint(body, jnt)
    a_c = a_O + cross(alpha, r_c_j) + cross(omega, cross(omega, r_c_j))
    result = (a_o, alpha, a_c)
    return result


def _joint_con_wrench(
    mech: Mechanism,
    body: RigidBody,
    jnt: RevoluteJoint | PrismaticJoint,
    body_dyn: dict[str, BodySummedDynEquation],
    q: NdArray,
    qd: NdArray,
    qdd: NdArray,
    u: NdArray,
    col_of: dict[int, int],
    pos_of: dict[int, int],
    u_of: dict[int, int],
) -> tuple[NdArray, NdArray]:
    key = body_key(body)
    blk = body_dyn.get(key)
    if blk is None:
        z = np.zeros(3, dtype=np.float64)
        result = (z.copy(), z.copy())
        return result
    E = (
        blk.M @ qdd
        + coriolis_term(blk.C, qd)
        + blk.G
        - blk.E
    )
    S = joint_motion_subspace(jnt)
    c0 = col_of[id(jnt)]
    p0 = pos_of[id(jnt)]
    nv_j = jnt.conf.nv
    theta = float(q[p0]) if p0 < q.size else 0.0
    omega_j = float(qd[c0]) if c0 < qd.size else 0.0
    k = float(joint_stiffness(jnt))
    c_d = float(joint_damping(jnt))
    if nv_j > 0:
        qj = np.full(nv_j, theta, dtype=np.float64)
        qdj = np.full(nv_j, omega_j, dtype=np.float64)
        E = E + S @ (k * qj) + S @ (c_d * qdj)
        if jnt.nu_effort > 0 and id(jnt) in u_of:
            u0 = u_of[id(jnt)]
            uj = u[u0 : u0 + nv_j] if u0 + nv_j <= u.size else np.zeros(nv_j, dtype=np.float64)
            E = E - S @ uj
        if jnt.nu_motion > 0 and jnt.runtime.effort.size == nv_j:
            msk = joint_nv_mask_from_dof6(jnt, jnt.motion_actuated_dof)
            tau_m = np.zeros(nv_j, dtype=np.float64)
            tau_m[msk] = jnt.runtime.effort[msk]
            E = E - S @ tau_m
    R_base = _joint_base_R(jnt)
    result = (R_base.T @ E[:3], R_base.T @ E[3:6])
    return result


def sensor_write_at(sen: Sensor, i_step: int, t: np_float64) -> None:
    if sen._timespan is not None and 0 <= i_step < sen._timespan.size:
        sen._timespan[i_step] = t
    if i_step > sen._N:
        sen._N = i_step


def record_kin_sensor(
    sen: Sensor,
    i_step: int,
    t: np_float64,
    pos: NdArray,
    vel: NdArray,
    acc: NdArray,
    quat: NdArray,
    omega: NdArray,
    alpha: NdArray,
) -> None:
    sensor_write_at(sen, i_step, t)
    sen.get_sig("lin.pos").data[i_step, :] = pos
    sen.get_sig("lin.vel").data[i_step, :] = vel
    if sen.has_sig("lin.acc"):
        sen.get_sig("lin.acc").data[i_step, :] = acc
    sen.get_sig("rot.quat").data[i_step, :] = quat
    sen.get_sig("rot.omega").data[i_step, :] = omega
    if sen.has_sig("rot.alpha"):
        sen.get_sig("rot.alpha").data[i_step, :] = alpha


def record_trans_sensor(
    sen: Sensor,
    i_step: int,
    t: np_float64,
    pos: NdArray,
    vel: NdArray,
    acc: NdArray,
) -> None:
    sensor_write_at(sen, i_step, t)
    sen.get_sig("pos").data[i_step, :] = pos
    sen.get_sig("vel").data[i_step, :] = vel
    if sen.has_sig("acc"):
        sen.get_sig("acc").data[i_step, :] = acc


def record_contact_sensor(sen: Sensor, i_step: int, t: np_float64, cntc: Contact) -> None:
    sensor_write_at(sen, i_step, t)
    rt = cntc.runtime
    d_pen = np.float64(0.0) if rt.d_pen is None else np.float64(rt.d_pen)
    vn = rt.vn_rel.reshape(-1)
    if vn.size >= 3:
        vn3 = vn[:3]
    else:
        vn3 = np.zeros(3, dtype=np.float64)
        vn3[: vn.size] = vn
    vt = rt.vt_rel.reshape(-1)
    if vt.size >= 3:
        vt3 = vt[:3]
    else:
        vt3 = np.zeros(3, dtype=np.float64)
        vt3[: vt.size] = vt
    Ff = rt.Ff.reshape(-1)
    if Ff.size >= 3:
        Ff3 = Ff[:3]
    else:
        Ff3 = np.zeros(3, dtype=np.float64)
        Ff3[: Ff.size] = Ff
    Fn = rt.Fn.reshape(-1)
    if Fn.size >= 3:
        Fn3 = Fn[:3]
    else:
        Fn3 = np.zeros(3, dtype=np.float64)
        Fn3[: Fn.size] = Fn
    sen.get_sig("cntc_sig").data[i_step] = float(rt.cntc_sig)
    sen.get_sig("d_pen").data[i_step] = float(d_pen)
    sen.get_sig("r_cntc").data[i_step, :] = rt.r_cntc
    sen.get_sig("vn_rel_cntc_mag").data[i_step] = float(rt.vn_rel_mag) if not np.isnan(rt.vn_rel_mag) else 0.0
    sen.get_sig("vt_rel_cntc_mag").data[i_step] = float(rt.vt_rel_mag) if not np.isnan(rt.vt_rel_mag) else 0.0
    sen.get_sig("vn_rel_cntc").data[i_step, :] = np.nan_to_num(vn3)
    sen.get_sig("vt_rel_cntc").data[i_step, :] = np.nan_to_num(vt3)
    sen.get_sig("v_rel_cntc").data[i_step, :] = np.nan_to_num(rt.v_rel)
    sen.get_sig("Fn_cntc_mag").data[i_step] = float(rt.Fn_mag)
    sen.get_sig("Ff_cntc_mag").data[i_step] = float(rt.Ff_mag)
    sen.get_sig("Fn_cntc").data[i_step, :] = Fn3
    sen.get_sig("Ff_cntc").data[i_step, :] = Ff3
    sen.get_sig("F_cntc").data[i_step, :] = rt.F
    if sen.has_sig("mu_eff"):
        mu = 0.0
        if (
            isinstance(cntc, SpatialContact)
            and cntc.forcemdl is not None
            and hasattr(cntc.forcemdl, "mu_eff")
        ):
            mu = float(cntc.forcemdl.mu_eff)
        sen.get_sig("mu_eff").data[i_step] = mu


def record_mechanical(
    mdl,
    i_step: int,
    t: np_float64,
    x: NdArray | None = None,
    xdot: NdArray | None = None,
    u: NdArray | None = None,
    plnt_recdata: dict[str, Sensor] | None = None,
) -> None:
    x_arr = np.zeros(int(mdl.n), dtype=np.float64) if x is None else np.asarray(x, dtype=np.float64).reshape(-1)
    xdot_arr = None if xdot is None else np.asarray(xdot, dtype=np.float64).reshape(-1)
    u_arr = np.zeros(int(mdl.nu), dtype=np.float64) if u is None else np.asarray(u, dtype=np.float64).reshape(-1)
    if x is not None:
        mdl._update_primitive(x_arr, u_arr)
        mdl._update_external()

    cntc_list = list(mdl.mechanism.cntc_list)
    constraints = []
    from dynsysutils.physmdl.mechanical.mechanism.utility.constraint.constraint import ConstraintComp

    for c in mdl.mechanism.component_list:
        if isinstance(c, ConstraintComp):
            constraints.append(c)
    has_ideal = any(isinstance(c, IdealRotationConstraint) and c.conf.enabled for c in constraints)
    seen_cntc: set[int] = set()
    for cnst in constraints + ([] if has_ideal else cntc_list):
        if not isinstance(cnst, Contact):
            continue
        cid = id(cnst)
        if cid in seen_cntc:
            continue
        seen_cntc.add(cid)
        cnst.update_kinematics()
        if not isinstance(cnst, IdealRotationConstraint):
            cnst.update_force()

    body_acc: dict[str, tuple[NdArray, NdArray, NdArray]] = {}
    joint_con: dict[str, tuple[NdArray, NdArray]] = {}
    n_v = int(mdl.nv)
    q_parts: list[np.ndarray] = []
    qd_parts: list[np.ndarray] = []
    for jnt in list(mdl.mechanism.joint_dict.values()):
        q_parts.append(np.asarray(jnt.runtime.motion.q, dtype=np.float64).reshape(-1))
        qd_parts.append(np.asarray(jnt.runtime.motion.qd, dtype=np.float64).reshape(-1))
    q = np.concatenate(q_parts) if len(q_parts) else np.zeros(0, dtype=np.float64)
    qd = np.concatenate(qd_parts) if len(qd_parts) else np.zeros(0, dtype=np.float64)
    nDof = count_dof(mdl.mechanism)
    col_of = joint_column_map(mdl.mechanism)
    qdd = np.zeros(nDof, dtype=np.float64)
    for jnt in list(mdl.mechanism.joint_dict.values()):
        c0 = col_of[id(jnt)]
        nv = int(np.count_nonzero(jnt.structural_dof))
        qdd[c0 : c0 + nv] = jnt.runtime.motion.qdd
    if xdot_arr is not None and n_v > 0:
        for jnt in mdl.mechanism.ordered_joints():
            jnt.update_acceleration(xdot_arr)
        mdl.update_frame_acc()
        mech = mdl.mechanism
        for body in mech.body_dict.values():
            key = body_key(body)
            fr = body.runtime.frame
            a_o = np.asarray(fr.runtime.a_o, dtype=np.float64).reshape(3).copy()
            alpha = np.asarray(fr.runtime.alpha, dtype=np.float64).reshape(3).copy()
            omega = np.asarray(fr.runtime.omega, dtype=np.float64).reshape(3)
            R = np.asarray(fr.runtime.R, dtype=np.float64)
            r_c = body.param.r_c_rel_o_fBody
            if r_c is None:
                a_c = a_o.copy()
            else:
                r_cw = R @ np.asarray(r_c, dtype=np.float64).reshape(3)
                a_c = a_o + cross(alpha, r_cw) + cross(omega, cross(omega, r_cw))
            body_acc[key] = (a_o, alpha, a_c)
            jnt = joint_of_body(mech, body)
            if jnt is not None:
                joint_con[jnt.uname] = (jnt.runtime.constraint_force, jnt.runtime.constraint_torque)

    zero3 = np.zeros(3, dtype=np.float64)
    free_lin = _free_joint_lin(mdl.mechanism, xdot_arr)

    rec_dict = plnt_recdata if plnt_recdata is not None else {s.name: s for s in mdl.gen_recdata_list()}
    sen_comp_pairs: list[tuple] = []
    for name, sen_d in rec_dict.items():
        attach_d = sen_d.attach if sen_d.attach else name
        sen_comp_pairs.append((sen_d, mdl.comp_dict.get(attach_d)))

    for sen, comp in sen_comp_pairs:
        attach = sen.attach if sen.attach else sen.name

        if isinstance(sen, ContactSensor):
            cntc_obj = None
            for c in constraints + cntc_list:
                if c.uname == attach or c.name == sen.name:
                    cntc_obj = c
                    break
            if cntc_obj is None:
                for c in constraints:
                    if isinstance(c, IdealRotationConstraint) and c.conf.enabled:
                        cntc_obj = c
                        break
            if cntc_obj is None and len(cntc_list) > 0:
                cntc_obj = cntc_list[0]
            if cntc_obj is not None and isinstance(cntc_obj, Contact):
                record_contact_sensor(sen, i_step, t, cntc_obj)
            continue

        if isinstance(sen, RigidBodySensor):
            body = None
            if isinstance(comp, RigidBody):
                body = comp
            elif mdl.mechanism is not None and attach in mdl.mechanism.body_dict:
                body = mdl.mechanism.body_dict[attach]
            if body is None:
                continue
            fr = body.runtime.frame
            R = fr.runtime.R
            quat = rotm2quat(R)
            pos = fr.runtime.r_o
            vel = fr.runtime.v_o
            omega = fr.runtime.omega
            key = body_key(body)
            if key in body_acc:
                acc, alpha, acc_c = body_acc[key]
            else:
                acc = zero3.copy()
                alpha = zero3.copy()
                acc_c = zero3.copy()
            r_c = body.param.r_c_rel_o_fBody
            if r_c is None:
                pos_c = pos.copy()
                vel_c = vel.copy()
                if key not in body_acc:
                    acc_c = acc.copy()
            else:
                r_c_a = r_c
                pos_c = pos + R @ r_c_a
                vel_c = vel + cross(omega, R @ r_c_a)
            sensor_write_at(sen, i_step, t)
            if sen.has_sig("org.lin.pos"):
                sen.get_sig("org.lin.pos").data[i_step, :] = pos
                sen.get_sig("org.lin.vel").data[i_step, :] = vel
                if sen.has_sig("org.lin.acc"):
                    sen.get_sig("org.lin.acc").data[i_step, :] = acc
                sen.get_sig("org.rot.quat").data[i_step, :] = quat
                sen.get_sig("org.rot.omega").data[i_step, :] = omega
                if sen.has_sig("org.rot.alpha"):
                    sen.get_sig("org.rot.alpha").data[i_step, :] = alpha
            if sen.has_sig("com.pos"):
                sen.get_sig("com.pos").data[i_step, :] = pos_c
                sen.get_sig("com.vel").data[i_step, :] = vel_c
                if sen.has_sig("com.acc"):
                    sen.get_sig("com.acc").data[i_step, :] = acc_c
            continue

        if isinstance(sen, KinSensor) and comp is not None and hasattr(comp, "frame"):
            fr = comp.runtime.frame
            R = fr.runtime.R
            quat = rotm2quat(R)
            acc = zero3.copy()
            alpha = zero3.copy()
            if isinstance(comp, RigidBody) and body_key(comp) in body_acc:
                acc, alpha, _acc_c = body_acc[body_key(comp)]
            record_kin_sensor(
                sen,
                i_step,
                t,
                pos=fr.runtime.r_o,
                vel=fr.runtime.v_o,
                acc=acc,
                quat=quat,
                omega=fr.runtime.omega,
                alpha=alpha,
            )
            continue
        if isinstance(sen, TranslationalKinSensor):
            if isinstance(comp, MechanismGroup):
                pos, vel = comp.cal_com_kinstates()
                mass_tot = 0.0
                a_sum = np.zeros(3, dtype=np.float64)
                for b in comp.components:
                    if not isinstance(b, RigidBody) or b.param.mass is None:
                        continue
                    m = float(b.param.mass)
                    mass_tot += m
                    key = body_key(b)
                    if key in body_acc:
                        a_sum += m * body_acc[key][2]
                acc = a_sum / mass_tot if mass_tot > 0.0 else zero3.copy()
                if free_lin is not None:
                    pos = pos - free_lin[0]
                    vel = vel - free_lin[1]
                    acc = acc - free_lin[2]
                record_trans_sensor(sen, i_step, t, pos=pos, vel=vel, acc=acc)
                continue
            if comp is not None and hasattr(comp, "param"):
                body = comp
                r_c = body.param.r_c_rel_o_fBody
                if r_c is None:
                    pos = body.runtime.frame.runtime.r_o
                    vel = body.runtime.frame.runtime.v_o
                else:
                    r_c_a = r_c
                    R = body.runtime.frame.runtime.R
                    pos = body.runtime.frame.runtime.r_o + R @ r_c_a
                    vel = body.runtime.frame.runtime.v_o + cross(body.runtime.frame.runtime.omega, R @ r_c_a)
                acc = zero3.copy()
                if isinstance(body, RigidBody) and body_key(body) in body_acc:
                    acc = body_acc[body_key(body)][2]
                record_trans_sensor(sen, i_step, t, pos=pos, vel=vel, acc=acc)
            continue
        if isinstance(sen, FrameSensor) and isinstance(comp, Frame):
            sensor_write_at(sen, i_step, t)
            sen.get_sig("R").data[i_step, :, :] = comp.runtime.R
            sen.get_sig("omega").data[i_step, :] = comp.runtime.omega
            sen.get_sig("r_o").data[i_step, :] = comp.runtime.r_o
            sen.get_sig("v_o").data[i_step, :] = comp.runtime.v_o
            if sen.has_sig("a_o"):
                sen.get_sig("a_o").data[i_step, :] = comp.runtime.a_o
            if sen.has_sig("alpha"):
                sen.get_sig("alpha").data[i_step, :] = comp.runtime.alpha
            continue
        if isinstance(comp, Joint) and len(comp.conf.sen_map) > 0:
            sensor_write_at(sen, i_step, t)
            written: set[str] = set()
            for src, src_i, path, col in comp.conf.sen_map:
                if not sen.has_sig(path):
                    continue
                if src == "q":
                    value = float(comp.runtime.motion.q[int(src_i)])
                elif src == "qd":
                    value = float(comp.runtime.motion.qd[int(src_i)])
                elif src == "qdd":
                    value = float(comp.runtime.motion.qdd[int(src_i)])
                elif src == "effort":
                    value = float(comp.runtime.effort[int(src_i)])
                elif int(src_i) < 3:
                    value = float(comp.runtime.constraint_force[int(src_i)])
                else:
                    value = float(comp.runtime.constraint_torque[int(src_i) - 3])
                sig = sen.get_sig(path)
                if int(col) < 0:
                    sig.data[i_step] = value
                else:
                    sig.data[i_step, int(col)] = value
                written.add(path)
            for path in ("eff.frc", "eff.trq"):
                if sen.has_sig(path) and path not in written:
                    sig = sen.get_sig(path)
                    if sig.shape == ():
                        sig.data[i_step] = np.nan
                    else:
                        sig.data[i_step, :] = np.nan
            continue
        if isinstance(sen, TransformSensorBus) or isinstance(comp, TransformSensor):
            ts = comp if isinstance(comp, TransformSensor) else None
            if ts is None and mdl.mechanism is not None and attach in mdl.mechanism.transformsensor_dict:
                ts = mdl.mechanism.transformsensor_dict[attach]
            if ts is None or ts.runtime.frame_F is None:
                continue
            ts.update_from_frames()
            sensor_write_at(sen, i_step, t)
            pos = ts.runtime.pos
            vel = ts.runtime.vel
            omega = ts.runtime.omega
            quat = ts.runtime.quat
            acc = np.asarray(ts.runtime.frame_F.runtime.a_o, dtype=np.float64).reshape(3).copy()
            alpha = zero3.copy()
            if mdl.mechanism is not None:
                for body in mdl.mechanism.body_dict.values():
                    if not np.allclose(body.runtime.frame.runtime.R, ts.runtime.frame_F.runtime.R):
                        continue
                    key = body_key(body)
                    if key in body_acc:
                        _acc_o, alpha, _acc_c = body_acc[key]
                    break
            if sen.has_sig("lin.pos"):
                sen.get_sig("lin.pos").data[i_step, :] = pos
                sen.get_sig("lin.vel").data[i_step, :] = vel
                if sen.has_sig("lin.acc"):
                    sen.get_sig("lin.acc").data[i_step, :] = acc
            if sen.has_sig("rot.quat"):
                sen.get_sig("rot.quat").data[i_step, :] = quat
                sen.get_sig("rot.omega").data[i_step, :] = omega
                if sen.has_sig("rot.alpha"):
                    sen.get_sig("rot.alpha").data[i_step, :] = alpha
            continue
        if isinstance(comp, SpringDamper):
            comp.update_kinematics()
            sensor_write_at(sen, i_step, t)
            if sen.has_sig("length"):
                sen.get_sig("length").data[i_step] = float(comp.runtime.length)
            if sen.has_sig("length_dot"):
                sen.get_sig("length_dot").data[i_step] = float(comp.runtime.length_dot)
            if sen.has_sig("wrench.frc"):
                # Match SM SenseForce sign: -(k*(L-L0) + c*Ldot).
                f_ext = float(comp.param.k) * (float(comp.runtime.length) - float(comp.param.L0))
                if comp.runtime.frame_B is not None and comp.runtime.frame_F is not None:
                    d = comp.runtime.frame_F.runtime.r_o - comp.runtime.frame_B.runtime.r_o
                    L = float(np.linalg.norm(d))
                    if L >= 1e-12:
                        n = d / L
                        v_rel = comp.runtime.frame_F.runtime.v_o - comp.runtime.frame_B.runtime.v_o
                        f_ext = f_ext + float(comp.param.c) * float(np.dot(v_rel, n))
                sen.get_sig("wrench.frc").data[i_step, :] = np.array(
                    [-f_ext, 0.0, 0.0], dtype=np.float64
                )
            if sen.has_sig("wrench.trq"):
                sen.get_sig("wrench.trq").data[i_step, :] = zero3
            if sen.has_sig("rel.pos"):
                if comp.runtime.frame_B is not None and comp.runtime.frame_F is not None:
                    d = comp.runtime.frame_F.runtime.r_o - comp.runtime.frame_B.runtime.r_o
                    sen.get_sig("rel.pos").data[i_step, :] = d
            if sen.has_sig("rel.vel"):
                if comp.runtime.frame_B is not None and comp.runtime.frame_F is not None:
                    dv = comp.runtime.frame_F.runtime.v_o - comp.runtime.frame_B.runtime.v_o
                    sen.get_sig("rel.vel").data[i_step, :] = dv
            continue

    if mdl.mechanism is not None:
        for sen_d in rec_dict.values():
            attach_j = sen_d.attach if sen_d.attach else sen_d.name
            jnt = mdl.mechanism.joint_dict.get(attach_j)
            if jnt is not None:
                u_j = jnt.cmd_u(u_arr)
                sen_d.record_cmd(u_j, i_step)
