"""Mechanical dynamics assembly (tree: leaf → root, torque about parent joint).

Design rules (plant-scalable-refactor one-step / general physmdl):
- Custom sphrrbt NE is plant-specific (e.g. separate double-handle formulas). General code
  must not fork per plant topology; recurse leaf → parent.
- Each body has exactly one parent joint (tree). Transforms may sit between joint and body
  frame; the articulation point for the moment equation is that parent joint.
- Force rows (0:3) are point-invariant; torque rows (3:6) are written about the parent joint,
  with CoM arm = r_com − r_joint (not body-origin unless coincident with the joint).
- When summing a child into a parent, use arm = r_child_joint − r_parent_joint (custom
  ``T1(r) @ f_child``). sphrrbt handles coincide origin with joint; the general rule still
  uses the joint, not the body frame origin.
- Pure body spatial eqs use classical joint-space kinematics along the root→body path:
  ``[a_O; alpha] = J qdd + c(q, qd)``, then ``M = I_sp J`` and bias
  ``C = I_sp c + [m ω×(ω×r_com); ω×I_O ω]`` (vector, like Featherstone / custom).

Moment origin (under test / may change):
- ``joint_origin_world``: **FreeJoint** uses follower **F** (body / outboard frame —
  ``frame_B`` is often world). Revolute / prismatic prefer **base B** (aligns with
  Simscape ``CompositeWrenchFrame=BaseFrame``). On prismatic joints B≠F; about F the
  parent constraint force has zero moment on the child body, about B it does not.
- Validation plants: ``cartpend`` / ``cartcartpend`` ``test/evl_ode.py`` (prismatic B);
  sphrrbt StickSlip ``test_ode_stickslip`` (FreeJoint F).

External effects:
- ``ExternalEffect`` (springs, contacts, …) live on ``MechanicalModel.ext_list``
  (contacts also via ``cntc_list``). After SS state + tree kinematics, update all
  externals (kinematics then force); springs fill body ``E`` before the CRBA sum.
"""

import numpy as np
from sciutils.linalg import cross

from dynsysutils.physmdl.mechanical.dynamics.common import (
    _parent_frame,
    _upstream_body,
    body_I_c_world,
    body_key,
    body_mass,
    children_of_body,
    count_dof,
    count_motion_dof,
    joint_column_map,
    joint_damping,
    joint_motion_subspace,
    joint_of_body,
    joint_origin_world,
    joint_stiffness,
    motion_qddot_indices,
    r_com_from_joint,
)
from dynsysutils.utils.t1_t2 import T1_fun
from dynsysutils.physmdl.mechanical.dynamics.equation import BodyPureDynEquation
from dynsysutils.physmdl.mechanical.mechanism.body.body import RigidBody
from dynsysutils.physmdl.mechanical.mechanism.joint.gimbal import GimbalJoint
from dynsysutils.physmdl.mechanical.mechanism.joint.joint import Joint
from dynsysutils.physmdl.mechanical.mechanism.joint.prismatic import PrismaticJoint
from dynsysutils.physmdl.mechanical.mechanism.joint.revolute import RevoluteJoint
from dynsysutils.physmdl.mechanical.mechanism.mechanism import Mechanism


def gravity_wrench_about_joint(body: RigidBody, jnt: Joint, g_world: np.ndarray) -> np.ndarray:
    """G spatial: M qdd + C + G = … with G = −wrench_gravity about parent joint."""
    m = float(body_mass(body))
    g = np.asarray(g_world, dtype=np.float64).reshape(3)
    W = m * g
    r = r_com_from_joint(body, jnt)
    wrench = np.zeros(6, dtype=np.float64)
    wrench[:3] = W
    wrench[3:6] = cross(r, W)
    result = -wrench
    return result


def body_offset(mech: Mechanism, body: RigidBody) -> np.ndarray:
    jnt = joint_of_body(mech, body)
    if jnt is None:
        return np.zeros(3, dtype=np.float64)
    parent_body = None if jnt.runtime.frame_B is None else _upstream_body(mech, jnt.runtime.frame_B)
    if parent_body is None:
        return joint_origin_world(jnt)
    parent_jnt = joint_of_body(mech, parent_body)
    if parent_jnt is None:
        return joint_origin_world(jnt)
    result = joint_origin_world(jnt) - joint_origin_world(parent_jnt)
    return result


def body_com_offset(mech: Mechanism, body: RigidBody) -> np.ndarray:
    jnt = joint_of_body(mech, body)
    if jnt is None:
        r_c = body.param.r_c_rel_o_fBody
        if r_c is None:
            return np.zeros(3, dtype=np.float64)
        return np.asarray(r_c, dtype=np.float64).reshape(3)
    result = r_com_from_joint(body, jnt)
    return result


def subtree_mass(mech: Mechanism, body: RigidBody) -> np.float64:
    total = body_mass(body)
    for child in children_of_body(mech, body):
        total = total + subtree_mass(mech, child)
    return total


def subtree_inertia_about(mech: Mechanism, body: RigidBody, r_ref: np.ndarray) -> np.float64:
    jnt = joint_of_body(mech, body)
    if jnt is None:
        return np.float64(0.0)
    r_com = r_com_from_joint(body, jnt) + np.asarray(r_ref, dtype=np.float64).reshape(3)
    total = body_mass(body) * np.float64(float(r_com @ r_com))
    for child in children_of_body(mech, body):
        total = total + subtree_inertia_about(mech, child, r_com)
    return total


def joints_root_to_body(mech: Mechanism, body: RigidBody) -> list[Joint]:
    """Parent joints on the path from root to ``body``, ordered root → leaf."""
    js: list[Joint] = []
    fr = body.runtime.frame
    visited: set[int] = set()
    while fr is not None and id(fr) not in visited:
        visited.add(id(fr))
        found = False
        for jnt in list(mech.joint_dict.values()):
            if jnt.runtime.frame_F is fr or (jnt.runtime.frame_F is not None and jnt.runtime.frame_F.uname == fr.uname):
                js.append(jnt)
                fr = jnt.runtime.frame_B
                found = True
                break
        if not found:
            fr = _parent_frame(mech, fr)
    result = list(reversed(js))
    return result


def classical_joint_accel_jacobian_bias(
    mech: Mechanism,
    body: RigidBody,
    col_of: dict[int, int],
    nDof: int,
    qd: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Classical ``[a_O; alpha] = J qdd + c`` about the body's parent joint, plus body ω.

    Uses ordinary point kinematics (not Featherstone spatial accel): transporting a
    parent twist across a fixed offset adds ``ω×(ω×r)`` to the linear bias.
    """
    path = joints_root_to_body(mech, body)
    J = np.zeros((6, nDof), dtype=np.float64)
    if len(path) == 0:
        return J, np.zeros(6, dtype=np.float64), np.zeros(3, dtype=np.float64)

    qd_a = np.asarray(qd, dtype=np.float64).reshape(-1)
    omega = np.zeros(3, dtype=np.float64)
    a_bias = np.zeros(3, dtype=np.float64)
    alpha_bias = np.zeros(3, dtype=np.float64)
    O_prev: np.ndarray | None = None
    for jnt in path:
        O = joint_origin_world(jnt)
        if O_prev is not None:
            r = O - O_prev
            a_bias = a_bias + cross(alpha_bias, r) + cross(omega, cross(omega, r))
        S = joint_motion_subspace(jnt)
        qd_j = jnt.runtime.motion.qd.reshape(-1)
        nv = int(S.shape[1])
        vJ = S @ qd_j[:nv]
        a_bias = a_bias + 2.0 * cross(omega, vJ[:3])
        alpha_bias = alpha_bias + cross(omega, vJ[3:6])
        if isinstance(jnt, GimbalJoint) and nv >= 2:
            for i_s in range(nv):
                for j_s in range(i_s + 1, nv):
                    alpha_bias = alpha_bias + (
                        float(qd_j[i_s]) * float(qd_j[j_s])
                        * cross(S[3:6, i_s], S[3:6, j_s])
                    )
        omega = omega + vJ[3:6]
        O_prev = O

    O_eval = joint_origin_world(path[-1])
    c = np.zeros(6, dtype=np.float64)
    c[:3] = a_bias
    c[3:6] = alpha_bias
    for jnt in path:
        O = joint_origin_world(jnt)
        r = O_eval - O
        S = joint_motion_subspace(jnt)
        nv = int(S.shape[1])
        msk_m = jnt._nv_motion_mask()
        i_cal = 0
        for k in range(nv):
            s_w = S[3:6, k]
            s_v = S[:3, k] + cross(s_w, r)
            if bool(msk_m[k]):
                qdd_k = float(jnt.runtime.motion.qdd[k])
                c[:3] = c[:3] + s_v * qdd_k
                c[3:6] = c[3:6] + s_w * qdd_k
            else:
                col = int(jnt.conf.q_v_motcal__coor[i_cal])
                J[:3, col] = s_v
                J[3:6, col] = s_w
                i_cal += 1
    return J, c, omega


def velocity_product_wrench(mass: np.float64, I_sp: np.ndarray, omega: np.ndarray, r_com: np.ndarray) -> np.ndarray:
    """Bias wrench ``[m ω×(ω×r); ω×I_O ω]`` with ``I_O = I_sp[3:6,3:6]`` about the joint."""
    om = np.asarray(omega, dtype=np.float64).reshape(3)
    r = np.asarray(r_com, dtype=np.float64).reshape(3)
    w = np.zeros(6, dtype=np.float64)
    w[:3] = float(mass) * cross(om, cross(om, r))
    I_o = np.asarray(I_sp[3:6, 3:6], dtype=np.float64)
    w[3:6] = cross(om, I_o @ om)
    return w


def coriolis_term(C: np.ndarray, qd: np.ndarray) -> np.ndarray:
    """Plant/body Coriolis contribution: bias vector, or ``C @ qd`` if matrix."""
    C_a = np.asarray(C, dtype=np.float64)
    qd_a = np.asarray(qd, dtype=np.float64).reshape(-1)
    if C_a.ndim == 1:
        result = C_a.reshape(-1)
        return result
    if C_a.ndim == 2 and C_a.shape[1] == qd_a.size:
        result = C_a @ qd_a
        return result
    result = np.zeros(int(C_a.shape[0]), dtype=np.float64)
    return result


def build_body_pure_dyn(
    mech: Mechanism,
    body: RigidBody,
    jnt: Joint | None,
    nu: int,
    nDof: int,
    col_of: dict[int, int],
    g_world: np.ndarray,
    qd: np.ndarray,
    dyn: BodyPureDynEquation | None = None,
) -> BodyPureDynEquation:
    """Spatial 6 eqs about parent joint: ``M = I J``, ``C = I c + v×*`` (bias vector)."""
    if dyn is None or dyn.nx != nDof or dyn.nu != nu or dyn.body is not body:
        dyn = BodyPureDynEquation(body, nDof, nu)
    else:
        dyn.M[:, :] = 0.0
        dyn.C[:] = 0.0
        dyn.G[:] = 0.0
        dyn.K[:] = 0.0
        dyn.D[:] = 0.0
        dyn.E[:] = 0.0
        dyn.F[:, :] = 0.0
    if jnt is None:
        return dyn
    J, c_acc, omega = classical_joint_accel_jacobian_bias(mech, body, col_of, nDof, qd)
    r_com = r_com_from_joint(body, jnt)
    rx = T1_fun(r_com)
    I_c = body_I_c_world(body)
    mass = body_mass(body)
    m = float(mass)
    J_v = J[:3, :] - rx @ J[3:6, :]
    c_v = c_acc[:3] - rx @ c_acc[3:6] + cross(omega, cross(omega, r_com))
    dyn.M[:3, :] = m * J_v
    dyn.M[3:6, :] = I_c @ J[3:6, :]
    dyn.C[:3] = m * c_v
    dyn.C[3:6] = I_c @ c_acc[3:6] + cross(omega, I_c @ omega)
    dyn.G[:3] = -m * g_world
    dyn.G[3:6] = 0.0
    dyn.F[:, :] = 0.0
    return dyn


def calculate_pure_dyn_dict(
    mech: Mechanism,
    g: np.float64,
    nv_motcal_aug: int,
    pure_dyn_dict: dict[str, BodyPureDynEquation] | None = None,
) -> dict[str, BodyPureDynEquation]:
    g_world = np.array([0.0, 0.0, -float(g)], dtype=np.float64)
    col_of = joint_column_map(mech)
    qd_parts: list[np.ndarray] = []
    for jnt in list(mech.joint_dict.values()):
        qd_parts.append(jnt.runtime.motion.qd)
    if len(qd_parts) == 0:
        qd_a = np.zeros(0, dtype=np.float64)
    else:
        qd_a = np.concatenate(qd_parts)
    if pure_dyn_dict is None:
        pure_dyn_dict = {}
    for body in list(mech.body_dict.values()):
        jnt = joint_of_body(mech, body)
        pure_dyn_dict[body.uname] = build_body_pure_dyn(
            mech, body, jnt, 0, nv_motcal_aug, col_of, g_world, qd_a,
            pure_dyn_dict.get(body.uname),
        )
    for sd in list(mech.springdamper_dict.values()):
        sd.contribute_body_wrench(mech, pure_dyn_dict)
    for body in list(mech.body_dict.values()):
        eq = pure_dyn_dict[body.uname].change_coor(body.runtime.frame.runtime.R.T)
        eq.F[:, :] = 0.0
        pure_dyn_dict[body.uname] = eq
    for sc in list(mech.spatialcontact_dict.values()):
        sc.contribute_body_wrench(pure_dyn_dict)
    return pure_dyn_dict
