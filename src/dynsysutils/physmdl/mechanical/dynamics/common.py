import numpy as np

from sciutils.rotation.elementary import Rx, Ry
from sciutils.rotation.inertia import cal_I_mat

from dynsysutils.physmdl.mechanical.mechanism.body.body import RigidBody
from dynsysutils.physmdl.mechanical.mechanism.joint.free import FreeJoint
from dynsysutils.physmdl.mechanical.mechanism.joint.joint import Joint
from dynsysutils.physmdl.mechanical.mechanism.joint.cartesian import CartesianJoint
from dynsysutils.physmdl.mechanical.mechanism.joint.gimbal import GimbalJoint
from dynsysutils.physmdl.mechanical.mechanism.joint.prismatic import PrismaticJoint
from dynsysutils.physmdl.mechanical.mechanism.joint.revolute import RevoluteJoint
from dynsysutils.physmdl.mechanical.mechanism.joint.spherical import SphericalJoint
from dynsysutils.physmdl.mechanical.mechanism.mechanism import Mechanism
from dynsysutils.physmdl.mechanical.element.frame import WORLD_FRAME, Frame
from dynsysutils.utils.t1_t2 import T1_fun


def count_dof(mech: Mechanism) -> int:
    total = 0
    for jnt in list(mech.joint_dict.values()):
        total += np.count_nonzero(jnt.structural_dof)
    return total


def count_actuated_dof(mech: Mechanism) -> int:
    total = 0
    for jnt in list(mech.joint_dict.values()):
        total += jnt.nu_effort
    return total


def count_motion_dof(mech: Mechanism) -> int:
    total = 0
    for jnt in list(mech.joint_dict.values()):
        total += jnt.nu_motion
    return total


def joint_nv_mask_from_dof6(jnt: Joint, mask6: np.ndarray) -> np.ndarray:
    axes = np.flatnonzero(jnt.structural_dof)
    result = mask6[axes]
    return result


def motion_qddot_indices(mech: Mechanism) -> np.ndarray:
    idx: list[int] = []
    i = 0
    for jnt in list(mech.joint_dict.values()):
        nv = np.count_nonzero(jnt.structural_dof)
        if nv == 0:
            continue
        msk = joint_nv_mask_from_dof6(jnt, jnt.motion_actuated_dof)
        for k in range(nv):
            if msk[k]:
                idx.append(i + k)
        i += nv
    result = np.asarray(idx, dtype=np.int64)
    return result


def motion_pos_vel_indices(mech: Mechanism) -> tuple[np.ndarray, np.ndarray]:
    """Global ``q`` / ``qd`` indices for motion-actuated axes (np==nv joints)."""
    pos_idx: list[int] = []
    vel_idx: list[int] = []
    i_p = 0
    i_v = 0
    for jnt in list(mech.joint_dict.values()):
        np_j = jnt.conf.np
        nv_j = np.count_nonzero(jnt.structural_dof)
        msk = joint_nv_mask_from_dof6(jnt, jnt.motion_actuated_dof)
        if np_j == nv_j:
            for k in range(nv_j):
                if msk[k]:
                    pos_idx.append(i_p + k)
                    vel_idx.append(i_v + k)
        else:
            for k in range(nv_j):
                if msk[k]:
                    vel_idx.append(i_v + k)
        i_p += np_j
        i_v += nv_j
    result = (
        np.asarray(pos_idx, dtype=np.int64),
        np.asarray(vel_idx, dtype=np.int64),
    )
    return result


def unpack_motion_u(
    u: np.ndarray,
    n_effort: int,
    n_motion: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Unpack plant ``u`` motion triples ``[q, qd, qdd]`` after effort inputs."""
    u_arr = np.asarray(u, dtype=np.float64).reshape(-1)
    n_e = int(n_effort)
    m = int(n_motion)
    need = n_e + 3 * m
    if u_arr.size < need:
        raise ValueError(
            f"unpack_motion_u: need u length >= {need}, got {u_arr.size}"
        )
    q_m = u_arr[n_e : n_e + 3 * m : 3].copy()
    qd_m = u_arr[n_e + 1 : n_e + 3 * m : 3].copy()
    qdd_m = u_arr[n_e + 2 : n_e + 3 * m : 3].copy()
    result = (q_m, qd_m, qdd_m)
    return result


def body_key(body: RigidBody) -> str:
    key = body.uname if body.uname else (body.name if body.name is not None else "body")
    return key


def body_by_uname(mech: Mechanism) -> dict[str, RigidBody]:
    table: dict[str, RigidBody] = {}
    for body in list(mech.body_dict.values()):
        table[body.uname] = body
    return table


def _body_of_frame(mech: Mechanism, fr: Frame | None) -> RigidBody | None:
    if fr is None:
        return None
    for body in list(mech.body_dict.values()):
        if body.runtime.frame is fr or body.runtime.frame.uname == fr.uname:
            return body
    return None


def _parent_frame(mech: Mechanism, fr: Frame) -> Frame | None:
    for xf in list(mech.transformation_dict.values()):
        if xf.runtime.frame_F is fr or (xf.runtime.frame_F is not None and xf.runtime.frame_F.uname == fr.uname):
            return xf.runtime.frame_B
    for jnt in list(mech.joint_dict.values()):
        if jnt.runtime.frame_F is fr or (jnt.runtime.frame_F is not None and jnt.runtime.frame_F.uname == fr.uname):
            return jnt.runtime.frame_B
    return None


def _child_frames(mech: Mechanism, fr: Frame) -> list[Frame]:
    out: list[Frame] = []
    for xf in list(mech.transformation_dict.values()):
        if xf.runtime.frame_B is fr or (xf.runtime.frame_B is not None and xf.runtime.frame_B.uname == fr.uname):
            if xf.runtime.frame_F is not None:
                out.append(xf.runtime.frame_F)
    for jnt in list(mech.joint_dict.values()):
        if jnt.runtime.frame_B is fr or (jnt.runtime.frame_B is not None and jnt.runtime.frame_B.uname == fr.uname):
            if jnt.runtime.frame_F is not None:
                out.append(jnt.runtime.frame_F)
    return out


def _upstream_body(mech: Mechanism, fr: Frame | None) -> RigidBody | None:
    cur = fr
    visited: set[int] = set()
    while cur is not None and id(cur) not in visited:
        visited.add(id(cur))
        body = _body_of_frame(mech, cur)
        if body is not None:
            return body
        cur = _parent_frame(mech, cur)
    return None


def _downstream_body(mech: Mechanism, fr: Frame | None) -> RigidBody | None:
    if fr is None:
        return None
    stack: list[Frame] = [fr]
    visited: set[int] = set()
    while len(stack) > 0:
        cur = stack.pop()
        if id(cur) in visited:
            continue
        visited.add(id(cur))
        body = _body_of_frame(mech, cur)
        if body is not None:
            return body
        stack.extend(_child_frames(mech, cur))
    return None


def joint_of_body(mech: Mechanism, body: RigidBody) -> Joint | None:
    fr = body.runtime.frame
    visited: set[int] = set()
    while fr is not None and id(fr) not in visited:
        visited.add(id(fr))
        for jnt in list(mech.joint_dict.values()):
            if jnt.runtime.frame_F is fr or (jnt.runtime.frame_F is not None and jnt.runtime.frame_F.uname == fr.uname):
                return jnt
        fr = _parent_frame(mech, fr)
    return None


def children_of_body(mech: Mechanism, body: RigidBody) -> list[RigidBody]:
    """Bodies whose parent joint hangs off this body (through any TF chain)."""
    kids: list[RigidBody] = []
    seen: set[str] = set()
    for jnt in list(mech.joint_dict.values()):
        if jnt.runtime.frame_B is None:
            continue
        parent_body = _upstream_body(mech, jnt.runtime.frame_B)
        if parent_body is not body:
            continue
        child = _downstream_body(mech, jnt.runtime.frame_F)
        if child is None or child is body:
            continue
        key = body_key(child)
        if key in seen:
            continue
        seen.add(key)
        kids.append(child)
    return kids


def root_bodies(mech: Mechanism) -> list[RigidBody]:
    roots: list[RigidBody] = []
    for body in list(mech.body_dict.values()):
        jnt = joint_of_body(mech, body)
        if jnt is None:
            fr = body.runtime.frame
            seen_fr: set[int] = set()
            reaches_world = False
            while fr is not None and id(fr) not in seen_fr:
                seen_fr.add(id(fr))
                if fr is WORLD_FRAME or fr.uname == WORLD_FRAME.uname:
                    reaches_world = True
                    break
                fr = _parent_frame(mech, fr)
            if reaches_world:
                roots.append(body)
            continue
        if jnt.runtime.frame_B is None:
            roots.append(body)
            continue
        if jnt.runtime.frame_B is WORLD_FRAME or jnt.runtime.frame_B.uname == WORLD_FRAME.uname:
            roots.append(body)
            continue
        parent_body = _upstream_body(mech, jnt.runtime.frame_B)
        if parent_body is None:
            roots.append(body)
    return roots


def joint_origin_world(jnt: Joint) -> np.ndarray:
    """Articulation point in world for spatial torque rows.

    FreeJoint: follower **F** (body). Revolute/prismatic: base **B** (Simscape BaseFrame).
    """
    if isinstance(jnt, FreeJoint):
        if jnt.runtime.frame_F is not None:
            result = jnt.runtime.frame_F.runtime.r_o
            return result
        if jnt.runtime.frame_B is not None:
            result = jnt.runtime.frame_B.runtime.r_o
            return result
        result = np.zeros(3, dtype=np.float64)
        return result
    if jnt.runtime.frame_B is not None:
        result = jnt.runtime.frame_B.runtime.r_o
        return result
    if jnt.runtime.frame_F is not None:
        result = jnt.runtime.frame_F.runtime.r_o
        return result
    result = np.zeros(3, dtype=np.float64)
    return result


def body_com_world(body: RigidBody) -> np.ndarray:
    r_o = body.runtime.frame.runtime.r_o
    R = body.runtime.frame.runtime.R
    r_c_rel = body.param.r_c_rel_o_fBody
    if r_c_rel is None:
        return r_o
    result = r_o + R @ r_c_rel
    return result


def r_com_from_joint(body: RigidBody, jnt: Joint) -> np.ndarray:
    """Arm from parent joint to CoM (torque reference)."""
    result = body_com_world(body) - joint_origin_world(jnt)
    return result


def body_mass(body: RigidBody) -> np.float64:
    if body.param.mass is None:
        return np.float64(0.0)
    result = np.float64(body.param.mass)
    return result


def body_I_c_world(body: RigidBody) -> np.ndarray:
    if body.param.I_c_prnc_fBody is None or body.param.I_c_prdc_fBody is None:
        return np.zeros((3, 3), dtype=np.float64)
    I_c = cal_I_mat(body.param.I_c_prnc_fBody, body.param.I_c_prdc_fBody)
    R = body.runtime.frame.runtime.R
    result = R @ I_c @ R.T
    return result


def spatial_inertia_about_point(mass: np.float64, I_c_world: np.ndarray, r_com: np.ndarray) -> np.ndarray:
    """6×6 spatial inertia about a point O; r_com = c − O."""
    m = float(mass)
    r = np.asarray(r_com, dtype=np.float64).reshape(3)
    rx = T1_fun(r)
    I_o = np.asarray(I_c_world, dtype=np.float64).reshape(3, 3) + m * (rx @ rx.T)
    I_sp = np.zeros((6, 6), dtype=np.float64)
    I_sp[:3, :3] = m * np.eye(3, dtype=np.float64)
    I_sp[:3, 3:6] = -m * rx
    I_sp[3:6, :3] = m * rx
    I_sp[3:6, 3:6] = I_o
    return I_sp


def body_spatial_inertia_about_joint(body: RigidBody, jnt: Joint) -> np.ndarray:
    r_com = r_com_from_joint(body, jnt)
    result = spatial_inertia_about_point(body_mass(body), body_I_c_world(body), r_com)
    return result


def wrench_transform_child_to_parent(r_child_joint_from_parent_joint: np.ndarray) -> np.ndarray:
    """Ad^T: wrench at child joint → wrench at parent joint; arm = r_cj − r_pj."""
    r = np.asarray(r_child_joint_from_parent_joint, dtype=np.float64).reshape(3)
    X = np.eye(6, dtype=np.float64)
    X[3:6, :3] = T1_fun(r)
    return X


def joint_axis_index(jnt: Joint) -> int:
    if isinstance(jnt, RevoluteJoint):
        result = int(jnt.param.free_axis_index) - 3
        return result
    if isinstance(jnt, PrismaticJoint):
        result = int(jnt.param.free_axis_index)
        return result
    result = 0
    return result


def joint_stiffness(jnt: Joint) -> np.float64:
    if isinstance(jnt, (RevoluteJoint, PrismaticJoint, SphericalJoint, CartesianJoint, GimbalJoint)):
        if jnt.param.k is None:
            return np.float64(0.0)
        result = np.float64(jnt.param.k)
        return result
    return np.float64(0.0)


def joint_damping(jnt: Joint) -> np.float64:
    if isinstance(jnt, (RevoluteJoint, PrismaticJoint, SphericalJoint, CartesianJoint, GimbalJoint)):
        if jnt.param.c is None:
            return np.float64(0.0)
        result = np.float64(jnt.param.c)
        return result
    return np.float64(0.0)


def joint_column_map(mech: Mechanism) -> dict[int, int]:
    col_of: dict[int, int] = {}
    start = 0
    for jnt in list(mech.joint_dict.values()):
        col_of[id(jnt)] = start
        start += np.count_nonzero(jnt.structural_dof)
    return col_of


def joint_position_map(mech: Mechanism) -> dict[int, int]:
    pos_of: dict[int, int] = {}
    start = 0
    for jnt in list(mech.joint_dict.values()):
        pos_of[id(jnt)] = start
        start += jnt.conf.np
    return pos_of


def joint_input_map(mech: Mechanism) -> dict[int, int]:
    u_of: dict[int, int] = {}
    start = 0
    for jnt in list(mech.joint_dict.values()):
        n_u = jnt.nu_effort
        if n_u <= 0:
            continue
        u_of[id(jnt)] = start
        start += n_u
    return u_of


def joint_motion_subspace(jnt: Joint) -> np.ndarray:
    """6×nv screw axes at the joint (world): twist = S @ qd_joint."""
    nv = np.count_nonzero(jnt.structural_dof)
    S = np.zeros((6, nv), dtype=np.float64)
    if isinstance(jnt, FreeJoint):
        S[:3, :3] = np.eye(3, dtype=np.float64)
        S[3:6, 3:6] = np.eye(3, dtype=np.float64)
        return S
    if jnt.runtime.frame_F is None:
        return S
    R = jnt.runtime.frame_F.runtime.R
    if isinstance(jnt, RevoluteJoint):
        axis = joint_axis_index(jnt)
        S[3:6, 0] = R[:, axis]
        return S
    if isinstance(jnt, PrismaticJoint):
        axis = joint_axis_index(jnt)
        S[:3, 0] = R[:, axis]
        return S
    if isinstance(jnt, GimbalJoint):
        R_B = np.eye(3, dtype=np.float64) if jnt.runtime.frame_B is None else np.asarray(jnt.runtime.frame_B.runtime.R, dtype=np.float64).reshape(3, 3)
        th = jnt.runtime.motion.q.reshape(3)
        Rx_m = Rx(float(th[0]))
        Ry_m = Ry(float(th[1]))
        S[3:6, 0] = R_B @ np.array([1.0, 0.0, 0.0], dtype=np.float64)
        S[3:6, 1] = R_B @ (Rx_m @ np.array([0.0, 1.0, 0.0], dtype=np.float64))
        S[3:6, 2] = R_B @ ((Rx_m @ Ry_m) @ np.array([0.0, 0.0, 1.0], dtype=np.float64))
        return S
    R_B = np.eye(3, dtype=np.float64) if jnt.runtime.frame_B is None else np.asarray(jnt.runtime.frame_B.runtime.R, dtype=np.float64).reshape(3, 3)
    if isinstance(jnt, CartesianJoint):
        S[:3, :] = R_B
        return S
    if isinstance(jnt, SphericalJoint):
        S[3:6, :] = R_B
        return S
    return S

