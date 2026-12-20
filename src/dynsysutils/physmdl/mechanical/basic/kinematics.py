import numpy as np
from sciutils.rotation.elementary import Rx, Ry, Rz
from sciutils.rotation.quaternions import quat2rotm
from sciutils.linalg import cross

from dynsysutils.physmdl.mechanical.mechanism.joint.cartesian import CartesianJoint
from dynsysutils.physmdl.mechanical.mechanism.joint.free import FreeJoint
from dynsysutils.physmdl.mechanical.mechanism.joint.gimbal import GimbalJoint
from dynsysutils.physmdl.mechanical.mechanism.joint.joint import Joint
from dynsysutils.physmdl.mechanical.mechanism.joint.prismatic import PrismaticJoint
from dynsysutils.physmdl.mechanical.mechanism.joint.revolute import RevoluteJoint
from dynsysutils.physmdl.mechanical.mechanism.joint.spherical import SphericalJoint
from dynsysutils.physmdl.mechanical.mechanism.joint.weld import WeldJoint
from dynsysutils.physmdl.mechanical.mechanism.mechanism import Mechanism
from dynsysutils.physmdl.mechanical.mechanism.utility.transformation import Transformation
from dynsysutils.physmdl.mechanical.element.frame import WORLD_FRAME, Frame

NdArray = np.ndarray


def apply_joint_pose(jnt: Joint, r_B: NdArray, R_B: NdArray, v_B: NdArray, w_B: NdArray) -> None:
    if jnt.runtime.frame_F is None:
        raise RuntimeError(f"Joint {jnt.uname!r}: frame_F is None")
    mot = jnt.runtime.motion
    if isinstance(jnt, RevoluteJoint):
        axis = int(jnt.param.free_axis_index) - 3
        th = float(mot.q[0])
        om = float(mot.qd[0])
        if axis == 0:
            R_rel = Rx(th)
        elif axis == 1:
            R_rel = Ry(th)
        else:
            R_rel = Rz(th)
        R_F = R_B @ R_rel
        r_F = r_B.copy()
        e_axis = R_B[:, axis]
        w_F = w_B + e_axis * om
        v_F = v_B.copy()
    elif isinstance(jnt, PrismaticJoint):
        axis = int(jnt.param.free_axis_index)
        e_axis = R_B[:, axis]
        R_F = R_B.copy()
        r_F = r_B + e_axis * float(mot.q[0])
        w_F = w_B.copy()
        v_F = v_B + e_axis * float(mot.qd[0])
    elif isinstance(jnt, CartesianJoint):
        R_F = R_B.copy()
        r_F = r_B + R_B @ mot.q.reshape(3)
        w_F = w_B.copy()
        v_F = v_B + R_B @ mot.qd.reshape(3)
    elif isinstance(jnt, SphericalJoint):
        R_rel = quat2rotm(mot.q.reshape(4))
        R_F = R_B @ R_rel
        r_F = r_B.copy()
        w_F = w_B + R_B @ mot.qd.reshape(3)
        v_F = v_B.copy()
    elif isinstance(jnt, GimbalJoint):
        th = mot.q.reshape(3)
        om = mot.qd.reshape(3)
        Rx_m = Rx(float(th[0]))
        Ry_m = Ry(float(th[1]))
        Rz_m = Rz(float(th[2]))
        R_rel = Rx_m @ Ry_m @ Rz_m
        R_F = R_B @ R_rel
        r_F = r_B.copy()
        w_rel = (
            np.array([1.0, 0.0, 0.0], dtype=np.float64) * float(om[0])
            + Rx_m @ (np.array([0.0, 1.0, 0.0], dtype=np.float64) * float(om[1]))
            + (Rx_m @ Ry_m) @ (np.array([0.0, 0.0, 1.0], dtype=np.float64) * float(om[2]))
        )
        w_F = w_B + R_B @ w_rel
        v_F = v_B.copy()
    elif isinstance(jnt, FreeJoint):
        R_rel = quat2rotm(mot.q[3:7])
        R_F = R_B @ R_rel
        r_F = r_B + R_B @ mot.q[0:3]
        w_F = w_B + R_B @ mot.qd[3:6]
        v_F = v_B + R_B @ mot.qd[0:3]
    elif isinstance(jnt, WeldJoint):
        R_F = R_B.copy()
        r_F = r_B.copy()
        w_F = w_B.copy()
        v_F = v_B.copy()
    else:
        R_F = R_B.copy()
        r_F = r_B.copy()
        w_F = w_B.copy()
        v_F = v_B.copy()
    jnt.runtime.frame_F.runtime.R = R_F
    jnt.runtime.frame_F.runtime.r_o = r_F
    jnt.runtime.frame_F.runtime.omega = w_F
    jnt.runtime.frame_F.runtime.v_o = v_F


def apply_transform_pose(xf: Transformation, r_B: NdArray, R_B: NdArray, v_B: NdArray, w_B: NdArray) -> None:
    r_F, R_F = xf.pose_F_from_B(r_B, R_B)
    r_rel = np.asarray(xf.param.r_rel_prnt_fPrnt, dtype=np.float64).reshape(3)
    v_F = v_B + cross(w_B, R_B @ r_rel)
    if xf.runtime.frame_F is None:
        raise RuntimeError(f"Transformation {xf.uname!r}: frame_F is None")
    xf.runtime.frame_F.runtime.r_o = r_F
    xf.runtime.frame_F.runtime.R = R_F
    xf.runtime.frame_F.runtime.omega = w_B.copy()
    xf.runtime.frame_F.runtime.v_o = v_F


def update_mechanism_kinematics(mech: Mechanism) -> None:
    WORLD_FRAME.runtime.R = np.eye(3, dtype=np.float64)
    WORLD_FRAME.runtime.r_o = np.zeros(3, dtype=np.float64)
    WORLD_FRAME.runtime.omega = np.zeros(3, dtype=np.float64)
    WORLD_FRAME.runtime.v_o = np.zeros(3, dtype=np.float64)

    visited: set[int] = {id(WORLD_FRAME)}
    stack: list[Frame] = [WORLD_FRAME]
    while len(stack) > 0:
        fr = stack.pop()
        r_B = np.asarray(fr.runtime.r_o, dtype=np.float64).reshape(3)
        R_B = np.asarray(fr.runtime.R, dtype=np.float64).reshape(3, 3)
        v_B = np.asarray(fr.runtime.v_o, dtype=np.float64).reshape(3)
        w_B = np.asarray(fr.runtime.omega, dtype=np.float64).reshape(3)
        for jnt in mech.joint_dict.values():
            if jnt.runtime.frame_B is fr and jnt.runtime.frame_F is not None:
                apply_joint_pose(jnt, r_B, R_B, v_B, w_B)
                if id(jnt.runtime.frame_F) not in visited:
                    visited.add(id(jnt.runtime.frame_F))
                    stack.append(jnt.runtime.frame_F)
        for xf in mech.transformation_dict.values():
            if xf.runtime.frame_B is fr and xf.runtime.frame_F is not None:
                apply_transform_pose(xf, r_B, R_B, v_B, w_B)
                if id(xf.runtime.frame_F) not in visited:
                    visited.add(id(xf.runtime.frame_F))
                    stack.append(xf.runtime.frame_F)
        for ts in mech.transformsensor_dict.values():
            if ts.runtime.frame_B is fr and ts.runtime.frame_F is not None:
                if id(ts.runtime.frame_F) not in visited:
                    visited.add(id(ts.runtime.frame_F))
                    stack.append(ts.runtime.frame_F)
                ts.update_from_frames()

    for ts in mech.transformsensor_dict.values():
        ts.update_from_frames()
