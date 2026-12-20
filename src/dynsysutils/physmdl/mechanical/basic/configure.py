import numpy as np

from dynsysutils.physmdl.element import PhysicalComp, SensibleComp
from dynsysutils.physmdl.iomap import ActuatorInputMapEntry
from dynsysutils.physmdl.mechanical.mechanism.joint.cartesian import CartesianJoint
from dynsysutils.physmdl.mechanical.mechanism.joint.gimbal import GimbalJoint
from dynsysutils.physmdl.mechanical.mechanism.joint.joint import Joint
from dynsysutils.physmdl.mechanical.mechanism.joint.prismatic import PrismaticJoint
from dynsysutils.physmdl.mechanical.mechanism.joint.revolute import RevoluteJoint
from dynsysutils.physmdl.mechanical.mechanism.joint.spherical import SphericalJoint
from dynsysutils.physmdl.mechanical.mechanism.mechanism import Mechanism
from dynsysutils.physmdl.mechanical.element.frame import Frame
from dynsysutils.physmdl.sensor import Sensor

NdArray = np.ndarray


def u_pack_joints(mech: Mechanism) -> list[Joint]:
    joints = mech.ordered_joints()
    cart = [j for j in joints if isinstance(j, CartesianJoint)]
    sph = [j for j in joints if isinstance(j, SphericalJoint)]
    rest = [
        j
        for j in joints
        if not isinstance(j, (CartesianJoint, SphericalJoint))
    ]
    result = cart + sph + rest
    return result


def build_input_actuator_map(mech: Mechanism) -> list[ActuatorInputMapEntry]:
    entries: list[ActuatorInputMapEntry] = []
    i_u = 0
    joints = u_pack_joints(mech)
    for jnt in joints:
        n_e = int(jnt.nu_effort)
        for _k in range(n_e):
            entries.append(
                ActuatorInputMapEntry(u_index=i_u, component=jnt.uname, channel="eff")
            )
            i_u += 1
    for jnt in joints:
        n_m = jnt.conf.nv_motcmd
        for _k in range(n_m):
            entries.append(
                ActuatorInputMapEntry(u_index=i_u, component=jnt.uname, channel="q")
            )
            entries.append(
                ActuatorInputMapEntry(u_index=i_u + 1, component=jnt.uname, channel="qd")
            )
            entries.append(
                ActuatorInputMapEntry(u_index=i_u + 2, component=jnt.uname, channel="qdd")
            )
            i_u += 3
    result = entries
    return result


def mech_components(mech: Mechanism) -> list[PhysicalComp]:
    comps: list[PhysicalComp] = list(mech.component_list)
    return comps


def validate_mechanism_frames(mech: Mechanism) -> None:
    for jnt in mech.joint_dict.values():
        if not isinstance(jnt.runtime.frame_B, Frame):
            raise TypeError(f"Joint {jnt.uname!r}: frame_B must be a Frame, got {type(jnt.runtime.frame_B)!r}")
        if not isinstance(jnt.runtime.frame_F, Frame):
            raise TypeError(f"Joint {jnt.uname!r}: frame_F must be a Frame, got {type(jnt.runtime.frame_F)!r}")
    for xf in mech.transformation_dict.values():
        if not isinstance(xf.runtime.frame_B, Frame):
            raise TypeError(
                f"Transformation {xf.uname!r}: frame_B must be a Frame, got {type(xf.runtime.frame_B)!r}"
            )
        if not isinstance(xf.runtime.frame_F, Frame):
            raise TypeError(
                f"Transformation {xf.uname!r}: frame_F must be a Frame, got {type(xf.runtime.frame_F)!r}"
            )
    for sd in mech.springdamper_dict.values():
        if not isinstance(sd.runtime.frame_B, Frame):
            raise TypeError(
                f"SpringDamper {sd.uname!r}: frame_B must be a Frame, got {type(sd.runtime.frame_B)!r}"
            )
        if not isinstance(sd.runtime.frame_F, Frame):
            raise TypeError(
                f"SpringDamper {sd.uname!r}: frame_F must be a Frame, got {type(sd.runtime.frame_F)!r}"
            )
    for ts in mech.transformsensor_dict.values():
        if not isinstance(ts.runtime.frame_B, Frame):
            raise TypeError(
                f"TransformSensor {ts.uname!r}: frame_B must be a Frame, got {type(ts.runtime.frame_B)!r}"
            )
        if not isinstance(ts.runtime.frame_F, Frame):
            raise TypeError(
                f"TransformSensor {ts.uname!r}: frame_F must be a Frame, got {type(ts.runtime.frame_F)!r}"
            )
    for body in mech.body_dict.values():
        if not isinstance(body.runtime.frame, Frame):
            raise TypeError(f"Body {body.uname!r}: frame must be a Frame, got {type(body.runtime.frame)!r}")
    mech.check_assembly()


def build_sen_dict(
    mech: Mechanism,
    cntc_list: list,
) -> dict[str, Sensor]:
    sensors: dict[str, Sensor] = {}
    items: list = []
    items.extend(mech.component_list)
    items.extend(mech.frame_dict.values())
    items.extend(cntc_list)
    seen: set[int] = set()
    for item in items:
        if id(item) in seen:
            continue
        seen.add(id(item))
        if not isinstance(item, SensibleComp):
            continue
        for sen in item.gen_recdata_list():
            sensors[sen.name] = sen
    return sensors


def default_sensor_map(mech: Mechanism) -> dict[str, dict[str, str]]:
    sensor_map: dict[str, dict[str, str]] = {}
    for jnt in mech.joint_dict.values():
        if isinstance(jnt, RevoluteJoint):
            sensor_map[jnt.uname] = {"theta": "kin.theta", "omega": "kin.omega"}
        elif isinstance(jnt, PrismaticJoint):
            sensor_map[jnt.uname] = {"pos": "kin.pos", "vel": "kin.vel"}
        elif isinstance(jnt, GimbalJoint):
            sensor_map[jnt.uname] = {"theta": "kin.theta", "omega": "kin.omega"}
        elif isinstance(jnt, CartesianJoint):
            sensor_map[jnt.uname] = {"pos": "kin.pos", "vel": "kin.vel"}
        elif isinstance(jnt, SphericalJoint):
            sensor_map[jnt.uname] = {"quat": "kin.quat", "omega": "kin.omega"}
        else:
            sensor_map[jnt.uname] = {}
    return sensor_map


def build_ss_index_maps(
    comp_dict: dict[str, PhysicalComp],
    actuator_u_slices: list[tuple[slice, str]],
) -> tuple[
    dict[str, NdArray],
    dict[str, slice],
    dict[str, NdArray],
    dict[str, NdArray],
    int,
    int,
]:
    pos_indices: dict[str, NdArray] = {}
    i_p = 0
    joints = [c for c in comp_dict.values() if isinstance(c, Joint)]
    cart = [j for j in joints if isinstance(j, CartesianJoint)]
    sph = [j for j in joints if isinstance(j, SphericalJoint)]
    rest = [j for j in joints if not isinstance(j, (CartesianJoint, SphericalJoint))]
    ss_joints: list[str] = [j.uname for j in (cart + sph + rest)]
    for uname in ss_joints:
        jnt = comp_dict[uname]
        if not isinstance(jnt, Joint):
            raise TypeError(f"MechanicalModel: ss component is not a Joint: {uname!r}")
        mot = jnt.runtime.motion
        n_p = jnt.conf.np_motcal
        pos_indices[uname] = np.arange(i_p, i_p + n_p, dtype=np.int64)
        i_p += n_p
    n_p_total = i_p

    vel_indices: dict[str, NdArray] = {}
    input_map: dict[str, slice] = {}
    i_v = n_p_total
    nu = 0
    for uname in ss_joints:
        jnt = comp_dict[uname]
        if not isinstance(jnt, Joint):
            raise TypeError(f"MechanicalModel: ss component is not a Joint: {uname!r}")
        mot = jnt.runtime.motion
        n_v = jnt.conf.nv_motcal
        vel_indices[uname] = np.arange(i_v, i_v + n_v, dtype=np.int64)
        i_v += n_v
        if jnt.nu_effort > 0:
            n_u = int(jnt.nu_effort)
            if n_u > 0:
                input_map[uname] = slice(nu, nu + n_u)
                nu += n_u

    state_map: dict[str, NdArray] = {}
    for uname in ss_joints:
        jnt = comp_dict[uname]
        if not isinstance(jnt, Joint):
            raise TypeError(f"MechanicalModel: ss component is not a Joint: {uname!r}")
        full = np.concatenate([pos_indices[uname], vel_indices[uname]])
        state_map[uname] = full
    for sl, name in actuator_u_slices:
        input_map[name] = sl
    qddot_map = {
        uname: (vel_indices[uname] - n_p_total).astype(np.int64).copy()
        for uname in ss_joints
        if uname in vel_indices
    }
    xdot_map = {uname: idxs.copy() for uname, idxs in state_map.items()}
    n = i_v
    return state_map, input_map, qddot_map, xdot_map, n, nu
