import numpy as np

from dynsysutils.physeng.simscape.model.plant_assembly import (
    components_needing_follower,
    spring_dampers,
    wire_contacts_and_constraints,
    wire_spring_damper_frames,
    wire_transform_sensor_frames,
)
from dynsysutils.physeng.simscape.model.plant_comp_body import ensure_body
from dynsysutils.physeng.simscape.model.plant_comp_joint import ensure_joint
from dynsysutils.physeng.simscape.model.plant_comp_sd import ensure_spring_damper
from dynsysutils.physeng.simscape.model.plant_comp_tf import ensure_transformation
from dynsysutils.physeng.simscape.model.plant_comp_tfsensor import ensure_transform_sensor
from dynsysutils.physeng.simscape.model.plant_comp_spatialcontact import (
    contact_uname,
    ensure_spatial_contact,
    spatial_contacts,
)
from dynsysutils.physeng.simscape.model.plant_comp_idealrotation import (
    ensure_ideal_rotation,
    ideal_rotations,
)
from dynsysutils.physeng.simscape.model.plant_comp_field import (
    ensure_field,
    field_owned_unames,
)
from dynsysutils.physmdl.mechanical.model import MechanicalModel
from pymatlabutils.simulink.blockdiagram import BlockDiagram
from dynsysutils.physeng.simscape.model.layout import (
    PlantLayoutGeom,
    DEFAULT_PLANT_LAYOUT,
)
from dynsysutils.physmdl.model import PhysicalModel
from dynsysutils.physmdl.mechanical.mechanism.joint.joint import Joint
from dynsysutils.physmdl.mechanical.mechanism.joint.cartesian import CartesianJoint
from dynsysutils.physmdl.mechanical.mechanism.joint.gimbal import GimbalJoint
from dynsysutils.physmdl.mechanical.mechanism.joint.prismatic import PrismaticJoint
from dynsysutils.physmdl.mechanical.mechanism.joint.revolute import RevoluteJoint
from dynsysutils.physmdl.mechanical.mechanism.joint.spherical import SphericalJoint
from dynsysutils.physmdl.mechanical.mechanism.joint.weld import WeldJoint
from dynsysutils.physmdl.mechanical.mechanism.mechanism import Mechanism
from dynsysutils.physmdl.mechanical.element.frame import Frame
from pymatlabutils.matlab.matlabengine import MatlabEngine
from beartype import beartype
from pymatlabutils.simulink.slx import Slx


@beartype
def _mechanical_mechanism(physical_plant: PhysicalModel) -> Mechanism:
    from dynsysutils.physmdl.mechanical.model import MechanicalModel

    if isinstance(physical_plant, Mechanism):
        return physical_plant
    if isinstance(physical_plant, MechanicalModel):
        mech = physical_plant.mechanism
        if mech is not None:
            return mech
    raise RuntimeError("physical_plant has no mechanical Mechanism")


@beartype
def _check_session(engine: MatlabEngine) -> None:
    if not engine.connected:
        engine.connect_session()
    engine.ensure_paths()


@beartype
def plant_geom(slx: Slx) -> PlantLayoutGeom:
    _ = slx
    result = DEFAULT_PLANT_LAYOUT
    return result


@beartype
def plant_gravity(slx: Slx) -> float:
    plant = slx.physical_plant
    if plant is None:
        return 9.80665
    if hasattr(plant, "environment"):
        return float(plant.environment.param.g)
    mdl = getattr(plant, "mdl", None)
    if mdl is not None and hasattr(mdl, "environment"):
        return float(mdl.environment.param.g)
    return 9.80665


@beartype
def ensure_per_component(slx: Slx, mech: Mechanism) -> None:
    plant_bd = slx.children[slx.plant_subsystem_name()]
    if not isinstance(plant_bd, BlockDiagram):
        raise RuntimeError(f"plant subsystem {slx.plant_subsystem_name()!r} is not a BlockDiagram")
    need_follower = components_needing_follower(slx, mech)
    owned_field = field_owned_unames(mech)
    ensure_world(plant_bd.children[mech.world.uname], slx, mech.world)
    if getattr(mech, "field", None) is not None and plant_bd.has_block("Field"):
        ensure_field(plant_bd.children["Field"], slx, mech)
    for body in list(mech.body_dict.values()):
        name = body.uname
        if name in owned_field:
            continue
        ensure_body(
            plant_bd.children[name],
            slx,
            body,
            has_follower=name in need_follower,
        )
    for xf in list(mech.transformation_dict.values()):
        name = xf.uname
        if name in owned_field:
            continue
        ensure_transformation(
            plant_bd.children[name],
            xf,
            has_follower=name in need_follower,
        )
    for jnt in list(mech.joint_dict.values()):
        name = jnt.uname
        if name in owned_field:
            continue
        ensure_joint(
            plant_bd.children[name],
            jnt,
            has_follower=name in need_follower,
        )
    for ts in list(mech.transformsensor_dict.values()):
        ensure_transform_sensor(plant_bd.children[ts.uname], ts)
    wire_transform_sensor_frames(plant_bd, slx, mech)
    for sd in spring_dampers(slx, mech):
        ensure_spring_damper(plant_bd.children[sd.uname], sd)
    wire_spring_damper_frames(plant_bd, slx, mech)
    for cntc, i_cntc in spatial_contacts(slx):
        uname = contact_uname(cntc, i_cntc)
        ensure_spatial_contact(plant_bd.children[uname], slx, cntc, i_cntc)
    wire_contacts_and_constraints(slx)
    for cnst in ideal_rotations(slx):
        ensure_ideal_rotation(plant_bd.child_bd(cnst.uname), cnst)


@beartype
def ensure_world(bd: BlockDiagram, slx: Slx, world: Frame) -> None:
    _ = world
    path = bd.path
    g = float(plant_gravity(slx))
    bd.matlab.eval(
            f"if isempty(find_system('{path}', 'SearchDepth', 1, 'MatchFilter', @Simulink.match.allVariants, 'Name', 'World Frame'))\n"
            f"  if isempty(find_system('{path}', 'SearchDepth', 1, 'MatchFilter', @Simulink.match.allVariants, 'Name', 'Solver Configuration'))\n"
            f"    add_block('nesl_utility/Solver Configuration', '{path}/Solver Configuration');\n"
            f"    set_param('{path}/Solver Configuration', 'Position', [40 40 80 80]);\n"
            f"  end\n"
            f"  if isempty(find_system('{path}', 'SearchDepth', 1, 'MatchFilter', @Simulink.match.allVariants, 'Name', 'Mechanism Configuration'))\n"
            f"    add_block('sm_lib/Utilities/Mechanism Configuration', "
            f"'{path}/Mechanism Configuration');\n"
            f"    set_param('{path}/Mechanism Configuration', 'Position', [40 120 100 160]);\n"
            f"  end\n"
            f"  add_block('sm_lib/Frames and Transforms/World Frame', '{path}/World Frame');\n"
            f"  set_param('{path}/World Frame', 'Position', [160 80 200 120]);\n"
            f"end\n"
            f"set_param('{path}/Mechanism Configuration', 'GravityVector', '[0 0 -{g}]');\n"
            f"try, add_line('{path}', 'World Frame/RConn1', 'F/RConn1', 'autorouting', 'on'); catch, end\n"
            f"try, add_line('{path}', 'Solver Configuration/RConn1', 'World Frame/RConn1', 'autorouting', 'on'); catch, end\n"
            f"try, add_line('{path}', 'Mechanism Configuration/RConn1', 'World Frame/RConn1', 'autorouting', 'on'); catch, end"
    )


def _x0_q(x0: np.ndarray, joint: Joint) -> np.ndarray:
    idx = joint.conf.q_p_state__coor
    q = x0[idx]
    return q


def _x0_qd(x0: np.ndarray, joint: Joint) -> np.ndarray:
    idx = joint.conf.q_v_state__coor
    qd = x0[idx]
    return qd


def _vec_ic(vals: np.ndarray) -> str:
    parts = "; ".join(f"{float(v)}" for v in vals.reshape(-1).tolist())
    result = f"[{parts}]"
    return result


@beartype
def ensure_initcond(
    slx: Slx,
    x0: np.ndarray,
    xdot0: np.ndarray | None = None,
    xddot0: np.ndarray | None = None,
) -> None:
    from dynsysutils.physeng.simscape.model.plant_comp_joint import check_param

    mdl = slx.physical_plant
    if not isinstance(mdl, MechanicalModel):
        raise TypeError("ensure_initcond requires MechanicalModel")
    mech = slx._mechanical_mechanism()
    constrained: set[str] = set()
    z3 = np.zeros(3, dtype=np.float64)
    for cnst in ideal_rotations(slx):
        cart = cnst.cartesian
        constrained.add(cart.uname)
        q = _x0_q(x0, cart)
        if int(q.size) < 3:
            q = z3
        qd = _x0_qd(x0, cart)
        if int(qd.size) < 3:
            qd = z3
        a0 = _x0_qd(xdot0, cart) if xdot0 is not None else z3
        if int(a0.size) < 3:
            a0 = z3
        j0 = _x0_qd(xddot0, cart) if xddot0 is not None else z3
        if int(j0.size) < 3:
            j0 = z3
        cpath = f"{slx.plant_ss}/{cnst.uname}"
        check_param(slx.matlab, f"{cpath}/pos_int", "InitialCondition", _vec_ic(q[:3]))
        check_param(slx.matlab, f"{cpath}/vel_int", "InitialCondition", _vec_ic(qd[:3]))
        check_param(slx.matlab, f"{cpath}/acc_int", "InitialCondition", _vec_ic(a0[:3]))
        check_param(slx.matlab, f"{cpath}/jrk_int", "InitialCondition", _vec_ic(j0[:3]))
    for jnt in list(mech.joint_dict.values()):
        if jnt.uname in constrained:
            continue
        jpath = f"{slx.plant_ss}/{jnt.uname}/joint"
        match jnt:
            case RevoluteJoint() | PrismaticJoint():
                q = _x0_q(x0, jnt)
                qd = _x0_qd(x0, jnt)
                if int(q.size) < 1 or int(qd.size) < 1:
                    continue
                check_param(slx.matlab, jpath, "PositionTargetValue", str(float(q[0])))
                check_param(slx.matlab, jpath, "VelocityTargetValue", str(float(qd[0])))
            case GimbalJoint():
                q = _x0_q(x0, jnt)
                qd = _x0_qd(x0, jnt)
                msk_m = jnt._nv_motion_mask()
                i_s = 0
                for i, a in enumerate(("Rx", "Ry", "Rz")):
                    if msk_m.size == 3 and bool(msk_m[i]):
                        continue
                    if i_s >= int(q.size) or i_s >= int(qd.size):
                        break
                    check_param(slx.matlab, jpath, f"{a}PositionTargetValue", str(float(q[i_s])))
                    check_param(slx.matlab, jpath, f"{a}VelocityTargetValue", str(float(qd[i_s])))
                    i_s += 1
            case SphericalJoint():
                q = _x0_q(x0, jnt)
                qd = _x0_qd(x0, jnt)
                if int(q.size) < 4 or int(qd.size) < 3:
                    raise ValueError(
                        f"ensure_initcond: spherical {jnt.uname} x0 size "
                        f"q={int(q.size)} qd={int(qd.size)}"
                    )
                check_param(
                    slx.matlab,
                    jpath,
                    "PositionTargetQuaternion",
                    f"[{float(q[0])} {float(q[1])} {float(q[2])} {float(q[3])}]",
                )
                check_param(
                    slx.matlab,
                    jpath,
                    "VelocityTargetValue",
                    f"[{float(qd[0])} {float(qd[1])} {float(qd[2])}]",
                )
            case CartesianJoint():
                q = _x0_q(x0, jnt)
                qd = _x0_qd(x0, jnt)
                if int(q.size) < 3 or int(qd.size) < 3:
                    raise ValueError(
                        f"ensure_initcond: cartesian {jnt.uname} x0 size "
                        f"q={int(q.size)} qd={int(qd.size)}"
                    )
                for i, a in enumerate(("Px", "Py", "Pz")):
                    check_param(slx.matlab, jpath, f"{a}PositionTargetValue", str(float(q[i])))
                    check_param(slx.matlab, jpath, f"{a}VelocityTargetValue", str(float(qd[i])))
            case WeldJoint():
                pass
            case _:
                raise TypeError(
                    f"ensure_initcond: unsupported joint {type(jnt).__name__} {jnt.uname}"
                )

