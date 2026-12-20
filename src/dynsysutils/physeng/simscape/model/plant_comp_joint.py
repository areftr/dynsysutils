"""Direct joint BD: ensure/check_* per family with check_param (no adjustedsimscape Actuated/Sensed).

Allowed helpers: frame conversions only (AxisPre/Post Rigid Transform, FtRotate).
Component shell is the joint subsystem; SM joint block is named ``joint`` inside it.
"""

import numpy as np

from pymatlabutils.simulink.block import matlab_quote
from pymatlabutils.simulink.blockdiagram import BlockDiagram
from pymatlabutils.matlab.matlabengine import MatlabEngine

from dynsysutils.datalib.signal import SignalBus
from dynsysutils.physmdl.mechanical.mechanism.joint.cartesian import CartesianJoint
from dynsysutils.physmdl.mechanical.mechanism.joint.free import FreeJoint
from dynsysutils.physmdl.mechanical.mechanism.joint.gimbal import GimbalJoint
from dynsysutils.physmdl.mechanical.mechanism.joint.joint import Joint
from dynsysutils.physmdl.mechanical.mechanism.joint.prismatic import PrismaticJoint
from dynsysutils.physmdl.mechanical.mechanism.joint.revolute import RevoluteJoint
from dynsysutils.physmdl.mechanical.mechanism.joint.spherical import SphericalJoint
from dynsysutils.physmdl.mechanical.mechanism.joint.weld import WeldJoint
from beartype import beartype

_AXIS_W = 80
_AXIS_H = 80
_AXIS_JOINT_GAP = 40
_AXIS_POST_GAP = 560
_FRAME_W = 30
_FRAME_H = 20
_FT_W = 80
_FT_H = 80
_FT_EDGE_DX = 180
_FT_EDGE_DY = 80
_PORT_SIDE_GAP = 200
_JOINT_X = 480
_MUX_X = 1400
_SEN_BUS_X = 1400
_SEN_BUS_X_WIDE = 2400
_BUS_LAYER_GAP = 100
_JOINT_H_SCALE = 1.6


def _joint_h(h: int) -> int:
    result = int(round(float(h) * _JOINT_H_SCALE))
    return result


@beartype
def _mux_axis_to_sensor(
    bd: BlockDiagram,
    mux_name: str,
    in_tags: tuple[str, str, str],
    out_tag: str,
    sig_name: str,
    x: int,
    y: int,
) -> None:
    bd.ensure_mux(mux_name, [int(x), int(y), int(x) + 20, int(y) + 80], 3)
    for i, tag in enumerate(in_tags, start=1):
        bd.ensure_from(mux_name, "Inport", i, tag=tag)
    bd.ensure_goto(mux_name, "Outport", 1, tag=out_tag, sig_name=sig_name)


@beartype
def _add_quat_normalize(bd: BlockDiagram, raw_tag: str, out_tag: str) -> None:
    script = (
        "function quat = fcn(quat_raw)\n"
        "quat = quat_raw;\n"
        "quat_raw_norm = norm(quat_raw);\n"
        "if quat_raw_norm < eps\n"
        "    quat(1) = 1;\n"
        "else\n"
        "    quat = quat_raw / quat_raw_norm;\n"
        "end\n"
        "end"
    )
    bd.ensure_matlab_function(
        "quat_norm",
        [1480, 10, 1620, 70],
        inputs=["quat_raw"],
        outputs=["quat"],
        script=script,
        input_tags=[raw_tag],
        output_tags=[out_tag],
    )


@beartype
def check_param(engine: MatlabEngine, block: str, param: str, value: str | float | int) -> None:
    parent, _, name = block.rpartition("/")
    BlockDiagram(path=parent, matlab=engine).checked_set_param(name, param, str(value))


# ---------------------------------------------------------------------------
# check_* joints
# ---------------------------------------------------------------------------


@beartype
def check_weld(engine: MatlabEngine, path: str, joint: WeldJoint) -> None:
    jpath = f"{path}/joint"
    bd = BlockDiagram(path=path, matlab=engine)
    joint_x = _JOINT_X
    joint_y = 120
    joint_w = 120
    joint_h = 200 if joint.conf.sensed else 80
    engine.eval(
        f"if isempty(find_system('{path}', 'SearchDepth', 1, "
        f"'MatchFilter', @Simulink.match.allVariants, 'Name', 'joint'))\n"
        f"  add_block('sm_lib/Joints/Weld Joint', '{jpath}');\n"
        f"end\n"
    )
    check_param(engine, jpath, "CompositeWrenchDir", "BaseOnFollower")
    check_param(engine, jpath, "CompositeWrenchFrame", "BaseFrame")
    sense_on = "on" if joint.conf.sensed and joint.conf.sense_deriv else "off"
    check_param(engine, jpath, "SenseConstraintForce", sense_on)
    check_param(engine, jpath, "SenseConstraintTorque", sense_on)
    check_param(engine, jpath, "SenseTotalForce", "off")
    check_param(engine, jpath, "SenseTotalTorque", "off")
    check_param(
        engine,
        jpath,
        "Position",
        f"[{joint_x} {joint_y} {joint_x + joint_w} {joint_y + _joint_h(joint_h)}]",
    )
    bd.ensure_line("B/RConn1", "joint/LConn1")
    bd.ensure_line("joint/RConn1", "F/RConn1")
    if joint.conf.sensed and joint.conf.sense_deriv:
        bd.ensure_ps2sim("joint", "RConn", 2, tag="sen_con_frc", name="frc")
        bd.ensure_ps2sim("joint", "RConn", 3, tag="sen_con_trq", name="trq")
        _add_sensor_layout(engine, path, joint)


@beartype
def check_prismatic(engine: MatlabEngine, path: str, joint: PrismaticJoint) -> None:
    case_id = int(joint.param.free_axis_index)
    jpath = f"{path}/joint"
    bd = BlockDiagram(path=path, matlab=engine)
    free_i = int(joint.param.free_axis_index)
    effort = bool(joint.effort_actuated_dof[free_i])
    motion = bool(joint.motion_actuated_dof[free_i]) or bool(joint.conf.constrained_dof[free_i])
    constrained = bool(joint.conf.constrained_dof[free_i])
    mot = joint.runtime.motion
    pos0 = float(mot.q.reshape(-1)[0])
    vel0 = float(mot.qd.reshape(-1)[0])
    k = 0.0 if joint.param.k is None else float(joint.param.k)
    c = 0.0 if joint.param.c is None else float(joint.param.c)
    q_eq = float(joint.param.q_eq)

    joint_x = _JOINT_X
    joint_y = 120
    joint_w = 120
    if joint.conf.sensed:
        joint_h = 320
    elif effort or motion or constrained:
        joint_h = 200
    else:
        joint_h = 80
    engine.eval(
        f"if isempty(find_system('{path}', 'SearchDepth', 1, "
        f"'MatchFilter', @Simulink.match.allVariants, 'Name', 'joint'))\n"
        f"  add_block('sm_lib/Joints/Prismatic Joint', '{jpath}');\n"
        f"end\n"
    )

    check_param(engine, jpath, "CompositeWrenchDir", "BaseOnFollower")
    check_param(engine, jpath, "CompositeWrenchFrame", "BaseFrame")
    check_param(engine, jpath, "PositionTargetSpecify", "on")
    check_param(engine, jpath, "PositionTargetPriority", "High")
    check_param(engine, jpath, "PositionTargetValue", str(pos0))
    check_param(engine, jpath, "PositionTargetValueUnits", "m")
    check_param(engine, jpath, "VelocityTargetSpecify", "on")
    check_param(engine, jpath, "VelocityTargetPriority", "High")
    check_param(engine, jpath, "VelocityTargetValue", str(vel0))
    check_param(engine, jpath, "VelocityTargetValueUnits", "m/s")
    check_param(
        engine,
        jpath,
        "InternalMechanics",
        "on" if (float(k) != 0.0 or float(c) != 0.0) else "off",
    )
    check_param(engine, jpath, "SpringStiffness", str(k))
    check_param(engine, jpath, "SpringStiffnessUnits", "N/m")
    check_param(engine, jpath, "DampingCoefficient", str(c))
    check_param(engine, jpath, "DampingCoefficientUnits", "N/(m/s)")
    check_param(engine, jpath, "EquilibriumPosition", str(q_eq))
    check_param(engine, jpath, "EquilibriumPositionUnits", "m")
    if motion or constrained:
        check_param(engine, jpath, "PositionTargetSpecify", "off")
        check_param(engine, jpath, "VelocityTargetSpecify", "off")
        check_param(engine, jpath, "MotionActuationMode", "InputMotion")
        check_param(engine, jpath, "TorqueActuationMode", "ComputedTorque")
    elif effort:
        check_param(engine, jpath, "TorqueActuationMode", "InputTorque")
        check_param(engine, jpath, "MotionActuationMode", "ComputedMotion")
    else:
        check_param(engine, jpath, "TorqueActuationMode", "ComputedTorque")
        check_param(engine, jpath, "MotionActuationMode", "ComputedMotion")
    sense_pv = "on" if joint.conf.sensed else "off"
    sense_extra = "on" if joint.conf.sensed and joint.conf.sense_deriv else "off"
    sense_acc = "on" if sense_extra == "on" or joint.conf.need_acc_port else "off"
    check_param(engine, jpath, "SensePosition", sense_pv)
    check_param(engine, jpath, "SenseVelocity", sense_pv)
    check_param(engine, jpath, "SenseAcceleration", sense_acc)
    check_param(engine, jpath, "SenseTorqueForce", sense_extra)
    check_param(engine, jpath, "SenseConstraintForce", sense_extra)
    check_param(engine, jpath, "SenseConstraintTorque", sense_extra)
    check_param(engine, jpath, "SenseTotalForce", "off")
    check_param(engine, jpath, "SenseTotalTorque", "off")

    check_param(
        engine,
        jpath,
        "Position",
        f"[{joint_x} {joint_y} {joint_x + joint_w} {joint_y + _joint_h(joint_h)}]",
    )

    add_axis_xf(
        engine=engine,
        parent=path,
        name="AxisPre",
        case_id=case_id,
        is_pre=True,
        joint_path=jpath,
    )
    add_axis_xf(
        engine=engine,
        parent=path,
        name="AxisPost",
        case_id=case_id,
        is_pre=False,
        joint_path=jpath,
    )

    if effort:
        bd.ensure_sim2ps("joint", "LConn", (2,))

    if motion:
        bd.ensure_sim2ps_with_deriv("joint", "LConn", (1, 2, 3))

    if joint.conf.sensed or joint.conf.need_acc_port:
        rconn = 2
        if joint.conf.sensed:
            bd.ensure_ps2sim("joint", "RConn", rconn, tag="sen_kin_pos", name="pos")
            rconn = rconn + 1
            bd.ensure_ps2sim("joint", "RConn", rconn, tag="sen_kin_vel", name="vel")
            rconn = rconn + 1
        if sense_acc == "on":
            bd.ensure_ps2sim("joint", "RConn", rconn, tag="sen_kin_acc", name="acc")
            rconn = rconn + 1
        if sense_extra == "on":
            bd.ensure_ps2sim("joint", "RConn", rconn, tag="sen_eff_frc", name="frc")
            rconn = rconn + 1
            bd.ensure_ps2sim("joint", "RConn", rconn, tag="con_frc", name="con_frc")
            rconn = rconn + 1
            bd.ensure_ps2sim("joint", "RConn", rconn, tag="con_trq", name="con_trq")
            ft_cx = joint_x + joint_w + _FT_EDGE_DX
            ft_cy = joint_y + _joint_h(joint_h) + _FT_EDGE_DY
            _add_constraint_conversion(
                engine, path, case_id=case_id, cx=ft_cx, cy=ft_cy
            )
        if len(joint.gen_recdata_list()) > 0:
            _add_sensor_layout(engine, path, joint)


@beartype
def _add_constraint_conversion(
    engine: MatlabEngine,
    path: str,
    case_id: int,
    cx: int,
    cy: int,
) -> None:
    """FtRotate centered at ``(cx, cy)``; From left / Goto right of its ports."""
    bd = BlockDiagram(path=path, matlab=engine)
    ft_x = int(cx) - _FT_W // 2
    ft_y = int(cy) - _FT_H // 2
    add_ft_rotate(engine, path, case_id, x=ft_x, y=ft_y)
    ft = matlab_quote(f"{path}/FtRotate")

    for k, tag in ((1, "con_frc"), (2, "con_trq")):
        bd.ensure_from("FtRotate", "Inport", k, tag=tag)

    for k, (tag, sig) in enumerate(
        (("sen_con_frc", "frc"), ("sen_con_trq", "trq")),
        start=1,
    ):
        engine.eval(
            f"ph = get_param('{ft}', 'PortHandles');\n"
            f"try, set_param(ph.Outport({k}), 'Name', '{sig}'); catch, end\n"
        )
        bd.ensure_goto("FtRotate", "Outport", k, tag=tag, sig_name=sig)


@beartype
def _add_sensor_layout(
    engine: MatlabEngine,
    path: str,
    joint: Joint,
    sen_bus_x: int | None = None,
) -> None:
    """Recursive sen buses; last layer left of ``sen`` From, then layers left."""
    sensors = joint.gen_recdata_list()
    if len(sensors) == 0:
        return
    sen = sensors[0]
    bd = BlockDiagram(path=path, matlab=engine)
    row_gap = 24
    geom = bd.layout
    port_gap = int(geom.goto_from_port_gap)
    bus_w = int(geom.bus_w)
    tag_w = int(geom.goto_from_width("sen_kin_quat_raw"))
    layer_dx = bus_w + 2 * port_gap + 2 * tag_w + _BUS_LAYER_GAP

    def bus_h(n_in: int) -> int:
        result = bd.layout.bus_height(n_in)
        return result

    if not bd.has_block("sen"):
        return
    sen_members: list[str] = []

    def members_with_source(bus: SignalBus, parent_tag: str) -> list[str]:
        names: list[str] = []
        nested = {child.name: child for child in bus.buses}
        for name in bus.members:
            if name == "cmd":
                continue
            child_tag = f"{parent_tag}_{name}"
            if name in nested:
                kids = members_with_source(nested[name], child_tag)
                if len(kids) > 0:
                    names.append(name)
            elif bd.has_block(f"Goto_{child_tag}"):
                names.append(name)
        if (
            joint.conf.need_acc_port
            and bus.name == "kin"
            and "alpha" not in names
            and bd.has_block(f"Goto_{parent_tag}_alpha")
        ):
            names.append("alpha")
        return names

    sen_members = members_with_source(sen, "sen")
    if sen_bus_x is None:
        sen_l, _sen_t = bd._block_top_left("sen")
        sen_from_ext = port_gap + int(geom.goto_from_width("sen"))
        sen_from_left = sen_l - sen_from_ext
        sen_bus_x = sen_from_left - _BUS_LAYER_GAP - sen_from_ext - bus_w
    bd.ensure_bus_creator(
        "sen_bus",
        sen_members,
        destination=None,
        x=sen_bus_x,
        y=80,
        tag="sen",
        out_sig_name="sen",
    )
    x0, y0 = bd._block_top_left("sen_bus")

    def add_sen_layer(
        bus: SignalBus,
        parent_tag: str,
        layer: int,
        y_top: int,
    ) -> None:
        x = x0 - layer * layer_dx
        y = y_top
        for child in bus.buses:
            if child.name == "cmd":
                continue
            child_tag = f"{parent_tag}_{child.name}"
            child_members = members_with_source(child, child_tag)
            if len(child_members) == 0:
                continue
            add_sen_layer(child, child_tag, layer + 1, y)
            bd.ensure_bus_creator(
                child.name,
                child_members,
                destination=None,
                x=x,
                y=y,
                tag=child_tag,
                out_sig_name=child.name,
            )
            y = y + bus_h(len(child_members)) + row_gap

    add_sen_layer(sen, "sen", layer=1, y_top=y0)


@beartype
def check_revolute(engine: MatlabEngine, path: str, joint: RevoluteJoint) -> None:
    case_id = int(joint.param.free_axis_index) + 1
    jpath = f"{path}/joint"
    bd = BlockDiagram(path=path, matlab=engine)
    free_i = int(joint.param.free_axis_index)
    effort = bool(joint.effort_actuated_dof[free_i])
    motion = bool(joint.motion_actuated_dof[free_i]) or bool(joint.conf.constrained_dof[free_i])
    constrained = bool(joint.conf.constrained_dof[free_i])
    mot = joint.runtime.motion
    pos0 = float(mot.q.reshape(-1)[0])
    vel0 = float(mot.qd.reshape(-1)[0])
    k = 0.0 if joint.param.k is None else float(joint.param.k)
    c = 0.0 if joint.param.c is None else float(joint.param.c)
    q_eq = float(joint.param.q_eq)

    joint_x = _JOINT_X
    joint_y = 120
    joint_w = 120
    if joint.conf.sensed:
        joint_h = 320
    elif effort or motion or constrained:
        joint_h = 200
    else:
        joint_h = 80
    engine.eval(
        f"if isempty(find_system('{path}', 'SearchDepth', 1, "
        f"'MatchFilter', @Simulink.match.allVariants, 'Name', 'joint'))\n"
        f"  add_block('sm_lib/Joints/Revolute Joint', '{jpath}');\n"
        f"end\n"
    )

    check_param(engine, jpath, "CompositeWrenchDir", "BaseOnFollower")
    check_param(engine, jpath, "CompositeWrenchFrame", "BaseFrame")
    check_param(engine, jpath, "PositionTargetSpecify", "on")
    check_param(engine, jpath, "PositionTargetPriority", "High")
    check_param(engine, jpath, "PositionTargetValue", str(pos0))
    check_param(engine, jpath, "PositionTargetValueUnits", "rad")
    check_param(engine, jpath, "VelocityTargetSpecify", "on")
    check_param(engine, jpath, "VelocityTargetPriority", "High")
    check_param(engine, jpath, "VelocityTargetValue", str(vel0))
    check_param(engine, jpath, "VelocityTargetValueUnits", "rad/s")
    check_param(
        engine,
        jpath,
        "InternalMechanics",
        "on" if (float(k) != 0.0 or float(c) != 0.0) else "off",
    )
    check_param(engine, jpath, "SpringStiffness", str(k))
    check_param(engine, jpath, "SpringStiffnessUnits", "N*m/rad")
    check_param(engine, jpath, "DampingCoefficient", str(c))
    check_param(engine, jpath, "DampingCoefficientUnits", "N*m/(rad/s)")
    check_param(engine, jpath, "EquilibriumPosition", str(q_eq))
    check_param(engine, jpath, "EquilibriumPositionUnits", "rad")
    if motion or constrained:
        check_param(engine, jpath, "PositionTargetSpecify", "off")
        check_param(engine, jpath, "VelocityTargetSpecify", "off")
        check_param(engine, jpath, "MotionActuationMode", "InputMotion")
        check_param(engine, jpath, "TorqueActuationMode", "ComputedTorque")
    elif effort:
        check_param(engine, jpath, "TorqueActuationMode", "InputTorque")
        check_param(engine, jpath, "MotionActuationMode", "ComputedMotion")
    else:
        check_param(engine, jpath, "TorqueActuationMode", "NoTorque")
        check_param(engine, jpath, "MotionActuationMode", "ComputedMotion")
    sense_pv = "on" if joint.conf.sensed else "off"
    sense_extra = "on" if joint.conf.sensed and joint.conf.sense_deriv else "off"
    sense_acc = "on" if sense_extra == "on" or joint.conf.need_acc_port else "off"
    check_param(engine, jpath, "SensePosition", sense_pv)
    check_param(engine, jpath, "SenseVelocity", sense_pv)
    check_param(engine, jpath, "SenseAcceleration", sense_acc)
    check_param(engine, jpath, "SenseTorqueForce", sense_extra)
    check_param(engine, jpath, "SenseConstraintForce", sense_extra)
    check_param(engine, jpath, "SenseConstraintTorque", sense_extra)
    check_param(engine, jpath, "SenseTotalForce", "off")
    check_param(engine, jpath, "SenseTotalTorque", "off")

    check_param(
        engine,
        jpath,
        "Position",
        f"[{joint_x} {joint_y} {joint_x + joint_w} {joint_y + _joint_h(joint_h)}]",
    )

    add_axis_xf(
        engine=engine,
        parent=path,
        name="AxisPre",
        case_id=case_id,
        is_pre=True,
        joint_path=jpath,
    )
    add_axis_xf(
        engine=engine,
        parent=path,
        name="AxisPost",
        case_id=case_id,
        is_pre=False,
        joint_path=jpath,
    )

    if effort:
        bd.ensure_sim2ps("joint", "LConn", (2,))
        q_ps = matlab_quote(bd.block_path("u_ps_2"))
        engine.eval(
            f"try, set_param('{q_ps}', 'Unit', 'N*m'); catch, end;\n"
        )

    if motion:
        bd.ensure_sim2ps_with_deriv("joint", "LConn", (1, 2, 3))
        q_ps = matlab_quote(bd.block_path("u_motion_ps_1"))
        engine.eval(
            f"try, set_param('{q_ps}', 'Unit', 'rad'); catch, end;\n"
        )

    if joint.conf.sensed or joint.conf.need_acc_port:
        rconn = 2
        if joint.conf.sensed:
            bd.ensure_ps2sim("joint", "RConn", rconn, tag="sen_kin_theta", name="theta")
            rconn = rconn + 1
            bd.ensure_ps2sim("joint", "RConn", rconn, tag="sen_kin_omega", name="omega")
            rconn = rconn + 1
        if sense_acc == "on":
            bd.ensure_ps2sim("joint", "RConn", rconn, tag="sen_kin_alpha", name="alpha")
            rconn = rconn + 1
        if sense_extra == "on":
            bd.ensure_ps2sim("joint", "RConn", rconn, tag="sen_eff_trq", name="trq")
            rconn = rconn + 1
            bd.ensure_ps2sim("joint", "RConn", rconn, tag="con_frc", name="con_frc")
            rconn = rconn + 1
            bd.ensure_ps2sim("joint", "RConn", rconn, tag="con_trq", name="con_trq")
            ft_cx = joint_x + joint_w + _FT_EDGE_DX
            ft_cy = joint_y + _joint_h(joint_h) + _FT_EDGE_DY
            _add_constraint_conversion(
                engine, path, case_id=case_id, cx=ft_cx, cy=ft_cy
            )
        if len(joint.gen_recdata_list()) > 0:
            _add_sensor_layout(engine, path, joint)


@beartype
def check_free(engine: MatlabEngine, path: str, joint: FreeJoint) -> None:
    jpath = f"{path}/joint"
    bd = BlockDiagram(path=path, matlab=engine)
    effort = np.asarray(joint.effort_actuated_dof, dtype=bool).reshape(6)
    motion = np.asarray(joint.motion_actuated_dof, dtype=bool).reshape(6)
    constrained = np.asarray(joint.conf.constrained_dof, dtype=bool).reshape(6)
    any_act = bool(np.any(effort | motion | constrained))

    joint_x = _JOINT_X
    joint_y = 120
    joint_w = 120
    if joint.conf.sensed:
        joint_h = 320
    elif any_act:
        joint_h = 200
    else:
        joint_h = 80

    engine.eval(
        f"if isempty(find_system('{path}', 'SearchDepth', 1, "
        f"'MatchFilter', @Simulink.match.allVariants, 'Name', 'joint'))\n"
        f"  add_block('sm_lib/Joints/6-DOF Joint', '{jpath}');\n"
        f"end\n"
    )

    ic_mot = joint.runtime.motion
    pos = [float(v) for v in ic_mot.q[0:3]]
    quat = [float(v) for v in ic_mot.q[3:7]]
    vel = [float(v) for v in ic_mot.qd[0:3]]
    omega = [float(v) for v in ic_mot.qd[3:6]]
    for i, a in enumerate(("Px", "Py", "Pz")):
        motion_prim = bool(motion[i]) or bool(constrained[i])
        check_param(
            engine,
            jpath,
            f"{a}PositionTargetSpecify",
            "off" if motion_prim else "on",
        )
        check_param(engine, jpath, f"{a}PositionTargetPriority", "High")
        check_param(engine, jpath, f"{a}PositionTargetValue", str(pos[i]))
        check_param(
            engine,
            jpath,
            f"{a}VelocityTargetSpecify",
            "off" if motion_prim else "on",
        )
        check_param(engine, jpath, f"{a}VelocityTargetPriority", "High")
        check_param(engine, jpath, f"{a}VelocityTargetValue", str(vel[i]))
        if motion_prim:
            check_param(engine, jpath, f"{a}MotionActuationMode", "InputMotion")
            check_param(engine, jpath, f"{a}TorqueActuationMode", "ComputedTorque")
        elif bool(effort[i]):
            check_param(engine, jpath, f"{a}TorqueActuationMode", "InputTorque")
            check_param(engine, jpath, f"{a}MotionActuationMode", "ComputedMotion")
        else:
            check_param(engine, jpath, f"{a}TorqueActuationMode", "NoTorque")
            check_param(engine, jpath, f"{a}MotionActuationMode", "ComputedMotion")
    sph_motion = bool(np.any(motion[3:6]) or np.any(constrained[3:6]))
    check_param(
        engine,
        jpath,
        "SphPositionTargetSpecify",
        "off" if sph_motion else "on",
    )
    check_param(engine, jpath, "SphPositionTargetPriority", "High")
    check_param(engine, jpath, "SphPositionTargetRotationMethod", "Quaternion")
    check_param(
        engine,
        jpath,
        "SphPositionTargetQuaternion",
        f"[{quat[0]} {quat[1]} {quat[2]} {quat[3]}]",
    )
    check_param(
        engine,
        jpath,
        "SphVelocityTargetSpecify",
        "off" if sph_motion else "on",
    )
    check_param(engine, jpath, "SphVelocityTargetPriority", "High")
    check_param(engine, jpath, "SphVelocityTargetValueUnits", "rad/s")
    check_param(engine, jpath, "SphVelocityTargetInFollowerFrame", "off")
    check_param(
        engine,
        jpath,
        "SphVelocityTargetValue",
        f"[{omega[0]} {omega[1]} {omega[2]}]",
    )
    if bool(np.any(effort[3:6])):
        check_param(engine, jpath, "SphTorqueActuationMode", "InputTorque")
        check_param(engine, jpath, "SphActuateTorque", "on")
    elif sph_motion:
        check_param(engine, jpath, "SphTorqueActuationMode", "ComputedTorque")
    else:
        check_param(engine, jpath, "SphTorqueActuationMode", "NoTorque")

    sense_pv = "on" if joint.conf.sensed else "off"
    sense_extra = "on" if joint.conf.sensed and joint.conf.sense_deriv else "off"
    sense_acc = "on" if sense_extra == "on" or joint.conf.need_acc_port else "off"
    for a in ("Px", "Py", "Pz"):
        check_param(engine, jpath, f"{a}SensePosition", sense_pv)
        check_param(engine, jpath, f"{a}SenseVelocity", sense_pv)
        check_param(engine, jpath, f"{a}SenseAcceleration", sense_acc)
        check_param(engine, jpath, f"{a}SenseTorqueForce", sense_extra)
    check_param(engine, jpath, "SphSensePosition", sense_pv)
    check_param(engine, jpath, "SphSenseVelocity", sense_pv)
    check_param(engine, jpath, "SphSenseAcceleration", sense_acc)
    check_param(engine, jpath, "SenseConstraintForce", sense_extra)
    check_param(engine, jpath, "SenseConstraintTorque", sense_extra)
    check_param(engine, jpath, "SenseTotalForce", "off")
    check_param(engine, jpath, "SenseTotalTorque", "off")

    check_param(
        engine,
        jpath,
        "Position",
        f"[{joint_x} {joint_y} {joint_x + joint_w} {joint_y + _joint_h(joint_h)}]",
    )
    BlockDiagram(path=path, matlab=engine).ensure_line("B/RConn1", "joint/LConn1")
    engine.eval(
        f"if ~isempty(find_system('{path}', 'SearchDepth', 1, "
        f"'MatchFilter', @Simulink.match.allVariants, 'Name', 'F'))\n"
        f"  try, add_line('{path}', 'joint/RConn1', 'F/RConn1', "
        f"'autorouting', 'on'); catch, end\n"
        f"end\n"
    )

    lconn = 2
    for i in range(3):
        if bool(effort[i]):
            bd.ensure_sim2ps("joint", "LConn", (lconn,))
            lconn += 1
    if bool(np.any(effort[3:6])):
        bd.ensure_sim2ps("joint", "LConn", (lconn,))
        lconn += 1

    mi = 0
    for i in range(3):
        if bool(motion[i]):
            base = 3 * mi
            bd.ensure_sim2ps_with_deriv(
                "joint", "LConn", (lconn, base + 1, base + 2, base + 3)
            )
            lconn += 1
            mi += 1
    # 6-DOF Joint has no spherical motion input ports on this MATLAB.

    if joint.conf.sensed or joint.conf.need_acc_port:
        rconn = 2
        for axis in ("x", "y", "z"):
            if joint.conf.sensed:
                bd.ensure_ps2sim("joint", "RConn", rconn, tag=f"{axis}_pos", name="pos")
                rconn = rconn + 1
                bd.ensure_ps2sim("joint", "RConn", rconn, tag=f"{axis}_vel", name="vel")
                rconn = rconn + 1
            if sense_acc == "on":
                bd.ensure_ps2sim("joint", "RConn", rconn, tag=f"{axis}_acc", name="acc")
                rconn = rconn + 1
            if sense_extra == "on":
                bd.ensure_ps2sim("joint", "RConn", rconn, tag=f"{axis}_frc", name="frc")
                rconn = rconn + 1
        if joint.conf.sensed:
            bd.ensure_ps2sim("joint", "RConn", rconn, tag="rot_quat_raw", name="quat_raw")
            rconn = rconn + 1
            bd.ensure_ps2sim("joint", "RConn", rconn, tag="sen_kin_rot_omega", name="omega")
            rconn = rconn + 1
        if sense_acc == "on":
            bd.ensure_ps2sim("joint", "RConn", rconn, tag="sen_kin_rot_alpha", name="alpha")
            rconn = rconn + 1
        if joint.conf.sensed:
            _add_quat_normalize(bd, "rot_quat_raw", "sen_kin_rot_quat")
        if sense_extra == "on":
            bd.ensure_ps2sim("joint", "RConn", rconn, tag="sen_con_frc", name="frc")
            rconn = rconn + 1
            bd.ensure_ps2sim("joint", "RConn", rconn, tag="sen_con_trq", name="trq")
        if joint.conf.sensed:
            _mux_axis_to_sensor(
                bd,
                "mux_kin_lin_pos",
                ("x_pos", "y_pos", "z_pos"),
                "sen_kin_lin_pos",
                "pos",
                x=_MUX_X,
                y=80,
            )
            _mux_axis_to_sensor(
                bd,
                "mux_kin_lin_vel",
                ("x_vel", "y_vel", "z_vel"),
                "sen_kin_lin_vel",
                "vel",
                x=_MUX_X,
                y=180,
            )
        if sense_acc == "on" and joint.conf.sensed:
            _mux_axis_to_sensor(
                bd,
                "mux_kin_lin_acc",
                ("x_acc", "y_acc", "z_acc"),
                "sen_kin_lin_acc",
                "acc",
                x=_MUX_X,
                y=280,
            )
        if sense_extra == "on":
            _mux_axis_to_sensor(
                bd,
                "mux_eff_frc",
                ("x_frc", "y_frc", "z_frc"),
                "sen_eff_frc",
                "frc",
                x=_MUX_X,
                y=380,
            )
        if len(joint.gen_recdata_list()) > 0:
            _add_sensor_layout(engine, path, joint)


@beartype
def check_spherical(engine: MatlabEngine, path: str, joint: SphericalJoint) -> None:
    jpath = f"{path}/joint"
    bd = BlockDiagram(path=path, matlab=engine)
    effort_dof = np.asarray(joint.effort_actuated_dof, dtype=bool).reshape(6)[3:6]
    motion_dof = np.asarray(joint.motion_actuated_dof, dtype=bool).reshape(6)[3:6]
    constrained_dof = np.asarray(joint.conf.constrained_dof, dtype=bool).reshape(6)[3:6]
    effort = bool(np.any(effort_dof))
    motion = bool(np.any(motion_dof))
    constrained = bool(np.any(constrained_dof))

    joint_x = _JOINT_X
    joint_y = 120
    joint_w = 120
    if joint.conf.sensed:
        joint_h = 320
    elif effort or motion or constrained:
        joint_h = 200
    else:
        joint_h = 80

    engine.eval(
        f"if isempty(find_system('{path}', 'SearchDepth', 1, "
        f"'MatchFilter', @Simulink.match.allVariants, 'Name', 'joint'))\n"
        f"  add_block('sm_lib/Joints/Spherical Joint', '{jpath}');\n"
        f"end\n"
    )

    ic_mot = joint.runtime.motion
    quat = [float(v) for v in ic_mot.q.reshape(4)]
    omega = [float(v) for v in ic_mot.qd.reshape(3)]
    check_param(engine, jpath, "PositionTargetSpecify", "on")
    check_param(engine, jpath, "PositionTargetPriority", "High")
    check_param(engine, jpath, "PositionTargetRotationMethod", "Quaternion")
    check_param(
        engine,
        jpath,
        "PositionTargetQuaternion",
        f"[{quat[0]} {quat[1]} {quat[2]} {quat[3]}]",
    )
    check_param(engine, jpath, "VelocityTargetSpecify", "on")
    check_param(engine, jpath, "VelocityTargetPriority", "High")
    check_param(engine, jpath, "VelocityTargetValueUnits", "rad/s")
    check_param(engine, jpath, "VelocityTargetInFollowerFrame", "off")
    check_param(engine, jpath, "CompositeWrenchDir", "BaseOnFollower")
    check_param(engine, jpath, "CompositeWrenchFrame", "BaseFrame")
    check_param(
        engine,
        jpath,
        "VelocityTargetValue",
        f"[{omega[0]} {omega[1]} {omega[2]}]",
    )
    if effort:
        check_param(engine, jpath, "TorqueActuationMode", "InputTorque")
        check_param(engine, jpath, "ActuateTorque", "on")
    else:
        check_param(engine, jpath, "TorqueActuationMode", "NoTorque")
        check_param(engine, jpath, "ActuateTorque", "off")

    sense_pv = "on" if joint.conf.sensed else "off"
    sense_extra = "on" if joint.conf.sensed and joint.conf.sense_deriv else "off"
    sense_acc = "on" if sense_extra == "on" or joint.conf.need_acc_port else "off"
    check_param(engine, jpath, "SensePosition", sense_pv)
    check_param(engine, jpath, "SenseVelocity", sense_pv)
    check_param(engine, jpath, "SenseAcceleration", sense_acc)
    check_param(engine, jpath, "SenseConstraintForce", sense_extra)
    check_param(engine, jpath, "SenseConstraintTorque", sense_extra)
    check_param(engine, jpath, "SenseTotalForce", "off")
    check_param(engine, jpath, "SenseTotalTorque", "off")

    check_param(
        engine,
        jpath,
        "Position",
        f"[{joint_x} {joint_y} {joint_x + joint_w} {joint_y + _joint_h(joint_h)}]",
    )
    BlockDiagram(path=path, matlab=engine).ensure_line("B/RConn1", "joint/LConn1")
    engine.eval(
        f"if ~isempty(find_system('{path}', 'SearchDepth', 1, "
        f"'MatchFilter', @Simulink.match.allVariants, 'Name', 'F'))\n"
        f"  try, add_line('{path}', 'joint/RConn1', 'F/RConn1', "
        f"'autorouting', 'on'); catch, end\n"
        f"end\n"
    )

    if effort:
        bd.ensure_sim2ps("joint", "LConn", (2,), source_inport="u_jnt")
    if motion:
        raise NotImplementedError(
            "Spherical Joint motion actuation is not supported on this MATLAB"
        )

    if joint.conf.sensed or joint.conf.need_acc_port:
        rconn = 2
        if joint.conf.sensed:
            bd.ensure_ps2sim("joint", "RConn", rconn, tag="sen_kin_quat_raw", name="quat_raw")
            rconn = rconn + 1
            bd.ensure_ps2sim("joint", "RConn", rconn, tag="sen_kin_omega", name="omega")
            rconn = rconn + 1
        if sense_acc == "on":
            bd.ensure_ps2sim("joint", "RConn", rconn, tag="sen_kin_alpha", name="alpha")
            rconn = rconn + 1
        if sense_extra == "on":
            bd.ensure_ps2sim("joint", "RConn", rconn, tag="sen_con_frc", name="frc")
            rconn = rconn + 1
            bd.ensure_ps2sim("joint", "RConn", rconn, tag="sen_con_trq", name="trq")
        if joint.conf.sensed:
            _add_quat_normalize(bd, "sen_kin_quat_raw", "sen_kin_quat")
        if len(joint.gen_recdata_list()) > 0:
            _add_sensor_layout(engine, path, joint)


@beartype
def check_cartesian(engine: MatlabEngine, path: str, joint: CartesianJoint) -> None:
    jpath = f"{path}/joint"
    bd = BlockDiagram(path=path, matlab=engine)
    effort = np.asarray(joint.effort_actuated_dof, dtype=bool).reshape(6)
    motion = np.asarray(joint.motion_actuated_dof, dtype=bool).reshape(6)
    constrained = np.asarray(joint.conf.constrained_dof, dtype=bool).reshape(6)
    any_act = bool(np.any(effort[:3] | motion[:3] | constrained[:3]))
    command_u = bool(np.any(effort[:3]) or np.any(motion[:3] & ~constrained[:3]))

    joint_x = _JOINT_X
    joint_y = 120
    joint_w = 120
    if joint.conf.sensed:
        joint_h = 576
    elif any_act:
        joint_h = 360
    else:
        joint_h = 144

    engine.eval(
        f"if isempty(find_system('{path}', 'SearchDepth', 1, "
        f"'MatchFilter', @Simulink.match.allVariants, 'Name', 'joint'))\n"
        f"  add_block('sm_lib/Joints/Cartesian Joint', '{jpath}');\n"
        f"end\n"
    )

    ic_mot = joint.runtime.motion
    pos = [float(v) for v in ic_mot.q.reshape(3)]
    vel = [float(v) for v in ic_mot.qd.reshape(3)]
    for i, a in enumerate(("Px", "Py", "Pz")):
        motion_prim = bool(motion[i]) or bool(constrained[i])
        check_param(
            engine,
            jpath,
            f"{a}PositionTargetSpecify",
            "off" if motion_prim else "on",
        )
        check_param(engine, jpath, f"{a}PositionTargetValue", str(pos[i]))
        check_param(engine, jpath, f"{a}PositionTargetValueUnits", "m")
        check_param(
            engine,
            jpath,
            f"{a}VelocityTargetSpecify",
            "off" if motion_prim else "on",
        )
        check_param(engine, jpath, f"{a}VelocityTargetValue", str(vel[i]))
        check_param(engine, jpath, f"{a}VelocityTargetValueUnits", "m/s")
        if motion_prim:
            check_param(engine, jpath, f"{a}MotionActuationMode", "InputMotion")
            check_param(engine, jpath, f"{a}TorqueActuationMode", "ComputedTorque")
        elif bool(effort[i]):
            check_param(engine, jpath, f"{a}TorqueActuationMode", "InputTorque")
            check_param(engine, jpath, f"{a}MotionActuationMode", "ComputedMotion")
        else:
            check_param(engine, jpath, f"{a}TorqueActuationMode", "None")
            check_param(engine, jpath, f"{a}MotionActuationMode", "ComputedMotion")

    check_param(engine, jpath, "CompositeWrenchDir", "BaseOnFollower")
    check_param(engine, jpath, "CompositeWrenchFrame", "BaseFrame")
    constrained = np.asarray(joint.conf.constrained_dof, dtype=bool).reshape(6)
    prim_is_effort = bool(np.any(constrained[:3]))
    if prim_is_effort and joint.conf.sense_deriv:
        sensors = joint.gen_recdata_list()
        if len(sensors) == 0 or not sensors[0].has_sig("eff.frc"):
            raise ValueError(f"{joint.uname} is constrained and has no effort sensor")
    sense_pv = "on" if joint.conf.sensed else "off"
    sense_extra = "on" if joint.conf.sensed and joint.conf.sense_deriv else "off"
    sense_acc = "on" if sense_extra == "on" or joint.conf.need_acc_port else "off"
    for i_ax, a in enumerate(("Px", "Py", "Pz")):
        check_param(engine, jpath, f"{a}SensePosition", sense_pv)
        check_param(engine, jpath, f"{a}SenseVelocity", sense_pv)
        check_param(engine, jpath, f"{a}SenseAcceleration", sense_acc)
        frc_sense = "on" if sense_extra == "on" and (prim_is_effort or bool(effort[i_ax])) else "off"
        check_param(engine, jpath, f"{a}SenseTorqueForce", frc_sense)
    check_param(engine, jpath, "SenseConstraintForce", sense_extra)
    check_param(engine, jpath, "SenseConstraintTorque", sense_extra)
    check_param(engine, jpath, "SenseTotalForce", "off")
    check_param(engine, jpath, "SenseTotalTorque", "off")

    check_param(
        engine,
        jpath,
        "Position",
        f"[{joint_x} {joint_y} {joint_x + joint_w} {joint_y + _joint_h(joint_h)}]",
    )
    BlockDiagram(path=path, matlab=engine).ensure_line("B/RConn1", "joint/LConn1")
    engine.eval(
        f"if ~isempty(find_system('{path}', 'SearchDepth', 1, "
        f"'MatchFilter', @Simulink.match.allVariants, 'Name', 'F'))\n"
        f"  try, add_line('{path}', 'joint/RConn1', 'F/RConn1', "
        f"'autorouting', 'on'); catch, end\n"
        f"end\n"
    )

    lconn = 2
    for i in range(3):
        if bool(effort[i]):
            bd.ensure_sim2ps("joint", "LConn", (lconn,))
            lconn += 1

    mi = 0
    motion_src = "conmot" if (not command_u) and bd.has_block("conmot") else "u_jnt"
    for i in range(3):
        if bool(motion[i]) or bool(constrained[i]):
            base = 3 * mi
            bd.ensure_sim2ps_with_deriv(
                "joint",
                "LConn",
                (lconn, base + 1, base + 2, base + 3),
                source_inport=motion_src,
            )
            lconn += 1
            mi += 1
    if bd.has_block("conmot") and mi > 0:
        bd.checked_set_param("conmot", "PortDimensions", str(3 * mi))

    if joint.conf.sensed or joint.conf.need_acc_port:
        rconn = 2
        for ia, axis in enumerate(("x", "y", "z")):
            if joint.conf.sensed:
                bd.ensure_ps2sim("joint", "RConn", rconn, tag=f"{axis}_pos", name="pos")
                rconn = rconn + 1
                bd.ensure_ps2sim("joint", "RConn", rconn, tag=f"{axis}_vel", name="vel")
                rconn = rconn + 1
            if sense_acc == "on":
                bd.ensure_ps2sim("joint", "RConn", rconn, tag=f"{axis}_acc", name="acc")
                rconn = rconn + 1
            if sense_extra == "on" and (prim_is_effort or bool(effort[ia])):
                bd.ensure_ps2sim("joint", "RConn", rconn, tag=f"{axis}_frc", name="frc")
                rconn = rconn + 1
        if sense_extra == "on":
            bd.ensure_ps2sim("joint", "RConn", rconn, tag="sen_con_frc", name="frc")
            rconn = rconn + 1
            bd.ensure_ps2sim("joint", "RConn", rconn, tag="sen_con_trq", name="trq")
        if joint.conf.sensed:
            _mux_axis_to_sensor(
                bd,
                "mux_kin_pos",
                ("x_pos", "y_pos", "z_pos"),
                "sen_kin_pos",
                "pos",
                x=_MUX_X,
                y=80,
            )
            _mux_axis_to_sensor(
                bd,
                "mux_kin_vel",
                ("x_vel", "y_vel", "z_vel"),
                "sen_kin_vel",
                "vel",
                x=_MUX_X,
                y=180,
            )
        if sense_acc == "on" and joint.conf.sensed:
            _mux_axis_to_sensor(
                bd,
                "mux_kin_acc",
                ("x_acc", "y_acc", "z_acc"),
                "sen_kin_acc",
                "acc",
                x=_MUX_X,
                y=280,
            )
        if sense_extra == "on" and (prim_is_effort or bool(np.any(effort[:3]))):
            _mux_axis_to_sensor(
                bd,
                "mux_eff_frc",
                ("x_frc", "y_frc", "z_frc"),
                "sen_eff_frc",
                "frc",
                x=_MUX_X,
                y=380,
            )
        if len(joint.gen_recdata_list()) > 0:
            _add_sensor_layout(engine, path, joint)


@beartype
def check_gimbal(engine: MatlabEngine, path: str, joint: GimbalJoint) -> None:
    jpath = f"{path}/joint"
    bd = BlockDiagram(path=path, matlab=engine)
    effort = np.asarray(joint.effort_actuated_dof, dtype=bool).reshape(6)
    motion = np.asarray(joint.motion_actuated_dof, dtype=bool).reshape(6)
    constrained = np.asarray(joint.conf.constrained_dof, dtype=bool).reshape(6)
    any_act = bool(np.any(effort[3:6] | motion[3:6] | constrained[3:6]))

    joint_x = _JOINT_X
    joint_y = 120
    joint_w = 120
    if joint.conf.sensed:
        joint_h = 320
    elif any_act:
        joint_h = 200
    else:
        joint_h = 80

    engine.eval(
        f"if isempty(find_system('{path}', 'SearchDepth', 1, "
        f"'MatchFilter', @Simulink.match.allVariants, 'Name', 'joint'))\n"
        f"  add_block('sm_lib/Joints/Gimbal Joint', '{jpath}');\n"
        f"end\n"
    )

    ic_mot = joint.runtime.motion
    th = [float(v) for v in ic_mot.q.reshape(3)]
    om = [float(v) for v in ic_mot.qd.reshape(3)]
    for i, a in enumerate(("Rx", "Ry", "Rz")):
        motion_prim = bool(motion[3 + i]) or bool(constrained[3 + i])
        check_param(
            engine,
            jpath,
            f"{a}PositionTargetSpecify",
            "off" if motion_prim else "on",
        )
        check_param(engine, jpath, f"{a}PositionTargetValue", str(th[i]))
        check_param(
            engine,
            jpath,
            f"{a}VelocityTargetSpecify",
            "off" if motion_prim else "on",
        )
        check_param(engine, jpath, f"{a}VelocityTargetValue", str(om[i]))
        if motion_prim:
            check_param(engine, jpath, f"{a}MotionActuationMode", "InputMotion")
            check_param(engine, jpath, f"{a}TorqueActuationMode", "ComputedTorque")
        elif bool(effort[3 + i]):
            check_param(engine, jpath, f"{a}TorqueActuationMode", "InputTorque")
            check_param(engine, jpath, f"{a}MotionActuationMode", "ComputedMotion")
        else:
            check_param(engine, jpath, f"{a}TorqueActuationMode", "NoTorque")
            check_param(engine, jpath, f"{a}MotionActuationMode", "ComputedMotion")

    sense_pv = "on" if joint.conf.sensed else "off"
    sense_extra = "on" if joint.conf.sensed and joint.conf.sense_deriv else "off"
    sense_acc = "on" if sense_extra == "on" or joint.conf.need_acc_port else "off"
    for a in ("Rx", "Ry", "Rz"):
        check_param(engine, jpath, f"{a}SensePosition", sense_pv)
        check_param(engine, jpath, f"{a}SenseVelocity", sense_pv)
        check_param(engine, jpath, f"{a}SenseAcceleration", sense_acc)
        check_param(engine, jpath, f"{a}SenseTorqueForce", sense_extra)
    check_param(engine, jpath, "SenseConstraintForce", sense_extra)
    check_param(engine, jpath, "SenseConstraintTorque", sense_extra)
    check_param(engine, jpath, "SenseTotalForce", "off")
    check_param(engine, jpath, "SenseTotalTorque", "off")

    check_param(engine, jpath, "CompositeWrenchDir", "BaseOnFollower")
    check_param(engine, jpath, "CompositeWrenchFrame", "BaseFrame")
    check_param(
        engine,
        jpath,
        "Position",
        f"[{joint_x} {joint_y} {joint_x + joint_w} {joint_y + _joint_h(joint_h)}]",
    )
    BlockDiagram(path=path, matlab=engine).ensure_line("B/RConn1", "joint/LConn1")
    engine.eval(
        f"if ~isempty(find_system('{path}', 'SearchDepth', 1, "
        f"'MatchFilter', @Simulink.match.allVariants, 'Name', 'F'))\n"
        f"  try, add_line('{path}', 'joint/RConn1', 'F/RConn1', "
        f"'autorouting', 'on'); catch, end\n"
        f"end\n"
    )

    lconn = 2
    mi = 0
    ei = 0
    parent = matlab_quote(path)
    mixed = bool(np.any(motion[3:6]) and np.any(effort[3:6]))
    engine.eval(
        f"if ~isempty(find_system('{parent}', 'SearchDepth', 1, "
        f"'MatchFilter', @Simulink.match.allVariants, 'Name', 'u_jnt'))\n"
        f"  set_param('{parent}/u_jnt', 'PortDimensions', '{int(joint.nu)}');\n"
        f"end\n"
    )
    for i in range(3):
        if bool(motion[3 + i]):
            if mixed:
                i0 = int(joint.nu_effort) + 3 * mi
                sel = (lconn, i0 + 1, i0 + 2, i0 + 3)
            else:
                base = 3 * mi
                sel = (lconn, base + 1, base + 2, base + 3)
            bd.ensure_sim2ps_with_deriv("joint", "LConn", sel)
            lconn += 1
            mi += 1
        elif bool(effort[3 + i]):
            if int(joint.nu) > 1:
                bd.ensure_sim2ps("joint", "LConn", (lconn, ei + 1))
            else:
                bd.ensure_sim2ps("joint", "LConn", (lconn,))
            ei += 1
            lconn += 1

    engine.eval(
        f"blks = find_system('{parent}', 'SearchDepth', 1, 'Type', 'Block');\n"
        f"for i = 1:numel(blks)\n"
        f"  nm = get_param(blks{{i}}, 'Name');\n"
        f"  if startsWith(nm, 'u_motion_ps_')\n"
        f"    set_param(blks{{i}}, 'Unit', 'rad');\n"
        f"  elseif startsWith(nm, 'u_ps_')\n"
        f"    set_param(blks{{i}}, 'Unit', 'N*m');\n"
        f"  end\n"
        f"end\n"
        f"if ~isempty(find_system('{parent}', 'SearchDepth', 1, "
        f"'MatchFilter', @Simulink.match.allVariants, 'Name', 'u_jnt'))\n"
        f"  set_param('{parent}/u_jnt', 'PortDimensions', '{int(joint.nu)}');\n"
        f"end\n"
    )

    if joint.conf.sensed or joint.conf.need_acc_port:
        rconn = 2
        for axis in ("x", "y", "z"):
            if joint.conf.sensed:
                bd.ensure_ps2sim("joint", "RConn", rconn, tag=f"{axis}_pos", name="pos")
                rconn = rconn + 1
                bd.ensure_ps2sim("joint", "RConn", rconn, tag=f"{axis}_vel", name="vel")
                rconn = rconn + 1
            if sense_acc == "on":
                bd.ensure_ps2sim("joint", "RConn", rconn, tag=f"{axis}_acc", name="acc")
                rconn = rconn + 1
            if sense_extra == "on":
                bd.ensure_ps2sim("joint", "RConn", rconn, tag=f"{axis}_trq", name="trq")
                rconn = rconn + 1
        if joint.conf.sensed:
            _mux_axis_to_sensor(
                bd,
                "mux_kin_theta",
                ("x_pos", "y_pos", "z_pos"),
                "sen_kin_theta",
                "theta",
                x=_MUX_X,
                y=80,
            )
            _mux_axis_to_sensor(
                bd,
                "mux_kin_omega",
                ("x_vel", "y_vel", "z_vel"),
                "sen_kin_omega",
                "omega",
                x=_MUX_X,
                y=180,
            )
        if sense_acc == "on" and joint.conf.sensed:
            _mux_axis_to_sensor(
                bd,
                "mux_kin_alpha",
                ("x_acc", "y_acc", "z_acc"),
                "sen_kin_alpha",
                "alpha",
                x=_MUX_X,
                y=280,
            )
        if sense_extra == "on":
            _mux_axis_to_sensor(
                bd,
                "mux_eff_trq",
                ("x_trq", "y_trq", "z_trq"),
                "sen_eff_trq",
                "trq",
                x=_MUX_X,
                y=380,
            )
            bd.ensure_ps2sim("joint", "RConn", rconn, tag="sen_con_frc", name="frc")
            rconn = rconn + 1
            bd.ensure_ps2sim("joint", "RConn", rconn, tag="sen_con_trq", name="trq")
        if len(joint.gen_recdata_list()) > 0:
            _add_sensor_layout(engine, path, joint)


# ---------------------------------------------------------------------------
# frame conversions (only allowed helpers)
# ---------------------------------------------------------------------------


@beartype
def add_axis_xf(
    *,
    engine: MatlabEngine,
    parent: str,
    name: str,
    case_id: int,
    is_pre: bool,
    joint_path: str,
) -> None:
    if case_id in (0, 4):
        axis_name = "+Y"
        angle_deg = 90.0
    elif case_id in (1, 5):
        axis_name = "+X"
        angle_deg = -90.0
    else:
        axis_name = "+Z"
        angle_deg = 0.0
    if (not is_pre) and angle_deg != 0.0:
        angle_deg = -angle_deg
    sp = f"{parent}/{name}"
    joint_name = joint_path.rsplit("/", 1)[-1]
    engine.eval(
        f"if isempty(find_system('{parent}', 'SearchDepth', 1, "
        f"'MatchFilter', @Simulink.match.allVariants, 'Name', '{name}'))\n"
        f"  add_block('built-in/Subsystem', '{sp}');\n"
        f"end\n"
        f"if isempty(find_system('{sp}', 'SearchDepth', 1, "
        f"'MatchFilter', @Simulink.match.allVariants, 'Name', 'xf'))\n"
        f"  Simulink.SubSystem.deleteContents('{sp}');\n"
        f"  add_block('nesl_utility/Connection Port', '{sp}/In', 'Side', 'Left');\n"
        f"  add_block('nesl_utility/Connection Port', '{sp}/Out', 'Side', 'Right');\n"
        f"  add_block('sm_lib/Frames and Transforms/Rigid Transform', '{sp}/xf');\n"
        f"end\n"
    )
    check_param(engine, f"{sp}/In", "Position", "[20 100 50 120]")
    check_param(engine, f"{sp}/Out", "Position", "[280 100 310 120]")
    check_param(engine, f"{sp}/Out", "Orientation", "left")
    check_param(engine, f"{sp}/Out", "NameLocation", "bottom")
    check_param(engine, f"{sp}/xf", "Position", "[110 90 190 130]")
    check_param(engine, f"{sp}/xf", "RotationMethod", "StandardAxis")
    check_param(engine, f"{sp}/xf", "RotationStandardAxis", axis_name)
    check_param(engine, f"{sp}/xf", "RotationAngle", str(angle_deg))
    BlockDiagram(path=sp, matlab=engine).ensure_line("In/RConn1", "xf/LConn1")
    BlockDiagram(path=sp, matlab=engine).ensure_line("xf/RConn1", "Out/RConn1")

    engine.eval(
        f"py_has_joint = ~isempty(find_system('{joint_path}', 'SearchDepth', 0));"
    )
    if not bool(engine.workspace["py_has_joint"]):
        return
    engine.eval(
        f"jpos = get_param('{joint_path}', 'Position');\n"
        f"jph = get_param('{joint_path}', 'PortHandles');\n"
        f"bport = get_param(jph.LConn(1), 'Position');\n"
        f"fport = get_param(jph.RConn(1), 'Position');\n"
        f"py_j_l = jpos(1); py_j_t = jpos(2);\n"
        f"py_j_r = jpos(3); py_j_b = jpos(4);\n"
        f"py_b_y = bport(2); py_f_y = fport(2);"
    )
    jl = int(float(engine.workspace["py_j_l"]))
    jr = int(float(engine.workspace["py_j_r"]))
    b_port_y = int(float(engine.workspace["py_b_y"]))
    f_port_y = int(float(engine.workspace["py_f_y"]))
    if is_pre:
        ax = jl - _AXIS_JOINT_GAP - _AXIS_W
        ay = b_port_y - _AXIS_H // 2
        check_param(
            engine,
            sp,
            "Position",
            f"[{ax} {ay} {ax + _AXIS_W} {ay + _AXIS_H}]",
        )
    else:
        ax = jr + _AXIS_POST_GAP
        ay = f_port_y - _AXIS_H // 2
        check_param(
            engine,
            sp,
            "Position",
            f"[{ax} {ay} {ax + _AXIS_W} {ay + _AXIS_H}]",
        )
        fy = f_port_y - _FRAME_H // 2
        BlockDiagram(path=parent, matlab=engine).ensure_line("B/RConn1", "AxisPre/LConn1")
        BlockDiagram(path=parent, matlab=engine).ensure_line("AxisPre/RConn1", f"{joint_name}/LConn1")
        BlockDiagram(path=parent, matlab=engine).ensure_line(f"{joint_name}/RConn1", "AxisPost/LConn1")
        engine.eval(
            f"try, add_line('{parent}', 'AxisPost/RConn1', 'F/RConn1', "
            f"'autorouting', 'on'); catch, end\n"
        )


@beartype
def add_ft_rotate(engine: MatlabEngine, parent: str, case_id: int, x: int, y: int) -> None:
    if case_id in (0, 4):
        ang = np.deg2rad(90.0)
        R = np.array(
            [[np.cos(ang), 0.0, np.sin(ang)], [0.0, 1.0, 0.0], [-np.sin(ang), 0.0, np.cos(ang)]],
            dtype=np.float64,
        )
    elif case_id in (1, 5):
        ang = np.deg2rad(-90.0)
        R = np.array(
            [[1.0, 0.0, 0.0], [0.0, np.cos(ang), -np.sin(ang)], [0.0, np.sin(ang), np.cos(ang)]],
            dtype=np.float64,
        )
    else:
        R = np.eye(3, dtype=np.float64)
    r00, r01, r02 = float(R[0, 0]), float(R[0, 1]), float(R[0, 2])
    r10, r11, r12 = float(R[1, 0]), float(R[1, 1]), float(R[1, 2])
    r20, r21, r22 = float(R[2, 0]), float(R[2, 1]), float(R[2, 2])
    script = (
        "function [frc, trq] = rot(frc_i, trq_i)\\n"
        f"R = [{r00} {r01} {r02}; {r10} {r11} {r12}; {r20} {r21} {r22}];\\n"
        "frc = R * frc_i(:);\\n"
        "trq = R * trq_i(:);\\n"
        "end"
    )
    sp = f"{parent}/FtRotate"
    engine.eval(
        f"if isempty(find_system('{parent}', 'SearchDepth', 1, "
        f"'MatchFilter', @Simulink.match.allVariants, 'Name', 'FtRotate'))\n"
        f"  add_block('built-in/Subsystem', '{sp}');\n"
        f"end\n"
        f"need = isempty(find_system('{sp}', 'SearchDepth', 1, "
        f"'MatchFilter', @Simulink.match.allVariants, 'Name', 'rot'));\n"
        f"if ~need\n"
        f"  ph = get_param('{sp}/rot', 'PortHandles');\n"
        f"  need = numel(ph.Inport) < 2 || numel(ph.Outport) < 2;\n"
        f"end\n"
        f"if need\n"
        f"  Simulink.SubSystem.deleteContents('{sp}');\n"
        f"  add_block('simulink/Sources/In1', '{sp}/frc_i');\n"
        f"  add_block('simulink/Sources/In1', '{sp}/trq_i');\n"
        f"  add_block('simulink/Sinks/Out1', '{sp}/frc');\n"
        f"  add_block('simulink/Sinks/Out1', '{sp}/trq');\n"
        f"  add_block('simulink/User-Defined Functions/MATLAB Function', '{sp}/rot');\n"
        f"end\n"
        f"cfg = get_param('{sp}/rot', 'MATLABFunctionConfiguration');\n"
        f"cfg.FunctionScript = sprintf('{script}');\n"
        f"phF = get_param('{sp}/frc_i', 'PortHandles');\n"
        f"phT = get_param('{sp}/trq_i', 'PortHandles');\n"
        f"phR = get_param('{sp}/rot', 'PortHandles');\n"
        f"phFo = get_param('{sp}/frc', 'PortHandles');\n"
        f"phTo = get_param('{sp}/trq', 'PortHandles');\n"
        f"try, add_line('{sp}', phF.Outport(1), phR.Inport(1), 'autorouting', 'on'); catch, end;\n"
        f"try, add_line('{sp}', phT.Outport(1), phR.Inport(2), 'autorouting', 'on'); catch, end;\n"
        f"try, add_line('{sp}', phR.Outport(1), phFo.Inport(1), 'autorouting', 'on'); catch, end;\n"
        f"try, add_line('{sp}', phR.Outport(2), phTo.Inport(1), 'autorouting', 'on'); catch, end;\n"
    )
    check_param(engine, f"{sp}/frc_i", "Position", "[20 40 50 60]")
    check_param(engine, f"{sp}/trq_i", "Position", "[20 100 50 120]")
    check_param(engine, f"{sp}/frc", "Position", "[320 40 350 60]")
    check_param(engine, f"{sp}/trq", "Position", "[320 100 350 120]")
    check_param(engine, f"{sp}/rot", "Position", "[140 50 250 130]")
    check_param(engine, sp, "Position", f"[{x} {y} {x + 80} {y + 80}]")


@beartype
def ensure_spatial_joint_sensing(engine: MatlabEngine, path: str, joint: Joint, family: str) -> None:
    """Activate Free/Spherical/Cartesian Joint sense (and optional act) ports in lib sen graph."""
    act_free = isinstance(joint, FreeJoint) and joint.actuated
    act_sph = isinstance(joint, SphericalJoint) and joint.actuated
    act_cart = isinstance(joint, CartesianJoint) and joint.actuated
    widen = 220 if family == "Free" else (180 if family == "Spherical" else 160)
    engine.eval(
        f"jhits = find_system('{path}/joint', 'LookUnderMasks', 'all', "
        f"'FollowLinks', 'on', 'SearchDepth', 1, 'Name', 'Joint');\n"
        f"if isempty(jhits)\n"
        f"  jhits = find_system('{path}/joint', 'LookUnderMasks', 'all', "
        f"  'FollowLinks', 'on', 'SearchDepth', 2, "
        f"  'Regexp', 'on', 'Name', '^(Joint|Free Joint|Spherical Joint|Cartesian Joint)$');\n"
        f"end\n"
        f"if isempty(jhits), return; end\n"
        f"jpath = jhits{{1}};\n"
        f"axes = {{'Px','Py','Pz'}};\n"
        f"for i = 1:numel(axes)\n"
        f"  a = axes{{i}};\n"
        f"  try, set_param(jpath, [a 'SensePosition'], 'on'); catch, end\n"
        f"  try, set_param(jpath, [a 'SenseVelocity'], 'on'); catch, end\n"
        f"  try, set_param(jpath, [a 'SenseAcceleration'], 'on'); catch, end\n"
        f"end\n"
        f"try, set_param(jpath, 'SphSensePosition', 'on'); catch, end\n"
        f"try, set_param(jpath, 'SphSenseVelocity', 'on'); catch, end\n"
        f"try, set_param(jpath, 'SphSenseAcceleration', 'on'); catch, end\n"
        f"try, set_param(jpath, 'SenseConstraintForce', 'on'); catch, end\n"
        f"try, set_param(jpath, 'SenseConstraintTorque', 'on'); catch, end\n"
        f"try, set_param(jpath, 'SenseTotalForce', 'off'); catch, end\n"
        f"try, set_param(jpath, 'SenseTotalTorque', 'off'); catch, end\n"
        f"if {1 if act_free else 0}\n"
        f"  for a = axes\n"
        f"    try, set_param(jpath, [a{{1}} 'ForceActuationMode'], 'ProvidedByInput'); catch, end\n"
        f"    try, set_param(jpath, [a{{1}} 'TorqueActuationMode'], 'ProvidedByInput'); catch, end\n"
        f"  end\n"
        f"  try, set_param(jpath, 'SphTorqueActuationMode', 'ProvidedByInput'); catch, end\n"
        f"end\n"
        f"if {1 if act_sph else 0}\n"
        f"  try, set_param(jpath, 'SphTorqueActuationMode', 'ProvidedByInput'); catch, end\n"
        f"end\n"
        f"if {1 if act_cart else 0}\n"
        f"  for a = axes\n"
        f"    try, set_param(jpath, [a{{1}} 'ForceActuationMode'], 'ProvidedByInput'); catch, end\n"
        f"  end\n"
        f"end\n"
        f"try\n"
        f"  p = get_param(jpath, 'Position');\n"
        f"  set_param(jpath, 'Position', [p(1) p(2) p(1)+{widen} p(4)]);\n"
        f"catch\n"
        f"end\n"
        f"sys = '{path}/joint';\n"
        f"lns = find_system(sys, 'FindAll', 'on', 'LookUnderMasks', 'all', "
        f"'FollowLinks', 'on', 'Type', 'line');\n"
        f"for i = 1:numel(lns)\n"
        f"  try\n"
        f"    nm = strtrim(string(get(lns(i), 'Name')));\n"
        f"    if strlength(nm) > 0\n"
        f"      set(lns(i), 'ShowPropagatedSignals', false);\n"
        f"    else\n"
        f"      set(lns(i), 'ShowPropagatedSignals', true);\n"
        f"    end\n"
        f"  catch\n"
        f"  end\n"
        f"end\n"
    )
    _ = family


@beartype
def ensure_joint(
    bd: BlockDiagram,
    joint: Joint,
    has_follower: bool,
) -> None:
    _ = has_follower
    path = bd.path
    engine = bd.matlab
    match joint:
        case WeldJoint():
            check_weld(engine, path, joint)
        case PrismaticJoint():
            check_prismatic(engine, path, joint)
        case RevoluteJoint():
            check_revolute(engine, path, joint)
        case FreeJoint():
            check_free(engine, path, joint)
        case SphericalJoint():
            check_spherical(engine, path, joint)
        case CartesianJoint():
            check_cartesian(engine, path, joint)
        case GimbalJoint():
            check_gimbal(engine, path, joint)
        case _:
            raise TypeError(
                f"direct joint BD not implemented for {type(joint).__name__}; "
                "extend plant_comp_joint.check_*"
            )

