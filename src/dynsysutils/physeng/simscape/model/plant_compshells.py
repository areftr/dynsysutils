from dynsysutils.physeng.simscape.model.layout import build_assembly_layout
from dynsysutils.physeng.simscape.model.plant_assembly import (
    assembly_frame_edges,
    components_needing_follower,
    spring_dampers,
)
from dynsysutils.physeng.simscape.model.plant_comp_spatialcontact import (
    contact_body_unames,
    contact_has_sensors,
    contact_uname,
    spatial_contacts,
)
from dynsysutils.physeng.simscape.model.plant_comp_idealrotation import (
    ideal_rotations,
)
from dynsysutils.physeng.simscape.model.plant_comp_field import (
    ensure_field_shell,
    field_owned_unames,
)
from dynsysutils.physmdl.mechanical.mechanism.mechanism import Mechanism
from pymatlabutils.simulink.blockdiagram import BlockDiagram
from beartype import beartype
from pymatlabutils.simulink.slx import Slx
import numpy as np


@beartype
def ensure(slx: Slx) -> None:
    mech = slx._mechanical_mechanism()
    plant_name = slx.plant_subsystem_name()
    plant_bd = slx.children[plant_name]
    if not isinstance(plant_bd, BlockDiagram):
        raise RuntimeError(f"plant subsystem {plant_name!r} is not a BlockDiagram")
    edges = assembly_frame_edges(slx, mech)
    order = assembly_order(slx, mech)
    goto_names = {j.uname for j in list(mech.joint_dict.values()) if j.conf.sensed}
    kind_of: dict[str, str] = {mech.world.uname: "body"}
    owned_field = field_owned_unames(mech)
    if getattr(mech, "field", None) is not None:
        kind_of["Field"] = "body"
    for body in list(mech.body_dict.values()):
        if body.uname not in owned_field:
            kind_of[body.uname] = "body"
    for jnt in list(mech.joint_dict.values()):
        if jnt.uname not in owned_field:
            kind_of[jnt.uname] = "joint"
    for xf in list(mech.transformation_dict.values()):
        if xf.uname not in owned_field:
            kind_of[xf.uname] = "tf"
    for ts in list(mech.transformsensor_dict.values()):
        kind_of[ts.uname] = "ts"
    for sd in spring_dampers(slx, mech):
        kind_of[sd.uname] = "ts"
    for cnst in ideal_rotations(slx):
        kind_of[cnst.uname] = "ir"
    ir_names = {c.uname for c in ideal_rotations(slx)}
    layout_order = [n for n in order if n not in ir_names]
    grid = build_assembly_layout(
        edges,
        layout_order,
        goto_names=goto_names,
        kind_of=kind_of,
        geom=slx._geom(),
    )
    origin_y = int(getattr(slx, "_comp_origin_y", 100))
    grid.origin_y = origin_y
    slx._layout_grid = grid
    pos_by_name = {cell.name: grid.position(cell) for cell in grid.cells}
    need_follower = components_needing_follower(slx, mech)
    world_uname = mech.world.uname
    for stale_name in sorted(owned_field):
        if plant_bd.has_block(stale_name):
            plant_bd.matlab.eval(
                f"sys = '{plant_bd.path}';\n"
                f"b = [sys '/{stale_name}'];\n"
                f"lh = get_param(b, 'LineHandles');\n"
                f"for f = fieldnames(lh)'\n"
                f"  for h = lh.(f{{1}})(:)', if h > 0, try, delete_line(h); catch, end, end, end\n"
                f"end\n"
                f"delete_block(b);"
            )
    for name in component_names(slx, mech):
        if name in ir_names:
            continue
        pos = pos_by_name[name]
        plant_bd.ensure_subsystem(name, pos)
        bd = plant_bd.children[name]
        if not isinstance(bd, BlockDiagram):
            raise RuntimeError(f"component {name!r} is not a BlockDiagram")
        if name == "Field":
            ensure_field_shell(bd, slx, mech)
            continue
        ensure_component_shell(
            bd,
            plant_bd,
            slx,
            name,
            is_world=(name == world_uname),
            has_follower=(name in need_follower) or (name == world_uname),
        )
    _place_ideal_rotation_shells(plant_bd, slx, pos_by_name)


@beartype
def assembly_order(slx: Slx, mech: Mechanism) -> list[str]:
    edges = assembly_frame_edges(slx, mech)
    if len(edges) == 0:
        return component_names(slx, mech)
    root = mech.world.uname
    succ: dict[str, list[str]] = {}
    for src, dst in edges:
        succ.setdefault(src, []).append(dst)
    order: list[str] = []
    seen: set[str] = set()
    queue: list[str] = [root]
    while len(queue) > 0:
        name = queue.pop(0)
        if name in seen:
            continue
        seen.add(name)
        order.append(name)
        for kid in succ.get(name, []):
            if kid not in seen:
                queue.append(kid)
    for name in component_names(slx, mech):
        if name not in seen:
            order.append(name)
    return order


@beartype
def component_names(slx: Slx, mech: Mechanism) -> list[str]:
    owned_field = field_owned_unames(mech)
    names = [mech.world.uname]
    if getattr(mech, "field", None) is not None:
        names.append("Field")
    for body in list(mech.body_dict.values()):
        if body.uname not in owned_field:
            names.append(body.uname)
    for jnt in list(mech.joint_dict.values()):
        if jnt.uname not in owned_field:
            names.append(jnt.uname)
    for xf in list(mech.transformation_dict.values()):
        if xf.uname not in owned_field:
            names.append(xf.uname)
    for ts in list(mech.transformsensor_dict.values()):
        names.append(ts.uname)
    for sd in spring_dampers(slx, mech):
        names.append(sd.uname)
    for cntc, i_cntc in spatial_contacts(slx):
        names.append(contact_uname(cntc, i_cntc))
    for cnst in ideal_rotations(slx):
        names.append(cnst.uname)
    return names


@beartype
def ensure_component_shell(
    bd: BlockDiagram,
    plant_bd: BlockDiagram,
    slx: Slx,
    name: str,
    is_world: bool,
    has_follower: bool,
) -> None:
    mech = slx._mechanical_mechanism()
    need_u = False
    need_sen = False
    need_geo = False
    need_bfr = False
    need_conmot = False
    is_contact = False
    skip_b = False
    related_inports: list[str] = []
    is_constraint = False
    if name in mech.joint_dict:
        jnt = mech.joint_dict[name]
        need_u = bool(
            np.any(np.asarray(jnt.effort_actuated_dof, dtype=bool))
            or np.any(
                np.asarray(jnt.motion_actuated_dof, dtype=bool)
                & ~np.asarray(jnt.conf.constrained_dof, dtype=bool)
            )
        )
        need_sen = bool(jnt.conf.sensed)
        need_conmot = bool(np.any(np.asarray(jnt.conf.constrained_dof, dtype=bool)))
    elif name in mech.transformsensor_dict:
        need_sen = True
        from dynsysutils.physmdl.mechanical.element.frame import WORLD_FRAME

        ts = mech.transformsensor_dict[name]
        skip_b = ts.runtime.frame_B is WORLD_FRAME or (
            getattr(ts.runtime.frame_B, "uname", None) == getattr(WORLD_FRAME, "uname", None)
        )
    elif name in mech.body_dict:
        body = mech.body_dict[name]
        plant = slx.physical_plant
        need_sen = bool(body.conf.sense or body.conf.sense_com)
        need_geo = plant is not None and name in contact_body_unames(plant)
    else:
        for sd in spring_dampers(slx, mech):
            if sd.uname == name:
                need_sen = True
                break
        for cntc, i_cntc in spatial_contacts(slx):
            if contact_uname(cntc, i_cntc) == name:
                is_contact = True
                need_sen = contact_has_sensors(cntc)
                break
        for cnst in ideal_rotations(slx):
            if cnst.uname == name:
                is_constraint = True
                related_inports = [rel.uname for rel in cnst.related_joints]
                if cnst.cartesian.uname not in related_inports:
                    related_inports.append(cnst.cartesian.uname)
                break
    geom = bd.layout
    in_w = int(geom.inport_w)
    in_h = int(geom.inport_h)
    out_w = int(geom.outport_w)
    out_h = int(geom.outport_h)
    conn_w = int(geom.conn_w)
    conn_h = int(geom.conn_h)
    gap = int(geom.io_row_gap)
    in_x = 40
    in_y0 = 40
    if is_constraint:
        out_x = 1200
    elif need_sen:
        out_x = 2800
    else:
        out_x = 720
    out_y0 = 40
    lconn_x = 20
    lconn_y = 240
    rconn_x = out_x
    rconn_y = 240

    def in_pos(i: int) -> list[int]:
        y = in_y0 + i * gap
        result = [in_x, y, in_x + in_w, y + in_h]
        return result

    def out_pos(i: int) -> list[int]:
        y = out_y0 + i * gap
        result = [out_x, y, out_x + out_w, y + out_h]
        return result

    def lconn_pos(i: int) -> list[int]:
        y = lconn_y + i * (conn_h + gap)
        result = [lconn_x, y, lconn_x + conn_w, y + conn_h]
        return result

    def rconn_pos(i: int) -> list[int]:
        y = rconn_y + i * (conn_h + gap)
        result = [rconn_x, y, rconn_x + conn_w, y + conn_h]
        return result

    if is_world:
        bd.ensure_rconn("F", rconn_pos(0))
        return
    if is_contact:
        bd.ensure_lconn("geo_B", lconn_pos(0))
        bd.ensure_rconn("geo_F", rconn_pos(0))
        if need_sen:
            bd.ensure_outport("sen", out_pos(0))
            plant_bd.ensure_goto(
                name, "Outport", 1, tag=f"sen_{name}", sig_name=f"sen_{name}"
            )
        return
    if is_constraint:
        for i, rel_name in enumerate(related_inports):
            bd.ensure_inport(rel_name, in_pos(i))
        bd.ensure_outport("conmot", out_pos(0))
        return
    i_in = 0
    i_out = 0
    i_l = 0
    i_r = 0
    if not skip_b:
        bd.ensure_lconn("B", lconn_pos(i_l))
        i_l += 1
    if need_bfr:
        bd.ensure_lconn("Bfr", lconn_pos(i_l))
        i_l += 1
    if has_follower:
        bd.ensure_rconn("F", rconn_pos(i_r))
        i_r += 1
    if need_geo:
        bd.ensure_rconn("geo", rconn_pos(i_r))
        i_r += 1
    if need_u:
        u_port = i_in + 1
        bd.ensure_inport("u_jnt", in_pos(i_in), sig_name="u_jnt")
        plant_bd.ensure_from(name, "Inport", u_port, tag=f"u_{name}")
        i_in += 1
    if need_conmot:
        bd.ensure_inport("conmot", in_pos(i_in))
        i_in += 1
    if need_sen:
        sen_port = i_out + 1
        bd.ensure_outport("sen", out_pos(i_out))
        plant_bd.ensure_goto(
            name, "Outport", sen_port, tag=f"sen_{name}", sig_name=f"sen_{name}"
        )
        i_out += 1


@beartype
def _place_ideal_rotation_shells(
    plant_bd: BlockDiagram,
    slx: Slx,
    pos_by_name: dict[str, str],
) -> None:
    gap = 40
    geom = slx._geom()
    ir_w, ir_h = geom.component_size("ir")
    mech = slx._mechanical_mechanism()
    pred: dict[str, str] = {}
    for src, dst in assembly_frame_edges(slx, mech):
        pred[dst] = src
    for cnst in ideal_rotations(slx):
        jname = cnst.joint.uname
        irname = cnst.uname
        anchor = pred.get(jname, jname)
        raw = pos_by_name.get(anchor)
        if raw is None:
            continue
        nums = [int(float(v)) for v in raw.strip("[]").split()]
        x0 = nums[0]
        y0 = nums[3] + gap
        pos = f"[{x0} {y0} {x0 + ir_w} {y0 + ir_h}]"
        plant_bd.ensure_subsystem(irname, pos)
        bd = plant_bd.children[irname]
        if not isinstance(bd, BlockDiagram):
            raise RuntimeError(f"component {irname!r} is not a BlockDiagram")
        ensure_component_shell(
            bd,
            plant_bd,
            slx,
            irname,
            is_world=False,
            has_follower=False,
        )
