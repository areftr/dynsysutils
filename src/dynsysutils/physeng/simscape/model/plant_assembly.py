from dynsysutils.physeng.simscape.model.plant_comp_spatialcontact import (
    contact_uname,
)
from dynsysutils.physeng.simscape.model.plant_comp_idealrotation import (
    ideal_rotations,
    named_io_port_number,
)
from dynsysutils.physeng.simscape.model.plant_comp_field import (
    field_owned_unames,
)
from dynsysutils.physmdl.mechanical.mechanism.mechanism import Mechanism
from dynsysutils.physmdl.mechanical.mechanism.utility.spatialcontact.cntcforce.smoothstickslip import SmoothStickSlip
from dynsysutils.physmdl.mechanical.mechanism.utility.spatialcontact.spatialcontact import SpatialContact
from dynsysutils.physmdl.mechanical.mechanism.utility.springdamper import SpringDamper
from dynsysutils.physmdl.mechanical.element.frame import Frame
from pymatlabutils.simulink.blockdiagram import BlockDiagram
from beartype import beartype
from pymatlabutils.simulink.slx import Slx


@beartype
def spring_dampers(slx: Slx, mech: Mechanism) -> list[SpringDamper]:
    found: dict[str, SpringDamper] = {}
    for sd in list(mech.springdamper_dict.values()):
        if isinstance(sd, SpringDamper):
            found[sd.uname] = sd
    plant = slx.physical_plant
    if plant is not None:
        for ext in list(getattr(plant, "ext_list", []) or []):
            if isinstance(ext, SpringDamper):
                found[ext.uname] = ext
    result = list(found.values())
    return result


@beartype
def frame_owner_uname(slx: Slx, mech: Mechanism, fr: Frame | None) -> str | None:
    from dynsysutils.physmdl.mechanical.element.frame import WORLD_FRAME

    if fr is None:
        return None
    if fr is WORLD_FRAME or fr.uname == WORLD_FRAME.uname:
        return WORLD_FRAME.uname
    for body in list(mech.body_dict.values()):
        if fr is body.runtime.frame or fr.uname == body.runtime.frame.uname:
            return body.uname
    for xf in list(mech.transformation_dict.values()):
        if fr is xf.runtime.frame_F or (xf.runtime.frame_F is not None and fr.uname == xf.runtime.frame_F.uname):
            return xf.uname
    if len(getattr(fr, "uname", "") or "") > 0:
        for jnt in list(mech.joint_dict.values()):
            if fr is jnt.runtime.frame_F or fr.uname == jnt.runtime.frame_F.uname:
                return jnt.uname
        return fr.uname
    return None


@beartype
def assembly_frame_edges(slx: Slx, mech: Mechanism) -> list[tuple[str, str]]:
    edges: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()

    def _add(a: str, b: str) -> None:
        if a == b:
            return
        edge = (a, b)
        if edge not in seen:
            edges.append(edge)
            seen.add(edge)

    def _same_frame(a, b) -> bool:
        if a is None or b is None:
            return False
        if a is b:
            return True
        return getattr(a, "uname", None) is not None and a.uname == getattr(b, "uname", None)

    force_xf: set[str] = set()
    changed = True
    while changed:
        changed = False
        for xf in list(mech.transformation_dict.values()):
            if xf.uname in force_xf:
                continue
            used = False
            for jnt in list(mech.joint_dict.values()):
                if _same_frame(jnt.runtime.frame_B, xf.runtime.frame_F):
                    used = True
                    break
            if not used:
                for xf2 in list(mech.transformation_dict.values()):
                    if xf2.uname in force_xf and _same_frame(xf2.runtime.frame_B, xf.runtime.frame_F):
                        used = True
                        break
            if not used:
                for body in list(mech.body_dict.values()):
                    if not _same_frame(xf.runtime.frame_F, body.runtime.frame):
                        continue
                    joint_owns = False
                    for jnt in list(mech.joint_dict.values()):
                        if _same_frame(jnt.runtime.frame_F, body.runtime.frame):
                            joint_owns = True
                            break
                    if not joint_owns:
                        used = True
                    break
            if not used:
                src = frame_owner_uname(slx, mech, xf.runtime.frame_B)
                if src is not None:
                    used = True
            if used:
                force_xf.add(xf.uname)
                changed = True

    for xf in list(mech.transformation_dict.values()):
        if xf.uname not in force_xf:
            continue
        src = frame_owner_uname(slx, mech, xf.runtime.frame_B)
        if src is None:
            continue
        _add(src, xf.uname)
        for body in list(mech.body_dict.values()):
            if _same_frame(xf.runtime.frame_F, body.runtime.frame):
                joint_owns = False
                for jnt in list(mech.joint_dict.values()):
                    if _same_frame(jnt.runtime.frame_F, body.runtime.frame):
                        joint_owns = True
                        break
                if not joint_owns:
                    _add(xf.uname, body.uname)
                break

    for jnt in list(mech.joint_dict.values()):
        src = frame_owner_uname(slx, mech, jnt.runtime.frame_B)
        dst = frame_owner_uname(slx, mech, jnt.runtime.frame_F)
        if dst is None or dst == jnt.uname:
            for xf in list(mech.transformation_dict.values()):
                if _same_frame(xf.runtime.frame_B, jnt.runtime.frame_F):
                    dst = xf.uname
                    break
        if src is None or dst is None:
            if len(jnt.chld_uname_list) == 0:
                continue
            dst = jnt.chld_uname_list[0]
            src = (
                jnt.prnt_uname_list[0]
                if len(jnt.prnt_uname_list) > 0
                else mech.world.uname
            )
        _add(src, jnt.uname)
        _add(jnt.uname, dst)

    owned_field = field_owned_unames(mech)
    if getattr(mech, "field", None) is not None:
        seen_r: set[tuple[str, str]] = set()
        r_edges: list[tuple[str, str]] = [(mech.world.uname, "Field")]
        seen_r.add((mech.world.uname, "Field"))
        for src, dst in edges:
            s_in = src in owned_field
            d_in = dst in owned_field
            if s_in and d_in:
                continue
            if not s_in and d_in:
                continue
            ns = "Field" if s_in else src
            nd = dst
            if (ns, nd) not in seen_r and ns != nd:
                seen_r.add((ns, nd))
                r_edges.append((ns, nd))
        edges = r_edges

    return edges


@beartype
def components_needing_follower(slx: Slx, mech: Mechanism) -> set[str]:
    result = {src for src, _ in assembly_frame_edges(slx, mech)}
    for xf in list(mech.transformation_dict.values()):
        result.add(xf.uname)
    for ts in list(mech.transformsensor_dict.values()):
        owner = frame_owner_uname(slx, mech, ts.runtime.frame_F)
        if owner is not None:
            result.add(owner)
        result.add(ts.uname)
    for sd in spring_dampers(slx, mech):
        result.add(sd.uname)
    return result


@beartype
def ensure_assembly(slx: Slx, mech: Mechanism) -> None:
    edges = assembly_frame_edges(slx, mech)
    for src, dst in edges:
        ensure_frame_line(slx, src, dst)
    verify_assembly_frame_lines(slx, edges)
    wire_constraint_io(slx)


@beartype
def wire_constraint_io(slx: Slx) -> None:
    bd = slx.children[slx.plant_subsystem_name()]
    if not isinstance(bd, BlockDiagram):
        return
    for cnst in ideal_rotations(slx):
        if not bd.has_block(cnst.uname):
            continue
        cnst_bd = BlockDiagram(path=f"{bd.path}/{cnst.uname}", matlab=bd.matlab)
        for rel_name in [rel.uname for rel in cnst.related_joints] + [cnst.cartesian.uname]:
            if not bd.has_block(rel_name):
                continue
            if not cnst_bd.has_block(rel_name):
                continue
            rel_i = named_io_port_number(bd, cnst.uname, rel_name)
            bd.ensure_from(cnst.uname, "Inport", rel_i, tag=f"sen_{rel_name}")
        jnt = cnst.joint
        if bd.has_block(jnt.uname):
            jnt_bd = BlockDiagram(path=f"{bd.path}/{jnt.uname}", matlab=bd.matlab)
            if jnt_bd.has_block("conmot") and cnst_bd.has_block("conmot"):
                out_i = named_io_port_number(bd, cnst.uname, "conmot")
                in_i = named_io_port_number(bd, jnt.uname, "conmot")
                tag = f"conmot_{jnt.uname}"
                bd.ensure_goto(cnst.uname, "Outport", out_i, tag=tag, sig_name="conmot")
                bd.ensure_from(jnt.uname, "Inport", in_i, tag=tag)


@beartype
def wire_transform_sensor_frames(plant_bd: BlockDiagram, slx: Slx, mech: Mechanism) -> None:
    from dynsysutils.physmdl.mechanical.element.frame import WORLD_FRAME

    for ts in list(mech.transformsensor_dict.values()):
        owner = frame_owner_uname(slx, mech, ts.runtime.frame_F)
        if owner is None:
            continue
        plant_bd.ensure_line(f"{owner}/RConn1", f"{ts.uname}/RConn1")
        base_is_world = ts.runtime.frame_B is WORLD_FRAME or (
            getattr(ts.runtime.frame_B, "uname", None) == getattr(WORLD_FRAME, "uname", None)
        )
        if base_is_world:
            continue
        base_owner = frame_owner_uname(slx, mech, ts.runtime.frame_B)
        if base_owner is None:
            continue
        plant_bd.ensure_line(f"{base_owner}/RConn1", f"{ts.uname}/LConn1")


@beartype
def wire_spring_damper_frames(plant_bd: BlockDiagram, slx: Slx, mech: Mechanism) -> None:
    for sd in spring_dampers(slx, mech):
        base_owner = frame_owner_uname(slx, mech, sd.runtime.frame_B)
        follow_owner = frame_owner_uname(slx, mech, sd.runtime.frame_F)
        if base_owner is None or follow_owner is None:
            continue
        plant_bd.ensure_line(f"{base_owner}/RConn1", f"{sd.uname}/LConn1")
        plant_bd.ensure_line(f"{follow_owner}/RConn1", f"{sd.uname}/RConn1")


@beartype
def _right_geo_index(slx: Slx, block: str, port_name: str = "geo") -> int:
    ss = slx.plant_ss
    slx.matlab.eval(
        f"bp = '{ss}/{block}';\n"
        f"cps = find_system(bp, 'SearchDepth', 1, 'BlockType', 'PMIOPort');\n"
        f"names = {{}};\n"
        f"ports = [];\n"
        f"for i = 1:numel(cps)\n"
        f"  if strcmp(get_param(cps{{i}}, 'Side'), 'Right')\n"
        f"    names{{end+1}} = get_param(cps{{i}}, 'Name');\n"
        f"    ports(end+1) = str2double(get_param(cps{{i}}, 'Port'));\n"
        f"  end\n"
        f"end\n"
        f"idx = 0;\n"
        f"if ~isempty(ports)\n"
        f"  [~, ord] = sort(ports);\n"
        f"  names = names(ord);\n"
        f"  gi = find(strcmp(names, '{port_name}'), 1, 'first');\n"
        f"  if ~isempty(gi), idx = gi; end\n"
        f"end\n"
        f"assignin('base', 'py_geo_i', idx);"
    )
    result = int(slx.matlab.workspace["py_geo_i"])
    return result


@beartype
def wire_spatial_contact(slx: Slx, cntc: SpatialContact, index: int) -> None:
    body1 = cntc.body1
    body2 = cntc.body2
    if body1 is None or body2 is None:
        return
    b1 = body1.uname
    b2 = body2.uname
    uname = contact_uname(cntc, index)
    plant_bd = slx.children[slx.plant_subsystem_name()]
    if not isinstance(plant_bd, BlockDiagram):
        raise RuntimeError("plant subsystem is not a BlockDiagram")
    mech = slx._mechanical_mechanism()
    owned_field = field_owned_unames(mech)
    if b1 in owned_field:
        src1 = "Field"
        g1 = _right_geo_index(slx, "Field", port_name=f"geo_{b1}")
    else:
        src1 = b1
        g1 = _right_geo_index(slx, b1)
    if b2 in owned_field:
        src2 = "Field"
        g2 = _right_geo_index(slx, "Field", port_name=f"geo_{b2}")
    else:
        src2 = b2
        g2 = _right_geo_index(slx, b2)
    if g1 < 1 or g2 < 1:
        raise RuntimeError(f"{uname} geometry port missing on {src1} or {src2}")
    plant_bd.ensure_line(f"{src1}/RConn{g1}", f"{uname}/LConn1")
    plant_bd.ensure_line(f"{src2}/RConn{g2}", f"{uname}/RConn1")


@beartype
def wire_contacts_and_constraints(slx: Slx) -> None:
    mdl = slx.physical_plant
    cntc_list = list(mdl.mechanism.cntc_list)
    for i_cntc, cntc in enumerate(cntc_list):
        if not isinstance(cntc, SpatialContact):
            continue
        forcemdl = getattr(cntc, "forcemdl", None)
        if isinstance(forcemdl, SmoothStickSlip):
            wire_spatial_contact(slx, cntc, index=i_cntc)



@beartype
def verify_assembly_frame_lines(slx: Slx, edges: list[tuple[str, str]]) -> None:
    for src, dst in edges:
        slx.matlab.eval(
            f"sys = '{slx.plant_ss}';\n"
            f"srcPath = [sys '/{src}'];\n"
            f"dstPath = [sys '/{dst}'];\n"
            f"dstH = get_param(dstPath, 'Handle');\n"
            f"pc = get_param(srcPath, 'PortConnectivity');\n"
            f"ok = false;\n"
            f"for i = 1:numel(pc)\n"
            f"  t = pc(i).Type;\n"
            f"  if (ischar(t) || isstring(t)) && startsWith(char(t), 'RConn') ...\n"
            f"      && ~isempty(pc(i).DstBlock) && any(pc(i).DstBlock == dstH)\n"
            f"    ok = true;\n"
            f"  end\n"
            f"end\n"
            f"if ~ok\n"
            f"  error('assembly frame line missing: %s -> %s', '{src}', '{dst}');\n"
            f"end"
        )


@beartype
def ensure_frame_line(slx: Slx, src_name: str, dst_name: str) -> None:
    """Connect src frame out (F, not geo) to dst frame in (B/LConn)."""
    ss = slx.plant_ss
    slx.matlab.eval(
        f"sys = '{ss}';\n"
        f"src = [sys '/{src_name}'];\n"
        f"dst = [sys '/{dst_name}'];\n"
        f"phs = get_param(src, 'PortHandles');\n"
        f"phd = get_param(dst, 'PortHandles');\n"
        f"if ~isfield(phs,'RConn') || isempty(phs.RConn)\n"
        f"  error('frame line: %s has no RConn (to %s)', '{src_name}', '{dst_name}');\n"
        f"end\n"
        f"if ~isfield(phd,'LConn') || isempty(phd.LConn)\n"
        f"  error('frame line: %s has no LConn (from %s)', '{dst_name}', '{src_name}');\n"
        f"end\n"
        f"srcIdx = 1;\n"
        f"cps = find_system(src, 'SearchDepth', 1, 'BlockType', 'PMIOPort');\n"
        f"names = {{}}; ports = [];\n"
        f"for i = 1:numel(cps)\n"
        f"  if strcmp(get_param(cps{{i}}, 'Side'), 'Right')\n"
        f"    names{{end+1}} = get_param(cps{{i}}, 'Name'); %#ok<AGROW>\n"
        f"    ports(end+1) = str2double(get_param(cps{{i}}, 'Port')); %#ok<AGROW>\n"
        f"  end\n"
        f"end\n"
        f"if ~isempty(ports)\n"
        f"  [~, ord] = sort(ports);\n"
        f"  names = names(ord);\n"
        f"  fi = find(strcmp(names, 'F'), 1, 'first');\n"
        f"  if isempty(fi), fi = find(startsWith(names, 'F_'), 1, 'first'); end\n"
        f"  if isempty(fi), fi = find(~startsWith(names, 'geo'), 1, 'first'); end\n"
        f"  if ~isempty(fi), srcIdx = fi; end\n"
        f"end\n"
        f"srcIdx = min(srcIdx, numel(phs.RConn));\n"
        f"dstH = get_param(dst, 'Handle');\n"
        f"pc = get_param(src, 'PortConnectivity');\n"
        f"already = false;\n"
        f"for i = 1:numel(pc)\n"
        f"  t = pc(i).Type;\n"
        f"  if (ischar(t) || isstring(t)) && strcmp(char(t), sprintf('RConn%d', srcIdx)) ...\n"
        f"      && ~isempty(pc(i).DstBlock) && any(pc(i).DstBlock == dstH)\n"
        f"    already = true;\n"
        f"  end\n"
        f"end\n"
        f"if ~already\n"
        f"  try\n"
        f"    add_line(sys, phs.RConn(srcIdx), phd.LConn(1), 'autorouting', 'on');\n"
        f"  catch\n"
        f"    add_line(sys, sprintf('%s/RConn%d','{src_name}',srcIdx), "
        f"'{dst_name}/LConn1', 'autorouting', 'on');\n"
        f"  end\n"
        f"end"
    )

