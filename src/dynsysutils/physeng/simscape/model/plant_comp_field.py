from beartype import beartype
from pymatlabutils.simulink.block import matlab_quote
from pymatlabutils.simulink.blockdiagram import BlockDiagram
from pymatlabutils.simulink.slx import Slx

from dynsysutils.physeng.simscape.model.plant_comp_body import ensure_body
from dynsysutils.physeng.simscape.model.plant_comp_joint import ensure_joint
from dynsysutils.physeng.simscape.model.plant_comp_tf import ensure_transformation
from dynsysutils.physmdl.mechanical.mechanism.body import RigidBody
from dynsysutils.physmdl.mechanical.mechanism.joint.joint import Joint
from dynsysutils.physmdl.mechanical.mechanism.mechanism import Mechanism
from dynsysutils.physmdl.mechanical.mechanism.utility.transformation import Transformation


@beartype
def field_owned_unames(mech: Mechanism) -> set[str]:
    field = getattr(mech, "field", None)
    if field is None:
        return set()
    names: set[str] = set()
    for g in field.ground:
        names.add(str(g.uname))
    for xf in field.ground_transforms:
        names.add(str(xf.uname))
    for jnt in field.ground_joints:
        names.add(str(jnt.uname))
    for obs in field.obstacle:
        names.add(str(obs.uname))
    for g in field.obstacle_geometricals:
        names.add(str(g.uname))
    for xf in field.obstacle_transforms:
        names.add(str(xf.uname))
    for jnt in field.obstacle_joints:
        names.add(str(jnt.uname))
    return names


@beartype
def field_geo_ports(mech: Mechanism) -> list[str]:
    field = getattr(mech, "field", None)
    if field is None:
        return []
    return [str(g.uname) for g in field.connected_geometricals(list(mech.cntc_list))]


@beartype
def field_frame_ports(mech: Mechanism) -> list[str]:
    field = getattr(mech, "field", None)
    if field is None:
        return []
    owned = field_owned_unames(mech)
    needed: set[str] = set()

    def _same(a, b) -> bool:
        if a is None or b is None:
            return False
        return (a is b) or (getattr(a, "uname", None) is not None and a.uname == getattr(b, "uname", None))

    body_by_frame = []
    for g in field.all_geometricals:
        body_by_frame.append((g.uname, g.runtime.frame))
    for uname, fr in body_by_frame:
        for xf in mech.transformation_dict.values():
            if xf.uname not in owned and _same(xf.runtime.frame_B, fr):
                needed.add(str(uname))
        for jnt in mech.joint_dict.values():
            if jnt.uname not in owned and _same(jnt.runtime.frame_B, fr):
                needed.add(str(uname))
        for ts in mech.transformsensor_dict.values():
            if ts.uname not in owned and (_same(ts.runtime.frame_B, fr) or _same(ts.runtime.frame_F, fr)):
                needed.add(str(uname))
    return [str(g.uname) for g in field.all_geometricals if str(g.uname) in needed]


@beartype
def field_sensed_ports(mech: Mechanism) -> list[tuple[str, str]]:
    owned = field_owned_unames(mech)
    if len(owned) == 0:
        return []
    ports: list[tuple[str, str]] = []
    for jnt in mech.joint_dict.values():
        if jnt.uname in owned and jnt.conf.sensed:
            ports.append((f"sen_{jnt.uname}", f"sen_{jnt.uname}"))
    for body in mech.body_dict.values():
        if body.uname in owned and (body.conf.sense or body.conf.sense_com):
            ports.append((f"sen_{body.uname}", f"sen_{body.uname}"))
    return ports


def _ensure_pmioports(
    bd: BlockDiagram,
    *,
    geo_names: list[str],
    frame_names: list[str],
    sen_names: list[str],
) -> None:
    bd.ensure_lconn("B", [30, 88, 60, 102])
    y = 40
    for gname in geo_names:
        bd.ensure_rconn(f"geo_{gname}", [780, y, 810, y + 14])
        y += 50
    for fname in frame_names:
        bd.ensure_rconn(f"F_{fname}", [780, y, 810, y + 14])
        y += 50
    for sname in sen_names:
        bd.ensure_outport(sname, [780, y, 810, y + 14])
        y += 40


def _right_port_index(bd: BlockDiagram, block_name: str, port_name: str) -> int:
    q_blk = matlab_quote(bd.block_path(block_name))
    q_port = matlab_quote(port_name)
    bd.matlab.eval(
        f"ps = find_system('{q_blk}', 'SearchDepth', 1, 'BlockType', 'PMIOPort');\n"
        f"rports = []; rnames = {{}};\n"
        f"for i = 1:numel(ps)\n"
        f"  if strcmp(get_param(ps{{i}}, 'Side'), 'Right')\n"
        f"    rnames{{end+1}} = get_param(ps{{i}}, 'Name'); %#ok<AGROW>\n"
        f"    rports(end+1) = str2double(get_param(ps{{i}}, 'Port')); %#ok<AGROW>\n"
        f"  end\n"
        f"end\n"
        f"[~, ord] = sort(rports);\n"
        f"rnames = rnames(ord);\n"
        f"idx = find(strcmp(rnames, '{q_port}'), 1, 'first');\n"
        f"if isempty(idx), idx = 0; end\n"
        f"assignin('base', 'py_fld_rport', idx);"
    )
    return int(bd.matlab.workspace["py_fld_rport"])


def _outport_index(bd: BlockDiagram, block_name: str, port_name: str) -> int:
    q_port = matlab_quote(f"{bd.block_path(block_name)}/{port_name}")
    bd.matlab.eval(
        f"p = str2double(get_param('{q_port}', 'Port'));\n"
        f"if isnan(p), p = 1; end\n"
        f"assignin('base', 'py_fld_oport', p);"
    )
    return int(bd.matlab.workspace["py_fld_oport"])


@beartype
def ensure_field_shell(bd: BlockDiagram, slx: Slx, mech: Mechanism) -> None:
    geo_names = field_geo_ports(mech)
    frame_names = field_frame_ports(mech)
    sen_ports = field_sensed_ports(mech)
    sen_names = [p for p, _t in sen_ports]
    _ensure_pmioports(
        bd,
        geo_names=geo_names,
        frame_names=frame_names,
        sen_names=sen_names,
    )
    plant_bd = slx.children[slx.plant_subsystem_name()]
    for idx, (_pname, tag) in enumerate(sen_ports, start=1):
        plant_bd.ensure_goto("Field", "Outport", idx, tag=tag, sig_name=tag)


def _wire_internal_group(
    sub_bd: BlockDiagram,
    slx: Slx,
    *,
    bodies: list,
    transforms: list[Transformation],
    joints: list[Joint],
    geo_names: list[str],
    frame_names: list[str],
    joint_motions: dict[str, tuple[float, float, float, float]] | None = None,
) -> None:
    motions = {} if joint_motions is None else joint_motions
    sen_names: list[str] = []
    for jnt in joints:
        if jnt.conf.sensed:
            sen_names.append(f"sen_{jnt.uname}")
    for b in bodies:
        if isinstance(b, RigidBody) and (b.conf.sense or b.conf.sense_com):
            sen_names.append(f"sen_{b.uname}")
    _ensure_pmioports(sub_bd, geo_names=geo_names, frame_names=frame_names, sen_names=sen_names)

    y = 60
    comp_frames: dict[int, tuple[str, bool]] = {}
    for xf in transforms:
        sub_bd.ensure_subsystem(xf.uname, f"[120 {y} 210 {y + 50}]")
        xf_bd = sub_bd.children[xf.uname]
        xf_bd.ensure_lconn("B", [30, 88, 60, 102])
        xf_bd.ensure_rconn("F", [420, 88, 450, 102])
        ensure_transformation(xf_bd, xf, has_follower=True)
        if xf.runtime.frame_F is not None:
            comp_frames[id(xf.runtime.frame_F)] = (xf.uname, False)
        y += 80
    y_j = 60
    for jnt in joints:
        sub_bd.ensure_subsystem(jnt.uname, f"[260 {y_j} 350 {y_j + 50}]")
        j_bd = sub_bd.children[jnt.uname]
        j_bd.ensure_lconn("B", [30, 88, 60, 102])
        j_bd.ensure_rconn("F", [420, 88, 450, 102])
        if jnt.conf.sensed:
            j_bd.ensure_outport("sen", [420, 140, 450, 154])
        if jnt.uname in motions:
            j_bd.ensure_inport("u_jnt", [30, 140, 60, 154])
        ensure_joint(j_bd, jnt, has_follower=True)
        if jnt.uname in motions:
            off, amp, omg, ph = motions[jnt.uname]
            clk_name = f"clk_{jnt.uname}"
            mot_name = f"mot_{jnt.uname}"
            sub_path = sub_bd.path
            sub_bd.matlab.eval(
                f"if isempty(find_system('{sub_path}', 'SearchDepth', 1, 'MatchFilter', @Simulink.match.allVariants, 'Name', '{clk_name}'))\n"
                f"  add_block('simulink/Sources/Clock', '{sub_path}/{clk_name}');\n"
                f"end\n"
                f"set_param('{sub_path}/{clk_name}', 'Position', [20 {y_j + 15} 50 {y_j + 45}]);"
            )
            script = (
                "function y = fcn(t)\n"
                f"off = {repr(float(off))}; amp = {repr(float(amp))}; "
                f"omg = {repr(float(omg))}; ph = {repr(float(ph))};\n"
                "th = omg * t + ph;\n"
                "q = off + amp * sin(th);\n"
                "qd = amp * omg * cos(th);\n"
                "qdd = -amp * (omg^2) * sin(th);\n"
                "y = [q; qd; qdd];\n"
                "end"
            )
            sub_bd.ensure_matlab_function(
                mot_name,
                [90, y_j + 10, 200, y_j + 50],
                inputs=["t"],
                outputs=["y"],
                script=script,
            )
            sub_bd.ensure_line(f"{clk_name}/1", f"{mot_name}/1")
            sub_bd.ensure_line(f"{mot_name}/1", f"{jnt.uname}/1")
        if jnt.runtime.frame_F is not None:
            comp_frames[id(jnt.runtime.frame_F)] = (jnt.uname, False)
        y_j += 80
    y_b = 60
    for b in bodies:
        sub_bd.ensure_subsystem(b.uname, f"[420 {y_b} 510 {y_b + 50}]")
        b_bd = sub_bd.children[b.uname]
        b_bd.ensure_lconn("B", [30, 88, 60, 102])
        need_geo = b.uname in geo_names
        need_f = b.uname in frame_names
        if need_f:
            b_bd.ensure_rconn("F", [420, 88, 450, 102])
        if need_geo:
            b_bd.ensure_rconn("geo", [420, 128, 450, 142])
        if isinstance(b, RigidBody) and (b.conf.sense or b.conf.sense_com):
            b_bd.ensure_outport("sen", [420, 168, 450, 182])
        if isinstance(b, RigidBody):
            ensure_body(b_bd, slx, b, has_follower=need_f)
        comp_frames[id(b.runtime.frame)] = (b.uname, need_f)
        y_b += 80

    def _src_port(fr) -> str | None:
        if fr is None:
            return None
        if fr.uname == "world":
            return "B/RConn1"
        if id(fr) in comp_frames:
            cname, _ = comp_frames[id(fr)]
            f_idx = _right_port_index(sub_bd, cname, "F")
            if f_idx >= 1:
                return f"{cname}/RConn{f_idx}"
            return f"{cname}/RConn1"
        return None

    for xf in transforms:
        src = _src_port(xf.runtime.frame_B)
        if src is not None:
            sub_bd.ensure_line(src, f"{xf.uname}/LConn1")
    for jnt in joints:
        src = _src_port(jnt.runtime.frame_B)
        if src is not None:
            sub_bd.ensure_line(src, f"{jnt.uname}/LConn1")
    for b in bodies:
        src_name = None
        for jnt in joints:
            if jnt.runtime.frame_F is b.runtime.frame:
                src_name = f"{jnt.uname}/RConn1"
                break
        if src_name is None:
            for xf in transforms:
                if xf.runtime.frame_F is b.runtime.frame:
                    src_name = f"{xf.uname}/RConn1"
                    break
        if src_name is not None:
            sub_bd.ensure_line(src_name, f"{b.uname}/LConn1")
        if b.uname in geo_names:
            g_idx = _right_port_index(sub_bd, b.uname, "geo")
            if g_idx >= 1:
                sub_bd.ensure_line(f"{b.uname}/RConn{g_idx}", f"geo_{b.uname}/RConn1")
        if b.uname in frame_names:
            f_idx = _right_port_index(sub_bd, b.uname, "F")
            if f_idx >= 1:
                sub_bd.ensure_line(f"{b.uname}/RConn{f_idx}", f"F_{b.uname}/RConn1")
        if isinstance(b, RigidBody) and (b.conf.sense or b.conf.sense_com):
            sub_bd.ensure_line(f"{b.uname}/1", f"sen_{b.uname}/1")
    for jnt in joints:
        if jnt.conf.sensed:
            sub_bd.ensure_line(f"{jnt.uname}/1", f"sen_{jnt.uname}/1")


@beartype
def ensure_field(bd: BlockDiagram, slx: Slx, mech: Mechanism) -> None:
    field = getattr(mech, "field", None)
    if field is None:
        return None
    ensure_field_shell(bd, slx, mech)
    geo_names = field_geo_ports(mech)
    frame_names = field_frame_ports(mech)
    for stale_sub in ("Ground", "Obstacle"):
        keep = (stale_sub == "Ground" and field.has_ground) or (
            stale_sub == "Obstacle" and field.has_obstacle
        )
        if (not keep) and bd.has_block(stale_sub):
            bd.matlab.eval(
                f"sys = '{bd.path}';\n"
                f"b = [sys '/{stale_sub}'];\n"
                f"lh = get_param(b, 'LineHandles');\n"
                f"for f = fieldnames(lh)'\n"
                f"  for h = lh.(f{{1}})(:)', if h > 0, try, delete_line(h); catch, end, end, end\n"
                f"end\n"
                f"delete_block(b);"
            )

    subspecs: list[tuple[str, list, list[Transformation], list[Joint], int]] = []
    if field.has_ground:
        subspecs.append(
            ("Ground", list(field.ground), list(field.ground_transforms), list(field.ground_joints), 60)
        )
    if field.has_obstacle:
        obs_bodies = [o for o in field.obstacle if o not in field.obstacle_geometricals] + list(
            field.obstacle_geometricals
        )
        subspecs.append(
            ("Obstacle", obs_bodies, list(field.obstacle_transforms), list(field.obstacle_joints), 200)
        )

    for sub_name, bodies, tfs, jnts, y_pos in subspecs:
        body_unames = {b.uname for b in bodies}
        sub_geo = [g for g in geo_names if g in body_unames]
        sub_frm = [f for f in frame_names if f in body_unames]
        bd.ensure_subsystem(sub_name, f"[280 {y_pos} 460 {y_pos + 110}]")
        sub_bd = bd.children[sub_name]
        sub_bd.clear_subsystem()
        _wire_internal_group(
            sub_bd,
            slx,
            bodies=bodies,
            transforms=tfs,
            joints=jnts,
            geo_names=sub_geo,
            frame_names=sub_frm,
            joint_motions=field.ground_joint_motions if sub_name == "Ground" else None,
        )
        bd.ensure_line("B/RConn1", f"{sub_name}/LConn1")
        for gname in sub_geo:
            r_idx = _right_port_index(bd, sub_name, f"geo_{gname}")
            if r_idx >= 1:
                bd.ensure_line(f"{sub_name}/RConn{r_idx}", f"geo_{gname}/RConn1")
        for fname in sub_frm:
            r_idx = _right_port_index(bd, sub_name, f"F_{fname}")
            if r_idx >= 1:
                bd.ensure_line(f"{sub_name}/RConn{r_idx}", f"F_{fname}/RConn1")
        for jnt in jnts:
            if jnt.conf.sensed:
                o_idx = _outport_index(bd, sub_name, f"sen_{jnt.uname}")
                bd.ensure_line(f"{sub_name}/{o_idx}", f"sen_{jnt.uname}/1")
        for b in bodies:
            if isinstance(b, RigidBody) and (b.conf.sense or b.conf.sense_com):
                o_idx = _outport_index(bd, sub_name, f"sen_{b.uname}")
                bd.ensure_line(f"{sub_name}/{o_idx}", f"sen_{b.uname}/1")
