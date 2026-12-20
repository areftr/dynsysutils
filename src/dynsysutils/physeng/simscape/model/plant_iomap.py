from dynsysutils.physeng.simscape.model.plant_comp_body import sensed_body_ports
from dynsysutils.physeng.simscape.model.plant_comp_sd import sensed_spring_damper_ports
from dynsysutils.physeng.simscape.model.plant_comp_spatialcontact import sensed_contact_ports
from dynsysutils.physeng.simscape.model.plant_comp_idealrotation import (
    sensed_idealrotation_ports,
    ideal_rotation_owned_unames,
)
from dynsysutils.physeng.simscape.model.plant_comp_field import (
    field_owned_unames,
)
from dynsysutils.physeng.simscape.model.plant_comp_tfsensor import sensed_transform_sensor_ports
from dynsysutils.physmdl.iomap import SensorOutputMapEntry, StateMapEntry
from dynsysutils.physmdl.mechanical.mechanism.joint.joint import Joint
from beartype import beartype
from pymatlabutils.simulink.slx import Slx
from pymatlabutils.simulink.blockdiagram import BlockDiagram

_SIGNAL_TO_SEN_PATH: dict[str, dict[str, str]] = {
    "Revolute": {
        "theta": "kin.theta",
        "omega": "kin.omega",
        "velocity": "kin.omega",
        "alpha": "kin.alpha",
        "acceleration": "kin.alpha",
        "tau": "eff.trq",
        "trq": "eff.trq",
        "act.trq": "eff.trq",
        "eff.trq": "eff.trq",
        "frc": "con.frc",
        "con.frc": "con.frc",
        "con.trq": "con.trq",
    },
    "Prismatic": {
        "pos": "kin.pos",
        "x": "kin.pos",
        "vel": "kin.vel",
        "velocity": "kin.vel",
        "acc": "kin.acc",
        "acceleration": "kin.acc",
        "force": "eff.frc",
        "tau": "eff.frc",
        "frc": "eff.frc",
        "act.frc": "eff.frc",
        "eff.frc": "eff.frc",
        "con.frc": "con.frc",
        "con.trq": "con.trq",
    },
    "Free": {
        "pos": "kin.lin.pos",
        "lin.pos": "kin.lin.pos",
        "vel": "kin.lin.vel",
        "lin.vel": "kin.lin.vel",
        "acc": "kin.lin.acc",
        "lin.acc": "kin.lin.acc",
        "quat": "kin.rot.quat",
        "rot.quat": "kin.rot.quat",
        "omega": "kin.rot.omega",
        "rot.omega": "kin.rot.omega",
        "alpha": "kin.rot.alpha",
        "rot.alpha": "kin.rot.alpha",
        "force": "eff.frc",
        "eff.frc": "eff.frc",
        "torque": "eff.trq",
        "eff.trq": "eff.trq",
        "con.frc": "con.frc",
        "con.trq": "con.trq",
    },
    "Spherical": {
        "quat": "kin.quat",
        "omega": "kin.omega",
        "alpha": "kin.alpha",
        "eff.trq": "eff.trq",
        "torque": "eff.trq",
        "con.frc": "con.frc",
        "con.trq": "con.trq",
    },
    "Cartesian": {
        "x": "kin.pos",
        "y": "kin.pos",
        "z": "kin.pos",
        "pos": "kin.pos",
        "vel": "kin.vel",
        "velocity": "kin.vel",
        "acc": "kin.acc",
        "acceleration": "kin.acc",
        "force": "eff.frc",
        "tau": "eff.frc",
        "eff.frc": "eff.frc",
        "con.frc": "con.frc",
        "con.trq": "con.trq",
    },
    "Gimbal": {
        "theta": "kin.theta",
        "omega": "kin.omega",
        "alpha": "kin.alpha",
        "eff.trq": "eff.trq",
        "torque": "eff.trq",
        "con.frc": "con.frc",
        "con.trq": "con.trq",
    },
    "Weld": {
        "frc": "con.frc",
        "trq": "con.trq",
        "con.frc": "con.frc",
        "con.trq": "con.trq",
    },
}


@beartype
def _joint_sen_family(joint_type_name: str) -> str:
    if "Revolute" in joint_type_name:
        return "Revolute"
    if "Cartesian" in joint_type_name:
        return "Cartesian"
    if "Prismatic" in joint_type_name:
        return "Prismatic"
    if "Spherical" in joint_type_name:
        return "Spherical"
    if "Gimbal" in joint_type_name:
        return "Gimbal"
    if "Free" in joint_type_name:
        return "Free"
    if "Weld" in joint_type_name:
        return "Weld"
    return "Prismatic"


@beartype
def _sen_element(family: str, signal: str) -> str:
    table = _SIGNAL_TO_SEN_PATH.get(family, {})
    if signal not in table:
        raise KeyError(f"No sen path for {family}.{signal}")
    result = table[signal]
    return result


@beartype
def ensure(slx: Slx) -> None:
    ensure_plnt_input(slx)
    ensure_plant_output(slx)


@beartype
def ensure_plnt_input(slx: Slx) -> None:
    nu = slx.physical_plant.nu
    io = slx.child_bd(slx.plant_subsystem_name())
    io.ensure_time("t_clock", [40, 20, 70, 40], tag="t_plnt")
    if nu > 0:
        io.ensure_inport("u_plnt", [40, 80, 70, 94], dim=nu, sig_name="u_plnt")
        _ensure_actuator_selectors(slx)
    else:
        slx._comp_origin_y = 120


@beartype
def ensure_plant_output(slx: Slx) -> None:
    ny = max(len(slx.map_y_to_sensor), 1)
    ss = slx.plant_ss
    io = slx.children[slx.plant_subsystem_name()]
    _ensure_output_bus(slx)
    maps_right = _ensure_maps_ss(slx)
    fcn_right = _ensure_plant_output_fcn(slx, maps_right)
    out_x = fcn_right + 140
    io.ensure_outport("yhat_plnt", [out_x, 80, out_x + 30, 94], dim=ny)
    io.ensure_outport("t_plnt", [out_x, 140, out_x + 30, 154], dim=1)
    slx.matlab.eval(
        f"set_param('{ss}/yhat_plnt', 'Port', '1');\n"
        f"set_param('{ss}/t_plnt', 'Port', '2');\n"
    )
    _clear_legacy_workspace_bus_types(slx, bus_path=None)
    _flush_tows_left(slx)


@beartype
def _actuator_u_indices(slx: Slx) -> list[tuple[list[int], str]]:
    skip_ir = ideal_rotation_owned_unames(slx._mechanical_mechanism())
    by_comp: dict[str, list[int]] = {}
    order: list[str] = []
    for e in slx.physical_plant.map_u_to_actuator:
        if e.component in skip_ir:
            continue
        if e.component not in by_comp:
            order.append(e.component)
            by_comp[e.component] = []
        by_comp[e.component].append(int(e.u_index))
    result: list[tuple[list[int], str]] = []
    for name in order:
        result.append((by_comp[name], name))
    return result


@beartype
def _ensure_actuator_selectors(slx: Slx) -> None:
    nu = slx.physical_plant.nu
    if nu == 0:
        return
    y_last = 130
    for i, (idxs, comp_name) in enumerate(_actuator_u_indices(slx)):
        n_out = len(idxs)
        y0 = 130 + i * (50 + 10 * n_out)
        pos = [20, y0, 50, y0 + 20 + 10 * n_out]
        y_last = pos[3]
        tag = f"u_{comp_name}"
        bd = slx.children[slx.plant_subsystem_name()]
        bd.ensure_selector(
            f"Selector_u_{comp_name}",
            pos,
            input_port_width=nu,
            indices=[k + 1 for k in idxs],
            in_tag="u_plnt",
            out_tag=tag,
        )
    slx._comp_origin_y = int(y_last) + 80


@beartype
def _ensure_actuator_selector(slx: Slx, index: int, idxs: list[int], comp_name: str) -> None:
    nu = slx.physical_plant.nu
    sel_name = f"Selector_u_{comp_name}"
    n_out = len(idxs)
    y0 = 40 + 60 * index
    pos = [80, y0, 110, y0 + 20 + 10 * n_out]
    tag = f"u_{comp_name}"
    bd = slx.children[slx.plant_subsystem_name()]
    bd.ensure_selector(
        sel_name,
        pos,
        input_port_width=nu,
        indices=[k + 1 for k in idxs],
        in_tag="u_plnt",
        out_tag=tag,
    )


@beartype
def _sensed_joints(slx: Slx) -> list[Joint]:
    mech = slx._mechanical_mechanism()
    result = [j for j in list(mech.joint_dict.values()) if j.conf.sensed]
    return result


@beartype
def _ensure_sensor_gotos(slx: Slx) -> None:
    """Place Goto exactly in front of each component sen Outport and connect it."""
    specs: list[tuple[str, str]] = [
        (jnt.uname, f"sen_{jnt.uname}") for jnt in _sensed_joints(slx)
    ]
    for comp, _outport, tag in (
        list(sensed_body_ports(slx))
        + list(sensed_transform_sensor_ports(slx))
        + list(sensed_spring_damper_ports(slx))
        + list(sensed_contact_ports(slx))
        + list(sensed_idealrotation_ports(slx))
    ):
        specs.append((comp, tag))
    bd = slx.children[slx.plant_subsystem_name()]
    owned_field = field_owned_unames(slx._mechanical_mechanism())
    for comp, tag in specs:
        if comp in owned_field:
            slx.matlab.eval(
                f"sys = '{slx.plant_ss}';\n"
                f"fld = [sys '/Field'];\n"
                f"op = [fld '/sen_{comp}'];\n"
                f"py_has_src = ~isempty(find_system(op, 'SearchDepth', 0));\n"
                f"py_port_kind = 'Outport';\n"
                f"py_port_index = 1;\n"
                f"if py_has_src\n"
                f"  py_port_index = str2double(get_param(op, 'Port'));\n"
                f"  if isnan(py_port_index), py_port_index = 1; end\n"
                f"end"
            )
            if bool(slx.matlab.workspace["py_has_src"]):
                port_index = int(slx.matlab.workspace["py_port_index"])
                bd.ensure_goto("Field", "Outport", port_index, tag=tag, sig_name=tag)
            continue
        slx.matlab.eval(
            f"sys = '{slx.plant_ss}';\n"
            f"comp = [sys '/{comp}'];\n"
            f"py_has_comp = ~isempty(find_system(comp, 'SearchDepth', 0));\n"
            f"py_has_src = false;\n"
            f"py_port_kind = '';\n"
            f"py_port_index = 0;\n"
            f"if py_has_comp\n"
            f"  ph = get_param(comp, 'PortHandles');\n"
            f"  if ~isempty(ph.Outport)\n"
            f"    oi = 1;\n"
            f"    for i = 1:numel(ph.Outport)\n"
            f"      try\n"
            f"        if strcmp(get(ph.Outport(i), 'Name'), 'sen'), oi = i; break; end\n"
            f"      catch\n"
            f"      end\n"
            f"    end\n"
            f"    try, set(ph.Outport(oi), 'Name', 'sen'); catch, end\n"
            f"    py_has_src = true;\n"
            f"    py_port_kind = 'Outport';\n"
            f"    py_port_index = oi;\n"
            f"  elseif ~isempty(ph.RConn)\n"
            f"    try, set(ph.RConn(end), 'Name', 'sen'); catch, end\n"
            f"    py_has_src = true;\n"
            f"    py_port_kind = 'RConn';\n"
            f"    py_port_index = numel(ph.RConn);\n"
            f"  end\n"
            f"end\n"
        )
        if not bool(slx.matlab.workspace["py_has_comp"]):
            continue
        if not bool(slx.matlab.workspace["py_has_src"]):
            continue
        port_kind = str(slx.matlab.workspace["py_port_kind"])
        port_index = int(slx.matlab.workspace["py_port_index"])
        bd.ensure_goto(comp, port_kind, port_index, tag=tag, sig_name=tag)


@beartype
def _joint_family(slx: Slx, component: str) -> str:
    mech = slx._mechanical_mechanism()
    for jnt in list(mech.joint_dict.values()):
        if jnt.uname == component:
            return _joint_sen_family(type(jnt).__name__)
    raise KeyError(f"Unknown joint component '{component}'")


@beartype
def _kin_maps(slx: Slx) -> tuple[list[StateMapEntry], list[StateMapEntry], list[StateMapEntry]]:
    mdl = slx.physical_plant
    n_p = int(mdl.np)
    q_map: list[StateMapEntry] = []
    qd_map: list[StateMapEntry] = []
    qdd_map: list[StateMapEntry] = []
    i_p = 0
    i_v = 0
    for uname in mdl.map_comp_to_x:
        jnt = mdl.comp_dict[uname]
        if not isinstance(jnt, Joint):
            continue
        family = _joint_sen_family(type(jnt).__name__)
        nq = jnt.conf.np
        nv = jnt.conf.nv
        msk_m = jnt._nv_motion_mask()
        if family == "Revolute":
            q_sigs = ("theta",)
            qd_sigs = ("omega",)
            qdd_sigs = ("alpha",)
        elif family == "Prismatic":
            q_sigs = ("pos",)
            qd_sigs = ("vel",)
            qdd_sigs = ("acc",)
        elif family == "Free":
            q_sigs = ("pos",) * 3 + ("quat",) * 4
            qd_sigs = ("vel",) * 3 + ("omega",) * 3
            qdd_sigs = ("acc",) * 3 + ("alpha",) * 3
        elif family == "Spherical":
            q_sigs = ("quat",) * 4
            qd_sigs = ("omega",) * 3
            qdd_sigs = ("alpha",) * 3
        elif family == "Cartesian":
            q_sigs = ("pos",) * 3
            qd_sigs = ("vel",) * 3
            qdd_sigs = ("acc",) * 3
        elif family == "Gimbal":
            q_sigs = ("theta",) * 3
            qd_sigs = ("omega",) * 3
            qdd_sigs = ("alpha",) * 3
        elif family == "Weld":
            q_sigs = ()
            qd_sigs = ()
            qdd_sigs = ()
        else:
            q_sigs = tuple(f"q{k}" for k in range(nq))
            qd_sigs = tuple(f"qd{k}" for k in range(nv))
            qdd_sigs = tuple(f"qdd{k}" for k in range(nv))
        for k, sig in enumerate(q_sigs[:nq]):
            if msk_m.size == nq and bool(msk_m[k]):
                continue
            q_map.append(StateMapEntry(x_index=i_p, component=uname, signal=sig, axis=k))
            i_p += 1
        for k, sig in enumerate(qd_sigs[:nv]):
            if msk_m.size == nv and bool(msk_m[k]):
                continue
            qd_map.append(StateMapEntry(x_index=n_p + i_v, component=uname, signal=sig, axis=k))
            qdd_sig = qdd_sigs[k] if k < len(qdd_sigs) else f"qdd{k}"
            qdd_map.append(
                StateMapEntry(x_index=n_p + i_v, component=uname, signal=qdd_sig, axis=k)
            )
            i_v += 1
    return q_map, qd_map, qdd_map


@beartype
def _signal_vector_width(slx: Slx, family: str, signal: str) -> int:
    if family == "Free":
        widths = {
            "pos": 3,
            "vel": 3,
            "acc": 3,
            "quat": 4,
            "omega": 3,
            "alpha": 3,
            "quat_dot": 4,
        }
        result = int(widths.get(signal, 1))
        return result
    if family == "Spherical":
        widths = {"quat": 4, "omega": 3, "alpha": 3, "quat_dot": 4}
        result = int(widths.get(signal, 1))
        return result
    if family == "Cartesian":
        widths = {
            "vel": 3,
            "acc": 3,
            "velocity": 3,
            "acceleration": 3,
            "pos": 3,
            "x": 3,
            "y": 3,
            "z": 3,
        }
        result = int(widths.get(signal, 1))
        return result
    if family == "Gimbal":
        widths = {"theta": 3, "omega": 3, "alpha": 3}
        result = int(widths.get(signal, 1))
        return result
    return 1


@beartype
def _x_map_entries(slx: Slx) -> list[StateMapEntry]:
    q_map, qd_map, _qdd_map = _kin_maps(slx)
    entries: list[StateMapEntry] = []
    i = 0
    for e in q_map:
        entries.append(
            StateMapEntry(
                x_index=i,
                component=e.component,
                signal=e.signal,
                axis=e.axis,
            )
        )
        i += 1
    for e in qd_map:
        entries.append(
            StateMapEntry(
                x_index=i,
                component=e.component,
                signal=e.signal,
                axis=e.axis,
            )
        )
        i += 1
    return entries


_Q_TO_QD_SIGNAL: dict[str, str] = {
    "pos": "vel",
    "x": "vel",
    "y": "vel",
    "z": "vel",
    "theta": "omega",
}

_QDOT_SCRIPT = (
    "function qdot = fcn(q, w)\n"
    "q = q(:);\n"
    "w = w(:);\n"
    "b = w(1); c = w(2); d = w(3);\n"
    "M = [0, -b, -c, -d; b, 0, -d, c; c, d, 0, -b; d, -c, b, 0];\n"
    "qdot = 0.5 * M * q;\n"
    "end"
)


@beartype
def _xdot_map_entries(slx: Slx) -> list[StateMapEntry]:
    q_map, qd_map, qdd_map = _kin_maps(slx)
    qd_by: dict[str, list[StateMapEntry]] = {}
    for e in qd_map:
        qd_by.setdefault(e.component, []).append(e)
    entries: list[StateMapEntry] = []
    i = 0
    for e in q_map:
        if e.signal == "quat":
            ax = 0 if e.axis is None else int(e.axis)
            entries.append(
                StateMapEntry(
                    x_index=i,
                    component=e.component,
                    signal="quat_dot",
                    axis=ax,
                )
            )
            i += 1
            continue
        cands = qd_by.get(e.component, [])
        if len(cands) == 0:
            continue
        want = _Q_TO_QD_SIGNAL.get(e.signal)
        if want is not None:
            typed = [c for c in cands if c.signal == want]
            if len(typed) > 0:
                cands = typed
        ax = 0 if e.axis is None else int(e.axis)
        pick = None
        for c in cands:
            c_ax = 0 if c.axis is None else int(c.axis)
            if c_ax == ax:
                pick = c
                break
        if pick is None:
            pick = cands[min(ax, len(cands) - 1)]
        entries.append(
            StateMapEntry(
                x_index=i,
                component=pick.component,
                signal=pick.signal,
                axis=pick.axis,
            )
        )
        i += 1
    for e in qdd_map:
        entries.append(
            StateMapEntry(
                x_index=i,
                component=e.component,
                signal=e.signal,
                axis=e.axis,
            )
        )
        i += 1
    return entries


@beartype
def _y_map_entries(slx: Slx) -> list[StateMapEntry]:
    entries: list[StateMapEntry] = []
    for e in sorted(slx.map_y_to_sensor, key=lambda m: int(m.y_index)):
        entries.append(
            StateMapEntry(
                x_index=int(e.y_index),
                component=e.component,
                signal=e.signal,
                axis=e.axis,
            )
        )
    return entries


@beartype
def _sen_bus_path(slx: Slx, component: str, signal: str) -> str:
    family = _y_entry_family(slx, component)
    leaf = _sen_element(family, signal)
    result = f"sen_{component}.{leaf}"
    return result


@beartype
def _ensure_map_mux(
    slx: Slx,
    bd: BlockDiagram,
    entries: list[StateMapEntry],
    bus_name: str,
    mux_name: str,
    goto_tag: str,
    out_sig_name: str,
    origin_xy: tuple[int, int],
) -> int:
    g = slx._geom().block
    x0, y0 = origin_xy
    ordered = sorted(entries, key=lambda e: int(e.x_index))
    n = max(len(ordered), 1)

    def _signal_on_bus(component: str, signal: str) -> bool:
        family = _y_entry_family(slx, component)
        leaf = _sen_element(family, signal)
        mech = slx._mechanical_mechanism()
        for jnt in list(mech.joint_dict.values()):
            if jnt.uname != component and (jnt.name or "") != component:
                continue
            if leaf == "kin.alpha" and jnt.conf.need_acc_port:
                return True
            slist = jnt.gen_recdata_list()
            if len(slist) == 0:
                return False
            return bool(slist[0].has_sig(leaf))
        return False
    if len(ordered) == 0:
        const_name = f"{mux_name}_const"
        bd.ensure_constant(
            const_name,
            [x0 + 200, y0, x0 + 230, y0 + 30],
            f"zeros({n},1)",
        )
        bd.ensure_goto(
            const_name,
            "Outport",
            1,
            tag=goto_tag,
            sig_name=out_sig_name,
        )
        return x0 + 230
    unique_paths: list[str] = []
    path_seen: set[str] = set()
    qdot_fcn_done: set[str] = set()
    for e in ordered:
        if e.signal == "quat_dot":
            for sig in ("quat", "omega"):
                path = _sen_bus_path(slx, e.component, sig)
                if path not in path_seen:
                    path_seen.add(path)
                    unique_paths.append(path)
            continue
        if not _signal_on_bus(e.component, e.signal):
            continue
        path = _sen_bus_path(slx, e.component, e.signal)
        if path not in path_seen:
            path_seen.add(path)
            unique_paths.append(path)
    if len(unique_paths) < 1:
        const_name = f"{mux_name}_const"
        bd.ensure_constant(
            const_name,
            [x0 + 200, y0, x0 + 230, y0 + 30],
            f"zeros({n},1)",
        )
        bd.ensure_goto(
            const_name,
            "Outport",
            1,
            tag=goto_tag,
            sig_name=out_sig_name,
        )
        return x0 + 230
    sel_x = x0
    sel_h = g.bus_sel_h_per * max(len(unique_paths), 1) + 10
    sel_pos = [sel_x, y0, sel_x + g.bus_sel_w, y0 + sel_h]
    bd.ensure_bus_selector(
        bus_name,
        sel_pos,
        unique_paths,
        in_tag="sen",
        emit_goto=False,
    )
    axis_x = sel_x + g.bus_sel_w + g.chain_gap
    mux_x = axis_x + g.sel_w + g.chain_gap
    mux_pos_s = g.mux_pos(mux_x, y0, n)
    mux_pos = [int(float(p)) for p in mux_pos_s.strip("[]").split()]
    bd.ensure_mux(mux_name, mux_pos, n)
    bd.ensure_goto(mux_name, "Outport", 1, tag=goto_tag, sig_name=out_sig_name)
    path_to_port = {p: i + 1 for i, p in enumerate(unique_paths)}
    index0 = min(int(e.x_index) for e in ordered)
    inferred_axis: dict[str, int] = {}
    for e in ordered:
        mux_port = (int(e.x_index) - index0) + 1
        family = _y_entry_family(slx, e.component)
        if e.signal == "quat_dot":
            fcn_name = f"qdot_{e.component}"
            q_path = _sen_bus_path(slx, e.component, "quat")
            w_path = _sen_bus_path(slx, e.component, "omega")
            q_tag = f"q_{e.component}"
            w_tag = f"w_{e.component}"
            qdot_tag = f"qdot_{e.component}"
            if e.component not in qdot_fcn_done:
                cy_fcn = g.mux_port_center_y(y0, n, mux_port)
                bd.ensure_matlab_function(
                    fcn_name,
                    [axis_x, cy_fcn - 40, axis_x + 80, cy_fcn + 40],
                    inputs=["q", "w"],
                    outputs=["qdot"],
                    script=_QDOT_SCRIPT,
                    input_tags=[q_tag, w_tag],
                    output_tags=[qdot_tag],
                )
                bd.ensure_goto(bus_name, "Outport", path_to_port[q_path], tag=q_tag)
                bd.ensure_goto(bus_name, "Outport", path_to_port[w_path], tag=w_tag)
                qdot_fcn_done.add(e.component)
            ax = 0 if e.axis is None else int(e.axis)
            sel_idx = ax + 1
            sel_name = f"sel_{mux_name}_{mux_port}"
            cy = g.mux_port_center_y(y0, n, mux_port)
            sel_h_ax = g.sel_h
            sel_pos_ax = [
                axis_x + 100,
                cy - sel_h_ax // 2,
                axis_x + 100 + g.sel_w,
                cy + sel_h_ax // 2,
            ]
            bd.ensure_selector(
                sel_name,
                sel_pos_ax,
                4,
                [sel_idx],
                emit_from=False,
            )
            bd.ensure_from(sel_name, "Inport", 1, tag=qdot_tag)
            bd.ensure_line(f"{sel_name}/1", f"{mux_name}/{mux_port}")
            continue
        if not _signal_on_bus(e.component, e.signal):
            const_name = f"{mux_name}_nan_{mux_port}"
            cy = g.mux_port_center_y(y0, n, mux_port)
            bd.ensure_constant(
                const_name,
                [axis_x, cy - 15, axis_x + 40, cy + 15],
                "nan",
            )
            bd.ensure_line(f"{const_name}/1", f"{mux_name}/{mux_port}")
            continue
        path = _sen_bus_path(slx, e.component, e.signal)
        width = _signal_vector_width(slx, family, e.signal)
        bus_port = path_to_port[path]
        if width > 1:
            if e.axis is not None:
                sel_idx = int(e.axis) + 1
            else:
                inferred_axis[path] = inferred_axis.get(path, 0) + 1
                sel_idx = inferred_axis[path]
            sel_name = f"sel_{mux_name}_{mux_port}"
            cy = g.mux_port_center_y(y0, n, mux_port)
            sel_h_ax = g.sel_h
            sel_pos_ax = [
                axis_x,
                cy - sel_h_ax // 2,
                axis_x + g.sel_w,
                cy + sel_h_ax // 2,
            ]
            bd.ensure_selector(
                sel_name,
                sel_pos_ax,
                width,
                [sel_idx],
                emit_from=False,
            )
            bd.ensure_line(f"{bus_name}/{bus_port}", f"{sel_name}/1")
            bd.ensure_line(f"{sel_name}/1", f"{mux_name}/{mux_port}")
        else:
            bd.ensure_line(f"{bus_name}/{bus_port}", f"{mux_name}/{mux_port}")
    return mux_pos[2]


@beartype
def _ensure_maps_ss(slx: Slx) -> int:
    plant_bd = slx.children[slx.plant_subsystem_name()]
    if not isinstance(plant_bd, BlockDiagram):
        raise RuntimeError("plant subsystem is not a BlockDiagram")
    pg = slx._geom()
    g = pg.block
    mech_w = 0 if slx._layout_grid is None else int(slx._layout_grid.total_width())
    bus_x = int(getattr(slx, "_kin_right_x", mech_w + pg.sen_bus_gap))
    x0 = bus_x + pg.region_gap
    x_entries = _x_map_entries(slx)
    xd_entries = _xdot_map_entries(slx)
    n_row = max(len(x_entries), len(xd_entries), 1)
    row_h = g.mux_height(n_row) + 80
    maps_w = 225
    maps_h = 280
    pos = f"[{x0} 40 {x0 + maps_w} {40 + maps_h}]"
    plant_bd.ensure_subsystem("State Maps", pos)
    maps_bd = plant_bd.children["State Maps"]
    if not isinstance(maps_bd, BlockDiagram):
        raise RuntimeError("State Maps is not a BlockDiagram")
    maps_bd.ensure_inport("sen", [40, 40, 70, 54])
    origin_x = 160
    mux_right = _ensure_map_mux(
        slx,
        maps_bd,
        x_entries,
        "x_select",
        "x_mux",
        "x_plnt",
        "x_plant",
        (origin_x, 40),
    )
    mux_right = max(
        mux_right,
        _ensure_map_mux(
            slx,
            maps_bd,
            xd_entries,
            "xdot_select",
            "xdot_mux",
            "xdot_plnt",
            "xdot_plant",
            (origin_x, 40 + row_h),
        ),
    )
    out_x = mux_right + 220
    maps_bd.ensure_outport("x_plnt", [out_x, 40, out_x + 30, 54])
    maps_bd.ensure_outport("xdot_plnt", [out_x, 80, out_x + 30, 94])
    plant_bd.ensure_from("State Maps", "Inport", 1, tag="sen")
    plant_bd.ensure_goto("State Maps", "Outport", 1, tag="x_plnt", sig_name="x_plant")
    plant_bd.ensure_goto("State Maps", "Outport", 2, tag="xdot_plnt", sig_name="xdot_plant")
    _ensure_to_workspace(slx, "y_plnt", "y_plnt", 0, 0)
    result = x0 + maps_w
    return result


@beartype
def _ensure_plant_output_fcn(slx: Slx, maps_right: int) -> int:
    plant_bd = slx.children[slx.plant_subsystem_name()]
    if not isinstance(plant_bd, BlockDiagram):
        raise RuntimeError("plant subsystem is not a BlockDiagram")
    ny = max(len(slx.map_y_to_sensor), 1)
    script = (
        f"function [y_plnt, yhat_plnt] = fcn(t_plnt, x_plnt)\n"
        f"y_plnt = zeros({ny}, 1);\n"
        f"yhat_plnt = zeros({ny}, 1);\n"
        f"coder.extrinsic('plant_output');\n"
        f"yp = zeros({ny}, 1);\n"
        f"ym = zeros({ny}, 1);\n"
        f"[yp, ym] = plant_output(t_plnt, x_plnt);\n"
        f"y_plnt = reshape(double(yp), {ny}, 1);\n"
        f"yhat_plnt = reshape(double(ym), {ny}, 1);\n"
        f"end"
    )
    fw = 160
    fx = maps_right + 140
    plant_bd.ensure_matlab_function(
        "plant_output",
        [fx, 40, fx + fw, 140],
        inputs=["t_plnt", "x_plnt"],
        outputs=["y_plnt", "yhat_plnt"],
        script=script,
        input_tags=["t_plnt", "x_plnt"],
        output_tags=["y_plnt", "yhat_plnt"],
    )
    result = fx + fw
    return result


@beartype
def _y_entry_family(slx: Slx, component: str) -> str:
    mech = slx._mechanical_mechanism()
    for jnt in list(mech.joint_dict.values()):
        if jnt.uname == component or (jnt.name or "") == component:
            result = _joint_sen_family(type(jnt).__name__)
            return result
    return "Revolute"




@beartype
def _ensure_to_workspace(
    slx: Slx,
    var_name: str,
    goto_tag: str,
    x: int,
    y: int,
    save_format: str = "Timeseries",
) -> None:
    """Register a To Workspace sink; placement is left-column via ``_flush_tows_left``."""
    _ = x
    _ = y
    if not hasattr(slx, "_tows_queue"):
        slx._tows_queue = []
    for item in slx._tows_queue:
        if item[0] == var_name:
            return
    slx._tows_queue.append((var_name, goto_tag, save_format))


@beartype
def _flush_tows_left(slx: Slx) -> None:
    """Place ALL From→ToWS pairs on the rightmost column, stacked under Outport."""
    g = slx._geom().block
    queue = list(getattr(slx, "_tows_queue", []) or [])
    if len(queue) == 0:
        return
    ss = slx.plant_ss
    bd = slx.children[slx.plant_subsystem_name()]
    gap = g.from_to_ws_gap
    tw_ws = g.to_ws_w
    th_ws = g.to_ws_h
    row = g.row_h
    slx.matlab.eval(
        f"sys = '{ss}';\n"
        f"blks = find_system(sys, 'SearchDepth', 1, 'Type', 'Block');\n"
        f"maxx = -inf; out_bottom = 40;\n"
        f"for i = 1:numel(blks)\n"
        f"  nm = get_param(blks{{i}}, 'Name');\n"
        f"  if startsWith(nm, 'ToWS_') || endsWith(nm, '_ws')\n"
        f"    continue;\n"
        f"  end\n"
        f"  p = get_param(blks{{i}}, 'Position');\n"
        f"  maxx = max(maxx, p(3));\n"
        f"  if strcmp(get_param(blks{{i}}, 'BlockType'), 'Outport')\n"
        f"    out_bottom = max(out_bottom, p(4));\n"
        f"  end\n"
        f"end\n"
        f"if ~isfinite(maxx), maxx = 400; end\n"
        f"py_from_x = maxx + 40;\n"
        f"py_y0 = out_bottom + 40;"
    )
    from_x = int(float(slx.matlab.workspace["py_from_x"]))
    y0 = int(float(slx.matlab.workspace["py_y0"]))
    for i, (var_name, tag, fmt) in enumerate(queue):
        blk = f"ToWS_{var_name}"
        frm = f"From_{var_name}_ws"
        tw = bd.layout.goto_from_width(frm)
        y = y0 + i * row
        ws_x = from_x + tw + gap
        bd.ensure_to_workspace(
            blk,
            [ws_x, y, ws_x + tw_ws, y + th_ws],
            tag=tag,
            variable_name=var_name,
            save_format=fmt,
        )
    slx._tows_queue = []


@beartype
def _ensure_kin_workspace_sinks(slx: Slx, x_sink: int) -> None:
    _ = x_sink
    specs = (
        ("x_plnt", "x_plnt"),
        ("xdot_plnt", "xdot_plnt"),
    )
    for var_name, tag in specs:
        _ensure_to_workspace(slx, var_name, tag, 0, 0)


@beartype
def _ensure_output_bus(slx: Slx) -> None:
    pg = slx._geom()
    signal_names = [f"sen_{jnt.uname}" for jnt in _sensed_joints(slx)]
    for _comp, _outport, tag in (
        list(sensed_body_ports(slx))
        + list(sensed_transform_sensor_ports(slx))
        + list(sensed_spring_damper_ports(slx))
        + list(sensed_contact_ports(slx))
        + list(sensed_idealrotation_ports(slx))
    ):
        signal_names.append(tag)
    mech_w = 0 if slx._layout_grid is None else int(slx._layout_grid.total_width())
    bus_root_x = mech_w + pg.sen_bus_gap
    slx._kin_right_x = bus_root_x
    bus_bd = slx.child_bd(slx.plant_subsystem_name())
    bus_bd.ensure_bus_creator(
        "output_bus",
        signal_names,
        x=bus_root_x,
        y=40,
        tag="sen",
        emit_goto=True,
        input_tags=signal_names,
        out_sig_name="sen",
    )
    bus_path = bus_bd.block_path("output_bus")
    _ensure_ss_tows(slx, bus_root_x)
    _ensure_to_workspace(slx, "sen", "sen", 0, 0, save_format="Timeseries")

    _clear_legacy_workspace_bus_types(slx, bus_path=bus_path)
    slx.matlab.eval(
        f"if strcmp(get_param('{slx.name}', 'BlockDiagramType'), 'model')\n"
        f"  set_param('{slx.name}', 'SimMechanicsOpenEditorOnUpdate', "
        f"'{'on' if slx.gui else 'off'}');\n"
        f"end"
    )


@beartype
def _ensure_ss_tows(slx: Slx, out_x: int) -> None:
    _ = out_x
    _ensure_to_workspace(slx, "t_plnt", "t_plnt", 0, 0)
    _ensure_to_workspace(slx, "x_plnt", "x_plnt", 0, 0)
    _ensure_to_workspace(slx, "xdot_plnt", "xdot_plnt", 0, 0)
    if slx.physical_plant.nu <= 0:
        return
    _ensure_to_workspace(slx, "u_plnt", "u_plnt", 0, 0)


@beartype
def _clear_legacy_workspace_bus_types(slx: Slx, bus_path: str | None = None) -> None:
    ss = slx.plant_ss
    paths = [ss]
    if bus_path:
        paths.append(bus_path)
    out_blk = f"{ss}/yhat_plnt"
    paths.append(out_blk)
    for path in paths:
        esc = path.replace("'", "''")
        slx.matlab.eval(
            f"try\n"
            f"  if ~isempty(find_system('{esc}', 'SearchDepth', 0))\n"
            f"    dt = get_param('{esc}', 'OutDataTypeStr');\n"
            f"    if startsWith(dt, 'Bus:')\n"
            f"      set_param('{esc}', 'OutDataTypeStr', 'Inherit: auto');\n"
            f"    end\n"
            f"  end\n"
            f"catch\n"
            f"end"
        )

