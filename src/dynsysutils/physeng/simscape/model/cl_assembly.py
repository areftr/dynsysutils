from pymatlabutils.simulink.blockdiagram import BlockDiagram

from dynsysutils.physeng.simscape.model.cl_shells import (
    TIME_SCHEDULED,
    _FS,
    n_ctrl,
    use_discrete_ctrl_update,
)
from beartype import beartype
from pymatlabutils.simulink.slx import Slx


@beartype
def ensure_cl_assembly(slx: Slx) -> None:
    _wire(slx)
    _add_ctrl_workspace_sinks(slx)
    _remove_toplevel_outports(slx)
    _configure_alg_loop_resolution(slx)


@beartype
def _configure_alg_loop_resolution(slx: Slx) -> None:
    bd = slx.name
    slx.matlab.eval(
        f"set_param('{bd}', 'ModelReferenceMinAlgLoopOccurrences', 'on');\n"
        f"if ~isempty(find_system('{bd}', 'SearchDepth', 1, {_FS}, "
        f"'Name', 'Controller'))\n"
        f"  set_param('{bd}/Controller', 'TreatAsAtomicUnit', 'off');\n"
        f"end\n"
        f"if ~isempty(find_system('{bd}', 'SearchDepth', 1, {_FS}, "
        f"'Name', '{TIME_SCHEDULED}'))\n"
        f"  set_param('{bd}/{TIME_SCHEDULED}', 'TreatAsAtomicUnit', 'off');\n"
        f"end"
    )


@beartype
def _wire(slx: Slx) -> None:
    bd = slx.name
    plant = TIME_SCHEDULED
    root = BlockDiagram(path=bd, matlab=slx.matlab)
    root.remove_block("y_memory")
    root.ensure_boundary_line("Controller", 1, plant, 1)
    root.ensure_boundary_line(plant, 1, "Controller", 1)
    root.ensure_boundary_line(plant, 2, "Controller", 2)


@beartype
def _remove_toplevel_outports(slx: Slx) -> None:
    bd = slx.name
    slx.matlab.eval(
        f"outs = find_system('{bd}', 'SearchDepth', 1, {_FS}, 'BlockType', 'Outport');\n"
        f"for i = 1:numel(outs)\n"
        f"  delete_block(outs{{i}});\n"
        f"end\n"
        f"if ~isempty(find_system('{bd}', 'SearchDepth', 1, {_FS}, "
        f"'Name', 'ToWS_y_ctrl'))\n"
        f"  delete_block('{bd}/ToWS_y_ctrl');\n"
        f"end\n"
        f"if ~isempty(find_system('{bd}', 'SearchDepth', 1, {_FS}, "
        f"'Name', 'ToWS_u_ctrl'))\n"
        f"  delete_block('{bd}/ToWS_u_ctrl');\n"
        f"end"
    )


@beartype
def _add_ctrl_workspace_sinks(slx: Slx) -> None:
    bd = slx.name
    ctrl = f"{bd}/Controller"
    n = n_ctrl(slx)
    slx.matlab.eval(
        f"if ~isempty(find_system('{ctrl}', 'SearchDepth', 1, {_FS}, "
        f"'Name', 'ToWS_y_ctrl'))\n"
        f"  delete_block('{ctrl}/ToWS_y_ctrl');\n"
        f"end"
    )
    slx._ctrl_tows_queue = []
    _ctrl_tow_from_goto(slx, 
        ctrl,
        src_block="y_plnt_meas",
        src_port=1,
        tag="y_plnt_meas",
        tows_name="ToWS_y_plnt_meas",
        var_name="y_plnt_meas",
        tows_pos="[0 0 0 0]",
    )
    _ctrl_tow_from_goto(slx, 
        ctrl,
        src_block="Controller Function Wrapper",
        src_port=1,
        tag="u_ctrl",
        tows_name="ToWS_u_ctrl",
        var_name="u_ctrl",
        tows_pos="[0 0 0 0]",
    )
    _ctrl_tow_from_goto(slx, 
        ctrl,
        src_block="t_clock",
        src_port=1,
        tag="t_ctrl",
        tows_name="ToWS_t_ctrl",
        var_name="t_ctrl",
        tows_pos="[0 0 0 0]",
    )
    if n > 0 and not use_discrete_ctrl_update(slx):
        _ctrl_tow_from_goto(slx, 
            ctrl,
            src_block="x_integrator",
            src_port=1,
            tag="x_ctrl",
            tows_name="ToWS_x_ctrl",
            var_name="x_ctrl",
            tows_pos="[0 0 0 0]",
        )
        _ctrl_tow_from_goto(slx, 
            ctrl,
            src_block="Controller Function Wrapper",
            src_port=2,
            tag="xdot_ctrl",
            tows_name="ToWS_xdot_ctrl",
            var_name="xdot_ctrl",
            tows_pos="[0 0 0 0]",
        )
    _flush_ctrl_tows_left(slx)


@beartype
def _ctrl_tow_from_goto(
    slx: Slx,
    ctrl: str,
    src_block: str,
    src_port: int,
    tag: str,
    tows_name: str,
    var_name: str,
    tows_pos: str,
) -> None:
    """Goto after source; From+ToWS placed later by ``_flush_ctrl_tows_left``."""
    _ = tows_pos
    bd = BlockDiagram(path=ctrl, matlab=slx.matlab)
    bd.ensure_goto(src_block, "Outport", src_port, tag=tag, sig_name=None)
    if not hasattr(slx, "_ctrl_tows_queue"):
        slx._ctrl_tows_queue = []
    for item in slx._ctrl_tows_queue:
        if item[0] == var_name:
            return
    slx._ctrl_tows_queue.append((var_name, tag, tows_name))


@beartype
def _flush_ctrl_tows_left(slx: Slx) -> None:
    from pymatlabutils.simulink.layout_geom import DEFAULT_LAYOUT

    g = DEFAULT_LAYOUT
    queue = list(getattr(slx, "_ctrl_tows_queue", []) or [])
    if len(queue) == 0:
        return
    ctrl = f"{slx.name}/Controller"
    bd = BlockDiagram(path=ctrl, matlab=slx.matlab)
    gap = g.from_to_ws_gap
    tw_ws = g.to_ws_w
    th_ws = g.to_ws_h
    row = g.row_h
    slx.matlab.eval(
        f"sys = '{ctrl}';\n"
        f"allb = find_system(sys, 'SearchDepth', 1, 'Type', 'Block');\n"
        f"maxx = -inf; out_bottom = 40;\n"
        f"for i = 1:numel(allb)\n"
        f"  nm = get_param(allb{{i}}, 'Name');\n"
        f"  if startsWith(nm, 'ToWS_') || endsWith(nm, '_ws'), continue; end\n"
        f"  p = get_param(allb{{i}}, 'Position');\n"
        f"  maxx = max(maxx, p(3));\n"
        f"  if strcmp(get_param(allb{{i}}, 'BlockType'), 'Outport')\n"
        f"    out_bottom = max(out_bottom, p(4));\n"
        f"  end\n"
        f"end\n"
        f"if ~isfinite(maxx), maxx = 400; end\n"
        f"py_from_x = maxx + 40;\n"
        f"py_y0 = out_bottom + 40;"
    )
    from_x = int(float(slx.matlab.workspace["py_from_x"]))
    y0 = int(float(slx.matlab.workspace["py_y0"]))
    for i, (var_name, tag, tows_name) in enumerate(queue):
        frm = f"From_{var_name}_ws"
        tw = bd.layout.goto_from_width(frm)
        y = y0 + i * row
        ws_x = from_x + tw + gap
        bd.ensure_to_workspace(
            tows_name,
            [ws_x, y, ws_x + tw_ws, y + th_ws],
            tag=tag,
            variable_name=var_name,
            save_format="Timeseries",
        )
    slx._ctrl_tows_queue = []

