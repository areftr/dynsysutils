from pymatlabutils.simulink.blockdiagram import BlockDiagram

from dynsysutils.physeng.simscape.model.cl_shells import (
    TIME_SCHEDULED,
    _FS,
    ts_in,
    ts_out,
    use_zoh_in,
    use_zoh_out,
)
from dynsysutils.physeng.simscape.model.plant import _mechanical_mechanism
from dynsysutils.physeng.simscape.model.plant_iomap import (
    _joint_sen_family,
    _sen_element,
)
from beartype import beartype
from pymatlabutils.simulink.slx import Slx


@beartype
def _ensure_sampling_subsystem(
    slx: Slx,
    path: str,
    in_name: str,
    out_name: str,
    dim: int,
    ts: float,
    use_zoh: bool,
    flag_var: str,
) -> None:
    """Variant Subsystem: Continuous = wire, Discrete = ZOH (inactive path compiled out)."""
    choice = "Discrete" if use_zoh else "Continuous"
    parent = path.rsplit("/", 1)[0]
    name = path.rsplit("/", 1)[-1]
    _ = choice
    slx.matlab.eval(
        f"need_rebuild = {int(slx.force_rebuild)};\n"
        f"if isempty(find_system('{parent}', 'SearchDepth', 1, {_FS}, "
        f"'Name', '{name}'))\n"
        f"  need_rebuild = 1;\n"
        f"elseif ~strcmp(get_param('{path}', 'BlockType'), 'SubSystem') || "
        f"isempty(find_system('{path}', 'SearchDepth', 1, {_FS}, "
        f"'Name', 'Continuous'))\n"
        f"  need_rebuild = 1;\n"
        f"end\n"
        f"if need_rebuild\n"
        f"  if ~isempty(find_system('{parent}', 'SearchDepth', 1, {_FS}, "
        f"'Name', '{name}'))\n"
        f"    delete_block('{path}');\n"
        f"  end\n"
        f"  add_block('simulink/Ports & Subsystems/Variant Subsystem', '{path}', "
        f"'Position', [80 70 180 160]);\n"
        f"  old = find_system('{path}', 'SearchDepth', 1, {_FS}, 'Type', 'Block');\n"
        f"  for i = 1:numel(old)\n"
        f"    if ~strcmp(old{{i}}, '{path}')\n"
        f"      delete_block(old{{i}});\n"
        f"    end\n"
        f"  end\n"
        f"  add_block('simulink/Sources/In1', '{path}/{in_name}', "
        f"'Position', [20 100 50 120]);\n"
        f"  add_block('simulink/Sinks/Out1', '{path}/{out_name}', "
        f"'Position', [320 100 350 120]);\n"
        f"  add_block('built-in/Subsystem', '{path}/Continuous', "
        f"'Position', [120 40 220 100]);\n"
        f"  add_block('built-in/Subsystem', '{path}/Discrete', "
        f"'Position', [120 120 220 180]);\n"
        f"  Simulink.SubSystem.deleteContents('{path}/Continuous');\n"
        f"  add_block('simulink/Sources/In1', '{path}/Continuous/{in_name}', "
        f"'Position', [20 40 50 60]);\n"
        f"  add_block('simulink/Sinks/Out1', '{path}/Continuous/{out_name}', "
        f"'Position', [160 40 190 60]);\n"
        f"  add_line('{path}/Continuous', '{in_name}/1', '{out_name}/1', "
        f"'autorouting', 'on');\n"
        f"  Simulink.SubSystem.deleteContents('{path}/Discrete');\n"
        f"  add_block('simulink/Sources/In1', '{path}/Discrete/{in_name}', "
        f"'Position', [20 40 50 60]);\n"
        f"  add_block('simulink/Sinks/Out1', '{path}/Discrete/{out_name}', "
        f"'Position', [220 40 250 60]);\n"
        f"  add_block('simulink/Discrete/Zero-Order Hold', '{path}/Discrete/zoh', "
        f"'Position', [100 35 130 65]);\n"
        f"  add_line('{path}/Discrete', '{in_name}/1', 'zoh/1', 'autorouting', 'on');\n"
        f"  add_line('{path}/Discrete', 'zoh/1', '{out_name}/1', 'autorouting', 'on');\n"
        f"  set_param('{path}', 'VariantControlMode', 'expression');\n"
        f"  set_param('{path}/Continuous', 'VariantControl', '{flag_var} == 0');\n"
        f"  set_param('{path}/Discrete', 'VariantControl', '{flag_var} == 1');\n"
        f"end\n"
        f"set_param('{path}/{in_name}', 'PortDimensions', '{dim}');\n"
        f"set_param('{path}/{out_name}', 'PortDimensions', '{dim}');\n"
        f"set_param('{path}/Continuous/{in_name}', 'PortDimensions', '{dim}');\n"
        f"set_param('{path}/Continuous/{out_name}', 'PortDimensions', '{dim}');\n"
        f"set_param('{path}/Discrete/{in_name}', 'PortDimensions', '{dim}');\n"
        f"set_param('{path}/Discrete/{out_name}', 'PortDimensions', '{dim}');\n"
        f"set_param('{path}/Discrete/zoh', 'SampleTime', '{ts}');\n"
        f"set_param('{path}/Continuous', 'VariantControl', '{flag_var} == 0');\n"
        f"set_param('{path}/Discrete', 'VariantControl', '{flag_var} == 1');\n"
        f"assignin('base', '{flag_var}', {1 if use_zoh else 0});"
    )
    _ = choice


@beartype
def ensure_cl_timescheduledplant(slx: Slx) -> None:
    bd = slx.name
    ts = f"{bd}/{TIME_SCHEDULED}"
    nu = max(slx.nu, 1)
    ny = max(slx.ny, 1)
    t_in = ts_in(slx)
    t_out = ts_out(slx)
    root = slx.dir.as_posix()
    plant = slx.plant_bd_name
    slx.matlab.eval(
        f"if isempty(find_system('{bd}', 'SearchDepth', 1, {_FS}, "
        f"'Name', '{TIME_SCHEDULED}'))\n"
        f"  add_block('built-in/Subsystem', '{ts}', 'Position', [360 60 720 280]);\n"
        f"end\n"
        f"if {int(slx.force_rebuild)}\n"
        f"  Simulink.SubSystem.deleteContents('{ts}');\n"
        f"end\n"
        f"if ~isempty(find_system('{ts}', 'SearchDepth', 1, {_FS}, 'Name', 'input')) "
        f"&& isempty(find_system('{ts}', 'SearchDepth', 1, {_FS}, 'Name', 'u_ctrl'))\n"
        f"  set_param('{ts}/input', 'Name', 'u_ctrl');\n"
        f"end\n"
        f"if ~isempty(find_system('{ts}', 'SearchDepth', 1, {_FS}, 'Name', 'u_plnt')) "
        f"&& isempty(find_system('{ts}', 'SearchDepth', 1, {_FS}, 'Name', 'u_ctrl'))\n"
        f"  set_param('{ts}/u_plnt', 'Name', 'u_ctrl');\n"
        f"end\n"
        f"if isempty(find_system('{ts}', 'SearchDepth', 1, {_FS}, 'Name', 'u_ctrl'))\n"
        f"  add_block('simulink/Sources/In1', '{ts}/u_ctrl', "
        f"'Position', [20 100 50 120]);\n"
        f"end\n"
        f"if ~isempty(find_system('{ts}', 'SearchDepth', 1, {_FS}, 'Name', 'output')) "
        f"&& isempty(find_system('{ts}', 'SearchDepth', 1, {_FS}, 'Name', 'y_plnt_meas'))\n"
        f"  set_param('{ts}/output', 'Name', 'y_plnt_meas');\n"
        f"end\n"
        f"if ~isempty(find_system('{ts}', 'SearchDepth', 1, {_FS}, 'Name', 'y_meas')) "
        f"&& isempty(find_system('{ts}', 'SearchDepth', 1, {_FS}, 'Name', 'y_plnt_meas'))\n"
        f"  set_param('{ts}/y_meas', 'Name', 'y_plnt_meas');\n"
        f"end\n"
        f"if isempty(find_system('{ts}', 'SearchDepth', 1, {_FS}, 'Name', 'y_plnt_meas'))\n"
        f"  add_block('simulink/Sinks/Out1', '{ts}/y_plnt_meas', "
        f"'Position', [620 80 650 100]);\n"
        f"end\n"
        f"if isempty(find_system('{ts}', 'SearchDepth', 1, {_FS}, 'Name', 't_meas'))\n"
        f"  add_block('simulink/Sinks/Out1', '{ts}/t_meas', "
        f"'Position', [620 160 650 180]);\n"
        f"end\n"
        f"set_param('{ts}/u_ctrl', 'PortDimensions', '{nu}');\n"
        f"set_param('{ts}/y_plnt_meas', 'PortDimensions', '{ny}');\n"
        f"set_param('{ts}/t_meas', 'PortDimensions', '1');\n"
        f"set_param('{ts}/y_plnt_meas', 'Port', '1');\n"
        f"set_param('{ts}/t_meas', 'Port', '2');\n"
        f"for nm = {{'y_select', 'y_mux', 'y_const', 'plant_y_term'}}\n"
        f"  bl = find_system('{ts}', 'SearchDepth', 1, {_FS}, 'Name', nm{{1}});\n"
        f"  if ~isempty(bl), delete_block(bl{{1}}); end\n"
        f"end\n"
        f"plantAbs = fullfile('{root}', '{plant}.slx');\n"
        f"if ~bdIsLoaded('{plant}')\n"
        f"  if exist(plantAbs, 'file')\n"
        f"    load_system(plantAbs);\n"
        f"  else\n"
        f"    error('Integrated: plant BD missing: %s', plantAbs);\n"
        f"  end\n"
        f"end\n"
        f"old_plant = find_system('{ts}', 'SearchDepth', 1, {_FS}, 'Name', 'Plant');\n"
        f"if ~isempty(old_plant)\n"
        f"  bt = get_param(old_plant{{1}}, 'BlockType');\n"
        f"  if ~strcmp(bt, 'SubSystem')\n"
        f"    delete_block(old_plant{{1}});\n"
        f"  else\n"
        f"    try\n"
        f"      rs = get_param(old_plant{{1}}, 'ReferencedSubsystem');\n"
        f"      if isempty(rs), delete_block(old_plant{{1}}); end\n"
        f"    catch\n"
        f"      delete_block(old_plant{{1}});\n"
        f"    end\n"
        f"  end\n"
        f"end\n"
        f"if isempty(find_system('{ts}', 'SearchDepth', 1, {_FS}, 'Name', 'Plant'))\n"
        f"  add_block('simulink/Ports & Subsystems/Subsystem Reference', '{ts}/Plant', "
        f"'Position', [360 70 500 180]);\n"
        f"end\n"
        f"set_param('{ts}/Plant', 'ReferencedSubsystem', '{plant}');"
    )
    act_script = (
        f"'function uhat_ctrl = fcn(t_ctrl, u_ctrl)' newline "
        f"'uhat_ctrl = zeros({nu}, 1);' newline "
        f"'coder.extrinsic(''plant_actuate'');' newline "
        f"'uh = zeros({nu}, 1);' newline "
        f"'uh = plant_actuate(t_ctrl, u_ctrl);' newline "
        f"'uhat_ctrl = reshape(double(uh), {nu}, 1);' newline "
        f"'end'"
    )
    slx.matlab.eval(
        f"if isempty(find_system('{ts}', 'SearchDepth', 1, {_FS}, 'Name', 't_act_clock'))\n"
        f"  add_block('simulink/Sources/Clock', '{ts}/t_act_clock', 'Position', [20 40 50 60]);\n"
        f"end\n"
        f"if isempty(find_system('{ts}', 'SearchDepth', 1, {_FS}, 'Name', 'Actuate Function Wrapper'))\n"
        f"  add_block('simulink/User-Defined Functions/MATLAB Function', "
        f"'{ts}/Actuate Function Wrapper', 'Position', [90 70 190 140]);\n"
        f"end\n"
        f"cfg = get_param('{ts}/Actuate Function Wrapper', 'MATLABFunctionConfiguration');\n"
        f"cfg.FunctionScript = [{act_script}];\n"
        f"if isempty(find_system('{ts}', 'SearchDepth', 1, {_FS}, 'Name', 'ToWS_uhat_ctrl'))\n"
        f"  add_block('simulink/Sinks/To Workspace', '{ts}/ToWS_uhat_ctrl', "
        f"'VariableName', 'uhat_ctrl', 'SaveFormat', 'Timeseries', 'Position', [220 20 290 45]);\n"
        f"end\n"
        f"if isempty(find_system('{ts}', 'SearchDepth', 1, {_FS}, 'Name', 'ToWS_yhat_plnt'))\n"
        f"  add_block('simulink/Sinks/To Workspace', '{ts}/ToWS_yhat_plnt', "
        f"'VariableName', 'yhat_plnt', 'SaveFormat', 'Timeseries', 'Position', [520 20 590 45]);\n"
        f"end"
    )
    _ensure_sampling_subsystem(slx, 
        f"{ts}/Input Sampling",
        in_name="uhat_ctrl",
        out_name="u_plnt",
        dim=nu,
        ts=t_in,
        use_zoh=use_zoh_in(slx),
        flag_var="simscape_use_zoh_in",
    )
    _ensure_sampling_subsystem(slx, 
        f"{ts}/Output Sampling",
        in_name="yhat_plnt",
        out_name="y_plnt_meas",
        dim=ny,
        ts=t_out,
        use_zoh=use_zoh_out(slx),
        flag_var="simscape_use_zoh_out",
    )
    _ensure_sampling_subsystem(slx, 
        f"{ts}/Time Sampling",
        in_name="t_plnt",
        out_name="t_meas",
        dim=1,
        ts=t_out,
        use_zoh=use_zoh_out(slx),
        flag_var="simscape_use_zoh_out",
    )
    slx.matlab.eval(
        f"set_param('{ts}/Input Sampling', 'Position', [220 70 320 160]);\n"
        f"set_param('{ts}/Output Sampling', 'Position', [540 50 640 140]);\n"
        f"set_param('{ts}/Time Sampling', 'Position', [540 160 640 250]);"
    )
    bd_ts = BlockDiagram(path=ts, matlab=slx.matlab)
    bd_ts.ensure_line("t_act_clock/1", "Actuate Function Wrapper/1")
    bd_ts.ensure_line("u_ctrl/1", "Actuate Function Wrapper/2")
    bd_ts.ensure_line("Actuate Function Wrapper/1", "Input Sampling/1")
    bd_ts.ensure_line("Actuate Function Wrapper/1", "ToWS_uhat_ctrl/1")
    bd_ts.ensure_line("Input Sampling/1", "Plant/1")
    bd_ts.ensure_line("Plant/1", "Output Sampling/1")
    bd_ts.ensure_line("Plant/1", "ToWS_yhat_plnt/1")
    bd_ts.ensure_line("Output Sampling/1", "y_plnt_meas/1")
    bd_ts.ensure_line("Plant/2", "Time Sampling/1")
    bd_ts.ensure_line("Time Sampling/1", "t_meas/1")


@beartype
def _sensor_output_signals(slx: Slx) -> list[str]:
    if slx.physical_plant is None:
        return []
    mech = _mechanical_mechanism(slx.physical_plant)
    ordered = sorted(slx.map_y_to_sensor, key=lambda e: int(e.y_index))
    signals: list[str] = []
    for entry in ordered:
        family = "Revolute"
        for jnt in list(mech.joint_dict.values()):
            if jnt.uname == entry.component or (jnt.name or "") == entry.component:
                family = _joint_sen_family(type(jnt).__name__)
                break
        leaf = _sen_element(family, entry.signal)
        signals.append(f"sen_{entry.component}.{leaf}")
    return signals


@beartype
def _ensure_sen_output_select(slx: Slx, parent: str, ny: int) -> int:
    signals = _sensor_output_signals(slx)
    n_y = len(signals)
    _ = ny
    if n_y == 0:
        slx.matlab.eval(
            f"ys = find_system('{parent}', 'SearchDepth', 1, {_FS}, 'Name', 'y_select');\n"
            f"if ~isempty(ys), delete_block(ys{{1}}); end\n"
            f"ym = find_system('{parent}', 'SearchDepth', 1, {_FS}, 'Name', 'y_mux');\n"
            f"if ~isempty(ym), delete_block(ym{{1}}); end"
        )
        return 0
    sel_h = 40 + 28 * n_y
    out_signals = ",".join(signals)
    slx.matlab.eval(
        f"if isempty(find_system('{parent}', 'SearchDepth', 1, {_FS}, "
        f"'Name', 'y_select'))\n"
        f"  add_block('simulink/Signal Routing/Bus Selector', '{parent}/y_select', "
        f"'Position', [400 40 415 {40 + sel_h}]);\n"
        f"end\n"
        f"set_param('{parent}/y_select', 'OutputSignals', '{out_signals}');\n"
        f"set_param('{parent}/y_select', 'Position', [400 40 415 {40 + sel_h}]);"
    )
    if n_y > 1:
        slx.matlab.eval(
            f"if isempty(find_system('{parent}', 'SearchDepth', 1, {_FS}, "
            f"'Name', 'y_mux'))\n"
            f"  add_block('simulink/Signal Routing/Mux', '{parent}/y_mux', "
            f"'Inputs', '{n_y}', 'Position', [440 40 455 {40 + sel_h}]);\n"
            f"end\n"
            f"set_param('{parent}/y_mux', 'Inputs', '{n_y}');\n"
            f"set_param('{parent}/y_mux', 'Position', [440 40 455 {40 + sel_h}]);"
        )
        for k in range(1, n_y + 1):
            BlockDiagram(path=parent, matlab=slx.matlab).ensure_line(f"y_select/{k}", f"y_mux/{k}")
    return n_y

