from dynsysutils.physeng.simscape.model.cl_shells import (
    _FS,
    n_ctrl,
    n_x0_ctrl,
    ts_ctrl,
    use_discrete_ctrl_update,
)
from beartype import beartype
from pymatlabutils.simulink.slx import Slx


@beartype
def ensure_cl_controller(slx: Slx) -> None:
    bd = slx.name
    n = n_ctrl(slx)
    nu = max(slx.nu, 1)
    ny = max(slx.ny, 1)
    x0_ic = slx._x0_ctrl_str
    stale = (
        f"~isempty(find_system('{bd}', 'SearchDepth', 1, {_FS}, 'Name', 'Controller')) && "
        f"isempty(find_system('{bd}/Controller', 'SearchDepth', 1, {_FS}, 'Name', 't_meas'))"
    )
    slx.matlab.eval(
        f"if {int(slx.force_rebuild)} || ({stale})\n"
        f"  if ~isempty(find_system('{bd}', 'SearchDepth', 1, {_FS}, "
        f"'Name', 'Controller'))\n"
        f"    delete_block('{bd}/Controller');\n"
        f"  end\n"
        f"end"
    )
    if use_discrete_ctrl_update(slx):
        ts_c = ts_ctrl(slx)
        n_x0 = n_x0_ctrl(slx)
        fcn_script = (
            f"'function u_ctrl = fcn(t_run, y_plnt_meas, t_meas)' newline "
            f"'u_ctrl = zeros({nu}, 1);' newline "
            f"'x_ctrl = zeros({n_x0}, 1);' newline "
            f"'x_ctrl(:) = {x0_ic};' newline "
            f"'coder.extrinsic(''controller'');' newline "
            f"'u_tmp = zeros({nu}, 1);' newline "
            f"'[u_tmp, ~] = controller(t_run, y_plnt_meas, t_meas, x_ctrl);' newline "
            f"'u_ctrl = reshape(double(u_tmp), {nu}, 1);' newline "
            f"'end'"
        )
        slx.matlab.eval(
            f"if isempty(find_system('{bd}', 'SearchDepth', 1, {_FS}, 'Name', 'Controller')) "
            f"|| isempty(find_system('{bd}/Controller', 'SearchDepth', 1, {_FS}, "
            f"'Name', 'Controller Function Wrapper'))\n"
            f"  if isempty(find_system('{bd}', 'SearchDepth', 1, {_FS}, 'Name', 'Controller'))\n"
            f"    add_block('built-in/Subsystem', '{bd}/Controller', "
            f"'Position', [40 80 280 240]);\n"
            f"  end\n"
            f"  try, add_block('simulink/Sources/In1', '{bd}/Controller/y_plnt_meas', "
            f"'Position', [20 80 50 100]); catch, end\n"
            f"  try, add_block('simulink/Sources/In1', '{bd}/Controller/t_meas', "
            f"'Position', [20 120 50 140]); catch, end\n"
            f"  try, add_block('simulink/Sinks/Out1', '{bd}/Controller/u_ctrl', "
            f"'Position', [420 80 450 100]); catch, end\n"
            f"  add_block('simulink/Sources/Clock', "
            f"'{bd}/Controller/t_clock', 'Position', [20 20 50 40]);\n"
            f"  add_block('simulink/User-Defined Functions/MATLAB Function', "
            f"'{bd}/Controller/Controller Function Wrapper', "
            f"'Position', [180 70 320 150]);\n"
            f"  cfg = get_param('{bd}/Controller/Controller Function Wrapper', "
            f"'MATLABFunctionConfiguration');\n"
            f"  cfg.FunctionScript = [{fcn_script}];\n"
            f"  add_line('{bd}/Controller', 't_clock/1', "
            f"'Controller Function Wrapper/1', 'autorouting', 'on');\n"
            f"  add_line('{bd}/Controller', 'y_plnt_meas/1', "
            f"'Controller Function Wrapper/2', 'autorouting', 'on');\n"
            f"  add_line('{bd}/Controller', 't_meas/1', "
            f"'Controller Function Wrapper/3', 'autorouting', 'on');\n"
            f"  add_line('{bd}/Controller', 'Controller Function Wrapper/1', "
            f"'u_ctrl/1', 'autorouting', 'on');\n"
            f"end\n"
            f"cfg = get_param('{bd}/Controller/Controller Function Wrapper', "
            f"'MATLABFunctionConfiguration');\n"
            f"cfg.FunctionScript = [{fcn_script}];\n"
            f"try, cfg.UpdateMethod = 'Discrete'; catch, end\n"
            f"try, cfg.SampleTime = '{ts_c}'; catch, end\n"
            f"try, set_param('{bd}/Controller/Controller Function Wrapper', "
            f"'SystemSampleTime', '{ts_c}'); catch, end\n"
            f"set_param('{bd}/Controller/y_plnt_meas', 'PortDimensions', '{ny}');\n"
            f"set_param('{bd}/Controller/t_meas', 'PortDimensions', '1');\n"
            f"set_param('{bd}/Controller/u_ctrl', 'PortDimensions', '{nu}');"
        )
    elif n > 0:
        fcn_script = (
            f"'function [u_ctrl, xdot_ctrl] = fcn(t_run, y_plnt_meas, t_meas, x_ctrl)' newline "
            f"'u_ctrl = zeros({nu}, 1);' newline "
            f"'xdot_ctrl = zeros({n}, 1);' newline "
            f"'coder.extrinsic(''controller'');' newline "
            f"'u_tmp = zeros({nu}, 1);' newline "
            f"'xd_tmp = zeros({n}, 1);' newline "
            f"'[u_tmp, xd_tmp] = controller(t_run, y_plnt_meas, t_meas, x_ctrl);' newline "
            f"'u_ctrl = reshape(double(u_tmp), {nu}, 1);' newline "
            f"'xdot_ctrl = reshape(double(xd_tmp), {n}, 1);' newline "
            f"'end'"
        )
        slx.matlab.eval(
            f"if isempty(find_system('{bd}', 'SearchDepth', 1, {_FS}, 'Name', 'Controller')) "
            f"|| isempty(find_system('{bd}/Controller', 'SearchDepth', 1, {_FS}, "
            f"'Name', 'Controller Function Wrapper'))\n"
            f"  if isempty(find_system('{bd}', 'SearchDepth', 1, {_FS}, 'Name', 'Controller'))\n"
            f"    add_block('built-in/Subsystem', '{bd}/Controller', "
            f"'Position', [40 80 280 260]);\n"
            f"  end\n"
            f"  try, add_block('simulink/Sources/In1', '{bd}/Controller/y_plnt_meas', "
            f"'Position', [20 80 50 100]); catch, end\n"
            f"  try, add_block('simulink/Sources/In1', '{bd}/Controller/t_meas', "
            f"'Position', [20 120 50 140]); catch, end\n"
            f"  try, add_block('simulink/Sinks/Out1', '{bd}/Controller/u_ctrl', "
            f"'Position', [420 80 450 100]); catch, end\n"
            f"  add_block('simulink/Sources/Clock', "
            f"'{bd}/Controller/t_clock', 'Position', [20 20 50 40]);\n"
            f"  add_block('simulink/Continuous/Integrator', "
            f"'{bd}/Controller/x_integrator', 'Position', [80 170 110 200]);\n"
            f"  set_param('{bd}/Controller/x_integrator', "
            f"'InitialCondition', '{x0_ic}');\n"
            f"  add_block('simulink/User-Defined Functions/MATLAB Function', "
            f"'{bd}/Controller/Controller Function Wrapper', "
            f"'Position', [180 70 320 170]);\n"
            f"  cfg = get_param('{bd}/Controller/Controller Function Wrapper', "
            f"'MATLABFunctionConfiguration');\n"
            f"  cfg.FunctionScript = [{fcn_script}];\n"
            f"  add_line('{bd}/Controller', 't_clock/1', "
            f"'Controller Function Wrapper/1', 'autorouting', 'on');\n"
            f"  add_line('{bd}/Controller', 'y_plnt_meas/1', "
            f"'Controller Function Wrapper/2', 'autorouting', 'on');\n"
            f"  add_line('{bd}/Controller', 't_meas/1', "
            f"'Controller Function Wrapper/3', 'autorouting', 'on');\n"
            f"  add_line('{bd}/Controller', 'x_integrator/1', "
            f"'Controller Function Wrapper/4', 'autorouting', 'on');\n"
            f"  add_line('{bd}/Controller', 'Controller Function Wrapper/1', "
            f"'u_ctrl/1', 'autorouting', 'on');\n"
            f"  add_line('{bd}/Controller', 'Controller Function Wrapper/2', "
            f"'x_integrator/1', 'autorouting', 'on');\n"
            f"end\n"
            f"cfg = get_param('{bd}/Controller/Controller Function Wrapper', "
            f"'MATLABFunctionConfiguration');\n"
            f"cfg.FunctionScript = [{fcn_script}];\n"
            f"set_param('{bd}/Controller/y_plnt_meas', 'PortDimensions', '{ny}');\n"
            f"set_param('{bd}/Controller/t_meas', 'PortDimensions', '1');\n"
            f"set_param('{bd}/Controller/u_ctrl', 'PortDimensions', '{nu}');\n"
            f"set_param('{bd}/Controller/x_integrator', "
            f"'InitialCondition', '{x0_ic}');"
        )
    else:
        fcn_script = (
            f"'function u_ctrl = fcn(t_run, y_plnt_meas, t_meas)' newline "
            f"'u_ctrl = zeros({nu}, 1);' newline "
            f"'coder.extrinsic(''controller'');' newline "
            f"'u_tmp = zeros({nu}, 1);' newline "
            f"'x_empty = zeros(0, 1);' newline "
            f"'[u_tmp, ~] = controller(t_run, y_plnt_meas, t_meas, x_empty);' newline "
            f"'u_ctrl = reshape(double(u_tmp), {nu}, 1);' newline "
            f"'end'"
        )
        slx.matlab.eval(
            f"if isempty(find_system('{bd}', 'SearchDepth', 1, {_FS}, 'Name', 'Controller')) "
            f"|| isempty(find_system('{bd}/Controller', 'SearchDepth', 1, {_FS}, "
            f"'Name', 'Controller Function Wrapper'))\n"
            f"  if isempty(find_system('{bd}', 'SearchDepth', 1, {_FS}, 'Name', 'Controller'))\n"
            f"    add_block('built-in/Subsystem', '{bd}/Controller', "
            f"'Position', [40 80 280 240]);\n"
            f"  end\n"
            f"  try, add_block('simulink/Sources/In1', '{bd}/Controller/y_plnt_meas', "
            f"'Position', [20 80 50 100]); catch, end\n"
            f"  try, add_block('simulink/Sources/In1', '{bd}/Controller/t_meas', "
            f"'Position', [20 120 50 140]); catch, end\n"
            f"  try, add_block('simulink/Sinks/Out1', '{bd}/Controller/u_ctrl', "
            f"'Position', [420 80 450 100]); catch, end\n"
            f"  add_block('simulink/Sources/Clock', "
            f"'{bd}/Controller/t_clock', 'Position', [20 20 50 40]);\n"
            f"  add_block('simulink/User-Defined Functions/MATLAB Function', "
            f"'{bd}/Controller/Controller Function Wrapper', "
            f"'Position', [180 70 320 150]);\n"
            f"  cfg = get_param('{bd}/Controller/Controller Function Wrapper', "
            f"'MATLABFunctionConfiguration');\n"
            f"  cfg.FunctionScript = [{fcn_script}];\n"
            f"  add_line('{bd}/Controller', 't_clock/1', "
            f"'Controller Function Wrapper/1', 'autorouting', 'on');\n"
            f"  add_line('{bd}/Controller', 'y_plnt_meas/1', "
            f"'Controller Function Wrapper/2', 'autorouting', 'on');\n"
            f"  add_line('{bd}/Controller', 't_meas/1', "
            f"'Controller Function Wrapper/3', 'autorouting', 'on');\n"
            f"  add_line('{bd}/Controller', 'Controller Function Wrapper/1', "
            f"'u_ctrl/1', 'autorouting', 'on');\n"
            f"end\n"
            f"cfg = get_param('{bd}/Controller/Controller Function Wrapper', "
            f"'MATLABFunctionConfiguration');\n"
            f"cfg.FunctionScript = [{fcn_script}];\n"
            f"set_param('{bd}/Controller/y_plnt_meas', 'PortDimensions', '{ny}');\n"
            f"set_param('{bd}/Controller/t_meas', 'PortDimensions', '1');\n"
            f"set_param('{bd}/Controller/u_ctrl', 'PortDimensions', '{nu}');"
        )

