from dynsysutils.enums import TimeDomain
from pymatlabutils.simulink.blockdiagram import BlockDiagram

import numpy as np
from beartype import beartype
from pymatlabutils.simulink.slx import Slx

_SAMPLING_TS_DEFAULT = 0.01
TIME_SCHEDULED = "Time-Scheduled Plant"
_FS = "'MatchFilter', @Simulink.match.allVariants"


@beartype
def n_ctrl(slx: Slx) -> int:
    if slx.controller is None:
        return 0
    return slx.controller.conf.n


@beartype
def x0_ctrl(slx: Slx) -> np.ndarray:
    if slx.controller is None:
        return np.zeros(0, dtype=np.float64)
    return slx.controller.internal.initcond.copy()


@beartype
def n_x0_ctrl(slx: Slx) -> int:
    return int(x0_ctrl(slx).size)


@beartype
def ts_in(slx: Slx) -> float:
    if slx.input_ts is None:
        return _SAMPLING_TS_DEFAULT
    return float(slx.input_ts)


@beartype
def ts_out(slx: Slx) -> float:
    if slx.output_ts is None:
        return _SAMPLING_TS_DEFAULT
    return float(slx.output_ts)


@beartype
def use_zoh_in(slx: Slx) -> bool:
    return slx.input_td != TimeDomain.Continuous


@beartype
def use_zoh_out(slx: Slx) -> bool:
    return slx.output_td != TimeDomain.Continuous


@beartype
def ts_ctrl(slx: Slx) -> float:
    if slx.controller is not None and slx.controller.opt.ts_update is not None:
        return float(slx.controller.opt.ts_update)
    if slx.ts_ctrl_update is None:
        return _SAMPLING_TS_DEFAULT
    return float(slx.ts_ctrl_update)


@beartype
def use_discrete_ctrl_update(slx: Slx) -> bool:
    if slx.controller is not None:
        return slx.controller.opt.td_update != TimeDomain.Continuous
    return slx.ctrl_update_td != TimeDomain.Continuous


@beartype
def ensure_cl_shells(slx: Slx) -> None:
    t_in = ts_in(slx)
    t_out = ts_out(slx)
    t_ctrl = ts_ctrl(slx)
    zoh_in = 1 if use_zoh_in(slx) else 0
    zoh_out = 1 if use_zoh_out(slx) else 0
    zoh_ctrl = 1 if use_discrete_ctrl_update(slx) else 0
    x0 = x0_ctrl(slx)
    if x0.size == 0:
        x0_str = "zeros(0,1)"
    else:
        x0_str = "[" + ";".join(f"{float(v)}" for v in x0.tolist()) + "]"
    torque = 0.5
    if slx.controller is not None:
        torque = float(getattr(slx.controller, "torque", 0.5))
    slx._torque = torque
    slx.matlab.eval(
        f"mdlWks = get_param('{slx.name}', 'ModelWorkspace');\n"
        f"assignin(mdlWks, 'simscape_use_zoh_in', {zoh_in});\n"
        f"assignin(mdlWks, 'simscape_use_zoh_out', {zoh_out});\n"
        f"assignin(mdlWks, 'simscape_zoh_ts_in', {t_in});\n"
        f"assignin(mdlWks, 'simscape_zoh_ts_out', {t_out});\n"
        f"assignin(mdlWks, 'simscape_ctrl_update_discrete', {zoh_ctrl});\n"
        f"assignin(mdlWks, 'simscape_ts_ctrl_update', {t_ctrl});\n"
        f"assignin(mdlWks, 'simscape_n_ctrl', {n_ctrl(slx)});\n"
        f"assignin(mdlWks, 'simscape_x0_ctrl', {x0_str});\n"
        f"assignin(mdlWks, 'simscape_nu', {slx.nu});\n"
        f"assignin(mdlWks, 'simscape_ny', {slx.ny});\n"
        f"assignin('base', 'simscape_use_zoh_in', {zoh_in});\n"
        f"assignin('base', 'simscape_use_zoh_out', {zoh_out});\n"
        f"assignin('base', 'simscape_zoh_ts_in', {t_in});\n"
        f"assignin('base', 'simscape_zoh_ts_out', {t_out});\n"
        f"assignin('base', 'simscape_ctrl_update_discrete', {zoh_ctrl});\n"
        f"assignin('base', 'simscape_ts_ctrl_update', {t_ctrl});\n"
        f"assignin('base', 'simscape_n_ctrl', {n_ctrl(slx)});\n"
        f"assignin('base', 'simscape_x0_ctrl', {x0_str});\n"
        f"assignin('base', 'simscape_nu', {slx.nu});\n"
        f"assignin('base', 'simscape_ny', {slx.ny});"
    )
    slx._x0_ctrl_str = x0_str
    slx.path = slx.name
    slx.ensure_subsystem("Controller", "[40 80 280 240]")
    slx.ensure_subsystem(TIME_SCHEDULED, "[360 60 720 280]")
    ctrl = slx.children["Controller"]
    tsp = slx.children[TIME_SCHEDULED]
    if not isinstance(ctrl, BlockDiagram) or not isinstance(tsp, BlockDiagram):
        raise RuntimeError("integrated shells: Controller and Time-Scheduled Plant must be subsystems")
    ctrl.ensure_inport_exists("y_plnt_meas")
    ctrl.ensure_inport_exists("t_meas")
    ctrl.ensure_outport_exists("u_ctrl")
    tsp.ensure_inport_exists("u_ctrl")
    tsp.ensure_outport_exists("y_plnt_meas")
    tsp.ensure_outport_exists("t_meas")

