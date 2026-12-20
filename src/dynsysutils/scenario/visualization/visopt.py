"""Scenario plot flags.

Bags and flags:
- visopt.ctrl — empty for now
- visopt.mdl — model figures
- visopt.sys — system signals (same names as the sys bag, with continuous/discrete controller state split)
"""

from pathlib import Path

from dynsysutils.physmdl.utils.opt.visopt import ModelVisOpt
from dynsysutils.utils.subfields_repr import SubfieldsReprMixin


class CtrlVisOpt(SubfieldsReprMixin):
    def __init__(self) -> None:
        return None


class SysVisOpt(SubfieldsReprMixin):
    u_plnt: bool
    x_plnt: bool
    xdot_plnt: bool
    y_plnt: bool
    yhat_plnt: bool
    y_plnt_meas: bool

    x_ctrl_cont: bool
    x_ctrl_desc: bool
    xdot_ctrl: bool
    u_ctrl: bool
    uhat_ctrl: bool

    def __init__(
        self,
        u_plnt: bool = False,
        x_plnt: bool = False,
        xdot_plnt: bool = False,
        y_plnt: bool = False,
        yhat_plnt: bool = False,
        y_plnt_meas: bool = False,
        x_ctrl_cont: bool = False,
        x_ctrl_desc: bool = False,
        xdot_ctrl: bool = False,
        u_ctrl: bool = False,
        uhat_ctrl: bool = False,
    ) -> None:
        self.u_plnt = bool(u_plnt)
        self.x_plnt = bool(x_plnt)
        self.xdot_plnt = bool(xdot_plnt)
        self.y_plnt = bool(y_plnt)
        self.yhat_plnt = bool(yhat_plnt)
        self.y_plnt_meas = bool(y_plnt_meas)

        self.x_ctrl_cont = bool(x_ctrl_cont)
        self.x_ctrl_desc = bool(x_ctrl_desc)
        self.xdot_ctrl = bool(xdot_ctrl)
        self.u_ctrl = bool(u_ctrl)
        self.uhat_ctrl = bool(uhat_ctrl)


class VisOpt(SubfieldsReprMixin):
    ctrl: CtrlVisOpt
    mdl: ModelVisOpt
    sys: SysVisOpt
    plot_results: bool
    save_plots: bool
    save_dir: Path | None

    def __init__(
        self,
        mdl: ModelVisOpt | None = None,
        sys: SysVisOpt | None = None,
        ctrl: CtrlVisOpt | None = None,
        save_plots: bool = False,
        save_dir: str | Path | None = None,
        plot_results: bool = True,
    ) -> None:
        self.ctrl = CtrlVisOpt() if ctrl is None else ctrl
        self.mdl = ModelVisOpt() if mdl is None else mdl
        self.sys = SysVisOpt() if sys is None else sys
        self.plot_results = bool(plot_results)
        self.save_plots = bool(save_plots)
        if save_dir is None:
            self.save_dir = None
        else:
            self.save_dir = Path(save_dir)

    @property
    def io(self) -> bool:
        result = bool(self.sys.u_plnt or self.sys.y_plnt)
        return result

    @io.setter
    def io(self, value: bool) -> None:
        flag = bool(value)
        self.sys.u_plnt = flag
        self.sys.y_plnt = flag
