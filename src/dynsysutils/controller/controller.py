from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np
from beartype import beartype

from dynsysutils.controller.iotimespec import IoTimeSpec
from dynsysutils.datalib.runrec import RunRec
from dynsysutils.datalib.signal import Signal
from dynsysutils.datalib.timeseries import TimeSeriesBus
from dynsysutils.enums import CtrlInitCondAutoSetType, TimeDomain
from dynsysutils.utils.struct_eq import struct_equal
from dynsysutils.utils.subfields_repr import SubfieldsReprMixin


def input_channel_of(sig: Signal) -> str:
    name = sig.name
    if ".cmd.frc" in name or ".cmd.trq" in name:
        return "eff"
    if ".cmd.pos" in name or ".cmd.theta" in name or ".cmd.quat" in name or ".cmd.lin.pos" in name or ".cmd.rot.quat" in name:
        return "q"
    if ".cmd.vel" in name or ".cmd.omega" in name or ".cmd.lin.vel" in name or ".cmd.rot.omega" in name:
        return "qd"
    if ".cmd.acc" in name or ".cmd.alpha" in name or ".cmd.lin.acc" in name or ".cmd.rot.alpha" in name:
        return "qdd"
    return "eff"


@beartype
class ObserveStatesByObserver:
    idx_x_by_observed: np.ndarray

    def __init__(
        self,
        idx_x_by_observed: np.ndarray,
    ) -> None:
        self.idx_x_by_observed = idx_x_by_observed


@beartype
class CtrlInitCondOpt(SubfieldsReprMixin):
    auto_set_type: CtrlInitCondAutoSetType
    ctrlinitcondcustom: np.ndarray | None
    ctrlinitcondbyplant: np.ndarray | None

    def __init__(
        self,
        auto_set_type: CtrlInitCondAutoSetType = CtrlInitCondAutoSetType.Default,
        ctrlinitcondcustom: np.ndarray | None = None,
        ctrlinitcondbyplant: np.ndarray | None = None,
    ) -> None:
        self.auto_set_type = auto_set_type
        self.ctrlinitcondcustom = (
            None
            if ctrlinitcondcustom is None
            else np.asarray(ctrlinitcondcustom, dtype=np.float64).reshape(-1).copy()
        )
        self.ctrlinitcondbyplant = (
            None
            if ctrlinitcondbyplant is None
            else np.asarray(ctrlinitcondbyplant, dtype=np.float64).reshape(-1).copy()
        )

    def validate(self) -> None:
        if self.auto_set_type == CtrlInitCondAutoSetType.Custom:
            if self.ctrlinitcondcustom is None:
                raise ValueError(
                    "ctrlinitcondcustom must not be None when auto_set_type is Custom"
                )
        elif self.ctrlinitcondcustom is not None:
            raise ValueError(
                "ctrlinitcondcustom must be None when auto_set_type is not Custom"
            )
        if self.auto_set_type == CtrlInitCondAutoSetType.ByPlant:
            if self.ctrlinitcondbyplant is None:
                raise ValueError(
                    "ctrlinitcondbyplant must not be None when auto_set_type is ByPlant"
                )
        elif self.ctrlinitcondbyplant is not None:
            raise ValueError(
                "ctrlinitcondbyplant must be None when auto_set_type is not ByPlant"
            )


@beartype
class CtrlObserverConf(SubfieldsReprMixin):
    output_fcn: Callable[[np.float64, np.ndarray], np.ndarray] | None
    idx_x_by_observed: np.ndarray | None
    observe_states_by_observer: ObserveStatesByObserver | None
    idx_x_o_by_y: np.ndarray | None
    fcn_x_o_by_y: Callable[[np.ndarray], np.ndarray] | None

    def __init__(
        self,
        output_fcn: Callable[[np.float64, np.ndarray], np.ndarray] | None = None,
        idx_x_by_observed: np.ndarray | None = None,
        observe_states_by_observer: ObserveStatesByObserver | None = None,
        idx_x_o_by_y: np.ndarray | None = None,
        fcn_x_o_by_y: Callable[[np.ndarray], np.ndarray] | None = None,
    ) -> None:
        self.output_fcn = output_fcn
        self.idx_x_by_observed = idx_x_by_observed
        self.observe_states_by_observer = observe_states_by_observer
        self.idx_x_o_by_y = idx_x_o_by_y
        self.fcn_x_o_by_y = fcn_x_o_by_y


@beartype
class CtrlTrackerConf(SubfieldsReprMixin):
    track_ref: Any
    err_rms_max: np.float64
    err_mean_max: np.float64

    def __init__(
        self,
        track_ref: Any = None,
        err_rms_max: np.float64 = np.float64(1e-1),
        err_mean_max: np.float64 = np.float64(1e-2),
    ) -> None:
        self.track_ref = track_ref
        self.err_rms_max = err_rms_max
        self.err_mean_max = err_mean_max


@beartype
class CtrlConf(SubfieldsReprMixin):
    nu_plnt: int
    ny_plnt: int
    n_plnt: int | None
    n: int
    n_desc: int | None
    use_desc_step: bool
    iotimespec: IoTimeSpec
    nu_plnt_effort: int
    nu_plnt_motion: int
    tracker: CtrlTrackerConf | None

    def __init__(
        self,
        nu_plnt: int = 0,
        ny_plnt: int = 0,
        n_plnt: int | None = None,
        n: int = 0,
        n_desc: int | None = None,
        use_desc_step: bool = False,
        iotimespec: IoTimeSpec | None = None,
        nu_plnt_effort: int = 0,
        nu_plnt_motion: int = 0,
        tracker: CtrlTrackerConf | None = None,
    ) -> None:
        self.nu_plnt = nu_plnt
        self.ny_plnt = ny_plnt
        self.n_plnt = n_plnt
        self.n = n
        self.n_desc = n_desc
        self.use_desc_step = use_desc_step
        self.iotimespec = IoTimeSpec() if iotimespec is None else iotimespec
        self.nu_plnt_effort = nu_plnt_effort
        self.nu_plnt_motion = nu_plnt_motion
        self.tracker = tracker


@beartype
class ControlParam(SubfieldsReprMixin):
    pass


@beartype
class ControllerOpt(SubfieldsReprMixin):
    initcond: CtrlInitCondOpt
    td_update: TimeDomain
    ts_update: np.float64 | None

    def __init__(
        self,
        initcond: CtrlInitCondOpt | None = None,
        td_update: TimeDomain | None = None,
        ts_update: float | np.float64 | None = None,
    ) -> None:
        self.initcond = CtrlInitCondOpt() if initcond is None else initcond
        self.td_update = TimeDomain.Continuous if td_update is None else td_update
        self.ts_update = None if ts_update is None else np.float64(ts_update)


@beartype
class CtrlInternal(SubfieldsReprMixin):
    initcond: np.ndarray
    initcond_desc: np.ndarray | None

    def __init__(
        self,
        initcond: np.ndarray | None = None,
        initcond_desc: np.ndarray | None = None,
    ) -> None:
        self.initcond = (
            np.zeros((0,), dtype=np.float64) if initcond is None else initcond
        )
        self.initcond_desc = initcond_desc


@beartype
class CtrlRuntime(SubfieldsReprMixin):
    x_desc: np.ndarray | None
    t_desc: np.float64 | None
    iStep_desc: int | None

    def __init__(
        self,
        x_desc: np.ndarray | None = None,
        t_desc: np.float64 | None = None,
        iStep_desc: int | None = None,
    ) -> None:
        self.x_desc = x_desc
        self.t_desc = t_desc
        self.iStep_desc = iStep_desc


@beartype
class ControllerResult(NamedTuple):
    u_plnt: np.ndarray
    xdot_ctrl: np.ndarray | None
    dictdata: dict[str, np.ndarray | np.float64]


@beartype
class Controller(SubfieldsReprMixin):
    name: str
    conf: CtrlConf
    param: ControlParam
    opt: ControllerOpt
    internal: CtrlInternal
    runtime: CtrlRuntime

    def __init__(
        self,
        name: str,
        nu_plnt: int | None = None,
        ny_plnt: int | None = None,
        iotimespec: IoTimeSpec | None = None,
        n_plnt: int | None = None,
        n: int = 0,
        td_update: TimeDomain | None = None,
        ts_update: float | np.float64 | None = None,
        use_desc_step: bool | None = None,
        conf: CtrlConf | None = None,
        param: ControlParam | None = None,
        opt: ControllerOpt | None = None,
        internal: CtrlInternal | None = None,
        runtime: CtrlRuntime | None = None,
    ) -> None:
        self.name = name

        conf_obj = CtrlConf() if conf is None else conf
        if nu_plnt is not None:
            conf_obj.nu_plnt = nu_plnt
        if ny_plnt is not None:
            conf_obj.ny_plnt = ny_plnt
        if iotimespec is not None:
            conf_obj.iotimespec = iotimespec
        if n_plnt is not None:
            conf_obj.n_plnt = n_plnt
        if conf_obj.nu_plnt_effort == 0 and conf_obj.nu_plnt_motion == 0 and conf_obj.nu_plnt > 0:
            conf_obj.nu_plnt_effort = conf_obj.nu_plnt
        self.conf = conf_obj

        opt_obj = ControllerOpt() if opt is None else opt
        if td_update is not None:
            opt_obj.td_update = td_update
        if ts_update is not None:
            opt_obj.ts_update = np.float64(ts_update)
        opt_obj.initcond.validate()
        self.opt = opt_obj

        self.param = ControlParam() if param is None else param
        self.internal = CtrlInternal() if internal is None else internal
        self.runtime = CtrlRuntime() if runtime is None else runtime

        if self.opt.td_update == TimeDomain.Continuous:
            self.conf.n = n
            self.conf.n_desc = None
            self.internal.initcond_desc = None
            self.runtime.iStep_desc = None
            self.runtime.t_desc = None
            self.runtime.x_desc = None
            self.conf.use_desc_step = False if use_desc_step is None else use_desc_step
        else:
            n_desc = n if n > 0 else 1
            self.conf.n = 0
            self.conf.n_desc = n_desc
            self.runtime.iStep_desc = -1
            self.runtime.t_desc = np.float64(0.0)
            self.runtime.x_desc = np.zeros((n_desc,), dtype=np.float64)
            self.internal.initcond_desc = self.runtime.x_desc.copy()
            self.conf.use_desc_step = True if use_desc_step is None else use_desc_step

        self.internal.initcond = np.zeros((self.conf.n,), dtype=np.float64)
        self.configure_initcond()

    def configure_initcond(self) -> None:
        ic_opt = self.opt.initcond
        ic_opt.validate()
        if ic_opt.auto_set_type == CtrlInitCondAutoSetType.Custom:
            assert ic_opt.ctrlinitcondcustom is not None
            ic = ic_opt.ctrlinitcondcustom.copy()
        elif ic_opt.auto_set_type == CtrlInitCondAutoSetType.ByPlant:
            assert ic_opt.ctrlinitcondbyplant is not None
            ic = ic_opt.ctrlinitcondbyplant.copy()
        else:
            n_ic = self.conf.n_desc if self.opt.td_update != TimeDomain.Continuous else self.conf.n
            ic = np.zeros((0 if n_ic is None else n_ic,), dtype=np.float64)
        if self.opt.td_update == TimeDomain.Continuous:
            self.internal.initcond = ic
        else:
            self.runtime.x_desc = ic.copy()
            self.internal.initcond_desc = ic.copy()

    def set_iotimespec(self, iotimespec: IoTimeSpec) -> None:
        self.conf.iotimespec = iotimespec

    def is_equal(self, other: object) -> bool:
        """Return True if *other* has the same class, interface, conf, and param."""
        if type(self) is not type(other):
            return False
        assert isinstance(other, Controller)
        if getattr(self, "opt", None) is None or getattr(other, "opt", None) is None:
            return False
        if not hasattr(self.conf, "n") or not hasattr(other.conf, "n"):
            return False
        if (
            self.conf.n != other.conf.n
            or self.opt.td_update != other.opt.td_update
            or not struct_equal(self.opt.ts_update, other.opt.ts_update)
        ):
            return False
        if not struct_equal(
            self.conf,
            other.conf,
            ignore_attrs=frozenset({"iotimespec"}),
        ):
            return False
        if not struct_equal(self.param, other.param):
            return False
        return True

    @property
    def n_plnt_states(self) -> int:
        if self.conf.n_plnt is not None:
            return int(self.conf.n_plnt)
        return 0

    def gen_recdata_list(self) -> list[TimeSeriesBus]:
        if self.opt.td_update == TimeDomain.Continuous or not self.conf.n_desc:
            return []
        bus = TimeSeriesBus(name="desc")
        bus.add_sig(Signal(name="x_desc", shape=(self.conf.n_desc,)))
        bus.add_sig(Signal(name="iStep_desc", shape=()))
        bus.add_sig(Signal(name="t_desc", shape=()))
        bus.add_sig(Signal(name="dt", shape=()))
        return [bus]

    def reset(self) -> None:
        if self.opt.td_update == TimeDomain.Continuous:
            return
        ic = self.internal.initcond
        if ic.size == 0 and self.internal.initcond_desc is not None:
            ic = self.internal.initcond_desc
        self.runtime.x_desc = np.asarray(ic, dtype=np.float64).reshape(-1).copy()
        self.runtime.t_desc = np.float64(0.0)
        self.runtime.iStep_desc = -1

    def _desc_step(
        self,
        t_run: np.float64,
        y_meas: np.ndarray,
        t_meas: np.float64,
        dictdata: dict[str, np.ndarray | np.float64],
    ) -> None:
        _ = t_run
        _ = y_meas
        _ = t_meas
        _ = dictdata
        raise NotImplementedError

    def calculate(
        self,
        t_run: np.float64,
        y_meas: np.ndarray,
        t_meas: np.float64,
        x_ctrl: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray | None, dict[str, np.ndarray | np.float64]]:
        if self.opt.td_update == TimeDomain.Continuous:
            result = self._calculate(t_run, y_meas, t_meas, x_ctrl)
        else:
            dictdata_desc: dict[str, np.ndarray | np.float64] = {}
            if self.conf.use_desc_step:
                if self.runtime.iStep_desc == -1:
                    self.runtime.iStep_desc = 0
                    self.runtime.t_desc = t_run
                    dictdata_desc["desc.x_desc"] = self.runtime.x_desc
                    dictdata_desc["desc.iStep_desc"] = np.float64(self.runtime.iStep_desc)
                    dictdata_desc["desc.t_desc"] = self.runtime.t_desc
                    dictdata_desc["desc.dt"] = np.float64(0.0)
                elif t_run > self.runtime.t_desc:
                    self._desc_step(t_run, y_meas, t_meas, dictdata_desc)
                else:
                    dictdata_desc["desc.x_desc"] = self.runtime.x_desc
                    dictdata_desc["desc.iStep_desc"] = np.float64(self.runtime.iStep_desc)
                    dictdata_desc["desc.t_desc"] = self.runtime.t_desc
                    dictdata_desc["desc.dt"] = np.float64(0.0)
                x_arg = self.runtime.x_desc
            else:
                x_arg = self.runtime.x_desc
            result = self._calculate(t_run, y_meas, t_meas, x_arg)
            result.dictdata.update(dictdata_desc)

        return result.u_plnt, result.xdot_ctrl, result.dictdata

    def _calculate(
        self,
        t_run: np.float64,
        y_meas: np.ndarray,
        t_meas: np.float64,
        x_ctrl: np.ndarray | None = None,
    ) -> ControllerResult:
        _ = t_run
        _ = y_meas
        _ = t_meas
        _ = x_ctrl
        raise NotImplementedError

    def plot_results(
        self,
        runrec: RunRec,
        save_dir: Path | None = None,
    ) -> list:
        _ = runrec
        _ = save_dir
        figs: list = []
        return figs

    @classmethod
    def plot_group_extras(
        cls,
        cases_list: list[tuple[str, RunRec]],
        save_dir: Path | None = None,
        runtag: str | None = None,
    ) -> list:
        _ = cases_list
        _ = save_dir
        _ = runtag
        return []
