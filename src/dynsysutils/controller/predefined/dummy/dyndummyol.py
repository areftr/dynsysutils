import numpy as np

from dynsysutils.controller.controller import ControlParam, Controller, ControllerResult, CtrlConf, input_channel_of
from dynsysutils.datalib.signal import MixedSignal
from dynsysutils.controller.iotimespec import IoTimeSpec
from dynsysutils.enums import TimeDomain
from beartype import beartype


@beartype
class DynDummyOlControlParam(ControlParam):
    A: np.ndarray
    omega: np.ndarray
    activate: bool


@beartype
class DynDummyOlController(Controller):
    param: DynDummyOlControlParam

    def __init__(
        self,
        name: str,
        nu_plnt: int,
        ny_plnt: int,
        iotimespec: IoTimeSpec | None = None,
        sig_u_plnt: MixedSignal | None = None,
        td_update: TimeDomain | None = TimeDomain.Continuous,
        ts_update: float | np.float64 | None = None,
        activate: bool = True,
    ) -> None:
        n_ctrl = nu_plnt + 1
        conf = CtrlConf()
        if sig_u_plnt is not None and len(sig_u_plnt) > 0:
            n_e = sum(1 for sig in sig_u_plnt.signals if input_channel_of(sig) == "eff")
            n_m = sum(1 for sig in sig_u_plnt.signals if input_channel_of(sig) == "qdd")
            conf.nu_plnt_effort = n_e
            conf.nu_plnt_motion = n_m
        super().__init__(
            name=name,
            nu_plnt=nu_plnt,
            ny_plnt=ny_plnt,
            n=n_ctrl,
            iotimespec=iotimespec,
            td_update=td_update,
            ts_update=ts_update,
            conf=conf,
            param=DynDummyOlControlParam()
        )
        self.internal.sig_u_plnt = sig_u_plnt
        self.opt.activate = activate
        self.param.activate = activate
        self.set_params()
        self.set_initial_cond()

    def _default_params(self) -> None:
        ne = self.conf.nu_plnt_effort
        self.param.A = np.array([0.5 + 0.1 * i for i in range(ne)], dtype=np.float64)
        self.param.omega = np.array([1.0 + 0.5 * i for i in range(ne)], dtype=np.float64)

    def _default_initial_cond(self) -> None:
        n_ic = self.conf.n_desc if self.opt.td_update != TimeDomain.Continuous else self.conf.n
        ic = np.array([0.3 + 0.2 * i for i in range(0 if n_ic is None else n_ic)])
        self.internal.initcond = ic
        if self.opt.td_update != TimeDomain.Continuous:
            self.runtime.x_desc = ic.copy()
            self.internal.initcond_desc = ic.copy()

    def set_params(self) -> None:
        self._default_params()

    def set_initial_cond(self) -> None:
        self._default_initial_cond()

    def _calculate(
        self,
        t_run: np.float64,
        y_meas: np.ndarray,
        t_meas: np.float64,
        x_ctrl: np.ndarray | None = None,
    ) -> ControllerResult:
        _ = y_meas
        _ = t_meas
        t = t_run
        u_plnt = np.zeros(self.conf.nu_plnt, dtype=np.float64)
        sig_u = getattr(self.internal, "sig_u_plnt", None)
        w = 0.1
        if sig_u is None or len(sig_u) == 0:
            ne = self.conf.nu_plnt_effort
            nm = self.conf.nu_plnt_motion
            if ne > 0 and self.param.activate:
                u_plnt[:ne] = self.param.A * np.cos(self.param.omega * t)
            for i in range(nm):
                base = ne + 3 * i
                u_plnt[base] = np.cos(w * t)
                u_plnt[base + 1] = -w * np.sin(w * t)
                u_plnt[base + 2] = -(w * w) * np.cos(w * t)
        else:
            i_e = 0
            for idx, sig in enumerate(sig_u.signals):
                ch = input_channel_of(sig)
                if ch == "eff":
                    if self.param.activate:
                        u_plnt[idx] = self.param.A[i_e] * np.cos(self.param.omega[i_e] * t)
                    i_e += 1
                elif ch == "q":
                    u_plnt[idx] = np.cos(w * t)
                elif ch == "qd":
                    u_plnt[idx] = -w * np.sin(w * t)
                elif ch == "qdd":
                    u_plnt[idx] = -(w * w) * np.cos(w * t)
        dictdata: dict[str, np.ndarray | np.float64] = {}
        xdot_ctrl = np.cos(x_ctrl + 0.1)
        return ControllerResult(u_plnt=u_plnt, xdot_ctrl=xdot_ctrl, dictdata=dictdata)

    def _desc_step(
        self,
        t_run: np.float64,
        y_meas: np.ndarray,
        t_meas: np.float64,
        dictdata: dict[str, np.ndarray | np.float64],
    ) -> None:
        dt = t_run - self.runtime.t_desc
        _ = y_meas
        _ = t_meas
        self.runtime.x_desc = np.cos(self.runtime.x_desc * dt)
        self.runtime.iStep_desc += 1
        self.runtime.t_desc = t_run
        dictdata["desc.x_desc"] = self.runtime.x_desc
        dictdata["desc.iStep_desc"] = np.float64(self.runtime.iStep_desc)
        dictdata["desc.t_desc"] = self.runtime.t_desc
        dictdata["desc.dt"] = dt
