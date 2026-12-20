from collections.abc import Callable

import numpy as np
from beartype import beartype

from dynsysutils.controller.controller import (
    ControlParam,
    Controller,
    ControllerOpt,
    CtrlConf,
    CtrlInternal,
    CtrlObserverConf,
    CtrlRuntime,
    ObserveStatesByObserver,
)
from dynsysutils.controller.iotimespec import IoTimeSpec
from dynsysutils.datalib.runrec import RunRec
from dynsysutils.enums import TimeDomain


@beartype
class ObserverController(Controller):
    def __init__(
        self,
        name: str,
        nu_plnt: int | None = None,
        ny_plnt: int | None = None,
        iotimespec: IoTimeSpec | None = None,
        idx_x_o_by_y: np.ndarray | None = None,
        fcn_x_o_by_y: Callable[[np.ndarray], np.ndarray] | None = None,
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
        observer: CtrlObserverConf | None = None,
        observer_output_fcn: Callable[[np.float64, np.ndarray], np.ndarray] | None = None,
        observer_idx_x_by_observed: np.ndarray | None = None,
        observer_observe_states_by_observer: ObserveStatesByObserver | None = None,
        **kwargs,
    ) -> None:
        super().__init__(
            name=name,
            nu_plnt=nu_plnt,
            ny_plnt=ny_plnt,
            iotimespec=iotimespec,
            n_plnt=n_plnt,
            n=n,
            td_update=td_update,
            ts_update=ts_update,
            use_desc_step=use_desc_step,
            conf=conf,
            param=param,
            opt=opt,
            internal=internal,
            runtime=runtime,
            **kwargs,
        )
        obs_conf = (
            observer
            if observer is not None
            else (getattr(self.conf, "observer", None) or CtrlObserverConf())
        )
        if idx_x_o_by_y is not None:
            obs_conf.idx_x_o_by_y = idx_x_o_by_y
        if fcn_x_o_by_y is not None:
            obs_conf.fcn_x_o_by_y = fcn_x_o_by_y
        if observer_output_fcn is not None:
            obs_conf.output_fcn = observer_output_fcn
        if observer_observe_states_by_observer is not None:
            obs_conf.observe_states_by_observer = observer_observe_states_by_observer
            obs_conf.idx_x_by_observed = observer_observe_states_by_observer.idx_x_by_observed
        elif observer_idx_x_by_observed is not None:
            obs_conf.idx_x_by_observed = observer_idx_x_by_observed
            obs_conf.observe_states_by_observer = ObserveStatesByObserver(
                idx_x_by_observed=observer_idx_x_by_observed
            )
        elif obs_conf.observe_states_by_observer is None and obs_conf.idx_x_o_by_y is None and self.n_obs_use() > 0:
            idx = np.arange(self.n_obs_use(), dtype=np.int64)
            obs_conf.idx_x_by_observed = idx
            obs_conf.observe_states_by_observer = ObserveStatesByObserver(idx_x_by_observed=idx)
        self.conf.observer = obs_conf
        if obs_conf.idx_x_o_by_y is not None:
            self.print_state_map()
        if obs_conf.observe_states_by_observer is not None:
            self.print_observer_map()

    def print_state_map(self) -> None:
        obs_conf = getattr(self.conf, "observer", None)
        idx_arr = None if obs_conf is None else obs_conf.idx_x_o_by_y
        if idx_arr is None:
            return
        n_idx = int(idx_arr.size)
        print(f"=== Controller Creation ({self.name}) ===")
        print(f"--- State Observation (idx_x_o_by_y: {n_idx} states) ---")
        for idx in idx_arr:
            i = int(idx)
            print(f"  x[{i:<2d}]")

    def map_x_to_mapped(self) -> dict[int, int]:
        obs_conf = getattr(self.conf, "observer", None)
        if obs_conf is None or obs_conf.idx_x_o_by_y is None:
            return {}
        return {int(idx): pos for pos, idx in enumerate(obs_conf.idx_x_o_by_y)}

    def set_output_to_state_map(
        self,
        idx_x_o_by_y: np.ndarray,
        fcn_x_o_by_y: Callable[[np.ndarray], np.ndarray],
    ) -> None:
        obs_conf = CtrlObserverConf() if getattr(self.conf, "observer", None) is None else self.conf.observer
        obs_conf.idx_x_o_by_y = idx_x_o_by_y
        obs_conf.fcn_x_o_by_y = fcn_x_o_by_y
        self.conf.observer = obs_conf

    def map_output_to_state(self, y_meas: np.ndarray) -> np.ndarray:
        obs_conf = getattr(self.conf, "observer", None)
        if obs_conf is None or obs_conf.fcn_x_o_by_y is None:
            raise RuntimeError(f"{self.name}: fcn_x_o_by_y is not set")
        return obs_conf.fcn_x_o_by_y(y_meas)

    def print_observer_map(self) -> None:
        obs_conf = self.conf.observer
        if obs_conf is None or obs_conf.observe_states_by_observer is None:
            return
        idx_arr = obs_conf.observe_states_by_observer.idx_x_by_observed
        if obs_conf.idx_x_o_by_y is None:
            print(f"=== Controller Creation ({self.name}) ===")
        print(
            f"--- State Observation (observed_states_by_observer: "
            f"full={self.is_full_observer}, {int(idx_arr.size)} states) ---"
        )
        for idx in idx_arr:
            i = int(idx)
            print(f"  x[{i:<2d}]")

    @property
    def is_full_observer(self) -> bool:
        obs_conf = self.conf.observer
        if obs_conf is None or obs_conf.idx_x_by_observed is None or self.n_plnt_states <= 0:
            return False
        return int(obs_conf.idx_x_by_observed.size) == self.n_plnt_states

    def map_x_to_observed(self) -> dict[int, int]:
        obs_conf = self.conf.observer
        if obs_conf is None or obs_conf.idx_x_by_observed is None:
            return {}
        return {int(idx): pos for pos, idx in enumerate(obs_conf.idx_x_by_observed)}

    def set_output_fcn(
        self,
        output_fcn: Callable[[np.float64, np.ndarray], np.ndarray],
    ) -> None:
        if self.conf.observer is None:
            self.conf.observer = CtrlObserverConf()
        self.conf.observer.output_fcn = output_fcn

    def yhat(self, t: np.float64, xhat: np.ndarray) -> np.ndarray:
        assert self.conf.observer is not None and self.conf.observer.output_fcn is not None
        y_h = self.conf.observer.output_fcn(t, xhat)
        return y_h

    def ey(self, t: np.float64, xhat: np.ndarray, y_meas: np.ndarray) -> np.ndarray:
        assert self.conf.observer is not None and self.conf.observer.output_fcn is not None
        e = y_meas - self.conf.observer.output_fcn(t, xhat)
        return e

    def n_obs_use(self) -> int:
        if self.conf.n > 0:
            return self.conf.n
        return 0 if self.conf.n_desc is None else self.conf.n_desc

    def n_hat(self) -> int:
        return self.n_obs_use()

    def xhat_from_runrec(self, runrec: RunRec) -> np.ndarray:
        if "desc" in runrec.ctrl:
            xhat = runrec.get_data("desc.x_desc", bag="ctrl")
            return xhat
        if "x_ctrl" in runrec.sys:
            xhat = runrec.get_data("x_ctrl.x_ctrl", bag="sys")
            return xhat
        raise KeyError(f"ObserverController: no xhat in runrec tag={runrec.tag}")

    def observation_kpi(self, runrec: RunRec) -> tuple[np.float64, np.float64, bool]:
        x = runrec.get_data("x_plnt.x_plnt", bag="sys")
        xhat = self.xhat_from_runrec(runrec)
        idx = None if self.conf.observer is None else self.conf.observer.idx_x_by_observed
        if idx is None:
            n_use = min(x.shape[1], xhat.shape[1])
            e = x[:, :n_use] - xhat[:, :n_use]
        else:
            n_use = min(int(idx.size), xhat.shape[1])
            e = x[:, idx[:n_use]] - xhat[:, :n_use]
        e_norm = np.sqrt(np.sum(e * e, axis=1))
        rms = np.float64(np.sqrt(np.mean(e_norm * e_norm)))
        mean = np.float64(np.mean(e_norm))
        passed = bool(rms <= np.float64(1.0))
        print(
            f"[ObserverController] kpi tag={runrec.tag} full={self.is_full_observer} rms={rms:.6g} mean={mean:.6g} passed={passed}"
        )
        return rms, mean, passed
