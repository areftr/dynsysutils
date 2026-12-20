from collections.abc import Callable

import numpy as np
from beartype import beartype

from dynsysutils.controller.by_feature.observer.modelbased.modelbased import ModelBasedObserverController
from dynsysutils.controller.by_objective.tracker.refoutmap import RefOutputMap
from dynsysutils.controller.by_objective.tracker.trackref import TrackRef
from dynsysutils.controller.controller import ControllerResult
from dynsysutils.controller.predefined.tr_lanza import TrLanzaCtrl
from dynsysutils.datalib.signal import Signal
from dynsysutils.enums import TimeDomain
from dynsysutils.physmdl.model import PhysicalModel
from dynsysutils.controller.iotimespec import IoTimeSpec


@beartype
class TrLanzaObTsmoCtrl(TrLanzaCtrl, ModelBasedObserverController):
    c: np.float64
    alpha: np.float64
    gamma_obs: np.float64
    k1: np.float64
    k2: np.float64

    def __init__(
        self,
        name: str,
        nu_plnt: int,
        ny_plnt: int,
        iotimespec: IoTimeSpec | None = None,
        map_u_to_signal: dict[int, Signal] | None = None,
        map_x_to_signal: dict[int, Signal] | None = None,
        map_y_to_signal: dict[int, Signal] | None = None,
        mdl_nom: PhysicalModel | None = None,
        output_fcn: Callable[[np.float64, np.ndarray], np.ndarray] | None = None,
        idx_x_by_observed: np.ndarray | None = None,
        track_ref: TrackRef | None = None,
        map_ref_to_y: RefOutputMap | None = None,
        learning: bool = True,
        td_update: TimeDomain | None = TimeDomain.Discrete,
        ts_update: float | np.float64 | None = 2e-2,
    ) -> None:
        n_obs = 0
        if mdl_nom is not None:
            n_obs = mdl_nom.n
        TrLanzaCtrl.__init__(
            self,
            name=name,
            nu_plnt=nu_plnt,
            ny_plnt=ny_plnt,
            iotimespec=iotimespec,
            map_u_to_signal=map_u_to_signal,
            map_x_to_signal=map_x_to_signal,
            map_y_to_signal=map_y_to_signal,
            n=n_obs,
            td_update=td_update,
            ts_update=ts_update,
            track_ref=track_ref,
            map_ref_to_y=map_ref_to_y,
            learning=learning,
        )
        self.mdl_nom = mdl_nom
        self.output_fcn = output_fcn
        if idx_x_by_observed is None and n_obs > 0:
            self.idx_x_by_observed = np.arange(n_obs, dtype=np.int64)
        else:
            self.idx_x_by_observed = idx_x_by_observed
        self.c = np.float64(2.0)
        self.alpha = np.float64(0.5)
        self.gamma_obs = np.float64(0.5)
        self.k1 = np.float64(4.0)
        self.k2 = np.float64(1.0)

    def reset(self) -> None:
        TrLanzaCtrl.reset(self)

    def inject(self, e: np.ndarray) -> np.ndarray:
        s = np.tanh(e / np.float64(0.05))
        ae = np.abs(e) + np.float64(1e-6)
        v = self.k1 * s * np.power(ae, float(self.gamma_obs)) + self.k2 * s
        n_obs = self.n_desc if self.n == 0 else self.n
        if v.size == n_obs:
            return np.clip(v, -20.0, 20.0)
        inj = np.zeros(n_obs, dtype=np.float64)
        n_use = min(v.size, n_obs)
        inj[:n_use] = v[:n_use]
        return np.clip(inj, -20.0, 20.0)

    def xdot_obs(self, t: np.float64, y_meas: np.ndarray, u: np.ndarray, xhat: np.ndarray) -> np.ndarray:
        e = self.ey(t, xhat, y_meas)
        f = self.xdot_nom(t, xhat, u)
        v = self.inject(e)
        xdot = f + v
        return xdot

    def _desc_step(
        self,
        t_run: np.float64,
        y_meas: np.ndarray,
        t_meas: np.float64,
        dictdata: dict[str, np.ndarray | np.float64],
    ) -> None:
        _ = t_meas
        dt = t_run - self._t_desc
        xhat = self._x_desc
        yhat = self.yhat(t_run, xhat)
        u = self.lanza_u(t_run, yhat)
        xdot = self.xdot_obs(t_run, y_meas, u, xhat)
        self._x_desc = xhat + xdot * dt
        self._iStep_desc += 1
        self._t_desc = t_run
        dictdata["desc.x_desc"] = self._x_desc
        dictdata["desc.iStep_desc"] = np.float64(self._iStep_desc)
        dictdata["desc.t_desc"] = self._t_desc
        dictdata["desc.dt"] = dt

    def _calculate(
        self,
        t_run: np.float64,
        y_meas: np.ndarray,
        t_meas: np.float64,
        x_ctrl: np.ndarray | None = None,
    ) -> ControllerResult:
        _ = t_meas
        if x_ctrl is None:
            xhat = self._x_desc
        else:
            xhat = x_ctrl
        yhat = self.yhat(t_run, xhat)
        u = self.lanza_u(t_run, yhat)
        xdot_ctrl = np.zeros(self.n, dtype=np.float64)
        result = ControllerResult(u_plnt=u, xdot_ctrl=xdot_ctrl, dictdata={})
        return result
