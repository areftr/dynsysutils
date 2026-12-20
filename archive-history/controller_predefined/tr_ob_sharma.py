from collections.abc import Callable

import numpy as np
from beartype import beartype

from dynsysutils.controller.by_feature.constrained.constrained import ConstrainedController
from dynsysutils.controller.by_feature.observer.modelbased.modelbased import ModelBasedObserverController
from dynsysutils.controller.by_method.classic.sliding import SlidingController
from dynsysutils.controller.by_objective.tracker.tracker import TrackerController
from dynsysutils.controller.by_objective.tracker.refoutmap import RefOutputMap
from dynsysutils.controller.by_objective.tracker.trackref import TrackRef
from dynsysutils.controller.controller import ControllerResult
from dynsysutils.datalib.signal import Signal
from dynsysutils.enums import TimeDomain
from dynsysutils.physmdl.model import PhysicalModel
from dynsysutils.controller.iotimespec import IoTimeSpec


@beartype
class TrObSharmaCtrl(
    TrackerController,
    SlidingController,
    ModelBasedObserverController,
    ConstrainedController,
):
    kp: np.float64
    kd: np.float64
    u_limit: np.float64
    eps: np.float64
    gamma1: np.float64
    gamma2: np.float64
    alpha0: np.float64
    kappa01: np.float64
    kappa02: np.float64
    c1: np.float64
    c2: np.float64
    eta: np.float64
    p_exp: np.float64
    q_exp: np.float64
    mu1: np.float64
    mu2: np.float64
    k1: np.float64
    k2: np.float64
    L_obs: np.float64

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
        td_update: TimeDomain | None = TimeDomain.Discrete,
        ts_update: float | np.float64 | None = 1e-2,
    ) -> None:
        n_obs = 0
        if mdl_nom is not None:
            n_obs = mdl_nom.n
        TrackerController.__init__(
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
            use_desc_step=True,
            track_ref=track_ref,
            map_ref_to_y=map_ref_to_y,
        )
        self.mdl_nom = mdl_nom
        self.output_fcn = output_fcn
        if idx_x_by_observed is None and n_obs > 0:
            self.idx_x_by_observed = np.arange(n_obs, dtype=np.int64)
        else:
            self.idx_x_by_observed = idx_x_by_observed
        self.kp = np.float64(12.0)
        self.kd = np.float64(4.0)
        self.u_limit = np.float64(8.0)
        self.eps = np.float64(1e-3)
        self.gamma1 = np.float64(0.5)
        self.gamma2 = np.float64(1.5)
        self.alpha0 = np.float64(3.0)
        self.kappa01 = np.float64(1.0)
        self.kappa02 = np.float64(1.0)
        self.c1 = np.float64(2.0)
        self.c2 = np.float64(2.0)
        self.eta = np.float64(1.0)
        self.p_exp = np.float64(0.5)
        self.q_exp = np.float64(1.5)
        self.mu1 = np.float64(0.5)
        self.mu2 = np.float64(1.5)
        self.k1 = np.float64(4.0)
        self.k2 = np.float64(1.0)
        self.L_obs = np.float64(4.0)

    def reset(self) -> None:
        TrackerController.reset(self)

    def phi_eps(self, x: np.ndarray) -> np.ndarray:
        g = self.gamma1
        val = x * np.power(x * x + self.eps * self.eps, 0.5 * (g - 1.0))
        return val

    def inject(self, e: np.ndarray) -> np.ndarray:
        s = np.tanh(e / np.float64(0.05))
        ae = np.abs(e) + np.float64(1e-6)
        v = self.L_obs * e + self.k1 * s * np.power(ae, float(self.mu1))
        v = v + self.k2 * s * np.power(ae, float(self.mu2))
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

    def sharma_u(self, t: np.float64, x_use: np.ndarray) -> np.ndarray:
        y_use = self.yhat(t, x_use)
        p, v, p_ref, v_ref = self.tracked_pos_vel(y_use, t)
        e = p - p_ref
        edot = v - v_ref
        s0 = e
        s1 = edot + self.alpha0 * s0 + self.kappa01 * self.phi_eps(s0)
        s1 = s1 + self.kappa02 * np.tanh(s0 / np.float64(0.05)) * np.power(np.abs(s0) + np.float64(1e-6), float(self.gamma2))
        u_pd = -self.kp * e - self.kd * edot
        as1 = np.abs(s1) + np.float64(1e-6)
        s1n = np.tanh(s1 / np.float64(0.05))
        u_n = (
            -self.c1 * s1n * np.power(as1, float(self.p_exp))
            - self.c2 * s1n * np.power(as1, float(self.q_exp))
            - self.eta * s1n
        )
        u_task = u_pd + u_n
        u = self.task_to_plant_u(u_task)
        u = np.clip(u, -self.u_limit, self.u_limit)
        return u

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
        u = self.sharma_u(t_run, xhat)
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
        u = self.sharma_u(t_run, xhat)
        xdot_ctrl = np.zeros(self.n, dtype=np.float64)
        result = ControllerResult(u_plnt=u, xdot_ctrl=xdot_ctrl, dictdata={})
        return result
