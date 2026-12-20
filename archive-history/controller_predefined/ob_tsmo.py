from collections.abc import Callable

import numpy as np
from beartype import beartype

from dynsysutils.controller.by_feature.observer.modelbased.modelbased import ModelBasedObserverController
from dynsysutils.controller.by_method.classic.sliding import SlidingController
from dynsysutils.controller.controller import ControllerResult
from dynsysutils.datalib.signal import Signal
from dynsysutils.enums import TimeDomain
from dynsysutils.physmdl.model import PhysicalModel
from dynsysutils.controller.iotimespec import IoTimeSpec


@beartype
class ObTsmoCtrl(ModelBasedObserverController, SlidingController):
    c: np.float64
    alpha: np.float64
    gamma: np.float64
    k1: np.float64
    k2: np.float64
    A_dummy: np.ndarray
    omega_dummy: np.ndarray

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
        td_update: TimeDomain | None = TimeDomain.Discrete,
        ts_update: float | np.float64 | None = 1e-2,
    ) -> None:
        super().__init__(
            name=name,
            nu_plnt=nu_plnt,
            ny_plnt=ny_plnt,
            iotimespec=iotimespec,
            map_u_to_signal=map_u_to_signal,
            map_x_to_signal=map_x_to_signal,
            map_y_to_signal=map_y_to_signal,
            n=0,
            td_update=td_update,
            ts_update=ts_update,
            use_desc_step=True,
            mdl_nom=mdl_nom,
            output_fcn=output_fcn,
            idx_x_by_observed=idx_x_by_observed,
        )
        self.c = np.float64(2.0)
        self.alpha = np.float64(0.5)
        self.gamma = np.float64(0.5)
        self.k1 = np.float64(4.0)
        self.k2 = np.float64(1.0)
        ne = self.nu_plnt_effort
        self.A_dummy = np.array([0.2 + 0.05 * i for i in range(ne)], dtype=np.float64)
        self.omega_dummy = np.array([0.8 + 0.2 * i for i in range(ne)], dtype=np.float64)

    def reset(self) -> None:
        super().reset()

    def inject(self, e: np.ndarray) -> np.ndarray:
        s = np.tanh(e / np.float64(0.05))
        ae = np.abs(e) + np.float64(1e-6)
        v = self.k1 * s * np.power(ae, float(self.gamma)) + self.k2 * s
        n_obs = self.n_desc if self.n == 0 else self.n
        if v.size == n_obs:
            return np.clip(v, -20.0, 20.0)
        inj = np.zeros(n_obs, dtype=np.float64)
        n_use = min(v.size, n_obs)
        inj[:n_use] = v[:n_use]
        return np.clip(inj, -20.0, 20.0)

    def dummy_u(self, t: np.float64) -> np.ndarray:
        u = np.zeros(self.nu_plnt, dtype=np.float64)
        ne = self.nu_plnt_effort
        if ne > 0:
            u[:ne] = self.A_dummy * np.cos(self.omega_dummy * t)
        return u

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
        u = self.dummy_u(t_run)
        xhat = self._x_desc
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
        u = self.dummy_u(t_run)
        _ = y_meas
        _ = x_ctrl
        xdot_ctrl = np.zeros(self.n, dtype=np.float64)
        result = ControllerResult(u_plnt=u, xdot_ctrl=xdot_ctrl, dictdata={})
        return result
