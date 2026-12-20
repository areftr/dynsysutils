from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch
from beartype import beartype

from dynsysutils.controller.by_feature.observer.datadriven.datadriven import DataDrivenObserverController
from dynsysutils.controller.by_method.rl.rl import RlController
from dynsysutils.controller.controller import ControllerResult
from dynsysutils.datalib.runrec import RunRec
from dynsysutils.datalib.signal import Signal
from dynsysutils.enums import TimeDomain
from dynsysutils.controller.iotimespec import IoTimeSpec


@beartype
class ObRlCtrl(DataDrivenObserverController, RlController):
    K: torch.Tensor
    device: torch.device
    lr: np.float64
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
        n: int = 0,
        td_update: TimeDomain | None = TimeDomain.Discrete,
        ts_update: float | np.float64 | None = 1e-2,
        output_fcn: Callable[[np.float64, np.ndarray], np.ndarray] | None = None,
        idx_x_by_observed: np.ndarray | None = None,
        learning: bool = True,
    ) -> None:
        super().__init__(
            name=name,
            nu_plnt=nu_plnt,
            ny_plnt=ny_plnt,
            iotimespec=iotimespec,
            map_u_to_signal=map_u_to_signal,
            map_x_to_signal=map_x_to_signal,
            map_y_to_signal=map_y_to_signal,
            n=n,
            td_update=td_update,
            ts_update=ts_update,
            use_desc_step=True,
            output_fcn=output_fcn,
            idx_x_by_observed=idx_x_by_observed,
        )
        self.learning = learning
        if torch.cuda.is_available():
            self.device = torch.device("cuda")
        else:
            self.device = torch.device("cpu")
        self.lr = np.float64(1e-2)
        self.K = torch.eye(n, ny_plnt, dtype=torch.float32, device=self.device) * 2.0
        ne = self.nu_plnt_effort
        self.A_dummy = np.array([0.2 + 0.05 * i for i in range(ne)], dtype=np.float64)
        self.omega_dummy = np.array([0.8 + 0.2 * i for i in range(ne)], dtype=np.float64)
        print(f"[ObRlCtrl] device={self.device} n={n} ny={ny_plnt}")

    def reset(self) -> None:
        super().reset()

    def reset_policy(self) -> None:
        n_obs = int(self.K.shape[0])
        ny = int(self.K.shape[1])
        self.K = torch.eye(n_obs, ny, dtype=torch.float32, device=self.device) * 2.0

    def save_model(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "K": self.K.detach().cpu(),
                "train_loss": [float(v) for v in self.train_loss],
                "train_tags": list(self.train_tags),
            },
            path,
        )

    def load_model(self, path: Path) -> None:
        blob = torch.load(path, map_location=self.device, weights_only=False)
        self.K = blob["K"].to(self.device)
        self.train_loss = [np.float64(v) for v in blob["train_loss"]]
        self.train_tags = [str(v) for v in blob["train_tags"]]
        print(f"[ObRlCtrl] loaded {path} episodes={len(self.train_loss)}")

    def dummy_u(self, t: np.float64) -> np.ndarray:
        u = np.zeros(self.nu_plnt, dtype=np.float64)
        ne = self.nu_plnt_effort
        if ne > 0:
            u[:ne] = self.A_dummy * np.cos(self.omega_dummy * t)
        return u

    def inject(self, e: np.ndarray) -> np.ndarray:
        e_t = torch.tensor(e, dtype=torch.float32, device=self.device)
        v_t = self.K @ e_t
        v = np.clip(v_t.detach().cpu().numpy(), -20.0, 20.0)
        n_obs = self.n_hat()
        if v.size == n_obs:
            return v
        inj = np.zeros(n_obs, dtype=np.float64)
        n_use = min(v.size, n_obs)
        inj[:n_use] = v[:n_use]
        return inj

    def learn_from_runrec(self, runrec: RunRec) -> None:
        if not self.learning:
            return
        xhat = self.xhat_from_runrec(runrec)
        x = runrec.get_data("x_plnt.x_plnt", bag="sys")
        y = runrec.get_data("y_plnt.y_plnt", bag="sys")
        n = min(x.shape[0], xhat.shape[0])
        if n < 2:
            return
        n_obs = int(self.K.shape[0])
        ny_k = int(self.K.shape[1])
        n_use = min(n_obs, x.shape[1], xhat.shape[1])
        e_x = torch.zeros((n, n_obs), dtype=torch.float32, device=self.device)
        e_x[:, :n_use] = torch.tensor(
            x[:n, :n_use] - xhat[:n, :n_use], dtype=torch.float32, device=self.device
        )
        tspan = runrec.timespan
        yhat = np.zeros((n, y.shape[1]), dtype=np.float64)
        for i in range(n):
            yhat[i, :] = self.output_fcn(np.float64(tspan[i]), xhat[i, :])
        n_y = min(ny_k, y.shape[1])
        ey = torch.zeros((n, ny_k), dtype=torch.float32, device=self.device)
        ey[:, :n_y] = torch.tensor(y[:n, :n_y] - yhat[:n, :n_y], dtype=torch.float32, device=self.device)
        self.K = self.K + self.lr * (e_x.T @ ey) / np.float64(n)
        self.K = torch.clamp(self.K, -20.0, 20.0)
        rms, _mean, _passed = self.observation_kpi(runrec)
        self.note_episode(runrec.tag, rms)

    def xdot_obs(self, t: np.float64, y_meas: np.ndarray, xhat: np.ndarray) -> np.ndarray:
        e = self.ey(t, xhat, y_meas)
        v = self.inject(e)
        return v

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
        xdot = self.xdot_obs(t_run, y_meas, xhat)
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
