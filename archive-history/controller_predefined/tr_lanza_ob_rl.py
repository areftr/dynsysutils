from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch
from beartype import beartype

from dynsysutils.controller.by_feature.observer.datadriven.datadriven import DataDrivenObserverController
from dynsysutils.controller.by_objective.tracker.refoutmap import RefOutputMap
from dynsysutils.controller.by_objective.tracker.trackref import TrackRef
from dynsysutils.controller.controller import ControllerResult
from dynsysutils.controller.predefined.tr_lanza import TrLanzaCtrl
from dynsysutils.datalib.runrec import RunRec
from dynsysutils.datalib.signal import Signal
from dynsysutils.enums import TimeDomain
from dynsysutils.controller.iotimespec import IoTimeSpec


@beartype
class TrLanzaObRlCtrl(TrLanzaCtrl, DataDrivenObserverController):
    K: torch.Tensor
    lr: np.float64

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
        output_fcn: Callable[[np.float64, np.ndarray], np.ndarray] | None = None,
        idx_x_by_observed: np.ndarray | None = None,
        track_ref: TrackRef | None = None,
        map_ref_to_y: RefOutputMap | None = None,
        learning: bool = True,
        td_update: TimeDomain | None = TimeDomain.Discrete,
        ts_update: float | np.float64 | None = 2e-2,
    ) -> None:
        TrLanzaCtrl.__init__(
            self,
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
            track_ref=track_ref,
            map_ref_to_y=map_ref_to_y,
            learning=learning,
        )
        self.output_fcn = output_fcn
        if idx_x_by_observed is None and n > 0:
            self.idx_x_by_observed = np.arange(n, dtype=np.int64)
        else:
            self.idx_x_by_observed = idx_x_by_observed
        self.lr = np.float64(1e-2)
        self.K = torch.eye(n, ny_plnt, dtype=torch.float32, device=self.device) * 2.0

    def reset(self) -> None:
        TrLanzaCtrl.reset(self)

    def begin_session(self, fresh: bool) -> None:
        self.learning = True
        if fresh:
            TrLanzaCtrl.reset_policy(self)
            n_obs = int(self.K.shape[0])
            ny = int(self.K.shape[1])
            self.K = torch.eye(n_obs, ny, dtype=torch.float32, device=self.device) * 2.0
            self.train_loss = []
            self.train_tags = []
            print(f"[{self.name}] training session reset")
        else:
            print(f"[{self.name}] training session continue")

    def save_model(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "Q": self.Q.detach().cpu(),
                "K": self.K.detach().cpu(),
                "train_loss": [float(v) for v in self.train_loss],
                "train_tags": list(self.train_tags),
                "eps_greedy": float(self.eps_greedy),
            },
            path,
        )

    def load_model(self, path: Path) -> None:
        blob = torch.load(path, map_location=self.device, weights_only=False)
        self.Q = blob["Q"].to(self.device)
        self.K = blob["K"].to(self.device)
        self.train_loss = [np.float64(v) for v in blob["train_loss"]]
        self.train_tags = [str(v) for v in blob["train_tags"]]
        self.eps_greedy = np.float64(blob["eps_greedy"])
        print(f"[TrLanzaObRlCtrl] loaded {path} episodes={len(self.train_loss)}")

    def inject(self, e: np.ndarray) -> np.ndarray:
        e_t = torch.tensor(e, dtype=torch.float32, device=self.device)
        v_t = self.K @ e_t
        v = v_t.detach().cpu().numpy()
        n_obs = self.n_obs_use()
        if v.size == n_obs:
            return np.clip(v, -20.0, 20.0)
        inj = np.zeros(n_obs, dtype=np.float64)
        n_use = min(v.size, n_obs)
        inj[:n_use] = v[:n_use]
        return np.clip(inj, -20.0, 20.0)

    def learn_from_runrec(self, runrec: RunRec) -> None:
        TrLanzaCtrl.learn_from_runrec(self, runrec)
        if not self.learning:
            return
        x = runrec.get_data("x_plnt.x_plnt", bag="sys")
        xhat = self.xhat_from_runrec(runrec)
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
        if x_ctrl is None:
            xhat = self._x_desc
        else:
            xhat = x_ctrl
        yhat = self.yhat(t_run, xhat)
        u = self.lanza_u(t_run, yhat)
        xdot_ctrl = np.zeros(self.n, dtype=np.float64)
        result = ControllerResult(u_plnt=u, xdot_ctrl=xdot_ctrl, dictdata={})
        return result
