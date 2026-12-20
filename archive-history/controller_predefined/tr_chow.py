from pathlib import Path

import numpy as np
import torch
from beartype import beartype

from dynsysutils.controller.by_feature.constrained.constrained import ConstrainedController
from dynsysutils.controller.by_method.rl.rl import RlController
from dynsysutils.controller.by_objective.tracker.tracker import TrackerController
from dynsysutils.controller.by_objective.tracker.refoutmap import RefOutputMap
from dynsysutils.controller.by_objective.tracker.trackref import TrackRef
from dynsysutils.controller.controller import ControllerResult
from dynsysutils.datalib.runrec import RunRec
from dynsysutils.datalib.signal import Signal
from dynsysutils.enums import TimeDomain
from dynsysutils.controller.iotimespec import IoTimeSpec


@beartype
class TrChowCtrl(TrackerController, RlController, ConstrainedController):
    Q: torch.Tensor
    device: torch.device
    kp: np.float64
    kd: np.float64
    alpha_v: np.float64
    d0: np.float64
    gamma: np.float64
    alpha_lr: np.float64
    eps_greedy: np.float64
    umax: np.float64
    u_limit: np.float64
    n_state: int
    n_action: int
    _e_prev: np.ndarray | None
    _a_prev: int | None
    _r_prev: np.float64 | None
    _safe_prev: bool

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
        ts_update: float | np.float64 | None = 2e-2,
        track_ref: TrackRef | None = None,
        map_ref_to_y: RefOutputMap | None = None,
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
            use_desc_step=(n > 0),
            track_ref=track_ref,
            map_ref_to_y=map_ref_to_y,
        )
        self.learning = learning
        if torch.cuda.is_available():
            self.device = torch.device("cuda")
        else:
            self.device = torch.device("cpu")
        self.kp = np.float64(12.0)
        self.kd = np.float64(4.0)
        self.alpha_v = np.float64(0.5)
        self.d0 = np.float64(0.25)
        self.gamma = np.float64(0.9)
        self.alpha_lr = np.float64(0.8)
        self.eps_greedy = np.float64(0.25)
        self.umax = np.float64(1.0)
        self.u_limit = np.float64(8.0)
        self.n_state = 7
        self.n_action = 5
        ns = self.n_state
        na = self.n_action
        self.Q = torch.zeros((ns * ns, na * na), dtype=torch.float32, device=self.device)
        self._e_prev = None
        self._a_prev = None
        self._r_prev = None
        self._safe_prev = False
        print(f"[TrChowCtrl] device={self.device}")

    def reset(self) -> None:
        super().reset()
        self._e_prev = None
        self._a_prev = None
        self._r_prev = None
        self._safe_prev = False

    def reset_policy(self) -> None:
        self.Q = torch.zeros_like(self.Q)
        self.eps_greedy = np.float64(0.25)
        self._e_prev = None
        self._a_prev = None
        self._r_prev = None
        self._safe_prev = False

    def save_model(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "Q": self.Q.detach().cpu(),
                "train_loss": [float(v) for v in self.train_loss],
                "train_tags": list(self.train_tags),
                "eps_greedy": float(self.eps_greedy),
            },
            path,
        )

    def load_model(self, path: Path) -> None:
        blob = torch.load(path, map_location=self.device, weights_only=False)
        self.Q = blob["Q"].to(self.device)
        self.train_loss = [np.float64(v) for v in blob["train_loss"]]
        self.train_tags = [str(v) for v in blob["train_tags"]]
        self.eps_greedy = np.float64(blob["eps_greedy"])
        print(f"[TrChowCtrl] loaded {path} episodes={len(self.train_loss)}")

    def quantize_e(self, e: np.ndarray) -> int:
        ns = self.n_state
        lim = np.float64(0.5)
        e0 = e[0]
        e1 = e[1]
        if e0 < -lim:
            e0 = -lim
        if e0 > lim:
            e0 = lim
        if e1 < -lim:
            e1 = -lim
        if e1 > lim:
            e1 = lim
        bins = np.linspace(-lim, lim, ns + 1)
        ix = int(np.clip(np.searchsorted(bins, e0, side="right") - 1, 0, ns - 1))
        iy = int(np.clip(np.searchsorted(bins, e1, side="right") - 1, 0, ns - 1))
        idx = ix * ns + iy
        return idx

    def action_from_index(self, idx: int) -> np.ndarray:
        na = self.n_action
        ix = idx // na
        iy = idx % na
        vals = np.linspace(-self.umax, self.umax, na)
        delta = np.array([vals[ix], vals[iy]], dtype=np.float64)
        return delta

    def zero_action_index(self) -> int:
        na = self.n_action
        mid = na // 2
        idx = mid * na + mid
        return idx

    def select_q_index(self, e: np.ndarray) -> int:
        s_idx = self.quantize_e(e)
        row = self.Q[s_idx]
        n_act = self.Q.shape[1]
        if float(torch.max(row).item()) == 0.0 and float(torch.min(row).item()) == 0.0:
            a_idx = self.zero_action_index()
            return a_idx
        if self.learning and float(torch.rand((), device=self.device)) < float(self.eps_greedy):
            a_idx = int(torch.randint(0, n_act, (1,), device=self.device).item())
        else:
            a_idx = int(torch.argmax(row).item())
        return a_idx

    def q_update(self, e_next: np.ndarray) -> None:
        if not self.learning or not self._safe_prev:
            return
        if self._e_prev is None or self._a_prev is None or self._r_prev is None:
            return
        s = self.quantize_e(self._e_prev)
        a = self._a_prev
        s2 = self.quantize_e(e_next)
        q_s2_max = float(torch.max(self.Q[s2]).item())
        target = float(self._r_prev) + float(self.gamma) * q_s2_max
        q_sa = float(self.Q[s, a].item())
        q_new = (1.0 - float(self.alpha_lr)) * q_sa + float(self.alpha_lr) * target
        self.Q[s, a] = q_new

    def learn_from_runrec(self, runrec: RunRec) -> None:
        if not self.learning:
            return
        self.eps_greedy = np.float64(max(0.05, float(self.eps_greedy) * 0.85))
        rms, _mean, _passed = self.tracking_kpi(runrec)
        self.note_episode(runrec.tag, rms)

    def chow_u(self, t: np.float64, x_use: np.ndarray) -> np.ndarray:
        p, v, p_ref, v_ref = self.tracked_pos_vel(x_use, t)
        e = p - p_ref
        edot = v - v_ref
        self.q_update(e)
        v_lyap = np.float64(0.5 * np.dot(e, e))
        vdot = np.float64(np.dot(e, edot))
        u_pd = -self.kp * e - self.kd * edot
        a_idx = self.select_q_index(e)
        delta = self.action_from_index(a_idx)
        e_next_est = e + edot * np.float64(0.02)
        v_next = np.float64(0.5 * np.dot(e_next_est, e_next_est))
        safe_lyap = bool(vdot <= -self.alpha_v * v_lyap and v_next <= self.d0 + v_lyap)
        if safe_lyap:
            u_task = u_pd + delta
            r = np.float64(-np.dot(e, e) - np.dot(delta, delta) / self.umax)
        else:
            u_task = u_pd
            a_idx = self.zero_action_index()
            r = np.float64(-np.dot(e, e))
        u = self.task_to_plant_u(u_task)
        u = np.clip(u, -self.u_limit, self.u_limit)
        self._e_prev = e.copy()
        self._a_prev = a_idx
        self._r_prev = r
        self._safe_prev = safe_lyap
        return u

    def _calculate(
        self,
        t_run: np.float64,
        y_meas: np.ndarray,
        t_meas: np.float64,
        x_ctrl: np.ndarray | None = None,
    ) -> ControllerResult:
        _ = t_meas
        _ = x_ctrl
        u = self.chow_u(t_run, y_meas)
        xdot_ctrl = np.zeros(self.n, dtype=np.float64)
        result = ControllerResult(u_plnt=u, xdot_ctrl=xdot_ctrl, dictdata={})
        return result
