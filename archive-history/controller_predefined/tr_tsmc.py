import numpy as np
from beartype import beartype

from dynsysutils.controller.by_feature.constrained.constrained import ConstrainedController
from dynsysutils.controller.by_method.classic.sliding import SlidingController
from dynsysutils.controller.by_objective.tracker.tracker import TrackerController
from dynsysutils.controller.by_objective.tracker.refoutmap import RefOutputMap
from dynsysutils.controller.by_objective.tracker.trackref import TrackRef
from dynsysutils.controller.controller import ControllerResult
from dynsysutils.datalib.signal import Signal
from dynsysutils.enums import TimeDomain
from dynsysutils.controller.iotimespec import IoTimeSpec


@beartype
class TrTsmcCtrl(TrackerController, SlidingController, ConstrainedController):
    kp: np.float64
    kd: np.float64
    u_limit: np.float64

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
        td_update: TimeDomain | None = TimeDomain.Continuous,
        ts_update: float | np.float64 | None = None,
        track_ref: TrackRef | None = None,
        map_ref_to_y: RefOutputMap | None = None,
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
            track_ref=track_ref,
            map_ref_to_y=map_ref_to_y,
        )
        self.kp = np.float64(12.0)
        self.kd = np.float64(4.0)
        self.u_limit = np.float64(8.0)

    def sliding_surface(self, e: np.ndarray, edot: np.ndarray) -> np.ndarray:
        s = edot + self.lam * e
        return s

    def tsmc_u(self, t: np.float64, x_use: np.ndarray) -> np.ndarray:
        p, v, p_ref, v_ref = self.tracked_pos_vel(x_use, t)
        e = p - p_ref
        edot = v - v_ref
        s = self.sliding_surface(e, edot)
        u_pd = -self.kp * e - self.kd * edot
        u_tsm = -self.beta * np.tanh(s / np.float64(0.05))
        u_task = u_pd + u_tsm
        u = self.task_to_plant_u(u_task)
        u = np.clip(u, -self.u_limit, self.u_limit)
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
        u = self.tsmc_u(t_run, y_meas)
        xdot_ctrl = np.zeros(self.n, dtype=np.float64)
        result = ControllerResult(u_plnt=u, xdot_ctrl=xdot_ctrl, dictdata={})
        return result
