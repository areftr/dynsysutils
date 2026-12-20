from collections.abc import Callable

import numpy as np
from beartype import beartype

from dynsysutils.controller.controller import ControlParam, Controller
from dynsysutils.enums import TimeDomain
from dynsysutils.controller.iotimespec import IoTimeSpec


@beartype
class ConstrainedController(Controller):
    def __init__(
        self,
        name: str,
        nu_plnt: int,
        ny_plnt: int,
        iotimespec: IoTimeSpec | None = None,
        n_plnt: int | None = None,
        n: int = 0,
        td_update: TimeDomain | None = None,
        ts_update: float | np.float64 | None = None,
        use_desc_step: bool | None = None,
        param: ControlParam | None = None,
        u_min: np.ndarray | None = None,
        u_max: np.ndarray | None = None,
        u_limit: np.float64 | None = None,
        state_min: np.ndarray | None = None,
        state_max: np.ndarray | None = None,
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
            param=param,
        )
        self.param.u_min = u_min
        self.param.u_max = u_max
        self.param.u_limit = u_limit
        self.param.state_min = state_min
        self.param.state_max = state_max
        self.runtime.n_sat = 0

    def reset(self) -> None:
        super().reset()
        self.runtime.n_sat = 0

    def set_input_bounds(self, u_min: np.ndarray, u_max: np.ndarray) -> None:
        self.param.u_min = u_min
        self.param.u_max = u_max
        print(f"[{self.name}] input bounds updated")

    def set_input_limit(self, u_limit: np.float64) -> None:
        self.param.u_limit = u_limit
        print(f"[{self.name}] u_limit={self.param.u_limit}")

    def set_state_bounds(self, state_min: np.ndarray, state_max: np.ndarray) -> None:
        self.param.state_min = state_min
        self.param.state_max = state_max
        print(f"[{self.name}] state bounds updated")

    def clip_input(self, u_raw: np.ndarray) -> np.ndarray:
        u_clip = u_raw.copy()
        if self.param.u_limit is not None:
            u_clip = np.clip(u_clip, -self.param.u_limit, self.param.u_limit)
        if self.param.u_min is not None and self.param.u_max is not None:
            u_clip = np.clip(u_clip, self.param.u_min, self.param.u_max)
        gap = np.float64(np.max(np.abs(u_raw - u_clip)))
        if gap > np.float64(0.0) and self.opt.td_update != TimeDomain.Continuous:
            self.runtime.n_sat = self.runtime.n_sat + 1
        return u_clip
