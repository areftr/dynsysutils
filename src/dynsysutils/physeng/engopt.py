import numpy as np

from dynsysutils.enums import TimeDomain
from dynsysutils.utils.subfields_repr import SubfieldsReprMixin
from beartype import beartype


@beartype
class PhysEngSolverOpt(SubfieldsReprMixin):
    method: str
    ts_max: np.float64 | None
    rtol: np.float64 | None
    atol: np.float64 | None

    def __init__(
        self,
        method: str = "ode45",
        ts_max: np.float64 | None = None,
        rtol: np.float64 | None = np.float64(1e-3),
        atol: np.float64 | None = np.float64(1e-6),
    ) -> None:
        self.method = method
        self.ts_max = np.float64(1e-1) if ts_max is None else np.float64(ts_max)
        self.rtol = np.float64(1e-3) if rtol is None else np.float64(rtol)
        self.atol = np.float64(1e-6) if atol is None else np.float64(atol)


@beartype
class PhysEngOpt(SubfieldsReprMixin):
    solver: PhysEngSolverOpt
    ctrl_update_td: TimeDomain
    ts_ctrl_update: np.float64 | None

    def __init__(
        self,
        solver: PhysEngSolverOpt | None = None,
        ctrl_update_td: TimeDomain = TimeDomain.Continuous,
        ts_ctrl_update: float | np.float64 | None = None,
    ) -> None:
        self.solver = PhysEngSolverOpt() if solver is None else solver
        self.ctrl_update_td = ctrl_update_td
        self.ts_ctrl_update = (
            None if ts_ctrl_update is None else np.float64(ts_ctrl_update)
        )


