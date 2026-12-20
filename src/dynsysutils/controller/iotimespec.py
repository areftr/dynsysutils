import numpy as np

from dynsysutils.enums import TimeDomain
from dynsysutils.utils.subfields_repr import SubfieldsReprMixin


class IoTimeSpec(SubfieldsReprMixin):
    td_actuation: TimeDomain
    td_meas: TimeDomain
    ts_actuation: np.float64 | None
    ts_meas: np.float64 | None
    ts_rec: np.float64 | None
    tspan_rec: np.ndarray | None

    def __init__(
        self,
        td_actuation: TimeDomain = TimeDomain.Continuous,
        td_meas: TimeDomain = TimeDomain.Continuous,
        ts_actuation: float | np.float64 | None = None,
        ts_meas: float | np.float64 | None = None,
        ts_rec: float | np.float64 | None = None,
        tspan_rec: np.ndarray | list | None = None,
    ) -> None:
        self.td_actuation = td_actuation
        self.td_meas = td_meas
        self.ts_actuation = None if ts_actuation is None else np.float64(ts_actuation)
        self.ts_meas = None if ts_meas is None else np.float64(ts_meas)
        self.ts_rec = None if ts_rec is None else np.float64(ts_rec)
        self.tspan_rec = (
            None
            if tspan_rec is None
            else np.asarray(tspan_rec, dtype=np.float64).reshape(-1).copy()
        )
