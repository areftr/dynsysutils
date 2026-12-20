import numpy as np

from dynsysutils.controller.iotimespec import IoTimeSpec
from dynsysutils.utils.subfields_repr import SubfieldsReprMixin
from beartype import beartype


@beartype
class RunOpt(SubfieldsReprMixin):
    t0: np.float64
    tf: np.float64
    x0: np.ndarray | None
    iotimespec: IoTimeSpec

    def __init__(
        self,
        t0: np.float64 | float | None = None,
        tf: np.float64 | float | None = None,
        x0: np.ndarray | None = None,
        iotimespec: IoTimeSpec | None = None,
        ts_rec: np.float64 | float | None = None,
        tspan_rec: np.ndarray | list | None = None,
    ) -> None:
        self.t0 = np.float64(0.0) if t0 is None else np.float64(t0)
        self.tf = np.float64(5.0) if tf is None else np.float64(tf)
        self.x0 = None if x0 is None else x0.copy()
        io = IoTimeSpec() if iotimespec is None else iotimespec
        if ts_rec is not None and io.ts_rec is None:
            io.ts_rec = np.float64(ts_rec)
        if tspan_rec is not None and io.tspan_rec is None:
            io.tspan_rec = np.asarray(tspan_rec, dtype=np.float64).reshape(-1).copy()
        self.iotimespec = io
