from abc import ABC, abstractmethod

import numpy as np

from dynsysutils.dynplnt.types import DynSysSpec
from dynsysutils.dynplnt.types import InitCond
from dynsysutils.signals.timeseries import TimeSeriesBus


class ControllerData(TimeSeriesBus):
    pass


class Controller(ABC):
    sysspec: DynSysSpec
    initcond: InitCond | None
    act_in_discrete: bool
    _step: ControllerData | None

    def __init__(self, sysspec: DynSysSpec, **kwargs) -> None:
        if kwargs:
            raise TypeError(f"{type(self).__name__}.__init__ unexpected kwargs: {sorted(kwargs)}")
        self.sysspec = sysspec
        self.initcond = None
        self.act_in_discrete = False
        self._step = None
        self.initialize()

    def initialize(self, t0: np.float64 = 0.0) -> None:
        pass

    def on_bound(self) -> None:
        pass

    def create_sensors(self) -> list[ControllerData]:
        return []

    def plot_results(
        self,
        simdata_list: list,
        labels: list[str] | None = None,
        linetypes: list[str] | None = None,
    ):
        raise NotImplementedError

    def on_record(self, recorder, i_step: int, dyn_out, t: float | None = None) -> None:
        pass

    def on_finished(self, recorder) -> None:
        pass

    def calculate(
        self,
        t: float,
        y_plnt: np.ndarray,
        x_ctrl: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        u_plnt, xdot_ctrl = self.calculate_u_plnt(t, y_plnt, x_ctrl)
        return u_plnt, xdot_ctrl

    @abstractmethod
    def calculate_u_plnt(
        self,
        t: float,
        y_plnt: np.ndarray,
        x_ctrl: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        raise NotImplementedError
