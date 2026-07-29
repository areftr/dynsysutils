from abc import abstractmethod

import numpy as np

from dynsysutils.dynplnt.dynplnt import DynamicPlant
from dynsysutils.dynplnt.types import DynSysSpec, PlntDynamicData
from dynsysutils.enums import TimeDomain
from dynsysutils.signals.recdata import RunRecord
from dynsysutils.utils.subfields_repr import SubfieldsReprMixin


class DynFcnResult(SubfieldsReprMixin):
    xdot: np.ndarray
    u_plnt: np.ndarray
    plnt: PlntDynamicData

    def __init__(
        self,
        xdot: np.ndarray,
        u_plnt: np.ndarray,
        plnt: PlntDynamicData,
    ) -> None:
        self.xdot = xdot
        self.u_plnt = u_plnt
        self.plnt = plnt


class MathDynPlnt(DynamicPlant):
    recorder: RunRecord | None

    def __init__(self, spec: DynSysSpec) -> None:
        super().__init__(spec=spec)
        self.recorder = None

    @abstractmethod
    def dyn_plnt(
        self,
        t: float,
        x_plnt: np.ndarray,
        u_plnt: np.ndarray,
    ) -> PlntDynamicData:
        raise NotImplementedError

    def get_plnt_output(self, t: float, x_plnt: np.ndarray) -> np.ndarray:
        y_plnt = x_plnt
        return y_plnt

    def set_u_plnt(
        self,
        t: float,
        y_plnt: np.ndarray,
        x_ctrl: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray | None]:
        y_plnt_ctrl = self.get_y_plnt_ctrl(t, y_plnt)

        if self.spec.plnt.input_timedomain == TimeDomain.Discrete:
            if self.controller.act_in_discrete is True:
                raise NotImplementedError("controller.act_in_discrete is not implemented")
            _, _ = self.controller.calculate(
                t, y_plnt_ctrl, x_ctrl,
            )
            u_plnt = self.runtime.u_plnt_last
            xdot_ctrl = np.zeros(self.spec.ctrl.n)
        else:
            u_plnt, xdot_ctrl = self.controller.calculate(
                t, y_plnt_ctrl, x_ctrl,
            )

        return u_plnt, xdot_ctrl

    def dyn_fcn(self, t: float, x: np.ndarray) -> DynFcnResult:
        n_plnt = self.spec.plnt.n
        x_plnt = x[:n_plnt]
        x_ctrl = x[n_plnt:]
        y_plnt = self.get_plnt_output(t, x_plnt)
        u_plnt, xdot_ctrl = self.set_u_plnt(t, y_plnt, x_ctrl)
        plnt = self.dyn_plnt(t, x_plnt, u_plnt)
        xdot_sys = np.concatenate([plnt.xdot, xdot_ctrl])
        dyn_out = DynFcnResult(
            xdot=xdot_sys,
            u_plnt=u_plnt,
            plnt=plnt,
        )
        return dyn_out

    def _rhs(self, t: float, x: np.ndarray) -> np.ndarray:
        dyn_out = self.dyn_fcn(t, x)
        return dyn_out.xdot

    @abstractmethod
    def record(
        self,
        i_step: int,
        t: float,
        x_sys: np.ndarray,
        dyn_out: DynFcnResult,
    ) -> None:
        raise NotImplementedError

    @abstractmethod
    def allocate_recorder(self, N: int) -> RunRecord:
        raise NotImplementedError
