from abc import ABC, abstractmethod

import numpy as np

from dynsysutils.control.control import Controller
from dynsysutils.dynplnt.types import DynSysSpec, InitCond
from dynsysutils.enums import TimeDomain
from dynsysutils.utils.subfields_repr import SubfieldsReprMixin


class DynPlntRunTime(SubfieldsReprMixin):
    t: float | None
    x_sys: np.ndarray | None
    y_plnt_ctrl_last: np.ndarray | None
    u_plnt_last: np.ndarray | None

    def __init__(self) -> None:
        self.t = None
        self.x_sys = None
        self.y_plnt_ctrl_last = None
        self.u_plnt_last = None


class DynamicPlant(ABC):
    spec: DynSysSpec
    controller: Controller | None
    initcond: InitCond | None
    runtime: DynPlntRunTime

    def __init__(self, spec: DynSysSpec) -> None:
        self.spec = spec
        self.controller = None
        self.initcond = None
        self.runtime = DynPlntRunTime()

    def reset_controller(self) -> None:
        self.controller = None
        self.spec.ctrl.n = None

    def bind_controller(self, controller: Controller) -> None:
        if self.controller is not None:
            raise RuntimeError("controller already bound")
        if controller.sysspec is not self.spec:
            raise RuntimeError("controller.sysspec must be the same object as plnt.spec")
        if self.spec.ctrl.n is None:
            raise RuntimeError("spec.ctrl.n must be set by the controller before bind")
        self.controller = controller
        controller.on_bound()

    def reset(self, t0: float = 0.0) -> None:
        if self.initcond is None:
            raise RuntimeError("initcond must be set before DynamicPlant.reset")
        if self.controller is None or self.controller.initcond is None:
            raise RuntimeError(
                "controller.initcond must be set before DynamicPlant.reset"
            )

        x0_plnt = self.initcond.x
        x0_ctrl = self.controller.initcond.x
        self.runtime.t = t0
        self.runtime.x_sys = np.concatenate([x0_plnt, x0_ctrl])

        if self.spec.plnt.output_timedomain == TimeDomain.Discrete:
            self.runtime.y_plnt_ctrl_last = np.zeros(self.spec.ctrl.ny_plnt)
        else:
            self.runtime.y_plnt_ctrl_last = None

        if self.spec.plnt.input_timedomain == TimeDomain.Discrete:
            self.runtime.u_plnt_last = np.zeros(self.spec.ctrl.nu_plnt)
        else:
            self.runtime.u_plnt_last = None

        print(f"[{type(self).__name__}] reset t={t0}")

    @abstractmethod
    def set_u_plnt(
        self,
        t: float,
        y_plnt: np.ndarray,
        x_ctrl: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray | None]:
        raise NotImplementedError

    @abstractmethod
    def get_plnt_output(self, t: float, x_plnt: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def get_y_plnt_ctrl(self, t: float, y_plnt: np.ndarray) -> np.ndarray:
        if self.spec.plnt.output_timedomain == TimeDomain.Discrete:
            y_plnt_ctrl = self.runtime.y_plnt_ctrl_last
        else:
            y_plnt_ctrl = y_plnt
        return y_plnt_ctrl

    def trig_plnt_output(self) -> None:
        t = self.runtime.t
        x_sys = self.runtime.x_sys
        n_plnt = self.spec.plnt.n
        y_plnt = self.get_plnt_output(t, x_sys[:n_plnt])
        self.runtime.y_plnt_ctrl_last = y_plnt

    def trig_plnt_input(self) -> None:
        t = self.runtime.t
        x_sys = self.runtime.x_sys
        n_plnt = self.spec.plnt.n
        x_plnt = x_sys[:n_plnt]
        x_ctrl = x_sys[n_plnt:]
        y_plnt = self.get_plnt_output(t, x_plnt)
        y_plnt_ctrl = self.get_y_plnt_ctrl(t, y_plnt)
        u_plnt, _ = self.controller.calculate(
            t, y_plnt_ctrl, x_ctrl,
        )
        self.runtime.u_plnt_last = u_plnt
