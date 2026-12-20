import numpy as np

from dynsysutils.controller.controller import ControlParam, Controller, ControllerResult
from dynsysutils.controller.iotimespec import IoTimeSpec
from beartype import beartype


@beartype
class DummyClControlParam(ControlParam):
    A: np.ndarray
    omega: np.ndarray
    phi: np.ndarray


@beartype
class DummyClController(Controller):
    param: DummyClControlParam

    def __init__(
        self,
        name: str,
        nu_plnt: int,
        ny_plnt: int,
        iotimespec: IoTimeSpec | None = None,
    ) -> None:
        super().__init__(
            name=name,
            nu_plnt=nu_plnt,
            ny_plnt=ny_plnt,
            iotimespec=iotimespec,
            param=DummyClControlParam(),
        )
        self.set_params()

    def _default_params(self) -> None:
        nu = self.conf.nu_plnt
        self.param.A = np.array([0.5 + 0.1 * i for i in range(nu)])
        self.param.omega = np.array([1.0 + 0.5 * i for i in range(nu)])
        self.param.phi = np.array([0.1 * i for i in range(nu)])

    def set_params(self) -> None:
        self._default_params()

    def _calculate(
        self,
        t_run: np.float64,
        y_meas: np.ndarray,
        t_meas: np.float64,
        x_ctrl: np.ndarray | None = None,
    ) -> ControllerResult:
        _ = y_meas
        _ = t_meas
        _ = x_ctrl
        t = t_run
        u_plnt = self.param.A * np.cos(self.param.omega * t + self.param.phi)
        dictdata: dict[str, np.ndarray | np.float64] = {}
        xdot_ctrl = None
        return ControllerResult(u_plnt=u_plnt, xdot_ctrl=xdot_ctrl, dictdata=dictdata)
