import numpy as np

from dynsysutils.enums import TimeDomain
from dynsysutils.controller.iotimespec import IoTimeSpec
from dynsysutils.utils.subfields_repr import SubfieldsReprMixin
from beartype import beartype


@beartype
class EngRunTime(SubfieldsReprMixin):
    iotimespec: IoTimeSpec
    ctrl_update_td: TimeDomain

    def __init__(
        self,
        iotimespec: IoTimeSpec,
        ctrl_update_td: TimeDomain = TimeDomain.Continuous,
    ) -> None:
        self.iotimespec = iotimespec
        self.ctrl_update_td = ctrl_update_td
        self._u_plnt: np.ndarray | None = None
        self._uhat_ctrl: np.ndarray | None = None
        self._yhat_plnt: np.ndarray | None = None
        self._y_plnt_meas: np.ndarray | None = None
        self._t_meas: np.float64 | None = None
        self._u_ctrl: np.ndarray | None = None
        self._t_ctrl: np.float64 | None = None
        self._dictdata_ctrl: dict[str, np.ndarray | np.float64] | None = None

    @property
    def u_plnt(self) -> np.ndarray | None:
        return self._u_plnt

    @u_plnt.setter
    def u_plnt(self, value: np.ndarray | None) -> None:
        self._u_plnt = value

    @property
    def uhat_ctrl(self) -> np.ndarray | None:
        return self._uhat_ctrl

    @uhat_ctrl.setter
    def uhat_ctrl(self, value: np.ndarray | None) -> None:
        self._uhat_ctrl = value

    @property
    def yhat_plnt(self) -> np.ndarray | None:
        return self._yhat_plnt

    @yhat_plnt.setter
    def yhat_plnt(self, value: np.ndarray | None) -> None:
        self._yhat_plnt = value

    @property
    def y_plnt_meas(self) -> np.ndarray | None:
        return self._y_plnt_meas

    @y_plnt_meas.setter
    def y_plnt_meas(self, value: np.ndarray | None) -> None:
        self._y_plnt_meas = value

    @property
    def t_meas(self) -> np.float64 | None:
        return self._t_meas

    @t_meas.setter
    def t_meas(self, value: np.float64 | None) -> None:
        self._t_meas = value

    @property
    def u_ctrl(self) -> np.ndarray | None:
        return self._u_ctrl

    @u_ctrl.setter
    def u_ctrl(self, value: np.ndarray | None) -> None:
        self._u_ctrl = value

    @property
    def t_ctrl(self) -> np.float64 | None:
        return self._t_ctrl

    @t_ctrl.setter
    def t_ctrl(self, value: np.float64 | None) -> None:
        self._t_ctrl = value

    @property
    def dictdata_ctrl(self) -> dict[str, np.ndarray | np.float64] | None:
        return self._dictdata_ctrl

    @dictdata_ctrl.setter
    def dictdata_ctrl(self, value: dict[str, np.ndarray | np.float64] | None) -> None:
        self._dictdata_ctrl = value
