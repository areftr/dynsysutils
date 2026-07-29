from dynsysutils.enums import TimeDomain
import numpy as np

from dynsysutils.utils.require_nonneg_int import require_nonneg_int
from dynsysutils.utils.subfields_repr import SubfieldsReprMixin


class _PlntSpec:
    n: int
    nu: int
    ny: int
    np: int
    nv: int
    input_timedomain: TimeDomain
    output_timedomain: TimeDomain

    def __init__(
        self,
        n: int,
        nu: int,
        ny: int,
        np: int,
        nv: int,
        input_timedomain: TimeDomain,
        output_timedomain: TimeDomain,
    ) -> None:
        self.n = n
        self.nu = nu
        self.ny = ny
        self.np = np
        self.nv = nv
        self.input_timedomain = input_timedomain
        self.output_timedomain = output_timedomain


class _CtrlSpec:
    nu_plnt: int
    ny_plnt: int
    n: int | None

    def __init__(
        self,
        nu_plnt_ctrl: int = 0,
        ny_plnt_ctrl: int = 0,
        n_ctrl: int | None = None,
    ) -> None:
        self.nu_plnt = require_nonneg_int("nu_plnt_ctrl", nu_plnt_ctrl)
        self.ny_plnt = require_nonneg_int("ny_plnt_ctrl", ny_plnt_ctrl)
        if n_ctrl is not None:
            self.n = require_nonneg_int("n_ctrl", n_ctrl)
        else:
            self.n = None


class DynSysSpec:
    plnt: _PlntSpec
    ctrl: _CtrlSpec

    def __init__(
        self,
        n_plnt: int,
        nu_plnt: int,
        ny_plnt: int,
        np_plnt: int,
        nv_plnt: int,
        input_timedomain: TimeDomain,
        output_timedomain: TimeDomain,
        nu_plnt_ctrl: int,
        ny_plnt_ctrl: int,
        n_ctrl: int | None = None,
    ) -> None:
        n_plnt = require_nonneg_int("n_plnt", n_plnt)
        nu_plnt = require_nonneg_int("nu_plnt", nu_plnt)
        ny_plnt = require_nonneg_int("ny_plnt", ny_plnt)
        np_plnt = require_nonneg_int("np_plnt", np_plnt)
        nv_plnt = require_nonneg_int("nv_plnt", nv_plnt)
        if np_plnt + nv_plnt != n_plnt:
            raise ValueError(
                f"np_plnt + nv_plnt must equal n_plnt; got {np_plnt}+{nv_plnt}!={n_plnt}"
            )
        self.plnt = _PlntSpec(
            n=n_plnt,
            nu=nu_plnt,
            ny=ny_plnt,
            np=np_plnt,
            nv=nv_plnt,
            input_timedomain=input_timedomain,
            output_timedomain=output_timedomain,
        )
        self.ctrl = _CtrlSpec(
            nu_plnt_ctrl=nu_plnt_ctrl,
            ny_plnt_ctrl=ny_plnt_ctrl,
            n_ctrl=n_ctrl,
        )

    @property
    def n(self) -> int:
        if self.ctrl.n is None:
            raise ValueError("n_ctrl is not set")
        return self.plnt.n + self.ctrl.n


class InitCond(SubfieldsReprMixin):
    _n: int

    def __init__(self, n: int) -> None:
        self._n = int(n)

    @property
    def n(self) -> int:
        return self._n

    @property
    def x(self) -> np.ndarray:
        return np.zeros(self._n, dtype=float)


class PlntDynamicData(SubfieldsReprMixin):
    xdot: np.ndarray

    def __init__(self, xdot: np.ndarray) -> None:
        self.xdot = xdot
