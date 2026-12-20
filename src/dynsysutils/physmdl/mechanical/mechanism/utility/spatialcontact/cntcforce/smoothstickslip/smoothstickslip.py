from pathlib import Path

import numpy as np

from typing import TypeAlias

from dynsysutils.physmdl.mechanical.mechanism.utility.spatialcontact.spatialcontact import CntcForceModel
from dynsysutils.physmdl.mechanical.element.contact import ContactSensor
from beartype import beartype

NumericLike: TypeAlias = np.ndarray | np.float64 | int | bool

SmoothStickSlipParams: TypeAlias = (
    dict[str, dict[str, np.float64 | np.ndarray] | np.float64 | int]
)

_MU_EFF_DB_PATH = Path(__file__).resolve().parent / "data" / "mu_eff_db_checkpoint.npz"
_MU_EFF_DB_CACHE: tuple[np.ndarray, np.ndarray] | None = None


@beartype
def load_mu_eff_db() -> tuple[np.ndarray, np.ndarray]:
    global _MU_EFF_DB_CACHE
    if _MU_EFF_DB_CACHE is None:
        data = np.load(_MU_EFF_DB_PATH)
        _MU_EFF_DB_CACHE = (data["x"], data["y"])
    return _MU_EFF_DB_CACHE


@beartype
def smoothing(val: NumericLike, val_crit: np.float64) -> np.ndarray:
    val_arr = np.asarray(val, dtype=np.float64)
    r = val_arr / val_crit
    return np.where(r < 1, 3 * r ** 2 - 2 * r ** 3, 1.0)


@beartype
class SmoothStickSlip(CntcForceModel):
    params: SmoothStickSlipParams
    mu_eff: np.float64

    def __init__(self, params: SmoothStickSlipParams) -> None:
        self.params = params
        self.mu_eff = np.float64(0.0)

    def make_sensor(self, name: str) -> ContactSensor:
        from dynsysutils.physmdl.mechanical.mechanism.utility.spatialcontact.cntcforce.smoothstickslip.sensor import (
            StickSlipContactMechanicalSensor,
        )

        result = StickSlipContactMechanicalSensor(name=name)
        return result

    def cal_mu_eff(self, vt_mag: NumericLike) -> np.float64 | np.ndarray:
        frictional = self.params["frictional"]
        mu_s = float(frictional["mu_static"])
        mu_d = float(frictional["mu_dynamic"])
        v_brk = float(frictional["v_crit"])
        v_coul = v_brk / 10.0
        gamma = 1.0
        lam = 2.34
        v_st = v_brk / ((gamma / lam) ** (1.0 / lam))
        scale = float(np.exp(-gamma / lam) * ((gamma / lam) ** (gamma / lam)))
        vt_arr = np.asarray(vt_mag, dtype=np.float64)
        ratio = vt_arr / v_st
        mu_eff = (
            (1.0 / scale) * (mu_s - mu_d) * np.exp(-(ratio ** lam)) * (ratio ** gamma)
            + mu_d * np.tanh(vt_arr / v_coul)
        )
        if vt_arr.ndim == 0:
            return np.float64(mu_eff)
        return np.asarray(mu_eff, dtype=np.float64)

    def calculate_force(
        self,
        *,
        d_pen: np.float64,
        vn_mag: np.float64,
        vt_mag: np.float64,
    ) -> tuple[np.float64, np.float64, np.float64]:
        s = smoothing(d_pen, np.float64(self.params["normal"]["w"]))
        fn_prim = self.params["normal"]["k"] * d_pen - self.params["normal"]["b"] * vn_mag
        fn_prim = max(float(fn_prim), 0.0)
        fn_mag = float(s * fn_prim) if d_pen > np.finfo(float).eps else 0.0
        mu_eff = np.float64(self.cal_mu_eff(vt_mag))
        ft_mag = float(mu_eff * fn_mag)
        result = (np.float64(fn_mag), np.float64(ft_mag), mu_eff)
        return result

    def update_force(
        self,
        *,
        d_pen: np.float64,
        vn_mag: np.float64,
        vt_mag: np.float64,
    ) -> tuple[np.float64, np.float64]:
        fn_mag, ft_mag, mu_eff = self.calculate_force(
            d_pen=d_pen,
            vn_mag=vn_mag,
            vt_mag=vt_mag,
        )
        self.mu_eff = np.float64(mu_eff)
        return fn_mag, ft_mag


@beartype
class SimscapeDefaultStickSlip(SmoothStickSlip):
    def cal_mu_eff(self, vt_mag: NumericLike) -> np.float64 | np.ndarray:
        x = np.asarray(self.params["mu_eff_db"]["x"], dtype=np.float64)
        y = np.asarray(self.params["mu_eff_db"]["y"], dtype=np.float64)
        vt_arr = np.asarray(vt_mag, dtype=np.float64)
        if vt_arr.ndim == 0:
            idx = np.argmin(np.abs(x - vt_arr))
            return np.float64(y[idx])
        out = np.empty_like(vt_arr, dtype=np.float64)
        for i, v in np.ndenumerate(vt_arr):
            idx = np.argmin(np.abs(x - v))
            out[i] = y[idx]
        return out
