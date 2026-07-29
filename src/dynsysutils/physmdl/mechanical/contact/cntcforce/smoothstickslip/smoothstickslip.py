from pathlib import Path

import numpy as np

from dynsysutils.physmdl.mechanical.contact.cntcforce.force import ContactForceModel

_MU_EFF_DB_PATH = Path(__file__).resolve().parent / "data" / "mu_eff_db_checkpoint.npz"
_MU_EFF_DB_CACHE: tuple[np.ndarray, np.ndarray] | None = None


def load_mu_eff_db() -> tuple[np.ndarray, np.ndarray]:
    global _MU_EFF_DB_CACHE
    if _MU_EFF_DB_CACHE is None:
        data = np.load(_MU_EFF_DB_PATH)
        _MU_EFF_DB_CACHE = (data["x"], data["y"])
    return _MU_EFF_DB_CACHE


def smoothing(val: object, val_crit: float) -> np.ndarray:
    val_arr = np.asarray(val, dtype=float)
    r = val_arr / val_crit
    return np.where(r < 1, 3 * r ** 2 - 2 * r ** 3, 1.0)


class SmoothStickSlip(ContactForceModel):
    params: dict

    def __init__(self, params: dict) -> None:
        self.params = params

    def cal_mu_eff(self, vt_mag: object) -> float | np.ndarray:
        x = np.asarray(self.params["mu_eff_db"]["x"], dtype=float)
        y = np.asarray(self.params["mu_eff_db"]["y"], dtype=float)
        vt_arr = np.asarray(vt_mag, dtype=float)
        if vt_arr.ndim == 0:
            idx = np.argmin(np.abs(x - vt_arr))
            return float(y[idx])
        out = np.empty_like(vt_arr, dtype=float)
        for i, v in np.ndenumerate(vt_arr):
            idx = np.argmin(np.abs(x - v))
            out[i] = y[idx]
        return out

    def cal_force(
        self, d_pen: float, v_pen: float, vt: object
    ) -> tuple[float, float, float]:
        s = smoothing(d_pen, self.params["normal"]["w"])
        fn_prim = self.params["normal"]["k"] * d_pen - self.params["normal"]["b"] * v_pen
        fn_prim = max(float(fn_prim), 0.0)
        fn_mag = float(s * fn_prim) if d_pen > np.finfo(float).eps else 0.0
        vt_arr = np.asarray(vt, dtype=float).reshape(-1)
        vt_mag = float(np.linalg.norm(vt_arr))
        mu_eff = self.cal_mu_eff(vt_mag)
        ff_mag = float(mu_eff * fn_mag)
        return fn_mag, ff_mag, float(mu_eff)
