import numpy as np

from dynsysutils.utils.subfields_repr import SubfieldsReprMixin


class ContactForceModel(SubfieldsReprMixin):
    def proj_ff(self, ff_mag: float, vt: object) -> np.ndarray:
        vt_arr = np.asarray(vt, dtype=float).reshape(-1)
        vt_mag = float(np.linalg.norm(vt_arr))
        if vt_mag > np.finfo(float).eps:
            return -vt_arr / vt_mag * ff_mag
        return np.zeros_like(vt_arr)
