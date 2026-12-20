import numpy as np

from dynsysutils.utils.subfields_repr import SubfieldsReprMixin


class PlantConf(SubfieldsReprMixin):
    pass


class PlantOpt(SubfieldsReprMixin):
    x0: np.ndarray | None

    def __init__(
        self,
        x0: np.ndarray | None = None,
    ) -> None:
        self.x0 = None if x0 is None else np.asarray(x0, dtype=np.float64).reshape(-1).copy()
