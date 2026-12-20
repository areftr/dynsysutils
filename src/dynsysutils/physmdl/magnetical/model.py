from dynsysutils.physmdl.magnetical.magnetical import MagneticalEntity
from dynsysutils.physmdl.model import PhysicalModel
import numpy as np
from beartype import beartype


@beartype
class MagneticalModel(PhysicalModel, MagneticalEntity):
    def __init__(self, name: str = "magmdl") -> None:
        PhysicalModel.__init__(self, name=name)

    def create_equation(
        self,
        x: np.ndarray,
        u: np.ndarray | None = None,
    ) -> None:
        _ = x
        _ = u
        raise NotImplementedError
