from dynsysutils.physmdl.electrical.electrical import ElectricalEntity
from dynsysutils.physmdl.model import PhysicalModel
import numpy as np
from beartype import beartype


@beartype
class ElectricalModel(PhysicalModel, ElectricalEntity):
    def __init__(self, name: str = "elecmdl") -> None:
        PhysicalModel.__init__(self, name=name)

    def create_equation(
        self,
        x: np.ndarray,
        u: np.ndarray | None = None,
    ) -> None:
        _ = x
        _ = u
        raise NotImplementedError
