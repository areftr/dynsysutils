from dynsysutils.physmdl.model import PhysicalModel
from dynsysutils.physmdl.electrical.model import ElectricalModel
from dynsysutils.physmdl.magnetical.model import MagneticalModel
from dynsysutils.physmdl.mechanical.model import MechanicalModel
from beartype import beartype



@beartype
class MultiDomainModel(PhysicalModel):
    mechanical: MechanicalModel | None
    electrical: ElectricalModel | None
    magnetical: MagneticalModel | None
    mixed: MechanicalModel | ElectricalModel | MagneticalModel | None

    def __init__(
        self,
        name: str,
    ) -> None:
        super().__init__( name = "Multi-Domain Physical Model")
        self.mechanical = None
        self.electrical = None
        self.magnetical = None
        self.mixed = None
