from dynsysutils.physmdl.element import PhysicalComp
from dynsysutils.physmdl.physical import PhysicalEntity
from beartype import beartype


@beartype
class ElectricalEntity(PhysicalEntity):
    pass


@beartype
class ElectricalComp(PhysicalComp, ElectricalEntity):
    def __init__(self, uid: int | None = None, uname: str | None = None) -> None:
        name = uname if uname is not None else (
            f"elec_{uid}" if uid is not None else "elec"
        )
        PhysicalComp.__init__(self, uname=name)
