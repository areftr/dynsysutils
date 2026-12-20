from dynsysutils.physmdl.element import PhysicalComp
from dynsysutils.physmdl.physical import PhysicalEntity
from beartype import beartype


@beartype
class MagneticalEntity(PhysicalEntity):
    pass


@beartype
class MagneticalComp(PhysicalComp, MagneticalEntity):
    def __init__(self, uid: int | None = None, uname: str | None = None) -> None:
        name = uname if uname is not None else (
            f"mag_{uid}" if uid is not None else "mag"
        )
        PhysicalComp.__init__(self, uname=name)
