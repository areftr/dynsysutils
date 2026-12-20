from dynsysutils.physmdl.element import PhysicalElement, PhysicalState
from dynsysutils.physmdl.magnetical.magnetical import MagneticalEntity
from beartype import beartype


@beartype
class MagneticalElementState(PhysicalState):
    pass


@beartype
class MagneticalElement(PhysicalElement, MagneticalEntity):
    state: MagneticalElementState

    def __init__(
        self,
        uid: int | None = None,
        state: MagneticalElementState | None = None,
    ) -> None:
        PhysicalElement.__init__(
            self,
            uid=uid,
            state=MagneticalElementState() if state is None else state,
        )
