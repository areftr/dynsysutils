from dynsysutils.physmdl.element import PhysicalElement, PhysicalState
from dynsysutils.physmdl.electrical.electrical import ElectricalEntity
from beartype import beartype


@beartype
class ElectricalElementState(PhysicalState):
    pass


@beartype
class ElectricalElement(PhysicalElement, ElectricalEntity):
    state: ElectricalElementState

    def __init__(
        self,
        uid: int | None = None,
        state: ElectricalElementState | None = None,
    ) -> None:
        PhysicalElement.__init__(
            self,
            uid=uid,
            state=ElectricalElementState() if state is None else state,
        )
