from dynsysutils.physmdl.element import PhysicalElement
from dynsysutils.physmdl.mechanical.mechanical import MechanicalEntity
from beartype import beartype


@beartype
class MechanicalElement(PhysicalElement, MechanicalEntity):
    pass
