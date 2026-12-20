from dynsysutils.physmdl.mechanical.element.frame import WORLD_FRAME, Frame
from beartype import beartype


@beartype
class MechanicalWorld(Frame):
    """Deprecated alias: world is the global WORLD_FRAME singleton."""

    def __new__(cls) -> Frame:
        return WORLD_FRAME
