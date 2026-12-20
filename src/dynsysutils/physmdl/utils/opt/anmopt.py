from dynsysutils.utils.subfields_repr import SubfieldsReprMixin
from beartype import beartype


@beartype
class ModelAnmOpt(SubfieldsReprMixin):
    speed: float

    def __init__(self, speed: float = 1.0) -> None:
        self.speed = float(speed)
