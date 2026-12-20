from dynsysutils.utils.subfields_repr import SubfieldsReprMixin


class AnmOpt(SubfieldsReprMixin):
    speed: float

    def __init__(self, speed: float = 1.0) -> None:
        self.speed = float(speed)
