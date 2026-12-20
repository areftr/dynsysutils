from dynsysutils.utils.subfields_repr import SubfieldsReprMixin
from beartype import beartype


@beartype
class EvlOpt(SubfieldsReprMixin):
    tol: float

    def __init__(self, tol: float = 1e-6) -> None:
        self.tol = float(tol)
