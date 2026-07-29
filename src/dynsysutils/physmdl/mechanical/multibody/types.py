import numpy as np

from dynsysutils.enums import GeometryTypes
from dynsysutils.physmdl.mechanical.mechanical import MechanicalModelComponent


class Geometry(MechanicalModelComponent):
    type: GeometryTypes

    def __init__(self) -> None:
        self.type = GeometryTypes.Undefined


class MechanicalEnvironment(MechanicalModelComponent):
    g: float

    def __init__(self, g: float = 9.80665) -> None:
        self.g = float(g)
