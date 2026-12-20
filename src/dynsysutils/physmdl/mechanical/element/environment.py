import numpy as np
from beartype import beartype

from dynsysutils.physmdl.element import (
    PhysicalElementConf,
    PhysicalElementParam,
    PhysicalElementRuntime,
)
from dynsysutils.physmdl.mechanical.element.element import MechanicalElement
from dynsysutils.physmdl.mechanical.element.field import Field


@beartype
class MechanicalEnvironmentConf(PhysicalElementConf):
    pass


@beartype
class MechanicalEnvironmentParam(PhysicalElementParam):
    g: np.float64

    def __init__(self, g: np.float64 = np.float64(9.80665)) -> None:
        self.g = np.float64(g)


@beartype
class MechanicalEnvironmentRuntime(PhysicalElementRuntime):
    pass


@beartype
class MechanicalEnvironment(MechanicalElement):
    conf: MechanicalEnvironmentConf
    param: MechanicalEnvironmentParam
    runtime: MechanicalEnvironmentRuntime
    field: Field | None

    def __init__(
        self,
        g: np.float64 = np.float64(9.80665),
        field: Field | None = None,
        name: str = "environment",
    ) -> None:
        super().__init__(
            name=name,
            conf=MechanicalEnvironmentConf(),
            param=MechanicalEnvironmentParam(g=g),
            runtime=MechanicalEnvironmentRuntime(),
        )
        self.field = field
