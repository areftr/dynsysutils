from dynsysutils.physmdl.element import (
    PhysicalComp,
    PhysicalElementConf,
    PhysicalElementParam,
    PhysicalElementRuntime,
)
from dynsysutils.physmdl.physical import PhysicalEntity
from beartype import beartype


@beartype
class MechanicalEntity(PhysicalEntity):
    pass


@beartype
class MechanicalComp(PhysicalComp, MechanicalEntity):
    def __init__(
        self,
        uname: str,
        conf: PhysicalElementConf | None = None,
        param: PhysicalElementParam | None = None,
        runtime: PhysicalElementRuntime | None = None,
    ) -> None:
        PhysicalComp.__init__(self, uname=uname, conf=conf, param=param, runtime=runtime)
