from beartype import beartype
import numpy as np

from dynsysutils.physmdl.physical import PhysicalEntity
from dynsysutils.physmdl.sensor import Sensor
from dynsysutils.utils.subfields_repr import SubfieldsReprMixin


@beartype
class PhysicalElementConf(SubfieldsReprMixin):
    pass


@beartype
class PhysicalElementParam(SubfieldsReprMixin):
    pass


@beartype
class PhysicalElementRuntime(SubfieldsReprMixin):
    pass


@beartype
class PhysicalElement(PhysicalEntity):
    name: str | None
    conf: PhysicalElementConf
    param: PhysicalElementParam
    runtime: PhysicalElementRuntime

    def __init__(
        self,
        name: str | None = None,
        conf: PhysicalElementConf | None = None,
        param: PhysicalElementParam | None = None,
        runtime: PhysicalElementRuntime | None = None,
    ) -> None:
        self.name = name
        self.conf = PhysicalElementConf() if conf is None else conf
        self.param = PhysicalElementParam() if param is None else param
        self.runtime = PhysicalElementRuntime() if runtime is None else runtime


@beartype
class PhysicalState(PhysicalEntity):
    @property
    def n(self) -> int:
        raise NotImplementedError

    def get(self) -> np.ndarray:
        raise NotImplementedError

    def set(self, x: np.ndarray) -> None:
        raise NotImplementedError


@beartype
class PhysicalComp(PhysicalElement):
    uname: str
    desc: str | None

    def __init__(
        self,
        uname: str,
        conf: PhysicalElementConf | None = None,
        param: PhysicalElementParam | None = None,
        runtime: PhysicalElementRuntime | None = None,
    ) -> None:
        PhysicalElement.__init__(self, name=uname, conf=conf, param=param, runtime=runtime)
        self.uname = uname
        self.desc = None


@beartype
class ActuatableComp(PhysicalComp):
    @property
    def nu(self) -> int:
        raise NotImplementedError


@beartype
class SensibleComp(PhysicalComp):
    def gen_recdata_list(self) -> list[Sensor]:
        return []
