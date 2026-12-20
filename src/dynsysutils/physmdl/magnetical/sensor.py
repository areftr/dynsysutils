from dynsysutils.physmdl.sensor import PhysicalSignal, Sensor
from dynsysutils.physmdl.magnetical.magnetical import MagneticalComp, MagneticalEntity
from beartype import beartype


@beartype
class MagneticalSignal(PhysicalSignal, MagneticalEntity):
    pass


@beartype
class MagneticalSensor(Sensor, MagneticalComp):
    def __init__(self, uid: int | None = None, name: str = "", label: str = "") -> None:
        Sensor.__init__(self, uid=uid, name=name, label=label)
