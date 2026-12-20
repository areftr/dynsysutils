from dynsysutils.physmdl.sensor import PhysicalSignal, Sensor
from dynsysutils.physmdl.electrical.electrical import ElectricalComp, ElectricalEntity
from beartype import beartype


@beartype
class ElectricalSignal(PhysicalSignal, ElectricalEntity):
    pass


@beartype
class ElectricalSensor(Sensor, ElectricalComp):
    def __init__(self, uid: int | None = None, name: str = "", label: str = "") -> None:
        Sensor.__init__(self, uid=uid, name=name, label=label)
