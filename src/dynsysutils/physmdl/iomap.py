from beartype import beartype
@beartype
class ActuatorInputMapEntry:
    u_index: int
    component: str
    channel: str

    def __init__(self, u_index: int, component: str, channel: str = "eff") -> None:
        self.u_index = int(u_index)
        self.component = str(component)
        self.channel = str(channel)


@beartype
class SensorOutputMapEntry:
    y_index: int
    component: str
    signal: str
    axis: int | None

    def __init__(
        self,
        y_index: int,
        component: str,
        signal: str,
        axis: int | None = None,
    ) -> None:
        self.y_index = int(y_index)
        self.component = str(component)
        self.signal = str(signal)
        self.axis = axis


@beartype
class StateMapEntry:
    x_index: int
    component: str
    signal: str
    name: str
    unit: str
    conversion: float
    axis: int | None

    def __init__(
        self,
        x_index: int,
        component: str,
        signal: str,
        name: str | None = None,
        unit: str = "",
        conversion: float = 1.0,
        axis: int | None = None,
    ) -> None:
        self.x_index = int(x_index)
        self.component = str(component)
        self.signal = str(signal)
        self.name = str(signal if name is None else name)
        self.unit = str(unit)
        self.conversion = float(conversion)
        self.axis = axis
