import numpy as np

from beartype import beartype

from dynsysutils.datalib.signal import Signal, SignalBus
from dynsysutils.datalib.timeseries import TimeSeriesBus
from dynsysutils.physmdl.physical import PhysicalEntity

_MECH_SYMBOL: dict[str, str] = {
    "pos": r"r",
    "vel": r"v",
    "acc": r"a",
    "theta": r"\theta",
    "omega": r"\omega",
    "alpha": r"\alpha",
    "frc": r"F",
    "trq": r"\tau",
    "quat": r"q",
    "r_o": r"r_{o}",
    "v_o": r"v_{o}",
    "R": r"R",
}


@beartype
class PhysicalSignal(Signal, PhysicalEntity):
    def __init__(
        self,
        name: str = "",
        label: str = "",
        shape: tuple[int, ...] = (),
        dtype: np.dtype = np.dtype(np.float64),
        unit: str = "",
        plotunit: str | None = None,
        symbol: str = "",
    ) -> None:
        sym = symbol if symbol != "" else (_MECH_SYMBOL[name] if name in _MECH_SYMBOL else name)
        super().__init__(
            name=name,
            label=label,
            shape=shape,
            dtype=dtype,
            unit=unit,
            plotunit=plotunit,
            symbol=sym,
        )


@beartype
class TensorialSignal(PhysicalSignal):
    """PhysicalSignal tagged with a reference frame name (e.g. for [omega_x]_{frame} plotting)."""

    frame: str

    def __init__(
        self,
        name: str = "",
        label: str = "",
        shape: tuple[int, ...] = (),
        dtype: np.dtype = np.dtype(np.float64),
        unit: str = "",
        plotunit: str | None = None,
        symbol: str = "",
        frame: str = "global",
    ) -> None:
        super().__init__(
            name=name,
            label=label,
            shape=shape,
            dtype=dtype,
            unit=unit,
            plotunit=plotunit,
            symbol=symbol,
        )
        self.frame = frame


@beartype
class Sensor(TimeSeriesBus, PhysicalEntity):
    uname: str
    name: str
    desc: str | None
    attach: str | None

    def __init__(self, uid: int | None = None, name: str = "", label: str = "") -> None:
        _ = uid
        TimeSeriesBus.__init__(self, name=name, label=label)
        self.uname = name
        self.name = name
        self.desc = None
        self.attach = None
        if label == "":
            self.label = name

    def get_layout(self) -> dict[str, None | dict]:
        result = _signal_bus_layout(self)
        return result


@beartype
def _signal_bus_layout(bus: SignalBus) -> dict[str, None | dict]:
    layout: dict[str, None | dict] = {}
    for child in bus._bus_list:
        layout[child.name] = _signal_bus_layout(child)
    for sig in bus._sig_list:
        layout[sig.name] = None
    return layout
