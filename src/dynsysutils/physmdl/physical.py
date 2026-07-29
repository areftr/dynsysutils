import numpy as np
from dynsysutils.utils.subfields_repr import SubfieldsReprMixin
from dynsysutils.signals.signal import Signal, SignalBus
from dynsysutils.signals.timeseries import TimeSeriesBus



class PhysicalModelComponent(SubfieldsReprMixin):
    pass



class PhysicalSignal(Signal, PhysicalModelComponent):
    unit: str
    plotunit: str

    def __init__(
        self,
        name: str = "",
        label: str = "",
        shape: tuple[int, ...] = (),
        dtype: np.dtype = np.float64,
        unit: str = "",
        plotunit: str | None = None,
    ) -> None:
        super().__init__(
            name=name,
            label=label,
            shape=shape,
            dtype=dtype,
        )
        self.unit = unit
        self.plotunit = unit if plotunit is None else plotunit


class PhysicalSignalBus(SignalBus, PhysicalModelComponent):
    pass

class Sensor(TimeSeriesBus, PhysicalModelComponent):
    pass

class PhysicalModel(SubfieldsReprMixin):
    pass




