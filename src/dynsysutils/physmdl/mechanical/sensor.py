import numpy as np

from dynsysutils.datalib.signal import SignalBus
from dynsysutils.physmdl.mechanical.mechanical import MechanicalComp, MechanicalEntity
from dynsysutils.physmdl.sensor import PhysicalSignal, Sensor, TensorialSignal
from beartype import beartype


@beartype
class MechanicalSignal(PhysicalSignal):
    pass


@beartype
class MechanicalSignalBus(SignalBus, MechanicalEntity):
    def __init__(
        self,
        uid: int | None = None,
        name: str = "",
        label: str = "",
        N_max: int | None = None,
    ) -> None:
        SignalBus.__init__(self, name=name, label=label)


@beartype
class MechanicalSensor(Sensor, MechanicalEntity):
    def __init__(
        self,
        uid: int | None = None,
        name: str = "",
        label: str = "",
        N_max: int | None = None,
    ) -> None:
        Sensor.__init__(self, uid=uid, name=name, label=label)

    def record_cmd(self, u_j: np.ndarray, i_step: int) -> None:
        _ = u_j
        _ = i_step
        return None


@beartype
class ScalarTranslationalKinBus(MechanicalSignalBus):
    def __init__(
        self,
        name: str = "",
        label: str = "",
        sense_deriv: bool = False,
        **kwargs,
    ) -> None:
        super().__init__(name=name, label=label, **kwargs)
        self.add_sig(MechanicalSignal(name="pos", unit="m"))
        self.add_sig(MechanicalSignal(name="vel", unit="m/s"))
        if sense_deriv:
            self.add_sig(MechanicalSignal(name="acc", unit="m/s^2"))


@beartype
class ScalarRotationalKinBus(MechanicalSignalBus):
    def __init__(
        self,
        name: str = "",
        label: str = "",
        sense_deriv: bool = False,
        **kwargs,
    ) -> None:
        super().__init__(name=name, label=label, **kwargs)
        self.add_sig(MechanicalSignal(name="theta", unit="rad"))
        self.add_sig(MechanicalSignal(name="omega", unit="rad/s"))
        if sense_deriv:
            self.add_sig(MechanicalSignal(name="alpha", unit="rad/s^2"))


@beartype
class TranslationalKinBus(MechanicalSignalBus):
    def __init__(
        self,
        name: str = "",
        label: str = "",
        sense_deriv: bool = False,
        frame: str = "global",
        **kwargs,
    ) -> None:
        super().__init__(name=name, label=label, **kwargs)
        self.add_sig(TensorialSignal(name="pos", shape=(3,), unit="m", frame=frame))
        self.add_sig(TensorialSignal(name="vel", shape=(3,), unit="m/s", frame=frame))
        if sense_deriv:
            self.add_sig(TensorialSignal(name="acc", shape=(3,), unit="m/s^2", frame=frame))


@beartype
class RotationalKinBus(MechanicalSignalBus):
    def __init__(
        self,
        name: str = "",
        label: str = "",
        sense_deriv: bool = False,
        frame: str = "global",
        **kwargs,
    ) -> None:
        super().__init__(name=name, label=label, **kwargs)
        self.add_sig(MechanicalSignal(name="quat", shape=(4,), unit="1"))
        self.add_sig(TensorialSignal(name="omega", shape=(3,), unit="rad/s", frame=frame))
        if sense_deriv:
            self.add_sig(TensorialSignal(name="alpha", shape=(3,), unit="rad/s^2", frame=frame))


@beartype
class KinBus(MechanicalSignalBus):
    def __init__(
        self,
        name: str = "",
        label: str = "",
        sense_deriv: bool = False,
        frame: str = "global",
        **kwargs,
    ) -> None:
        super().__init__(name=name, label=label, **kwargs)
        self.add_bus(TranslationalKinBus(name="lin", sense_deriv=sense_deriv, frame=frame))
        self.add_bus(RotationalKinBus(name="rot", sense_deriv=sense_deriv, frame=frame))


@beartype
class WrenchBus(MechanicalSignalBus):
    def __init__(
        self,
        name: str = "",
        label: str = "",
        frame: str = "global",
        **kwargs,
    ) -> None:
        super().__init__(name=name, label=label, **kwargs)
        self.add_sig(TensorialSignal(name="frc", shape=(3,), unit="N", frame=frame))
        self.add_sig(TensorialSignal(name="trq", shape=(3,), unit="N.m", frame=frame))


@beartype
class TranslationalKinSensor(MechanicalSensor):
    def __init__(
        self,
        N_max: int | None = None,
        name: str = "mech",
        sense_deriv: bool = False,
        frame: str = "global",
    ) -> None:
        MechanicalSensor.__init__(self, name=name, N_max=N_max)
        self.add_sig(TensorialSignal(name="pos", shape=(3,), unit="m", frame=frame))
        self.add_sig(TensorialSignal(name="vel", shape=(3,), unit="m/s", frame=frame))
        if sense_deriv:
            self.add_sig(TensorialSignal(name="acc", shape=(3,), unit="m/s^2", frame=frame))


@beartype
class RotationalKinSensor(RotationalKinBus, MechanicalSensor):
    def __init__(
        self,
        N_max: int | None = None,
        name: str = "rot",
        sense_deriv: bool = False,
    ) -> None:
        super().__init__(N_max=N_max, name=name, sense_deriv=sense_deriv)


@beartype
class KinSensor(KinBus, MechanicalSensor):
    def __init__(
        self,
        N_max: int | None = None,
        name: str = "frame",
        sense_deriv: bool = False,
    ) -> None:
        super().__init__(N_max=N_max, name=name, sense_deriv=sense_deriv)


