import numpy as np

from dynsysutils.physmdl.mechanical.mechanical import (
    MechanicalSignal, 
    MechanicalSignalBus, 
    MechanicalSensor
   )

class ScalarTranslationalKinBus(MechanicalSignalBus):
    def __init__(self, name: str = "", label: str = "", **kwargs) -> None:
        super().__init__(name=name, label=label, **kwargs)
        self.add_sig(MechanicalSignal(name="pos", unit="m"))
        self.add_sig(MechanicalSignal(name="vel", unit="m/s"))
        self.add_sig(MechanicalSignal(name="acc", unit="m/s^2"))


class ScalarRotationalKinBus(MechanicalSignalBus):
    def __init__(self, name: str = "", label: str = "", **kwargs) -> None:
        super().__init__(name=name, label=label, **kwargs)
        self.add_sig(MechanicalSignal(name="quat", unit="1"))
        self.add_sig(MechanicalSignal(name="omega", unit="rad/s"))
        self.add_sig(MechanicalSignal(name="alpha", unit="rad/s^2"))


class TranslationalKinBus(MechanicalSignalBus):
    def __init__(self, name: str = "", label: str = "", **kwargs) -> None:
        super().__init__(name=name, label=label, **kwargs)
        self.add_sig(MechanicalSignal(name="pos", shape=(3, ), unit="m"))
        self.add_sig(MechanicalSignal(name="vel", shape=(3, ), unit="m/s"))
        self.add_sig(MechanicalSignal(name="acc", shape=(3, ), unit="m/s^2"))


class RotationalKinBus(MechanicalSignalBus):
    def __init__(self, name: str = "", label: str = "", **kwargs) -> None:
        super().__init__(name=name, label=label, **kwargs)
        self.add_sig(MechanicalSignal(name="quat", shape=(4, ), unit="1"))
        self.add_sig(MechanicalSignal(name="omega", shape=(3, ), unit="rad/s"))
        self.add_sig(MechanicalSignal(name="alpha", shape=(3, ), unit="rad/s^2"))


class KinBus(MechanicalSignalBus):
    def __init__(self, name: str = "", label: str = "", **kwargs) -> None:
        super().__init__(name=name, label=label, **kwargs)
        self.add_bus(TranslationalKinBus(name="lin"))
        self.add_bus(RotationalKinBus(name="rot"))


class WrenchBus(MechanicalSignalBus):
    def __init__(self, name: str = "", label: str = "", **kwargs) -> None:
        super().__init__(name=name, label=label, **kwargs)
        self.add_sig(MechanicalSignal(name="frc", shape=(3, ), unit="N"))
        self.add_sig(MechanicalSignal(name="trq", shape=(3, ), unit="N.m"))


class TranslationalKinSensor(TranslationalKinBus, MechanicalSensor):
    def __init__(self, N_max: int | None = None, name: str = "mech") -> None:
        super().__init__(N_max=N_max, name=name)

    def record_step(
        self,
        t: np.float64,
        pos: np.ndarray,
        vel: np.ndarray,
        acc: np.ndarray,
    ) -> None:
        i_step = self._step(t)
        self.get_sig("pos").data[i_step, :] = pos
        self.get_sig("vel").data[i_step, :] = vel
        self.get_sig("acc").data[i_step, :] = acc

    def plot(self, fig=None, axis_dict=None, label=None, signames=None, timespan=None, title=None, windowname=None, linetype=None):
        if signames is None:
            signames = ["pos", "vel", "acc"]
        return self._plot_signals(fig=fig, axis_dict=axis_dict, label=label, signames=signames, timespan=timespan, title=title, windowname=windowname, linetype=linetype)

    def plot_path(self, fig=None, ax=None, label=None, windowname=None, linetype=None, title=None):
        return self._plot_path(pos_key="pos", fig=fig, ax=ax, label=label, windowname=windowname, linetype=linetype, title=title)


class RotationalKinSensor(RotationalKinBus, MechanicalSensor):
    def __init__(self, N_max: int | None = None, name: str = "rot") -> None:
        super().__init__(N_max=N_max, name=name)

    def record_step(
        self,
        t: float,
        quat: np.ndarray,
        omega: np.ndarray,
        alpha: np.ndarray,
    ) -> None:
        i_step = self._step(t)
        self.get_sig("quat").data[i_step, :] = quat
        self.get_sig("omega").data[i_step, :] = omega
        self.get_sig("alpha").data[i_step, :] = alpha

    def plot(self, fig=None, axis_dict=None, label=None, signames=None, timespan=None, title=None, windowname=None, linetype=None):
        if signames is None:
            signames = ["quat", "omega", "alpha"]
        return self._plot_signals(fig=fig, axis_dict=axis_dict, label=label, signames=signames, timespan=timespan, title=title, windowname=windowname, linetype=linetype)


class KinSensor(KinBus, MechanicalSensor):
    def __init__(self, N_max: int | None = None, name: str = "frame") -> None:
        super().__init__(N_max=N_max, name=name)

    def record_step(
        self,
        t: float,
        pos: np.ndarray,
        vel: np.ndarray,
        acc: np.ndarray,
        quat: np.ndarray,
        omega: np.ndarray,
        alpha: np.ndarray,
    ) -> None:
        i_step = self._step(t)
        self.get_sig("lin.pos").data[i_step, :] = pos
        self.get_sig("lin.vel").data[i_step, :] = vel
        self.get_sig("lin.acc").data[i_step, :] = acc
        self.get_sig("rot.quat").data[i_step, :] = quat
        self.get_sig("rot.omega").data[i_step, :] = omega
        self.get_sig("rot.alpha").data[i_step, :] = alpha

    def plot(self, fig=None, axis_dict=None, label=None, signames=None, timespan=None, title=None, windowname=None, linetype=None):
        if signames is None:
            signames = ["lin.pos", "lin.vel", "lin.acc", "rot.omega", "rot.alpha"]
        return self._plot_signals(fig=fig, axis_dict=axis_dict, label=label, signames=signames, timespan=timespan, title=title, windowname=windowname, linetype=linetype)

    def plot_path(self, fig=None, ax=None, label=None, windowname=None, linetype=None, title=None):
        return self._plot_path(pos_key="lin.pos", fig=fig, ax=ax, label=label, windowname=windowname, linetype=linetype, title=title)


