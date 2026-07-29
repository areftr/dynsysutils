from dynsysutils.physmdl.mechanical.sensor import (
    KinSensor,
    MechanicalSensor,
    KinBus,
    RotationalKinBus,
    TranslationalKinBus,
    TranslationalKinSensor,
    WrenchBus,
)
from dynsysutils.physmdl.mechanical.mechanical import MechanicalSignal, MechanicalSignalBus
import numpy as np

class SphericalJointSensor(MechanicalSensor):
    def __init__(self, N_max: int | None = None, name: str = "sjnt") -> None:
        super().__init__(N_max=N_max, name=name)
        self.add_bus(KinBus(name="kin"))
        self.add_bus(WrenchBus(name="con"))
        self.add_bus(WrenchBus(name="act"))

    def record_step(
        self,
        t: np.float64,
        pos: np.ndarray,
        vel: np.ndarray,
        acc: np.ndarray,
        quat: np.ndarray,
        omega: np.ndarray,
        alpha: np.ndarray,
        F_con: np.ndarray,
        T_con: np.ndarray,
        F_act: np.ndarray,
        T_act: np.ndarray,
    ) -> None:
        i_step = self._step(t)
        self.get_sig("kin.lin.pos").data[i_step, :] = pos
        self.get_sig("kin.lin.vel").data[i_step, :] = vel
        self.get_sig("kin.lin.acc").data[i_step, :] = acc
        self.get_sig("kin.rot.quat").data[i_step, :] = quat
        self.get_sig("kin.rot.omega").data[i_step, :] = omega
        self.get_sig("kin.rot.alpha").data[i_step, :] = alpha
        self.get_sig("con.frc").data[i_step, :] = F_con
        self.get_sig("con.trq").data[i_step, :] = T_con
        self.get_sig("act.frc").data[i_step, :] = F_act
        self.get_sig("act.trq").data[i_step, :] = T_act

    def plot(self, fig=None, axis_dict=None, label=None, signames=None, timespan=None, title=None, windowname=None, linetype=None):
        if signames is None:
            signames = ["kin.lin.pos", "kin.lin.vel", "kin.lin.acc", "kin.rot.omega", "kin.rot.alpha"]
        return self._plot_signals(fig=fig, axis_dict=axis_dict, label=label, signames=signames, timespan=timespan, title=title, windowname=windowname, linetype=linetype)


class RevoluteJointSensor(MechanicalSensor):
    def __init__(self, N_max: int | None = None, name: str = "hjnt") -> None:
        super().__init__(N_max=N_max, name=name)
        kin = MechanicalSignalBus(name="kin")
        kin.add_sig(MechanicalSignal(name="pos", unit="rad"))
        kin.add_sig(MechanicalSignal(name="vel", unit="rad/s"))
        kin.add_sig(MechanicalSignal(name="acc", unit="rad/s^2"))
        self.add_bus(kin)
        self.add_bus(WrenchBus(name="con"))
        self.add_sig(MechanicalSignal(name="act", unit="N.m"))

    def record_step(
        self,
        t: float,
        pos: np.ndarray,
        vel: np.ndarray,
        acc: np.ndarray,
        F_con: np.ndarray,
        T_con: np.ndarray,
        F_act: np.ndarray,
        T_act: np.ndarray,
    ) -> None:
        i_step = self._step(t)
        self.get_sig("kin.pos").data[i_step, :] = pos
        self.get_sig("kin.vel").data[i_step, :] = vel
        self.get_sig("kin.acc").data[i_step, :] = acc
        self.get_sig("con.frc").data[i_step, :] = F_con
        self.get_sig("con.trq").data[i_step, :] = T_con
        self.get_sig("act").data[i_step, :] = T_act

    def plot(self, fig=None, axis_dict=None, label=None, signames=None, timespan=None, title=None, windowname=None, linetype=None):
        if signames is None:
            signames = ["kin.pos", "kin.vel", "kin.acc", "act"]
        return self._plot_signals(fig=fig, axis_dict=axis_dict, label=label, signames=signames, timespan=timespan, title=title, windowname=windowname, linetype=linetype)


class RigidBodySensor(MechanicalSensor):
    def __init__(self, N_max: int | None = None, name: str = "body") -> None:
        super().__init__(N_max=N_max, name=name)

        rotkin = RotationalKinBus(name="rot")
  
        linkin = MechanicalSignalBus(name="linkin")
        org = KinSensor(name="org")
        org.get_bus("lin").add_sig(MechanicalSignal(name="F_ext", shape=(3,), unit="N"))
        org.get_bus("rot").add_sig(MechanicalSignal(name="T_ext", shape=(3,), unit="N.m"))
        linkin.add_bus(org)
        com = TranslationalKinBus(name="com")
        com.add_sig(MechanicalSignal(name="F_ext", shape=(3,), unit="N"))
        linkin.add_bus(com)

        ext = WrenchBus(name="ext")
       
        self.add_bus(org)
        self.add_bus(com)
        self.add_bus(linkin)
        self.add_bus(rotkin)
        self.add_bus(ext)

    def plot_lin(self, fig=None, axis_dict=None, label=None, timespan=None, title=None, windowname=None, linetype=None):
        return self._plot_signals(
            fig=fig,
            axis_dict=axis_dict,
            label=label,
            signames=["org.lin.pos", "org.lin.vel", "org.lin.acc"],
            timespan=timespan,
            title=title,
            windowname=windowname if windowname is not None else (title if title is not None else "Linear kinematics"),
            linetype=linetype,
        )

    def plot_rot(self, fig=None, axis_dict=None, label=None, timespan=None, title=None, windowname=None, linetype=None):
        return self._plot_signals(
            fig=fig,
            axis_dict=axis_dict,
            label=label,
            signames=["org.rot.omega", "org.rot.alpha"],
            timespan=timespan,
            title=title,
            windowname=windowname if windowname is not None else (title if title is not None else "Rotational kinematics"),
            linetype=linetype,
        )

    def plot_path(self, fig=None, ax=None, label=None, windowname=None, linetype=None, title=None):
        return self._plot_path(pos_key="org.lin.pos", fig=fig, ax=ax, label=label, windowname=windowname, linetype=linetype, title=title)


