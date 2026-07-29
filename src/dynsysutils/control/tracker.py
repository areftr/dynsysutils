from __future__ import annotations

from enum import Enum

import numpy as np

from dynsysutils.control.control import Controller, ControllerData
from dynsysutils.dynplnt.types import DynSysSpec
from dynsysutils.physmdl.mechanical.mechanical import MechanicalSignal
from dynsysutils.physmdl.mechanical.sensor import TranslationalKinBus
from dynsysutils.signals.signal import SignalBus


class RefPath:
    def generate(self, t: float):
        raise NotImplementedError


class SensorCategory(Enum):
    Kin3dTrans = "kin_3d_trans"
    Kin3dRot = "kin_3d_rot"
    Kin1d = "kin_1d"


def _as_category_list(
    value: SensorCategory | list[SensorCategory] | tuple[SensorCategory, ...],
) -> list[SensorCategory]:
    if isinstance(value, SensorCategory):
        return [value]
    return list(value)


def _kin3d_trans_keys(prefix: str) -> dict[str, tuple[tuple[int, ...], str, str, str]]:
    return {
        f"{prefix}.lin.pos": ((0, 3), "m", "m", r"$r$"),
        f"{prefix}.lin.vel": ((0, 3), "m/s", "m/s", r"$v$"),
        f"{prefix}.lin.acc": ((0, 3), "m/s^2", "m/s^2", r"$a$"),
    }


def _kin3d_rot_keys(prefix: str) -> dict[str, tuple[tuple[int, ...], str, str, str]]:
    return {
        f"{prefix}.rot.omega": ((0, 3), "rad/s", "deg/s", r"$\omega$"),
        f"{prefix}.rot.alpha": ((0, 3), "rad/s^2", "deg/s^2", r"$\alpha$"),
    }


def _kin1d_keys(prefix: str) -> dict[str, tuple[tuple[int, ...], str, str, str]]:
    return {
        f"{prefix}.kin.pos": ((0, 1), "1", "1", r"$q$"),
        f"{prefix}.kin.vel": ((0, 1), "1", "1", r"$\dot{q}$"),
        f"{prefix}.kin.acc": ((0, 1), "1", "1", r"$\ddot{q}$"),
    }


def _keys_for_category(cat: SensorCategory, prefix: str) -> dict[str, tuple[tuple[int, ...], str, str, str]]:
    if cat == SensorCategory.Kin3dTrans:
        return _kin3d_trans_keys(prefix)
    if cat == SensorCategory.Kin3dRot:
        return _kin3d_rot_keys(prefix)
    return _kin1d_keys(prefix)


def _build_sensor_fields(
    index_map: dict[int, SensorCategory | list[SensorCategory] | tuple[SensorCategory, ...]],
    name_prefix: str,
) -> tuple[dict[str, np.ndarray], dict[str, str], dict[str, str], dict[str, str]]:
    data: dict[str, np.ndarray] = {}
    unit: dict[str, str] = {}
    plotunit: dict[str, str] = {}
    siglabel: dict[str, str] = {}
    for idx in sorted(index_map.keys()):
        cats = _as_category_list(index_map[idx])
        for cat in cats:
            prefix = f"{name_prefix}.{idx}.{cat.value}"
            for key, (shape, u, pu, lab) in _keys_for_category(cat, prefix).items():
                data[key] = np.empty(shape, dtype=float)
                unit[key] = u
                plotunit[key] = pu
                siglabel[key] = lab
    return data, unit, plotunit, siglabel


class TrackingData(ControllerData):
    y_map: dict[int, SensorCategory | list[SensorCategory] | tuple[SensorCategory, ...]]
    y_ref_map: dict[int, int]

    def __init__(
        self,
        y_map: dict[int, SensorCategory | list[SensorCategory] | tuple[SensorCategory, ...]],
        y_ref_map: dict[int, int],
        N_max: int | None = None,
        name: str = "ctrl_req",
    ) -> None:
        super().__init__(N_max=N_max, name=name)
        self.y_map = dict(y_map)
        self.y_ref_map = dict(y_ref_map)
        self.add_sig(MechanicalSignal(name="p_trck_ref", shape=(3,), unit="m"))
        self.add_sig(MechanicalSignal(name="v_trck_ref", shape=(3,), unit="m/s"))
        self.add_sig(MechanicalSignal(name="a_trck_ref", shape=(3,), unit="m/s^2"))

    def plot(self, fig=None, axis_dict=None, label=None, signames=None, timespan=None, title=None, windowname=None, linetype=None):
        result = self._plot_signals(
            fig=fig,
            axis_dict=axis_dict,
            label=label,
            signames=signames,
            timespan=timespan,
            title=title,
            windowname=windowname if windowname is not None else "TrackingData (new api)",
            linetype=linetype,
        )
        return result


class ControllerDesiredStatesData(ControllerData):
    def __init__(self, N_max: int | None = None, name: str = "des") -> None:
        super().__init__(N_max=N_max, name=name)
        org = SignalBus(name="org")
        org.add_bus(TranslationalKinBus(name="lin"))
        rot = SignalBus(name="rot")
        rot.add_sig(MechanicalSignal(name="omega", shape=(3,), unit="rad/s", plotunit="deg/s"))
        rot.add_sig(MechanicalSignal(name="alpha", shape=(3,), unit="rad/s^2", plotunit="deg/s^2"))
        org.add_bus(rot)
        self.add_bus(org)

    def plot_lin(self, fig=None, axis_dict=None, label=None, timespan=None, title=None, windowname=None, linetype=None):
        result = self._plot_signals(
            fig=fig,
            axis_dict=axis_dict,
            label=label,
            signames=["org.lin.pos", "org.lin.vel", "org.lin.acc"],
            timespan=timespan,
            title=title,
            windowname=windowname if windowname is not None else "Desired linear kinematics (new api)",
            linetype=linetype,
        )
        return result

    def plot_rot(self, fig=None, axis_dict=None, label=None, timespan=None, title=None, windowname=None, linetype=None):
        result = self._plot_signals(
            fig=fig,
            axis_dict=axis_dict,
            label=label,
            signames=["org.rot.omega", "org.rot.alpha"],
            timespan=timespan,
            title=title,
            windowname=windowname if windowname is not None else "Desired rotational kinematics (new api)",
            linetype=linetype,
        )
        return result


class TrackerController(Controller):
    refpath: RefPath | None
    x_map: dict[int, SensorCategory | list[SensorCategory] | tuple[SensorCategory, ...]]
    y_map: dict[int, SensorCategory | list[SensorCategory] | tuple[SensorCategory, ...]]
    y_ref_map: dict[int, int]

    def __init__(
        self,
        sysspec: DynSysSpec,
        refpath: RefPath | None = None,
        x_map: dict[int, SensorCategory | list[SensorCategory] | tuple[SensorCategory, ...]] | None = None,
        y_map: dict[int, SensorCategory | list[SensorCategory] | tuple[SensorCategory, ...]] | None = None,
        y_ref_map: dict[int, int] | None = None,
        **kwargs,
    ) -> None:
        self.refpath = refpath
        self.x_map = {} if x_map is None else dict(x_map)
        self.y_map = {} if y_map is None else dict(y_map)
        self.y_ref_map = {} if y_ref_map is None else dict(y_ref_map)
        print(
            f"[{type(self).__name__}] maps set "
            f"x_map={list(self.x_map.keys())} "
            f"y_map={list(self.y_map.keys())} "
            f"y_ref_map={dict(self.y_ref_map)}"
        )
        super().__init__(sysspec=sysspec, **kwargs)

    def create_sensors(self) -> list[ControllerData]:
        sensors = super().create_sensors()
        if self.y_map or self.y_ref_map:
            sensors.append(TrackingData(y_map=self.y_map, y_ref_map=self.y_ref_map, name="ctrl_req"))
        return sensors

    def on_record(self, recorder, i_step: int, dyn_out, t: float | None = None) -> None:
        super().on_record(recorder, i_step, dyn_out, t=t)
        if self.refpath is not None and "refpath" in recorder.ctrl:
            t_use = float(t) if t is not None else float(i_step)
            p_ref, v_ref, a_ref = self.refpath.generate(t_use)
            ref = recorder.ctrl["refpath"]
            if ref.has_sig("org.lin.pos"):
                ref.get_sig("org.lin.pos").data[i_step, :] = np.asarray(p_ref, dtype=np.float64).reshape(3)
                ref.get_sig("org.lin.vel").data[i_step, :] = np.asarray(v_ref, dtype=np.float64).reshape(3)
                ref.get_sig("org.lin.acc").data[i_step, :] = np.asarray(a_ref, dtype=np.float64).reshape(3)
        step = self._step
        if step is None:
            return
        if "ctrl_req" in recorder.ctrl and hasattr(step, "p_trck_ref"):
            req = recorder.ctrl["ctrl_req"]
            if req.has_sig("p_trck_ref"):
                req.get_sig("p_trck_ref").data[i_step, :] = np.asarray(step.p_trck_ref, dtype=np.float64).reshape(3)
                req.get_sig("v_trck_ref").data[i_step, :] = np.asarray(step.v_trck_ref, dtype=np.float64).reshape(3)
                req.get_sig("a_trck_ref").data[i_step, :] = np.asarray(step.a_trck_ref, dtype=np.float64).reshape(3)


class FullTrackerController(TrackerController):
    def create_sensors(self) -> list:
        sensors = super().create_sensors()
        names = {getattr(s, "name", "") for s in sensors}
        if "des" not in names:
            sensors.append(ControllerDesiredStatesData(name="des"))
        return sensors

    def on_record(self, recorder, i_step: int, dyn_out, t: float | None = None) -> None:
        super().on_record(recorder, i_step, dyn_out, t=t)
        step = self._step
        if step is None or "des" not in recorder.ctrl:
            return
        if not hasattr(step, "p_plnt_des"):
            return
        des = recorder.ctrl["des"]
        p_des = np.asarray(step.p_plnt_des, dtype=np.float64).reshape(-1)
        v_des = np.asarray(step.v_plnt_des, dtype=np.float64).reshape(-1)
        a_des = np.asarray(step.a_plnt_des, dtype=np.float64).reshape(-1)
        des.get_sig("org.lin.pos").data[i_step, :] = p_des[:3]
        des.get_sig("org.lin.vel").data[i_step, :] = v_des[:3]
        des.get_sig("org.lin.acc").data[i_step, :] = a_des[:3]
        if v_des.size >= 6 and des.has_sig("org.rot.omega"):
            des.get_sig("org.rot.omega").data[i_step, :] = v_des[3:6]
        if a_des.size >= 6 and des.has_sig("org.rot.alpha"):
            des.get_sig("org.rot.alpha").data[i_step, :] = a_des[3:6]

    def plot_des(self, simdata_list: list, labels: list[str] | None = None):
        fig = None
        axis_dict = None
        for i, sd in enumerate(simdata_list):
            if "des" not in sd.ctrl:
                continue
            label = None if labels is None else labels[i]
            des = sd.ctrl["des"]
            fig, axis_dict = des.plot_lin(
                fig=fig,
                axis_dict=axis_dict,
                label=label,
                timespan=sd.timespan,
                    windowname="Desired linear kinematics (new api)",
            )
        return fig, axis_dict

    def plot_results(
        self,
        simdata_list: list,
        labels: list[str] | None = None,
        linetypes: list[str] | None = None,
    ) -> list:
        figs = []
        fig_des, _ = self.plot_des(simdata_list, labels=labels)
        if fig_des is not None:
            figs.append(fig_des)
        return figs
