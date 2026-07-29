from __future__ import annotations

import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from dynsysutils.control.control import Controller, ControllerData
from dynsysutils.dynplnt.types import DynSysSpec
from dynsysutils.physmdl.mechanical.mechanical import MechanicalSignal


class LyapunovData(ControllerData):
    def __init__(self, N_max: int | None = None, name: str = "lyap") -> None:
        super().__init__(N_max=N_max, name=name)
        self.add_sig(MechanicalSignal(name="V", unit="1"))
        self.add_sig(MechanicalSignal(name="Vdot", unit="1"))

    def plot_lyapunov(
        self,
        fig: Figure | None = None,
        axes: list[Axes] | None = None,
        label: str | None = None,
        timespan: np.ndarray | None = None,
        windowname: str | None = None,
        linetype: str | None = None,
    ) -> tuple[Figure, list[Axes]]:
        import matplotlib.pyplot as plt

        if timespan is not None:
            t = np.asarray(timespan, dtype=np.float64).reshape(-1)
        elif self._N >= 0:
            t = self._timespan[: self._N + 1]
        else:
            t = self._timespan
        n = int(t.size)
        V = np.asarray(self.get_sig("V").data, dtype=np.float64).reshape(-1)[:n]
        Vdot = np.asarray(self.get_sig("Vdot").data, dtype=np.float64).reshape(-1)[:n]
        plot_label = self.name if label is None else label
        ls = linetype if linetype is not None else "-"
        created = fig is None or axes is None
        if created:
            fig, axes_arr = plt.subplots(3, 1, figsize=(8, 9))
            axes = list(axes_arr)
            win = windowname if windowname is not None else "Lyapunov (new api)"
            fig.suptitle(win)
            if fig.canvas.manager is not None:
                fig.canvas.manager.set_window_title(win)
            axes[0].set_ylabel(r"$V$")
            axes[0].grid(True)
            axes[1].set_ylabel(r"$\dot{V}$")
            axes[1].set_xlabel("Time (s)")
            axes[1].grid(True)
            axes[2].set_xlabel(r"$V$")
            axes[2].set_ylabel(r"$\dot{V}$")
            axes[2].grid(True)
        for ax in axes:
            ax.grid(True)
        axes[0].plot(t, V, linewidth=1.5, linestyle=ls, label=plot_label)
        axes[1].plot(t, Vdot, linewidth=1.5, linestyle=ls, label=plot_label)
        axes[2].plot(V, Vdot, linewidth=1.5, linestyle=ls, label=plot_label)
        if plot_label:
            for ax in axes:
                ax.legend(loc="best")
        if created:
            fig.tight_layout()
        result = (fig, axes)
        return result


class ClassicController(Controller):
    def __init__(self, sysspec: DynSysSpec, **kwargs) -> None:
        super().__init__(sysspec, **kwargs)

    def create_sensors(self) -> list[ControllerData]:
        sensors = super().create_sensors()
        sensors.append(LyapunovData(name="lyap"))
        return sensors

    def on_record(self, recorder, i_step: int, dyn_out, t: float | None = None) -> None:
        super().on_record(recorder, i_step, dyn_out, t=t)
        step = self._step
        if step is None or "lyap" not in recorder.ctrl:
            return
        lyap = recorder.ctrl["lyap"]
        if hasattr(step, "V") and recorder.ctrl["lyap"].has_sig("V"):
            v = np.asarray(step.V, dtype=np.float64)
            lyap.get_sig("V").data[i_step] = np.float64(v.reshape(-1)[0]) if v.size else np.nan
        if hasattr(step, "Vdot") and recorder.ctrl["lyap"].has_sig("Vdot"):
            vd = np.asarray(step.Vdot, dtype=np.float64)
            lyap.get_sig("Vdot").data[i_step] = np.float64(vd.reshape(-1)[0]) if vd.size else np.nan
