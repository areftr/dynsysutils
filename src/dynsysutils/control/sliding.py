from __future__ import annotations

import numpy as np

from dynsysutils.control.classic import ClassicController
from dynsysutils.control.control import ControllerData
from dynsysutils.dynplnt.types import DynSysSpec
from dynsysutils.physmdl.mechanical.mechanical import MechanicalSignal
from dynsysutils.signals.timeseries import TimeSeriesBus


class SmcData(ControllerData):
    ns: int

    def __init__(self, ns: int = 2, N_max: int | None = None, name: str = "smc") -> None:
        super().__init__(N_max=N_max, name=name)
        self.ns = int(ns)
        self.add_sig(MechanicalSignal(name="z1", shape=(self.ns,), unit="1"))
        self.add_sig(MechanicalSignal(name="z2", shape=(self.ns,), unit="1"))
        self.add_sig(MechanicalSignal(name="s", shape=(self.ns,), unit="1"))
        self.add_sig(MechanicalSignal(name="z1dot", shape=(self.ns,), unit="1"))
        self.add_sig(MechanicalSignal(name="z2dot", shape=(self.ns,), unit="1"))
        self.add_sig(MechanicalSignal(name="sdot", shape=(self.ns,), unit="1"))

    def _timespan_plot(self, timespan: np.ndarray | None) -> np.ndarray:
        if timespan is not None:
            result = np.asarray(timespan, dtype=np.float64).reshape(-1)
            return result
        if self._N >= 0:
            result = self._timespan[: self._N + 1]
            return result
        result = self._timespan
        return result

    def _sig_mat(self, key: str, n: int | None = None) -> np.ndarray:
        y = np.asarray(self.get_sig(key).data, dtype=np.float64)
        if y.ndim == 1:
            y = y.reshape(-1, 1)
        if n is not None:
            y = y[:n]
        return y

    def plot_error_dynamics(
        self,
        fig=None,
        axes=None,
        label: str | None = None,
        timespan: np.ndarray | None = None,
        linetype: str | None = None,
        windowname: str | None = None,
    ):
        import matplotlib.pyplot as plt

        err_attrs = ["z1", "z1dot", "z2", "z2dot", "s", "sdot"]
        t = self._timespan_plot(timespan)
        n = int(t.size)
        mats = [self._sig_mat(attr, n) for attr in err_attrs]
        ns = int(mats[0].shape[1])
        nrows = len(err_attrs)
        plot_label = self.name if label is None else label
        ls = linetype if linetype is not None else "-"
        created = fig is None or axes is None
        if created:
            fig, axes = plt.subplots(nrows, ns, sharex=True, figsize=(3.5 * ns, 2.2 * nrows))
            win_name = "Error dynamics (new api)" if windowname is None else windowname
            fig.suptitle(win_name)
            if fig.canvas.manager is not None:
                fig.canvas.manager.set_window_title(win_name)
            if ns == 1:
                axes = np.array(axes, dtype=object).reshape(nrows, 1)
            for i_row in range(nrows):
                for j in range(ns):
                    ax = axes[i_row, j]
                    ax.grid(True)
                    if i_row == nrows - 1:
                        ax.set_xlabel("Time (s)")
        for i_row in range(nrows):
            for j in range(ns):
                if j >= mats[i_row].shape[1]:
                    continue
                ax = axes[i_row, j]
                ax.plot(t, mats[i_row][:, j], linewidth=1.5, linestyle=ls, label=plot_label)
        if plot_label:
            axes[0, ns - 1].legend(loc="best")
        if created:
            fig.tight_layout()
        return fig, axes

    def plot_phase(self, fig=None, axes=None, label: str | None = None, linetype: str | None = None, post=None, draw_surfaces: bool = False, windowname: str | None = None):
        import matplotlib.pyplot as plt

        z1 = self._sig_mat("z1")
        z1dot = self._sig_mat("z1dot")
        z2 = self._sig_mat("z2")
        z2dot = self._sig_mat("z2dot")
        s = self._sig_mat("s")
        sdot = self._sig_mat("sdot")
        ns = int(z1.shape[1])
        nrows = 4
        plot_label = self.name if label is None else label
        ls = linetype if linetype is not None else "-"
        created = fig is None or axes is None
        if created:
            fig, axes = plt.subplots(nrows, ns, figsize=(3.5 * ns, 3.2 * nrows))
            win_name = "Error phase plane (new api)" if windowname is None else windowname
            fig.suptitle(win_name)
            if fig.canvas.manager is not None:
                fig.canvas.manager.set_window_title(win_name)
            if ns == 1:
                axes = np.array(axes, dtype=object).reshape(nrows, 1)
            for j in range(ns):
                for i_row in range(nrows):
                    axes[i_row, j].grid(True)
        for j in range(ns):
            axes[0, j].plot(z1[:, j], z1dot[:, j], linewidth=1.5, linestyle=ls, label=plot_label)
            axes[1, j].plot(z2[:, j], z2dot[:, j], linewidth=1.5, linestyle=ls, label=plot_label)
            axes[2, j].plot(z1[:, j], z2[:, j], linewidth=1.5, linestyle=ls, label=plot_label)
            axes[3, j].plot(s[:, j], sdot[:, j], linewidth=1.5, linestyle=ls, label=plot_label)
        if plot_label:
            for i_row in range(nrows):
                axes[i_row, ns - 1].legend(loc="best")
        if created:
            fig.tight_layout()
        return fig, axes


def make_sliding_mode_sensor(ns: int = 2, N_max: int | None = None, name: str = "smc"):
    class SlidingModeSensor(TimeSeriesBus):
        ns: int

        def _timespan_plot(self, timespan: np.ndarray | None) -> np.ndarray:
            if timespan is not None:
                t = np.asarray(timespan, dtype=np.float64).reshape(-1)
                return t
            if self._N >= 0:
                t = self._timespan[: self._N + 1]
                return t
            t = self._timespan
            return t

        def _sig_mat(self, key: str, n: int | None = None) -> np.ndarray:
            y = np.asarray(self.get_sig(key).data, dtype=np.float64)
            if y.ndim == 1:
                y = y.reshape(-1, 1)
            if n is not None:
                y = y[:n]
            return y

        def plot(
            self,
            fig: object | None = None,
            axis_dict: dict | None = None,
            label: str | None = None,
            signames: list[str] | None = None,
            timespan: np.ndarray | None = None,
            title: str | None = None,
            windowname: str | None = None,
            linetype: str | None = None,
        ) -> tuple[object | None, dict]:
            if signames is None:
                signames = ["z1", "z1dot", "z2", "z2dot", "s", "sdot"]
            result = self._plot_signals(
                fig=fig,
                axis_dict=axis_dict,
                label=label,
                signames=signames,
                timespan=timespan,
                title=title,
                windowname=windowname if windowname is not None else (title if title is not None else "Error dynamics"),
                linetype=linetype,
            )
            return result

        def plot_error_dynamics(
            self,
            fig: object | None = None,
            axes: object | None = None,
            label: str | None = None,
            timespan: np.ndarray | None = None,
            linetype: str | None = None,
        ) -> tuple[object, object]:
            import matplotlib.pyplot as plt

            err_attrs = ["z1", "z1dot", "z2", "z2dot", "s", "sdot"]
            err_ylabels = [
                r"$z_{{1,{0}}}$",
                r"$\dot{{z}}_{{1,{0}}}$",
                r"$z_{{2,{0}}}$",
                r"$\dot{{z}}_{{2,{0}}}$",
                r"$s_{{{0}}}$",
                r"$\dot{{s}}_{{{0}}}$",
            ]
            t = self._timespan_plot(timespan)
            n = int(t.size)
            mats = [self._sig_mat(attr, n) for attr in err_attrs]
            ns = int(mats[0].shape[1])
            nrows = len(err_attrs)
            plot_label = self.name if label is None else label
            ls = linetype if linetype is not None else "-"
            created = fig is None or axes is None
            if created:
                fig, axes = plt.subplots(nrows, ns, sharex=True, figsize=(3.5 * ns, 2.2 * nrows))
                win_name = "Error dynamics"
                fig.suptitle(win_name)
                if fig.canvas.manager is not None:
                    fig.canvas.manager.set_window_title(win_name)
                if ns == 1:
                    axes = np.array(axes, dtype=object).reshape(nrows, 1)
                for i_row in range(nrows):
                    for j in range(ns):
                        ax = axes[i_row, j]
                        ax.set_ylabel(err_ylabels[i_row].format(j + 1))
                        ax.grid(True)
                        if i_row == nrows - 1:
                            ax.set_xlabel("Time (s)")
            for i_row in range(nrows):
                for j in range(ns):
                    if j >= mats[i_row].shape[1]:
                        continue
                    ax = axes[i_row, j]
                    ax.plot(t, mats[i_row][:, j], linewidth=1.5, linestyle=ls, label=plot_label)
            if plot_label:
                axes[0, ns - 1].legend(loc="best")
            if created:
                fig.tight_layout()
            return fig, axes

        def plot_phase(
            self,
            fig: object | None = None,
            axes: object | None = None,
            label: str | None = None,
            linetype: str | None = None,
            post: TimeSeriesBus | None = None,
            draw_surfaces: bool = False,
        ) -> tuple[object, object]:
            import matplotlib.pyplot as plt

            z1 = self._sig_mat("z1")
            ns = int(z1.shape[1])
            nrows = 4
            plot_label = self.name if label is None else label
            ls = linetype if linetype is not None else "-"
            created = fig is None or axes is None
            if created:
                fig, axes = plt.subplots(nrows, ns, figsize=(3.5 * ns, 3.2 * nrows))
                win_name = "Error phase plane"
                fig.suptitle(win_name)
                if fig.canvas.manager is not None:
                    fig.canvas.manager.set_window_title(win_name)
                if ns == 1:
                    axes = np.array(axes, dtype=object).reshape(nrows, 1)
                for j in range(ns):
                    axes[0, j].set_xlabel(rf"$z_{{1,{j + 1}}}$")
                    axes[0, j].set_ylabel(rf"$\dot{{z}}_{{1,{j + 1}}}$")
                    axes[0, j].grid(True)
                    axes[1, j].set_xlabel(rf"$z_{{2,{j + 1}}}$")
                    axes[1, j].set_ylabel(rf"$\dot{{z}}_{{2,{j + 1}}}$")
                    axes[1, j].grid(True)
                    axes[2, j].set_xlabel(rf"$z_{{1,{j + 1}}}$")
                    axes[2, j].set_ylabel(rf"$z_{{2,{j + 1}}}$")
                    axes[2, j].grid(True)
                    axes[3, j].set_xlabel(rf"$s_{{{j + 1}}}$")
                    axes[3, j].set_ylabel(rf"$\dot{{s}}_{{{j + 1}}}$")
                    axes[3, j].grid(True)

            z1dot = self._sig_mat("z1dot")
            z2 = self._sig_mat("z2")
            z2dot = self._sig_mat("z2dot")
            s = self._sig_mat("s")
            sdot = self._sig_mat("sdot")
            for j in range(ns):
                if j >= z1.shape[1]:
                    continue
                axes[0, j].plot(z1[:, j], z1dot[:, j], linewidth=1.5, linestyle=ls, label=plot_label)
                axes[1, j].plot(z2[:, j], z2dot[:, j], linewidth=1.5, linestyle=ls, label=plot_label)
                axes[2, j].plot(z1[:, j], z2[:, j], linewidth=1.5, linestyle=ls, label=plot_label)
                axes[3, j].plot(s[:, j], sdot[:, j], linewidth=1.5, linestyle=ls, label=plot_label)

            if draw_surfaces and post is not None:
                if post.has_sig("z1_sliding") and post.has_sig("z2_sliding"):
                    z1_sl = np.asarray(post.get_sig("z1_sliding").data, dtype=np.float64)
                    z2_sl = np.asarray(post.get_sig("z2_sliding").data, dtype=np.float64)
                    if z1_sl.ndim == 1:
                        z1_sl = z1_sl.reshape(-1, 1)
                        z2_sl = z2_sl.reshape(-1, 1)
                    for j in range(ns):
                        if j >= z1_sl.shape[1]:
                            continue
                        axes[2, j].plot(
                            z1_sl[:, j],
                            z2_sl[:, j],
                            linewidth=1.5,
                            linestyle=":",
                            label="sliding surface",
                        )
                if post.has_sig("sdes") and post.has_sig("sdot_des"):
                    sdes = np.asarray(post.get_sig("sdes").data, dtype=np.float64)
                    sdot_des = np.asarray(post.get_sig("sdot_des").data, dtype=np.float64)
                    if sdes.ndim == 1:
                        sdes = sdes.reshape(-1, 1)
                        sdot_des = sdot_des.reshape(-1, 1)
                    for j in range(ns):
                        if j >= sdes.shape[1]:
                            continue
                        axes[3, j].plot(
                            sdes[:, j],
                            sdot_des[:, j],
                            linewidth=1.5,
                            linestyle=":",
                            label="reaching surface",
                        )

            if plot_label:
                for i_row in range(nrows):
                    axes[i_row, ns - 1].legend(loc="best")
            if created:
                fig.tight_layout()
            return fig, axes

    sen = SlidingModeSensor(N_max=N_max, name=name)
    sen.add_sig(MechanicalSignal(name="z1", shape=(0, ns), unit="1"))
    sen.add_sig(MechanicalSignal(name="z2", shape=(0, ns), unit="1"))
    sen.add_sig(MechanicalSignal(name="s", shape=(0, ns), unit="1"))
    sen.add_sig(MechanicalSignal(name="z1dot", shape=(0, ns), unit="1"))
    sen.add_sig(MechanicalSignal(name="z2dot", shape=(0, ns), unit="1"))
    sen.add_sig(MechanicalSignal(name="sdot", shape=(0, ns), unit="1"))
    sen.ns = int(ns)
    return sen


class SlidingModeController(ClassicController):
    ns: int

    def __init__(self, sysspec: DynSysSpec, ns: int = 0, **kwargs) -> None:
        self.ns = int(ns)
        print(f"[{type(self).__name__}] ns set to {self.ns}")
        super().__init__(sysspec=sysspec, **kwargs)

    def create_sensors(self) -> list[ControllerData]:
        sensors = super().create_sensors()
        if self.ns > 0:
            sensors.append(SmcData(ns=self.ns, name="smc"))
        return sensors

    def on_record(self, recorder, i_step: int, dyn_out, t: float | None = None) -> None:
        super().on_record(recorder, i_step, dyn_out, t=t)
        step = self._step
        if step is None or self.ns <= 0 or "smc" not in recorder.ctrl:
            return
        smc = recorder.ctrl["smc"]
        ns = self.ns
        for key in ("z1", "z2", "s", "z1dot", "z2dot", "sdot"):
            if hasattr(step, key):
                smc.get_sig(key).data[i_step, :ns] = np.asarray(getattr(step, key), dtype=np.float64).reshape(-1)[:ns]

    def on_finished(self, recorder) -> None:
        super().on_finished(recorder)
        if self.ns <= 0 or "smc" not in recorder.ctrl:
            return
        if "ctrl_post" not in recorder.ctrl:
            return
        smc = recorder.ctrl["smc"]
        post = recorder.ctrl["ctrl_post"]
        ns = self.ns
        if post.get_sig("z1_sliding").data.shape[0] == 0:
            return
        n_span = post.get_sig("z1_sliding").data.shape[0]
        for i_s in range(ns):
            z1 = np.asarray(smc.get_sig("z1").data[:, i_s], dtype=np.float64)
            s = np.asarray(smc.get_sig("s").data[:, i_s], dtype=np.float64)
            if np.nanmax(z1) - np.nanmin(z1) < 1e-3:
                z1_span = np.linspace(-1e-3, 1e-3, n_span)
            else:
                z1_span = np.linspace(np.nanmin(z1), np.nanmax(z1), n_span)
            if np.nanmax(s) - np.nanmin(s) < 1e-3:
                s_span = np.linspace(-1e-3, 1e-3, n_span)
            else:
                s_span = np.linspace(np.nanmin(s), np.nanmax(s), n_span)
            post.get_sig("z1_sliding").data[:, i_s] = z1_span
            post.get_sig("sdes").data[:, i_s] = s_span
            self._fill_post_sliding(post, i_s, z1_span, s_span)

    def _fill_post_sliding(self, post, i_s, z1_span, s_span):
        pass

    def plot_smc(
        self,
        simdata_list: list,
        labels: list[str] | None = None,
        linetypes: list[str] | None = None,
    ) -> list:
        figs: list = []
        if self.ns <= 0:
            return figs

        fig_e: object | None = None
        axes_e: object | None = None
        for i, sd in enumerate(simdata_list):
            if "smc" not in sd.ctrl:
                continue
            label = None if labels is None else labels[i]
            ls = None if linetypes is None else linetypes[i]
            fig_e, axes_e = sd.ctrl["smc"].plot_error_dynamics(
                fig=fig_e,
                axes=axes_e,
                label=label,
                timespan=sd.timespan,
                linetype=ls,
            )
        if fig_e is not None:
            figs.append(fig_e)

        post0 = None
        for sd in simdata_list:
            if "ctrl_post" not in sd.ctrl:
                continue
            post = sd.ctrl["ctrl_post"]
            if post.has_sig("z1_sliding"):
                post0 = post
                break

        fig_p: object | None = None
        axes_p: object | None = None
        first_smc = True
        for i, sd in enumerate(simdata_list):
            if "smc" not in sd.ctrl:
                continue
            label = None if labels is None else labels[i]
            ls = None if linetypes is None else linetypes[i]
            fig_p, axes_p = sd.ctrl["smc"].plot_phase(
                fig=fig_p,
                axes=axes_p,
                label=label,
                linetype=ls,
                post=post0 if first_smc else None,
                draw_surfaces=first_smc,
            )
            first_smc = False
        if fig_p is not None:
            figs.append(fig_p)

        return figs

    def plot_results(
        self,
        simdata_list: list,
        labels: list[str] | None = None,
        linetypes: list[str] | None = None,
    ) -> list:
        figs = ClassicController.plot_results(self, simdata_list, labels=labels, linetypes=linetypes)
        figs.extend(self.plot_smc(simdata_list, labels=labels, linetypes=linetypes))
        return figs
