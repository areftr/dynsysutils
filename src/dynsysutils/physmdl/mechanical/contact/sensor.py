from dynsysutils.physmdl.mechanical.sensor import MechanicalSensor
from dynsysutils.physmdl.mechanical.mechanical import MechanicalSignal
import numpy as np

class SpatialContactSensor(MechanicalSensor):
    def __init__(self, N_max: int | None = None, name: str = "cntc") -> None:
        super().__init__(N_max=N_max, name=name)
        self.add_sig(MechanicalSignal(name="cntc_sig", unit="1"))
        self.add_sig(MechanicalSignal(name="d_pen", unit="m"))
        self.add_sig(MechanicalSignal(name="r_cntc", shape=(3, ), unit="m"))
        self.add_sig(MechanicalSignal(name="vn_cntc_mag", unit="m/s"))
        self.add_sig(MechanicalSignal(name="vt_cntc_mag", unit="m/s"))
        self.add_sig(MechanicalSignal(name="vn_cntc", unit="m/s"))
        self.add_sig(MechanicalSignal(name="vt_cntc", shape=(2,), unit="m/s"))
        self.add_sig(MechanicalSignal(name="v_cntc", shape=(3, ), unit="m/s"))
        self.add_sig(MechanicalSignal(name="Fn_cntc_mag", unit="N"))
        self.add_sig(MechanicalSignal(name="Ff_cntc_mag", unit="N"))
        self.add_sig(MechanicalSignal(name="Fn_cntc", unit="N"))
        self.add_sig(MechanicalSignal(name="Ff_cntc", shape=(2,), unit="N"))
        self.add_sig(MechanicalSignal(name="F_cntc", shape=(3, ), unit="N"))


    def _timespan_plot(self, timespan: np.ndarray | None) -> np.ndarray:
        if timespan is not None:
            t = np.asarray(timespan, dtype=np.float64).reshape(-1)
            return t
        if self._N >= 0:
            t = self._timespan[: self._N + 1, 0]
            return t
        t = self._timespan[:, 0]
        return t

    def _plot_vec3(
        self,
        key: str,
        fig: object | None,
        axes: object | None,
        label: str | None,
        timespan: np.ndarray | None,
        linetype: str | None,
        fig_name: str,
        var_name: str,
        symbol: str,
        unit: str,
    ) -> tuple[object, object]:
        import matplotlib.pyplot as plt

        t = self._timespan_plot(timespan)
        n = int(t.size)
        y = np.asarray(self.get_sig(key).data, dtype=np.float64)
        if y.ndim == 1:
            y = y.reshape(-1, 1)
        y = y[:n]
        plot_label = self.name if label is None else label
        ls = linetype if linetype is not None else "-"
        dim_names = ("x", "y", "z")
        unit_str = f" ({unit})" if unit else ""
        created = fig is None or axes is None
        if created:
            fig, axes = plt.subplots(3, 1, sharex=True, figsize=(8, 7))
            if fig.canvas.manager is not None:
                fig.canvas.manager.set_window_title(fig_name)
            fig.suptitle(var_name)
            for i_dim in range(3):
                ax = axes[i_dim]
                ax.grid(True)
                if "_" in symbol:
                    ax.set_ylabel(rf"$({symbol})_{{{dim_names[i_dim]}}}${unit_str}")
                else:
                    ax.set_ylabel(rf"${symbol}_{{{dim_names[i_dim]}}}${unit_str}")
            axes[2].set_xlabel("Time (s)")
        for i_dim in range(3):
            axes[i_dim].plot(t, y[:, i_dim], linewidth=1.5, linestyle=ls, label=plot_label)
        if plot_label:
            axes[2].legend(loc="best")
        if created:
            fig.tight_layout()
        return fig, axes

    def _plot_normal(
        self,
        fig: object | None,
        axes: object | None,
        label: str | None,
        timespan: np.ndarray | None,
        linetype: str | None,
    ) -> tuple[object, object]:
        import matplotlib.pyplot as plt

        t = self._timespan_plot(timespan)
        n = int(t.size)
        cntc_sig = np.asarray(self.get_sig("cntc_sig").data, dtype=np.float64).reshape(-1)[:n]
        d_pen = np.asarray(self.get_sig("d_pen").data, dtype=np.float64).reshape(-1)[:n]
        vn_cntc = np.asarray(self.get_sig("vn_cntc").data, dtype=np.float64).reshape(-1)[:n]
        plot_label = self.name if label is None else label
        ls = linetype if linetype is not None else "-"
        created = fig is None or axes is None
        if created:
            fig, axes = plt.subplots(3, 1, sharex=True, figsize=(8, 7))
            fig.suptitle("Normal Contact Data")
            if fig.canvas.manager is not None:
                fig.canvas.manager.set_window_title("Normal Contact Data")
            axes[0].set_title("Contact Signal")
            axes[0].grid(True)
            axes[1].set_title("Penetration Depth")
            axes[1].set_ylabel(r"$d_{\mathrm{pen}}$ (m)")
            axes[1].grid(True)
            axes[2].set_ylabel(r"$v_n$ (m/s)")
            axes[2].grid(True)
            axes[2].set_xlabel("Time (s)")
        axes[0].plot(t, cntc_sig, linestyle=ls, label=plot_label)
        axes[1].plot(t, d_pen, linestyle=ls, label=plot_label)
        axes[2].plot(t, vn_cntc, linestyle=ls, label=plot_label)
        if plot_label:
            axes[2].legend(loc="best")
        if created:
            fig.tight_layout()
        return fig, axes

    def plot(
        self,
        fig_arr: list | None = None,
        axis_list: dict | None = None,
        label: str | None = None,
        timespan: np.ndarray | None = None,
        linetype: str | None = None,
        contact_model: object | None = None,
    ) -> tuple[list, dict]:
        self._check_fig_axis_list(fig_arr, axis_list)
        if fig_arr is None:
            fig_arr = []
        if axis_list is None:
            axis_list = {}

        axes_f = axis_list.get("F_cntc")
        fig_f = axes_f[0].figure if axes_f is not None else None
        fig_f, axes_f = self._plot_vec3(
            key="F_cntc",
            fig=fig_f,
            axes=axes_f,
            label=label,
            timespan=timespan,
            linetype=linetype,
            fig_name="Contact Force",
            var_name="Contact Force",
            symbol=r"F_{\mathrm{cntc}}",
            unit="N",
        )
        axis_list["F_cntc"] = axes_f
        if fig_f not in fig_arr:
            fig_arr.append(fig_f)

        axes_v = axis_list.get("v_cntc")
        fig_v = axes_v[0].figure if axes_v is not None else None
        fig_v, axes_v = self._plot_vec3(
            key="v_cntc",
            fig=fig_v,
            axes=axes_v,
            label=label,
            timespan=timespan,
            linetype=linetype,
            fig_name="Contact Velocity",
            var_name="Contact Velocity",
            symbol=r"v_{\mathrm{cntc}}",
            unit="m/s",
        )
        axis_list["v_cntc"] = axes_v
        if fig_v not in fig_arr:
            fig_arr.append(fig_v)

        axes_n = axis_list.get("normal")
        fig_n = axes_n[0].figure if axes_n is not None else None
        fig_n, axes_n = self._plot_normal(
            fig=fig_n,
            axes=axes_n,
            label=label,
            timespan=timespan,
            linetype=linetype,
        )
        axis_list["normal"] = axes_n
        if fig_n not in fig_arr:
            fig_arr.append(fig_n)

        return fig_arr, axis_list