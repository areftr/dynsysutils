from __future__ import annotations

import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from dynsysutils.datalib.signal import SignalBus
from beartype import beartype


@beartype
class TimeSeriesBus(SignalBus):
    _N_max: int
    _N: int
    _timespan: np.ndarray | None

    def __init__(
        self,
        N_max: int | None = None,
        name: str = "",
        label: str = "",
        **kwargs,
    ) -> None:
        super().__init__(name=name, label=label, **kwargs)
        self._N_max = 0
        self._N = -1
        self._timespan = None
        if N_max is not None:
            self.allocate(N_max)

    @property
    def timespan(self) -> np.ndarray | None:
        return self._timespan

    @property
    def signames(self) -> list[str]:
        names: list[str] = []
        for sig in self._sig_list:
            names.append(sig.name)
        for bus in self._bus_list:
            for sig in bus._sig_list:
                names.append(f"{bus.name}.{sig.name}")
        return names

    def allocate(self, N: int) -> None:
        self._N_max = N
        self._N = -1
        self._timespan = np.full((N,), np.nan, dtype=np.float64)
        super().allocate(N)

    def clear_run_data(self) -> None:
        self._N_max = 0
        self._N = -1
        self._timespan = None
        super().clear_run_data()

    def _step(self, t: np.float64) -> int:
        self._N += 1
        self._timespan[self._N] = t
        return self._N

    def record_step(self, t: np.float64) -> None:
        raise NotImplementedError

    @staticmethod
    def _check_fig_axis_list(
        fig_arr: list[Figure] | Figure | None,
        axis_list: dict[str, list[Axes]] | None,
    ) -> None:
        if fig_arr is None or axis_list is None:
            return
        if isinstance(fig_arr, list):
            figs: list[Figure] = fig_arr
        else:
            figs = [fig_arr]
        fig_ids: set[int] = {id(f) for f in figs}
        for _key, ax_val in axis_list.items():
            if ax_val is None:
                continue
            for ax in np.asarray(ax_val, dtype=object).ravel():
                if id(ax.figure) not in fig_ids:
                    raise ValueError(
                        "axis_list axis does not belong to any figure in fig_arr"
                    )

    def _plot_signals(
        self,
        fig: Figure | None = None,
        axis_dict: dict[str, list[Axes]] | None = None,
        label: str | None = None,
        signames: list[str] | None = None,
        timespan: np.ndarray | None = None,
        title: str | None = None,
        windowname: str | None = None,
        linetype: str | None = None,
    ) -> tuple[Figure | None, dict[str, list[Axes]]]:
        import matplotlib.pyplot as plt

        if signames is None:
            signames = self.signames
        if axis_dict is None:
            axis_dict = {}
        self._check_fig_axis_list(fig, axis_dict if axis_dict else None)
        if windowname is None:
            windowname = title
        if timespan is not None:
            t = np.asarray(timespan, dtype=np.float64).reshape(-1)
        elif self._N >= 0:
            t = self._timespan[: self._N + 1]
        else:
            t = self._timespan
        n = int(t.size)
        n_rows = len(signames)
        n_cols = 1
        for key in signames:
            arr = np.asarray(self.get_sig(key).data, dtype=np.float64)
            if arr.ndim >= 2:
                n_cols = max(n_cols, int(arr.shape[1]))
        created_fig = fig is None and not axis_dict
        if created_fig:
            fig, axes = plt.subplots(n_rows, n_cols, sharex=True, figsize=(3.5 * n_cols, max(3.0, 2.5 * n_rows)))
            axes = np.asarray(axes, dtype=object)
            if n_rows == 1 and n_cols == 1:
                axes = axes.reshape(1, 1)
            elif n_rows == 1:
                axes = axes.reshape(1, n_cols)
            elif n_cols == 1:
                axes = axes.reshape(n_rows, 1)
            win_name = windowname if windowname is not None else (self.name or "Sensor")
            if fig.canvas.manager is not None:
                fig.canvas.manager.set_window_title(win_name)
            fig.suptitle(win_name)
            for i_row, key in enumerate(signames):
                axis_dict[key] = [axes[i_row, i_col] for i_col in range(n_cols)]
                sig_lab = self.get_sig(key).label
                for i_col in range(n_cols):
                    ax = axes[i_row, i_col]
                    ax.grid(True)
                    if i_col == 0:
                        ax.set_ylabel(sig_lab)
                    if i_row == n_rows - 1:
                        ax.set_xlabel("Time")
        plot_label = self.name if label is None else label
        ls = linetype if linetype is not None else "-"
        for key in signames:
            arr = np.asarray(self.get_sig(key).data, dtype=np.float64)
            y = arr[:n] if n > 0 else arr
            if y.ndim == 1:
                y = y.reshape(-1, 1)
            if y.ndim > 2:
                y = y.reshape(y.shape[0], -1)
            axes_i = axis_dict[key]
            for i_dim, ax in enumerate(axes_i):
                if i_dim >= y.shape[1]:
                    break
                ax.plot(t, y[:, i_dim], linewidth=1.5, linestyle=ls, label=plot_label)
        if created_fig and fig is not None:
            fig.tight_layout()
        return fig, axis_dict

    def _plot_path(
        self,
        pos_key: str,
        fig: Figure | None = None,
        ax: Axes | None = None,
        label: str | None = None,
        windowname: str | None = None,
        linetype: str | None = None,
        title: str | None = None,
    ) -> tuple[Figure | None, Axes | None]:
        import matplotlib.pyplot as plt

        if windowname is None:
            windowname = title
        plot_label = self.name if label is None else label
        ls = linetype if linetype is not None else "-"
        pos = np.asarray(self.get_sig(pos_key).data, dtype=np.float64)
        if pos.ndim == 1:
            pos = pos.reshape(-1, 1)
        created_fig = fig is None and ax is None
        if created_fig:
            fig = plt.figure(figsize=(8, 6))
            win_name = windowname if windowname is not None else (self.name or "Path")
            if fig.canvas.manager is not None:
                fig.canvas.manager.set_window_title(win_name)
            fig.suptitle(win_name)
            ax = fig.add_subplot(111, projection="3d")
            ax.set_xlabel("X")
            ax.set_ylabel("Y")
            ax.set_zlabel("Z")
        ax.plot(pos[:, 0], pos[:, 1], pos[:, 2], linestyle=ls, label=plot_label)
        if plot_label:
            ax.legend(loc="best")
        return fig, ax
