from collections.abc import Callable
from pathlib import Path

import numpy as np
from beartype import beartype

from dynsysutils.controller.by_method.classic.classic import ClassicController
from dynsysutils.controller.controller import ControlParam
from dynsysutils.datalib.runrec import RunRec
from dynsysutils.datalib.signal import Signal
from dynsysutils.datalib.timeseries import TimeSeriesBus
from dynsysutils.enums import TimeDomain
from dynsysutils.controller.iotimespec import IoTimeSpec


@beartype
class SlidingController(ClassicController):
    def __init__(
        self,
        name: str,
        nu_plnt: int,
        ny_plnt: int,
        iotimespec: IoTimeSpec | None = None,
        n_plnt: int | None = None,
        n: int = 0,
        td_update: TimeDomain | None = None,
        ts_update: float | np.float64 | None = None,
        use_desc_step: bool | None = None,
        param: ControlParam | None = None,
        lam: np.float64 = np.float64(3.0),
        beta: np.float64 = np.float64(4.0),
        ns: int = 0,
    ) -> None:
        super().__init__(
            name=name,
            nu_plnt=nu_plnt,
            ny_plnt=ny_plnt,
            iotimespec=iotimespec,
            n_plnt=n_plnt,
            n=n,
            td_update=td_update,
            ts_update=ts_update,
            use_desc_step=use_desc_step,
            param=param,
        )
        self.param.lam = lam
        self.param.beta = beta
        self.conf.ns = ns

    def gen_recdata_list(self) -> list[TimeSeriesBus]:
        buses = super().gen_recdata_list()
        if self.conf.ns > 0:
            smc = TimeSeriesBus(name="smc")
            smc.add_sig(Signal(name="z1", shape=(self.conf.ns,)))
            smc.add_sig(Signal(name="z2", shape=(self.conf.ns,)))
            smc.add_sig(Signal(name="z1dot", shape=(self.conf.ns,)))
            smc.add_sig(Signal(name="z2dot", shape=(self.conf.ns,)))
            smc.add_sig(Signal(name="s", shape=(self.conf.ns,)))
            smc.add_sig(Signal(name="sdot", shape=(self.conf.ns,)))
            buses.append(smc)
        return buses

    def sliding_surface(self, e: np.ndarray, edot: np.ndarray) -> np.ndarray:
        _ = e
        _ = edot
        raise NotImplementedError

    @staticmethod
    def plot_sliding(
        smc_cases: list[tuple[str, RunRec]],
        save_dir: Path | None = None,
        runtag: str | None = None,
    ) -> list:
        from matplotlib import pyplot as plt

        from dynsysutils.physmdl.mechanical.utils.plot import (
            _apply_figure_name,
            _show_if_interactive,
        )

        figs: list = []
        if len(smc_cases) == 0:
            return figs

        is_agg = plt.get_backend().lower() == "agg"

        def _finish(fig, fname: str) -> None:
            if save_dir is not None:
                save_dir.mkdir(parents=True, exist_ok=True)
                fig.savefig(save_dir / fname)
            if is_agg:
                if save_dir is not None:
                    plt.close(fig)
            else:
                _show_if_interactive([fig])

        def _max_cols(sig_name: str) -> int:
            m = 0
            for _name, rec in smc_cases:
                if "smc" not in rec.ctrl or not rec.ctrl["smc"].has_sig(sig_name):
                    continue
                arr = np.asarray(rec.get_data(f"smc.{sig_name}", bag="ctrl"), dtype=np.float64)
                if arr.ndim == 1:
                    m = max(m, 1)
                else:
                    m = max(m, int(arr.shape[1]))
            return m

        def _get_2d(rec: RunRec, sig_name: str) -> np.ndarray | None:
            if "smc" not in rec.ctrl or not rec.ctrl["smc"].has_sig(sig_name):
                return None
            arr = np.asarray(rec.get_data(f"smc.{sig_name}", bag="ctrl"), dtype=np.float64)
            if arr.ndim == 1:
                arr = arr.reshape(-1, 1)
            return arr

        # 1. Sliding Surfaces vs time (s, sdot)
        ns_s = _max_cols("s")
        has_sdot = _max_cols("sdot") > 0
        if ns_s > 0:
            n_cols = 2 if has_sdot else 1
            fig_h = 2.8 * ns_s
            fig_s, axes_s = plt.subplots(ns_s, n_cols, sharex=True, figsize=(5.0 * n_cols, fig_h), squeeze=False)
            for case_name, rec in smc_cases:
                s_data = _get_2d(rec, "s")
                if s_data is None:
                    continue
                t = np.asarray(rec.timespan, dtype=np.float64).reshape(-1)
                n = min(t.size, s_data.shape[0])
                sdot_data = _get_2d(rec, "sdot") if has_sdot else None
                if sdot_data is not None:
                    n = min(n, sdot_data.shape[0])
                if n == 0:
                    continue
                for i_s in range(int(s_data.shape[1])):
                    axes_s[i_s, 0].plot(t[:n], s_data[:n, i_s], label=case_name)
                    if sdot_data is not None and i_s < sdot_data.shape[1]:
                        axes_s[i_s, 1].plot(t[:n], sdot_data[:n, i_s], label=case_name)
            for i_s in range(ns_s):
                axes_s[i_s, 0].axhline(0.0, color="k", linestyle="--", linewidth=0.8)
                axes_s[i_s, 0].set_ylabel(rf"$s_{{{i_s + 1}}}$")
                axes_s[i_s, 0].grid(True, alpha=0.3)
                axes_s[i_s, 0].legend(fontsize=7)
                if has_sdot:
                    axes_s[i_s, 1].axhline(0.0, color="k", linestyle="--", linewidth=0.8)
                    axes_s[i_s, 1].set_ylabel(rf"$\dot{{s}}_{{{i_s + 1}}}$")
                    axes_s[i_s, 1].grid(True, alpha=0.3)
                    axes_s[i_s, 1].legend(fontsize=7)
            for col in range(n_cols):
                axes_s[-1, col].set_xlabel("t (s)")
            _apply_figure_name(fig_s, "Controller Plots: Sliding Surfaces", runtag)
            top_rect = max(0.84, 1.0 - 0.75 / max(fig_h, 1.0))
            fig_s.tight_layout(rect=[0.0, 0.0, 1.0, top_rect])
            figs.append(fig_s)
            _finish(fig_s, "ctrl_smc_sliding.png")

        # 2. Sliding Surface Phase Portraits (sdot_i vs s_i)
        ns_sp = min(ns_s, _max_cols("sdot"))
        if ns_sp > 0:
            fig_h = 3.4 * ns_sp
            fig_sp, axes_sp = plt.subplots(ns_sp, 1, figsize=(6.2, fig_h), squeeze=False)
            labeled_se = [False] * ns_sp
            for case_name, rec in smc_cases:
                s_data = _get_2d(rec, "s")
                sdot_data = _get_2d(rec, "sdot")
                if s_data is None or sdot_data is None:
                    continue
                n = min(s_data.shape[0], sdot_data.shape[0])
                if n == 0:
                    continue
                ns_case = min(int(s_data.shape[1]), int(sdot_data.shape[1]))
                for i_s in range(ns_case):
                    ax = axes_sp[i_s, 0]
                    ax.plot(s_data[:n, i_s], sdot_data[:n, i_s], label=case_name)
                    ax.plot(
                        [s_data[0, i_s]],
                        [sdot_data[0, i_s]],
                        "ko",
                        markersize=5,
                        label="start" if not labeled_se[i_s] else None,
                    )
                    ax.plot(
                        [s_data[n - 1, i_s]],
                        [sdot_data[n - 1, i_s]],
                        "kx",
                        markersize=6,
                        label="end" if not labeled_se[i_s] else None,
                    )
                    labeled_se[i_s] = True
            for i_s in range(ns_sp):
                ax = axes_sp[i_s, 0]
                ax.axhline(0.0, color="k", linestyle="--", linewidth=0.8)
                ax.axvline(0.0, color="k", linestyle="--", linewidth=0.8)
                ax.set_xlabel(rf"$s_{{{i_s + 1}}}$")
                ax.set_ylabel(rf"$\dot{{s}}_{{{i_s + 1}}}$")
                ax.grid(True, alpha=0.3)
                ax.legend(fontsize=7)
            _apply_figure_name(fig_sp, "Controller Plots: Sliding Surface Phase Portraits", runtag)
            top_rect = max(0.84, 1.0 - 0.75 / max(fig_h, 1.0))
            fig_sp.tight_layout(rect=[0.0, 0.0, 1.0, top_rect])
            figs.append(fig_sp)
            _finish(fig_sp, "ctrl_smc_sliding_phase.png")

        # 3. Error States vs time (z1, z2)
        ns_z1 = _max_cols("z1")
        ns_z2 = _max_cols("z2")
        ns_z = max(ns_z1, ns_z2)
        if ns_z > 0:
            has_z1 = ns_z1 > 0
            has_z2 = ns_z2 > 0
            n_cols = 2 if (has_z1 and has_z2) else 1
            fig_h = 2.6 * ns_z
            fig_z, axes_z = plt.subplots(ns_z, n_cols, sharex=True, figsize=(5.0 * n_cols, fig_h), squeeze=False)
            for case_name, rec in smc_cases:
                z1_data = _get_2d(rec, "z1")
                z2_data = _get_2d(rec, "z2")
                if z1_data is None and z2_data is None:
                    continue
                t = np.asarray(rec.timespan, dtype=np.float64).reshape(-1)
                n = t.size
                if z1_data is not None:
                    n = min(n, z1_data.shape[0])
                if z2_data is not None:
                    n = min(n, z2_data.shape[0])
                if n == 0:
                    continue
                if has_z1 and z1_data is not None:
                    for i_s in range(int(z1_data.shape[1])):
                        axes_z[i_s, 0].plot(t[:n], z1_data[:n, i_s], label=case_name)
                if has_z2 and z2_data is not None:
                    c2 = 1 if has_z1 else 0
                    for i_s in range(int(z2_data.shape[1])):
                        axes_z[i_s, c2].plot(t[:n], z2_data[:n, i_s], label=case_name)
            for i_s in range(ns_z):
                if has_z1:
                    axes_z[i_s, 0].axhline(0.0, color="k", linestyle="--", linewidth=0.8)
                    axes_z[i_s, 0].set_ylabel(rf"$z_{{1,{i_s + 1}}}$")
                    axes_z[i_s, 0].grid(True, alpha=0.3)
                    axes_z[i_s, 0].legend(fontsize=7)
                if has_z2:
                    c2 = 1 if has_z1 else 0
                    axes_z[i_s, c2].axhline(0.0, color="k", linestyle="--", linewidth=0.8)
                    axes_z[i_s, c2].set_ylabel(rf"$z_{{2,{i_s + 1}}}$")
                    axes_z[i_s, c2].grid(True, alpha=0.3)
                    axes_z[i_s, c2].legend(fontsize=7)
            for col in range(n_cols):
                axes_z[-1, col].set_xlabel("t (s)")
            _apply_figure_name(fig_z, "Controller Plots: Error States (z1, z2)", runtag)
            top_rect = max(0.84, 1.0 - 0.75 / max(fig_h, 1.0))
            fig_z.tight_layout(rect=[0.0, 0.0, 1.0, top_rect])
            figs.append(fig_z)
            _finish(fig_z, "ctrl_smc_z.png")

        # 4. Error Derivatives vs time (z1dot, z2dot)
        ns_zd1 = _max_cols("z1dot")
        ns_zd2 = _max_cols("z2dot")
        ns_zd = max(ns_zd1, ns_zd2)
        if ns_zd > 0:
            has_zd1 = ns_zd1 > 0
            has_zd2 = ns_zd2 > 0
            n_cols = 2 if (has_zd1 and has_zd2) else 1
            fig_h = 2.6 * ns_zd
            fig_zd, axes_zd = plt.subplots(ns_zd, n_cols, sharex=True, figsize=(5.0 * n_cols, fig_h), squeeze=False)
            for case_name, rec in smc_cases:
                zd1_data = _get_2d(rec, "z1dot")
                zd2_data = _get_2d(rec, "z2dot")
                if zd1_data is None and zd2_data is None:
                    continue
                t = np.asarray(rec.timespan, dtype=np.float64).reshape(-1)
                n = t.size
                if zd1_data is not None:
                    n = min(n, zd1_data.shape[0])
                if zd2_data is not None:
                    n = min(n, zd2_data.shape[0])
                if n == 0:
                    continue
                if has_zd1 and zd1_data is not None:
                    for i_s in range(int(zd1_data.shape[1])):
                        axes_zd[i_s, 0].plot(t[:n], zd1_data[:n, i_s], label=case_name)
                if has_zd2 and zd2_data is not None:
                    c2 = 1 if has_zd1 else 0
                    for i_s in range(int(zd2_data.shape[1])):
                        axes_zd[i_s, c2].plot(t[:n], zd2_data[:n, i_s], label=case_name)
            for i_s in range(ns_zd):
                if has_zd1:
                    axes_zd[i_s, 0].axhline(0.0, color="k", linestyle="--", linewidth=0.8)
                    axes_zd[i_s, 0].set_ylabel(rf"$\dot{{z}}_{{1,{i_s + 1}}}$")
                    axes_zd[i_s, 0].grid(True, alpha=0.3)
                    axes_zd[i_s, 0].legend(fontsize=7)
                if has_zd2:
                    c2 = 1 if has_zd1 else 0
                    axes_zd[i_s, c2].axhline(0.0, color="k", linestyle="--", linewidth=0.8)
                    axes_zd[i_s, c2].set_ylabel(rf"$\dot{{z}}_{{2,{i_s + 1}}}$")
                    axes_zd[i_s, c2].grid(True, alpha=0.3)
                    axes_zd[i_s, c2].legend(fontsize=7)
            for col in range(n_cols):
                axes_zd[-1, col].set_xlabel("t (s)")
            _apply_figure_name(fig_zd, "Controller Plots: Error Derivatives (z1dot, z2dot)", runtag)
            top_rect = max(0.84, 1.0 - 0.75 / max(fig_h, 1.0))
            fig_zd.tight_layout(rect=[0.0, 0.0, 1.0, top_rect])
            figs.append(fig_zd)
            _finish(fig_zd, "ctrl_smc_zdot.png")

        # 5. Error Phase Portraits (z2_i vs z1_i, n rows)
        ns_ep = min(ns_z1, ns_z2)
        if ns_ep > 0:
            fig_h = 3.4 * ns_ep
            fig_ep, axes_ep = plt.subplots(ns_ep, 1, figsize=(6.2, fig_h), squeeze=False)
            labeled_se = [False] * ns_ep
            for case_name, rec in smc_cases:
                z1_data = _get_2d(rec, "z1")
                z2_data = _get_2d(rec, "z2")
                if z1_data is None or z2_data is None:
                    continue
                n = min(z1_data.shape[0], z2_data.shape[0])
                if n == 0:
                    continue
                ns_case = min(int(z1_data.shape[1]), int(z2_data.shape[1]))
                for i_s in range(ns_case):
                    ax = axes_ep[i_s, 0]
                    ax.plot(z1_data[:n, i_s], z2_data[:n, i_s], label=case_name)
                    ax.plot(
                        [z1_data[0, i_s]],
                        [z2_data[0, i_s]],
                        "ko",
                        markersize=5,
                        label="start" if not labeled_se[i_s] else None,
                    )
                    ax.plot(
                        [z1_data[n - 1, i_s]],
                        [z2_data[n - 1, i_s]],
                        "kx",
                        markersize=6,
                        label="end" if not labeled_se[i_s] else None,
                    )
                    labeled_se[i_s] = True
            for i_s in range(ns_ep):
                ax = axes_ep[i_s, 0]
                ax.axhline(0.0, color="k", linestyle="--", linewidth=0.8)
                ax.axvline(0.0, color="k", linestyle="--", linewidth=0.8)
                ax.set_xlabel(rf"$z_{{1,{i_s + 1}}}$")
                ax.set_ylabel(rf"$z_{{2,{i_s + 1}}}$")
                ax.grid(True, alpha=0.3)
                ax.legend(fontsize=7)
            _apply_figure_name(fig_ep, "Controller Plots: Error Phase Portraits", runtag)
            top_rect = max(0.84, 1.0 - 0.75 / max(fig_h, 1.0))
            fig_ep.tight_layout(rect=[0.0, 0.0, 1.0, top_rect])
            figs.append(fig_ep)
            _finish(fig_ep, "ctrl_smc_error_phase.png")

        return figs
