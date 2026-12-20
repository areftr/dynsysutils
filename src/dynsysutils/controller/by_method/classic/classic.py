from pathlib import Path

import numpy as np
from beartype import beartype

from dynsysutils.controller.controller import Controller
from dynsysutils.datalib.runrec import RunRec


@beartype
class ClassicController(Controller):
    @staticmethod
    def plot_lyapunov(
        lyap_cases: list[tuple[str, RunRec]],
        save_dir: Path | None = None,
        runtag: str | None = None,
    ) -> list:
        from matplotlib import pyplot as plt

        from dynsysutils.physmdl.mechanical.utils.plot import (
            _apply_figure_name,
            _show_if_interactive,
        )

        figs: list = []
        if len(lyap_cases) == 0:
            return figs
        is_agg = plt.get_backend().lower() == "agg"
        fig_l, axes_l = plt.subplots(2, 1, sharex=True, figsize=(8, 5))
        for case_name, rec in lyap_cases:
            t = np.asarray(rec.timespan, dtype=np.float64).reshape(-1)
            v_data = np.asarray(rec.get_data("lyap.V", bag="ctrl"), dtype=np.float64).reshape(-1)
            vdot_data = np.asarray(rec.get_data("lyap.Vdot", bag="ctrl"), dtype=np.float64).reshape(-1)
            n = min(t.size, v_data.size, vdot_data.size)
            if n == 0:
                continue
            axes_l[0].plot(t[:n], v_data[:n], label=case_name)
            axes_l[1].plot(t[:n], vdot_data[:n], label=case_name)
        axes_l[0].set_ylabel(r"$V$")
        axes_l[0].grid(True, alpha=0.3)
        axes_l[0].legend(fontsize=8)
        axes_l[1].axhline(0.0, color="k", linestyle="--", linewidth=0.8)
        axes_l[1].set_ylabel(r"$\dot{V}$")
        axes_l[1].set_xlabel("t (s)")
        axes_l[1].grid(True, alpha=0.3)
        axes_l[1].legend(fontsize=8)
        _apply_figure_name(fig_l, "Controller Plots: Lyapunov Function", runtag)
        fig_l.tight_layout(rect=[0.0, 0.0, 1.0, 0.90])
        figs.append(fig_l)
        if save_dir is not None:
            save_dir.mkdir(parents=True, exist_ok=True)
            fig_l.savefig(save_dir / "ctrl_lyapunov.png")
        if is_agg:
            if save_dir is not None:
                plt.close(fig_l)
        else:
            _show_if_interactive([fig_l])
        return figs
