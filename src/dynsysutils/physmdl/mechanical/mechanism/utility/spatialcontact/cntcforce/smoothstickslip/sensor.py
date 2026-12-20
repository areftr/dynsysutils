import numpy as np

from dynsysutils.physmdl.mechanical.mechanism.utility.spatialcontact.cntcforce.smoothstickslip.smoothstickslip import (
    SmoothStickSlip,
)
from dynsysutils.physmdl.mechanical.element.contact import ContactSensor
from dynsysutils.physmdl.mechanical.sensor import MechanicalSignal
from beartype import beartype


@beartype
class StickSlipContactMechanicalSensor(ContactSensor):
    def __init__(self, N_max: int | None = None, name: str = "cntc") -> None:
        super().__init__(N_max=N_max, name=name)
        self.add_sig(MechanicalSignal(name="mu_eff", unit="1"))

    def plot_friction(
        self,
        fig_arr: list,
        axis_list: dict,
        label: str | None,
        timespan: np.ndarray | None,
        linetype: str | None,
        contact_model: SmoothStickSlip | None,
    ) -> tuple[list, dict]:
        import matplotlib.pyplot as plt

        t = self._timespan_plot(timespan)
        n = int(t.size)
        vt_mag = np.asarray(self.get_sig("vt_rel_cntc_mag").data, dtype=np.float64).reshape(-1)[:n]
        mu_eff = np.asarray(self.get_sig("mu_eff").data, dtype=np.float64).reshape(-1)[:n]
        plot_label = self.name if label is None else label
        ls = linetype if linetype is not None else "-"

        axes_ft = axis_list.get("friction_time")
        fig_ft = axes_ft[0].figure if axes_ft is not None else None
        created_ft = fig_ft is None or axes_ft is None
        v_crit: float | None = None
        if contact_model is not None and hasattr(contact_model, "params"):
            v_crit = float(contact_model.params["frictional"]["v_crit"])
        if created_ft:
            fig_ft, axes_ft = plt.subplots(2, 1, sharex=True, figsize=(8, 5))
            fig_ft.suptitle("Contact Friction Data:1")
            if fig_ft.canvas.manager is not None:
                fig_ft.canvas.manager.set_window_title("Contact Friction Data:1")
            axes_ft[0].set_title("Tangential Velocity Magnitude")
            axes_ft[0].set_ylabel(r"$|v_t|$ (m/s)")
            axes_ft[0].grid(True)
            axes_ft[1].set_title("Effective Coefficient")
            axes_ft[1].set_ylabel(r"$\mu_{\mathrm{eff}}$")
            axes_ft[1].grid(True)
            axes_ft[1].set_xlabel("Time (s)")
        axes_ft[0].plot(t, vt_mag, linewidth=1.5, linestyle=ls, label=plot_label)
        axes_ft[1].plot(t, mu_eff, linestyle=ls, label=plot_label)
        if created_ft and v_crit is not None:
            axes_ft[0].plot(
                t,
                np.full(t.size, v_crit),
                linestyle=":",
                linewidth=2,
                label=r"$v_{\mathrm{crit}}$",
            )
        axes_ft[0].legend(loc="best")
        axes_ft[1].legend(loc="best")
        if created_ft:
            fig_ft.tight_layout()
        axis_list["friction_time"] = axes_ft
        if fig_ft not in fig_arr:
            fig_arr.append(fig_ft)

        vt_span_end_coef = 5.0
        ax_mu = axis_list.get("friction_char")
        fig_mu = ax_mu.figure if ax_mu is not None else None
        created_mu = fig_mu is None or ax_mu is None
        if created_mu:
            fig_mu = plt.figure(figsize=(8, 5))
            fig_mu.suptitle("Contact Friction Data:2")
            if fig_mu.canvas.manager is not None:
                fig_mu.canvas.manager.set_window_title("Contact Friction Data:2")
            ax_mu = fig_mu.add_subplot(111)
            ax_mu.grid(True)
            ax_mu.set_title("Effective Coefficient of friction (general)")
            ax_mu.set_ylabel(r"$\mu_{\mathrm{eff}}$")
            if v_crit is not None:
                ax_mu.set_xlabel(
                    rf"Relative Tangential Velocity $[0,\ {vt_span_end_coef:g}\,v_{{\mathrm{{crit}}}}]$"
                )
            else:
                ax_mu.set_xlabel(r"Relative Tangential Velocity")
        if v_crit is not None:
            idx = (
                (vt_mag > 0.0)
                & (vt_mag <= vt_span_end_coef * v_crit)
                & (mu_eff > np.finfo(float).eps)
            )
        else:
            idx = (vt_mag > 0.0) & (mu_eff > np.finfo(float).eps)
        x_sel = vt_mag[idx]
        y_sel = mu_eff[idx]
        if x_sel.size > 0:
            x_unique, ia = np.unique(x_sel, return_index=True)
            order = np.argsort(x_unique)
            ax_mu.plot(
                x_unique[order],
                y_sel[ia[order]],
                linestyle=ls,
                linewidth=1.5,
                label=plot_label,
            )
        if created_mu and contact_model is not None and v_crit is not None and hasattr(contact_model, "cal_mu_eff"):
            cntc_params = contact_model.params
            vt_mag_span = np.linspace(0.0, vt_span_end_coef * v_crit, 1003)
            mu_analytic = np.asarray(contact_model.cal_mu_eff(vt_mag_span), dtype=np.float64)
            ax_mu.plot(vt_mag_span, mu_analytic, linestyle=":", linewidth=2, label="Analytic")
            ax_mu.plot(
                vt_mag_span,
                np.full(vt_mag_span.size, cntc_params["frictional"]["mu_dynamic"]),
                linestyle=":",
                linewidth=2,
                label=r"$\mu_d$",
            )
            ax_mu.plot(
                vt_mag_span,
                np.full(vt_mag_span.size, cntc_params["frictional"]["mu_static"]),
                linestyle=":",
                linewidth=2,
                label=r"$\mu_s$",
            )
            ax_mu.plot(
                v_crit,
                contact_model.cal_mu_eff(np.float64(v_crit)),
                marker="o",
                linestyle="None",
                label=r"$v_{\mathrm{crit}}$",
            )
        ax_mu.legend(loc="best")
        if created_mu:
            fig_mu.tight_layout()
        axis_list["friction_char"] = ax_mu
        if fig_mu not in fig_arr:
            fig_arr.append(fig_mu)

        return fig_arr, axis_list

    def plot(
        self,
        fig_arr: list | None = None,
        axis_list: dict | None = None,
        label: str | None = None,
        timespan: np.ndarray | None = None,
        linetype: str | None = None,
        contact_model: SmoothStickSlip | None = None,
    ) -> tuple[list, dict]:
        fig_arr, axis_list = ContactSensor.plot(
            self,
            fig_arr=fig_arr,
            axis_list=axis_list,
            label=label,
            timespan=timespan,
            linetype=linetype,
            contact_model=contact_model,
        )
        fig_arr, axis_list = self.plot_friction(
            fig_arr=fig_arr,
            axis_list=axis_list,
            label=label,
            timespan=timespan,
            linetype=linetype,
            contact_model=contact_model,
        )
        return fig_arr, axis_list
