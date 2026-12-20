from pathlib import Path

import numpy as np

from dynsysutils.datalib.runrec import RunRec
from dynsysutils.datalib.signal import MixedSignal
from dynsysutils.physmdl.utils.opt.visopt import ModelVisOpt
from dynsysutils.plnt.plant import PhysicalPlant
from dynsysutils.scenario.core import ScenarioCases
from dynsysutils.scenario.visualization.visopt import SysVisOpt, VisOpt


def _sys_vector_present(runrec_dict: dict[str, RunRec], key: str) -> bool:
    for rec in runrec_dict.values():
        if key not in rec.sys:
            continue
        y = np.asarray(rec.sys[key].get_sig(key).data, dtype=np.float64)
        if y.size == 0:
            continue
        if np.any(np.isfinite(y)):
            return True
    return False


def plot_results_by_mdl(
    plant: PhysicalPlant,
    runrec_dict: dict[str, RunRec],
    visopt: ModelVisOpt,
    runtag: str | None = None,
) -> list:
    result = plant.mdlbase.plot(
        runrec_dict,
        visopt=visopt,
        runtag=runtag,
    )
    return result


def plot_plant_ss_vector(
    runrec_dict: dict[str, RunRec],
    sys_key: str,
    sig_name: str,
    title: str,
    row_prefix: str,
    runtag: str | None = None,
) -> list:
    from matplotlib import pyplot as plt

    figs: list = []
    if len(runrec_dict) == 0:
        return figs
    if not _sys_vector_present(runrec_dict, sys_key):
        return figs
    n_row = 0
    for rec in runrec_dict.values():
        if sys_key not in rec.sys:
            continue
        y = np.asarray(rec.sys[sys_key].get_sig(sig_name).data, dtype=np.float64)
        if y.ndim == 1:
            y = y.reshape(-1, 1)
        n_row = max(n_row, int(y.shape[1]))
    if n_row <= 0:
        return figs
    if n_row > 6:
        n_cols = 2
        n_grid_rows = (n_row + 1) // 2
        fig_h = 1.75 * n_grid_rows
        fig, axes_grid = plt.subplots(n_grid_rows, n_cols, sharex=True, figsize=(10.5, fig_h), squeeze=False)
        axes_all = list(axes_grid.ravel())
        axes = axes_all[:n_row]
        for unused_ax in axes_all[n_row:]:
            unused_ax.set_visible(False)
    else:
        n_cols = 1
        n_grid_rows = n_row
        fig_h = 1.9 * max(n_row, 1)
        fig, axes_grid = plt.subplots(n_row, 1, sharex=True, figsize=(8, fig_h), squeeze=False)
        axes = list(axes_grid.ravel())
    tag = "" if runtag is None else str(runtag)
    if tag == "":
        fig.suptitle(title)
        window = title
    else:
        fig.suptitle(f"{tag}\n{title}")
        window = f"{tag} | {title}"
    if fig.canvas.manager is not None:
        fig.canvas.manager.set_window_title(window)
    ref_mixed: MixedSignal | None = None
    for tag, rec in runrec_dict.items():
        if sys_key not in rec.sys:
            continue
        t = np.asarray(rec.timespan, dtype=np.float64).reshape(-1)
        sig_obj = rec.sys[sys_key].get_sig(sig_name)
        if ref_mixed is None and isinstance(sig_obj, MixedSignal):
            ref_mixed = sig_obj
        y = np.asarray(sig_obj.data, dtype=np.float64)
        if y.ndim == 1:
            y = y.reshape(-1, 1)
        n = min(int(t.size), int(y.shape[0]))
        for i, ax in enumerate(axes):
            if i < y.shape[1]:
                yi = y[:n, i]
                if isinstance(sig_obj, MixedSignal) and i < len(sig_obj):
                    yi = sig_obj.element(i).to_plot_data(yi)
                ax.plot(t[:n], yi, label=tag)
    for i, ax in enumerate(axes):
        if ref_mixed is not None and i < len(ref_mixed):
            ax.set_ylabel(ref_mixed.element(i).plot_ylabel(index=str(i + 1)))
        else:
            ax.set_ylabel(rf"${row_prefix}_{{{i + 1}}}$")
        ax.grid(True, alpha=0.3)
        lo, hi = ax.get_ylim()
        if hi - lo < 2e-5:
            mid = 0.5 * (lo + hi)
            ax.set_ylim(mid - 1e-5, mid + 1e-5)
    axes[0].legend(fontsize=8)
    if n_cols == 1:
        axes[-1].set_xlabel("t (s)")
    else:
        for col in range(n_cols):
            last_row_in_col = n_grid_rows - 1
            while last_row_in_col * n_cols + col >= n_row and last_row_in_col > 0:
                last_row_in_col -= 1
            axes[last_row_in_col * n_cols + col].set_xlabel("t (s)")
    top_rect = max(0.84, 1.0 - 0.75 / max(fig_h, 1.0))
    fig.tight_layout(rect=[0.0, 0.0, 1.0, top_rect])
    figs.append(fig)
    if len(figs) > 0:
        from dynsysutils.physmdl.mechanical.utils.plot import _show_if_interactive

        _show_if_interactive(figs)
    return figs


def plot_ctrl_state(
    runrec_dict: dict[str, RunRec],
    runtag: str | None = None,
) -> list:
    result = plot_plant_ss_vector(
        runrec_dict,
        sys_key="x_ctrl",
        sig_name="x_ctrl",
        title="System Plots: Controller Continuous-Time States",
        row_prefix="x",
        runtag=runtag,
    )
    return result


def plot_ctrl_y_plnt_meas(
    runrec_dict: dict[str, RunRec],
    runtag: str | None = None,
) -> list:
    result = plot_plant_ss_vector(
        runrec_dict,
        sys_key="y_plnt_meas",
        sig_name="y_plnt_meas",
        title="System Plots: Measured Output (y_plnt_meas)",
        row_prefix="y",
        runtag=runtag,
    )
    return result


def plot_ctrl_u_ctrl(
    runrec_dict: dict[str, RunRec],
    runtag: str | None = None,
) -> list:
    result = plot_plant_ss_vector(
        runrec_dict,
        sys_key="u_ctrl",
        sig_name="u_ctrl",
        title="System Plots: Commanded Input (u_ctrl)",
        row_prefix="u",
        runtag=runtag,
    )
    return result


def plot_ctrl_state_desc(
    runrec_dict: dict[str, RunRec],
    runtag: str | None = None,
) -> list:
    from matplotlib import pyplot as plt

    figs: list = []
    if len(runrec_dict) == 0:
        return figs

    n_desc = 0
    for rec in runrec_dict.values():
        if "desc" in rec.ctrl:
            xd = np.asarray(rec.ctrl["desc"].get_sig("x_desc").data, dtype=np.float64)
            if xd.ndim == 1:
                xd = xd.reshape(-1, 1)
            n_desc = max(n_desc, int(xd.shape[1]))
    if n_desc <= 0:
        return figs

    fig, axes = plt.subplots(n_desc, 1, sharex=True, figsize=(8, 2.2 * max(n_desc, 1)))
    if n_desc == 1:
        axes = [axes]
    base = "System Plots: Controller Discrete-Time States"
    tag = "" if runtag is None else str(runtag)
    if tag == "":
        fig.suptitle(base)
        window = base
    else:
        fig.suptitle(f"{tag}\n{base}")
        window = f"{tag} | {base}"
    if fig.canvas.manager is not None:
        fig.canvas.manager.set_window_title(window)
    for tag, rec in runrec_dict.items():
        if "desc" in rec.ctrl:
            xd = np.asarray(rec.ctrl["desc"].get_sig("x_desc").data, dtype=np.float64)
            istep = np.asarray(
                rec.ctrl["desc"].get_sig("iStep_desc").data, dtype=np.float64
            ).reshape(-1)
            t_desc = np.asarray(
                rec.ctrl["desc"].get_sig("t_desc").data, dtype=np.float64
            ).reshape(-1)
            if xd.ndim == 1:
                xd = xd.reshape(-1, 1)
            valid = np.isfinite(istep) & np.isfinite(t_desc)
            if not np.any(valid):
                continue
            idx = np.flatnonzero(valid)
            step_change = np.concatenate([[True], np.diff(istep[idx]) != 0.0])
            upd = idx[step_change]
            t_u = t_desc[upd]
            xd_u = xd[upd, :]
            for i, ax in enumerate(axes):
                if i < xd_u.shape[1]:
                    ax.step(t_u, xd_u[:, i], where="post", label=tag, marker="o")
    for i, ax in enumerate(axes):
        ax.set_ylabel(rf"$x_{{{i + 1}}}$")
        ax.grid(True, alpha=0.3)
        lo, hi = ax.get_ylim()
        if hi - lo < 2e-5:
            mid = 0.5 * (lo + hi)
            ax.set_ylim(mid - 1e-5, mid + 1e-5)
    axes[0].legend(fontsize=8)
    axes[-1].set_xlabel("t (s)")
    fig_h = 2.2 * max(n_desc, 1)
    top_rect = max(0.84, 1.0 - 0.75 / max(fig_h, 1.0))
    fig.tight_layout(rect=[0.0, 0.0, 1.0, top_rect])
    figs.append(fig)
    if len(figs) > 0:
        from dynsysutils.physmdl.mechanical.utils.plot import _show_if_interactive

        _show_if_interactive(figs)
    return figs


def plot_system_results(
    runrec_dict: dict[str, RunRec],
    visopt: SysVisOpt | None = None,
    save_plots: bool = False,
    save_dir: Path | None = None,
    runtag: str | None = None,
) -> list:
    sys_figs: list = []
    if visopt is None:
        visopt = SysVisOpt()
    if visopt.u_plnt:
        sys_figs.extend(
            plot_plant_ss_vector(
                runrec_dict,
                sys_key="u_plnt",
                sig_name="u_plnt",
                title="System Plots: Plant Input (u_plnt)",
                row_prefix="u",
                runtag=runtag,
            )
        )
    if visopt.x_plnt:
        sys_figs.extend(
            plot_plant_ss_vector(
                runrec_dict,
                sys_key="x_plnt",
                sig_name="x_plnt",
                title="System Plots: Plant State (x_plnt)",
                row_prefix="x",
                runtag=runtag,
            )
        )
    if visopt.xdot_plnt:
        sys_figs.extend(
            plot_plant_ss_vector(
                runrec_dict,
                sys_key="xdot_plnt",
                sig_name="xdot_plnt",
                title="System Plots: Plant State Derivative (xdot_plnt)",
                row_prefix=r"\dot{x}",
                runtag=runtag,
            )
        )
    if visopt.y_plnt:
        sys_figs.extend(
            plot_plant_ss_vector(
                runrec_dict,
                sys_key="y_plnt",
                sig_name="y_plnt",
                title="System Plots: Plant Output (y_plnt)",
                row_prefix="y",
                runtag=runtag,
            )
        )
    if visopt.yhat_plnt:
        sys_figs.extend(
            plot_plant_ss_vector(
                runrec_dict,
                sys_key="yhat_plnt",
                sig_name="yhat_plnt",
                title="System Plots: Noisy Output (yhat_plnt)",
                row_prefix=r"\hat{y}",
                runtag=runtag,
            )
        )
    if visopt.y_plnt_meas:
        sys_figs.extend(plot_ctrl_y_plnt_meas(runrec_dict, runtag=runtag))
    if visopt.x_ctrl_cont and _sys_vector_present(runrec_dict, "x_ctrl"):
        sys_figs.extend(plot_ctrl_state(runrec_dict, runtag=runtag))
    if visopt.x_ctrl_desc:
        sys_figs.extend(plot_ctrl_state_desc(runrec_dict, runtag=runtag))
    if visopt.xdot_ctrl and _sys_vector_present(runrec_dict, "xdot_ctrl"):
        sys_figs.extend(
            plot_plant_ss_vector(
                runrec_dict,
                sys_key="xdot_ctrl",
                sig_name="xdot_ctrl",
                title="System Plots: Controller State Derivative (xdot_ctrl)",
                row_prefix=r"\dot{x}",
                runtag=runtag,
            )
        )
    if visopt.u_ctrl:
        sys_figs.extend(plot_ctrl_u_ctrl(runrec_dict, runtag=runtag))
    if visopt.uhat_ctrl:
        sys_figs.extend(
            plot_plant_ss_vector(
                runrec_dict,
                sys_key="uhat_ctrl",
                sig_name="uhat_ctrl",
                title="System Plots: Disturbed Input (uhat_ctrl)",
                row_prefix=r"\hat{u}",
                runtag=runtag,
            )
        )
    from dynsysutils.physmdl.mechanical.utils.plot import floor_ylim_figs

    floor_ylim_figs(sys_figs)
    if save_plots and save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)
        for i, fig in enumerate(sys_figs):
            fig.savefig(save_dir / f"sys_fig_{i:02d}.png")
    return sys_figs


def plot_model_results(
    plant: PhysicalPlant,
    runrec_dict: dict[str, RunRec],
    visopt: ModelVisOpt | None = None,
    save_plots: bool = False,
    save_dir: Path | None = None,
    runtag: str | None = None,
) -> list:
    if visopt is None:
        visopt = ModelVisOpt()
    mdl_figs = plot_results_by_mdl(plant, runrec_dict, visopt, runtag=runtag)
    if save_plots and save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)
        for i, fig in enumerate(mdl_figs):
            fig.savefig(save_dir / f"mdl_fig_{i:02d}.png")
    return mdl_figs


def plot_results(
    plant: PhysicalPlant,
    runrec_dict: dict[str, RunRec],
    visopt: VisOpt | None = None,
    runtag: str | None = None,
) -> list:
    if visopt is None:
        visopt = VisOpt()
    if not visopt.plot_results:
        return []
    sys_figs = plot_system_results(
        runrec_dict=runrec_dict,
        visopt=visopt.sys,
        save_plots=visopt.save_plots,
        save_dir=visopt.save_dir,
        runtag=runtag,
    )
    mdl_figs = plot_model_results(
        plant=plant,
        runrec_dict=runrec_dict,
        visopt=visopt.mdl,
        save_plots=visopt.save_plots,
        save_dir=visopt.save_dir,
        runtag=runtag,
    )
    return sys_figs + mdl_figs


def _finish_ctrl_fig(
    fig,
    filename: str,
    save_dir: Path | None,
    is_agg: bool,
) -> None:
    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_dir / filename)
    if is_agg:
        from matplotlib import pyplot as plt

        if save_dir is not None:
            plt.close(fig)
    else:
        from dynsysutils.physmdl.mechanical.utils.plot import _show_if_interactive

        _show_if_interactive([fig])


def plot_controller_results(
    cases: dict[str, ScenarioCases],
    save_dir: Path | None = None,
    runtag: str | None = None,
) -> list:
    from matplotlib import pyplot as plt

    from dynsysutils.physmdl.mechanical.utils.plot import _apply_figure_name

    figs: list = []
    if len(cases) == 0:
        return figs
    is_agg = plt.get_backend().lower() == "agg"

    # 1. des (desired x_des, xdot_des, y_des)
    def _has_finite_des(rec: RunRec) -> bool:
        if "des" not in rec.ctrl:
            return False
        des_bus = rec.ctrl["des"]
        for k in ("x_des", "xdot_des", "y_des"):
            if des_bus.has_sig(k) and np.any(np.isfinite(des_bus.get_sig(k).data)):
                return True
        return False

    des_cases = [
        (name, c.controller, c.runrec)
        for name, c in cases.items()
        if c.runrec is not None and _has_finite_des(c.runrec)
    ]
    if len(des_cases) > 0:
        from dynsysutils.controller.by_objective.tracker.tracker import TrackerController

        figs.extend(
            TrackerController.plot_desired_signals(
                des_cases,
                save_dir=save_dir,
                runtag=runtag,
            )
        )

    # 2. ref (reference kinematics & reference path — skip if already plotted via des)
    req_cases = [
        (name, c.runrec)
        for name, c in cases.items()
        if c.runrec is not None
        and ("ref" in c.runrec.ctrl or "ctrl_req" in c.runrec.ctrl)
        and not _has_finite_des(c.runrec)
    ]
    if len(req_cases) > 0:
        fig_r, axes_r = plt.subplots(3, 1, sharex=True, figsize=(8, 6.5))
        ref_paths: list[tuple[str, np.ndarray]] = []
        for case_name, rec in req_cases:
            t = np.asarray(rec.timespan, dtype=np.float64).reshape(-1)
            bus_n = "ref" if "ref" in rec.ctrl else "ctrl_req"
            p_k = "ref.pos" if bus_n == "ref" else "ctrl_req.p_trck_ref"
            v_k = "ref.vel" if bus_n == "ref" else "ctrl_req.v_trck_ref"
            a_k = "ref.acc" if bus_n == "ref" else "ctrl_req.a_trck_ref"
            p_req = np.asarray(rec.get_data(p_k, bag="ctrl"), dtype=np.float64)
            v_req = np.asarray(rec.get_data(v_k, bag="ctrl"), dtype=np.float64)
            a_req = np.asarray(rec.get_data(a_k, bag="ctrl"), dtype=np.float64)
            n = min(t.size, p_req.shape[0], v_req.shape[0], a_req.shape[0])
            if n == 0:
                continue
            if p_req.ndim == 1:
                p_req = p_req.reshape(-1, 1)
                v_req = v_req.reshape(-1, 1)
                a_req = a_req.reshape(-1, 1)
            n_comp = min(3, p_req.shape[1])
            for k in range(n_comp):
                lbl_k = ("x", "y", "z")[k]
                lbl = f"{case_name}:{lbl_k}" if len(req_cases) > 1 else lbl_k
                axes_r[0].plot(t[:n], p_req[:n, k], label=lbl)
                axes_r[1].plot(t[:n], v_req[:n, k], label=lbl)
                axes_r[2].plot(t[:n], a_req[:n, k], label=lbl)
            if p_req.shape[1] >= 2:
                ref_paths.append((case_name, p_req[:n, :]))
        axes_r[0].set_ylabel(r"$p_{ref}\ (m)$")
        axes_r[1].set_ylabel(r"$v_{ref}\ (m/s)$")
        axes_r[2].set_ylabel(r"$a_{ref}\ (m/s^{2})$")
        axes_r[2].set_xlabel("t (s)")
        for ax in axes_r:
            ax.grid(True, alpha=0.3)
            ax.legend(fontsize=7, ncol=3)
        _apply_figure_name(fig_r, "Controller Plots: Reference Kinematics", runtag)
        fig_r.tight_layout(rect=[0.0, 0.0, 1.0, 0.90])
        figs.append(fig_r)
        _finish_ctrl_fig(fig_r, "ctrl_req.png", save_dir, is_agg)

        if len(ref_paths) > 0:
            p0 = ref_paths[0][1]
            is_3d = p0.shape[1] >= 3
            if is_3d:
                fig_rp = plt.figure(figsize=(6.8, 6.0))
                ax_rp = fig_rp.add_subplot(111, projection="3d")
                for r_idx, (case_name, p_arr) in enumerate(ref_paths):
                    lbl = f"{case_name}:ref" if len(ref_paths) > 1 else "ref"
                    ax_rp.plot(p_arr[:, 0], p_arr[:, 1], p_arr[:, 2], "--", label=lbl)
                    ax_rp.plot([p_arr[0, 0]], [p_arr[0, 1]], [p_arr[0, 2]], "ko", markersize=5, label="start" if r_idx == 0 else None)
                    ax_rp.plot([p_arr[-1, 0]], [p_arr[-1, 1]], [p_arr[-1, 2]], "kx", markersize=6, label="end" if r_idx == 0 else None)
                ax_rp.set_xlabel("x (m)")
                ax_rp.set_ylabel("y (m)")
                ax_rp.set_zlabel("z (m)")
                ax_rp.legend(fontsize=8)
            else:
                fig_rp, ax_rp = plt.subplots(1, 1, figsize=(6.2, 5.8))
                for r_idx, (case_name, p_arr) in enumerate(ref_paths):
                    lbl = f"{case_name}:ref" if len(ref_paths) > 1 else "ref"
                    ax_rp.plot(p_arr[:, 0], p_arr[:, 1], "--", label=lbl)
                    ax_rp.plot([p_arr[0, 0]], [p_arr[0, 1]], "ko", markersize=5, label="start" if r_idx == 0 else None)
                    ax_rp.plot([p_arr[-1, 0]], [p_arr[-1, 1]], "kx", markersize=6, label="end" if r_idx == 0 else None)
                ax_rp.set_xlabel("x (m)")
                ax_rp.set_ylabel("y (m)")
                ax_rp.set_aspect("equal", adjustable="datalim")
                ax_rp.grid(True, alpha=0.3)
                ax_rp.legend(fontsize=8)
            _apply_figure_name(fig_rp, "Controller Plots: Reference Path", runtag)
            fig_rp.tight_layout(rect=[0.0, 0.0, 1.0, 0.88])
            figs.append(fig_rp)
            _finish_ctrl_fig(fig_rp, "ctrl_ref_path.png", save_dir, is_agg)

    # 3. lyap (Lyapunov V, Vdot -> ClassicController)
    lyap_cases = [
        (name, c.runrec)
        for name, c in cases.items()
        if c.runrec is not None and "lyap" in c.runrec.ctrl
    ]
    if len(lyap_cases) > 0:
        from dynsysutils.controller.by_method.classic.classic import ClassicController

        figs.extend(
            ClassicController.plot_lyapunov(
                lyap_cases,
                save_dir=save_dir,
                runtag=runtag,
            )
        )

    # 4. smc (sliding surfaces s, sdot -> SlidingController)
    smc_cases = [
        (name, c.runrec)
        for name, c in cases.items()
        if c.runrec is not None and "smc" in c.runrec.ctrl
    ]
    if len(smc_cases) > 0:
        from dynsysutils.controller.by_method.classic.sliding import SlidingController

        figs.extend(
            SlidingController.plot_sliding(
                smc_cases,
                save_dir=save_dir,
                runtag=runtag,
            )
        )

    # 5. Controller-specific group extras (e.g. phase portraits on SphrRbtClassicSmBase)
    from dynsysutils.controller.controller import Controller

    extra_cls_groups: dict[type, list[tuple[str, RunRec]]] = {}
    for name, c in cases.items():
        if c.runrec is None or c.controller is None:
            continue
        c_cls = type(c.controller)
        if c_cls.plot_group_extras is not Controller.plot_group_extras:
            if c_cls not in extra_cls_groups:
                extra_cls_groups[c_cls] = []
            extra_cls_groups[c_cls].append((name, c.runrec))
    for c_cls, grp_cases in extra_cls_groups.items():
        figs.extend(c_cls.plot_group_extras(grp_cases, save_dir=save_dir, runtag=runtag))

    # 5. Generic remaining rec.ctrl buses (excluding desc, ref, ctrl_req, des, lyap, smc)
    handled = {"desc", "ref", "ctrl_req", "des", "lyap", "smc"}
    extra_buses: list[str] = []
    for c in cases.values():
        if c.runrec is None:
            continue
        for bus_name in c.runrec.ctrl:
            if bus_name not in handled and bus_name not in extra_buses:
                extra_buses.append(bus_name)
    for bus_name in extra_buses:
        sig_names: list[str] = []
        bus_cases: list[tuple[str, RunRec]] = []
        for name, c in cases.items():
            if c.runrec is None or bus_name not in c.runrec.ctrl:
                continue
            bus_cases.append((name, c.runrec))
            for sname in c.runrec.ctrl[bus_name].members:
                if sname not in sig_names:
                    sig_names.append(sname)
        if len(sig_names) == 0:
            continue
        n_rows = len(sig_names)
        fig_e, axes_e = plt.subplots(n_rows, 1, sharex=True, figsize=(8, 2.4 * n_rows))
        if n_rows == 1:
            axes_e = [axes_e]
        for row, sname in enumerate(sig_names):
            for case_name, rec in bus_cases:
                if not rec.ctrl[bus_name].has_sig(sname):
                    continue
                t = np.asarray(rec.timespan, dtype=np.float64).reshape(-1)
                arr = np.asarray(rec.ctrl[bus_name].get_sig(sname).data, dtype=np.float64)
                n = min(t.size, arr.shape[0])
                if n == 0:
                    continue
                if arr.ndim == 1:
                    axes_e[row].plot(t[:n], arr[:n], label=case_name)
                else:
                    for col in range(arr.shape[1]):
                        axes_e[row].plot(t[:n], arr[:n, col], label=f"{case_name}[{col}]")
            axes_e[row].set_ylabel(sname)
            axes_e[row].grid(True, alpha=0.3)
            axes_e[row].legend(fontsize=7)
        axes_e[-1].set_xlabel("t (s)")
        _apply_figure_name(fig_e, f"Controller Plots: {bus_name}", runtag)
        fig_e.tight_layout(rect=[0.0, 0.0, 1.0, 0.90])
        figs.append(fig_e)
        _finish_ctrl_fig(fig_e, f"ctrl_{bus_name}.png", save_dir, is_agg)

    return figs
