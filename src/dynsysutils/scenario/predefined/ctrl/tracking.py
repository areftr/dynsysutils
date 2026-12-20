from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from beartype import beartype

from dynsysutils.controller.by_objective.tracker.tracker import TrackerController, _sys_signal_map
from dynsysutils.controller.by_objective.tracker.trackingreference import (
    RefIndexMapEntry,
    TrackingReference,
    TrackingReferenceType,
)
from dynsysutils.controller.controller import Controller
from dynsysutils.controller.iotimespec import IoTimeSpec
from dynsysutils.datalib.signal import SignalBase
from dynsysutils.physeng.engopt import PhysEngOpt
from dynsysutils.physeng.physeng import PhysicalEngine
from dynsysutils.physeng.runopt import RunOpt
from dynsysutils.physmdl.mechanical.utils.plot import _apply_figure_name, _show_if_interactive
from dynsysutils.plnt.opt import PlantOpt
from dynsysutils.plnt.plant import Plant
from dynsysutils.scenario.core import Scenario, ScenarioCases
from sciutils.trajectory import Trajectory


def _finish_tracking_fig(fig, save_path: Path | None, is_agg: bool) -> None:
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path)
    if is_agg:
        if save_path is not None:
            plt.close(fig)
    else:
        _show_if_interactive([fig])


def _extract_case_sections(
    ctrl: TrackerController,
    case: ScenarioCases,
) -> list[tuple]:
    """Return list of (section_key, kind, traj_name, traj, t, p_act, v_act, a_act, p_ref, v_ref, a_ref, sig_map, is_target)."""
    runrec = case.runrec
    t = np.asarray(runrec.timespan, dtype=np.float64).reshape(-1)
    sections = []

    tr = ctrl.conf.tracker
    if tr is None or tr.track_ref is None:
        return sections
    tref = tr.track_ref

    def _collect(
        kind: str,
        entries: list[RefIndexMapEntry],
        sig_data: np.ndarray,
        deriv_data: np.ndarray | None,
        sig_map: dict[int, SignalBase] | None,
    ) -> None:
        n = min(int(t.size), int(sig_data.shape[0]))
        if deriv_data is not None:
            n = min(n, int(deriv_data.shape[0]))
        if n <= 0 or len(entries) == 0:
            return

        grouped: dict[tuple[TrackingReferenceType, int], dict[int, RefIndexMapEntry]] = {}
        for entry in entries:
            key = (entry.ref_type, entry.ref_idx)
            if key not in grouped:
                grouped[key] = {}
            grouped[key][entry.deriv_order] = entry

        for idx_s, ((r_type, r_idx), by_ord) in enumerate(grouped.items()):
            item = tref.get_item(r_type, r_idx)
            pos_e = by_ord.get(0)
            vel_e = by_ord.get(1)
            acc_e = by_ord.get(2)
            if pos_e is None and vel_e is None:
                continue

            if pos_e is not None:
                d = int(pos_e.idx_target.size)
                p_act = sig_data[:n, pos_e.idx_target]
                p_ref = np.zeros((n, d), dtype=np.float64)
                for i in range(n):
                    p_ref[i, :] = tref.eval_item(r_type, r_idx, np.float64(t[i]), 0)[pos_e.idx_ref]
                is_tgt = pos_e.is_target
            else:
                d = int(vel_e.idx_target.size)
                p_act = None
                p_ref = np.zeros((n, 0), dtype=np.float64)
                is_tgt = vel_e.is_target

            v_act = None
            v_ref = np.zeros((n, d), dtype=np.float64)
            if vel_e is not None:
                v_act = sig_data[:n, vel_e.idx_target]
                for i in range(n):
                    v_ref[i, :] = tref.eval_item(r_type, r_idx, np.float64(t[i]), 1)[vel_e.idx_ref]
            elif pos_e is not None:
                for i in range(n):
                    v_ref[i, :] = tref.eval_item(r_type, r_idx, np.float64(t[i]), 1)[pos_e.idx_ref]

            a_act = None
            a_ref = np.zeros((n, d), dtype=np.float64)
            if acc_e is not None:
                a_act = sig_data[:n, acc_e.idx_target]
                for i in range(n):
                    a_ref[i, :] = tref.eval_item(r_type, r_idx, np.float64(t[i]), 2)[acc_e.idx_ref]
            else:
                ref_idx_src = vel_e.idx_ref if vel_e is not None else pos_e.idx_ref
                for i in range(n):
                    a_ref[i, :] = tref.eval_item(r_type, r_idx, np.float64(t[i]), 2)[ref_idx_src]
                if deriv_data is not None and vel_e is not None and deriv_data.shape[1] > int(np.max(vel_e.idx_target)):
                    cand = deriv_data[:n, vel_e.idx_target]
                    if np.any(np.isfinite(cand)):
                        a_act = cand

            t_name = item.name if item.name != "" else f"{kind}_{idx_s}"
            mode = "pos" if pos_e is not None else "vel"
            skey = f"{kind}:{mode}:{idx_s}:{t_name}:{d}"
            sections.append((skey, kind, t_name, item, t[:n], p_act, v_act, a_act, p_ref, v_ref, a_ref, sig_map, is_tgt))

    if len(tref.idx_ref_to_y) > 0 and "y_plnt" in runrec.sys:
        sig_y = np.asarray(runrec.get_data("y_plnt.y_plnt", bag="sys"), dtype=np.float64)
        _collect("output", tref.idx_ref_to_y, sig_y, None, _sys_signal_map(runrec, "y_plnt"))

    if len(tref.idx_ref_to_x) > 0 and "x_plnt" in runrec.sys:
        sig_x = np.asarray(runrec.get_data("x_plnt.x_plnt", bag="sys"), dtype=np.float64)
        xdot = None
        if "xdot_plnt" in runrec.sys:
            xdot = np.asarray(runrec.get_data("xdot_plnt.xdot_plnt", bag="sys"), dtype=np.float64)
        _collect("state", tref.idx_ref_to_x, sig_x, xdot, _sys_signal_map(runrec, "x_plnt"))

    return sections


def _plot_section_grid(
    entries: list[tuple],
    runtag: str | None,
    save_path: Path | None,
    is_agg: bool,
):
    _case_name, _skey, _kind, traj_name, traj, _t0, p0, _v0, _a0, _pr0, _vr0, _ar0, _smap, is_target0 = entries[0]
    has_pos = p0 is not None
    d = int(p0.shape[1]) if has_pos else int(entries[0][7].shape[1])
    n_rows = d + 1
    n_cols = 3 if has_pos else 2
    fig_h = 2.4 * n_rows
    fig, axes = plt.subplots(n_rows, n_cols, sharex=True, figsize=(4.2 * n_cols, fig_h), squeeze=False)
    axis_labels = ("X", "Y", "Z")
    u_p = getattr(traj, "unit", "") or "1"
    u_v = getattr(traj, "vel_unit", "") or "1"
    u_a = getattr(traj, "acc_unit", "") or "1"

    ref_drawn = False
    has_any_acc = False
    for c_name, _sk, _kd, _tn, _tr, t, p_act, v_act, a_act, p_ref, v_ref, a_ref, _smap, is_tgt in entries:
        col_shift = 0
        t_mask = np.asarray(is_tgt, dtype=bool)
        if not np.any(t_mask):
            t_mask = np.ones(d, dtype=bool)
        if has_pos and p_act is not None:
            for r in range(d):
                axes[r, 0].plot(t, p_act[:, r], label=c_name)
                if not ref_drawn:
                    axes[r, 0].plot(t, p_ref[:, r], "k--", label="ref")
            e_p = np.sqrt(np.sum((p_act[:, t_mask] - p_ref[:, t_mask]) ** 2, axis=1))
            axes[d, 0].plot(t, e_p, label=c_name)
            col_shift = 1

        if v_act is not None:
            for r in range(d):
                axes[r, col_shift].plot(t, v_act[:, r], label=c_name)
                if not ref_drawn:
                    axes[r, col_shift].plot(t, v_ref[:, r], "k--", label="ref")
            e_v = np.sqrt(np.sum((v_act[:, t_mask] - v_ref[:, t_mask]) ** 2, axis=1))
            axes[d, col_shift].plot(t, e_v, label=c_name)

        acc_col = col_shift + 1
        if not ref_drawn:
            for r in range(d):
                axes[r, acc_col].plot(t, a_ref[:, r], "k--", label="ref")
        if a_act is not None and np.any(np.isfinite(a_act)):
            has_any_acc = True
            for r in range(d):
                axes[r, acc_col].plot(t, a_act[:, r], label=c_name)
            e_a = np.sqrt(np.sum((a_act[:, t_mask] - a_ref[:, t_mask]) ** 2, axis=1))
            axes[d, acc_col].plot(t, e_a, label=c_name)
        ref_drawn = True

    if has_pos:
        axes[0, 0].set_title(f"Position ({u_p})")
        axes[0, 1].set_title(f"Velocity ({u_v})")
        axes[0, 2].set_title(f"Acceleration ({u_a})")
        axes[d, 0].set_ylabel(r"$\|e_p\|$")
        axes[d, 1].set_ylabel(r"$\|e_v\|$")
        axes[d, 2].set_ylabel(r"$\|e_a\|$")
    else:
        axes[0, 0].set_title(f"Velocity ({u_v})")
        axes[0, 1].set_title(f"Acceleration ({u_a})")
        axes[d, 0].set_ylabel(r"$\|e_v\|$")
        axes[d, 1].set_ylabel(r"$\|e_a\|$")

    for r in range(d):
        lbl = axis_labels[r] if r < 3 else f"c{r}"
        if r < int(is_target0.size) and bool(is_target0[r]):
            lbl = f"{lbl} (target)"
        axes[r, 0].set_ylabel(lbl)
    for r in range(n_rows):
        for col in range(n_cols):
            axes[r, col].grid(True, alpha=0.3)
    axes[0, 0].legend(fontsize=7)
    axes[d, 0].legend(fontsize=7)
    if not has_any_acc:
        axes[0, n_cols - 1].legend(fontsize=7)
    for col in range(n_cols):
        axes[d, col].set_xlabel("t (s)")
    _apply_figure_name(fig, f"Tracking Plots: {traj_name} ({d}D)", runtag)
    top_rect = max(0.84, 1.0 - 0.75 / max(fig_h, 1.0))
    fig.tight_layout(rect=[0.0, 0.0, 1.0, top_rect])
    _finish_tracking_fig(fig, save_path, is_agg)
    return fig


def _plot_section_path(
    entries: list[tuple],
    runtag: str | None,
    save_path: Path | None,
    is_agg: bool,
):
    _case_name, _skey, _kind, traj_name, traj, _t0, p0, _v0, _a0, pr0, _vr0, _ar0, _smap, _itgt0 = entries[0]
    if p0 is None:
        return None
    d = int(p0.shape[1])
    if d not in (2, 3):
        return None
    u_p = getattr(traj, "unit", "") or "m"
    if d == 2:
        fig, ax = plt.subplots(1, 1, figsize=(6.2, 5.8))
        ax.plot(pr0[:, 0], pr0[:, 1], "k--", label="ref")
        ax.plot([pr0[0, 0]], [pr0[0, 1]], "ko", markersize=5, label="start")
        ax.plot([pr0[-1, 0]], [pr0[-1, 1]], "kx", markersize=6, label="end")
        for c_name, _sk, _kd, _tn, _tr, _t, p_act, _v, _a, _pr, _vr, _ar, _sm, _it in entries:
            ax.plot(p_act[:, 0], p_act[:, 1], label=c_name)
            ax.plot([p_act[0, 0]], [p_act[0, 1]], "ko", markersize=5)
            ax.plot([p_act[-1, 0]], [p_act[-1, 1]], "kx", markersize=6)
        ax.set_xlabel(f"x ({u_p})")
        ax.set_ylabel(f"y ({u_p})")
        ax.set_aspect("equal", adjustable="datalim")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
    else:
        fig = plt.figure(figsize=(6.8, 6.0))
        ax = fig.add_subplot(111, projection="3d")
        ax.plot(pr0[:, 0], pr0[:, 1], pr0[:, 2], "k--", label="ref")
        ax.plot([pr0[0, 0]], [pr0[0, 1]], [pr0[0, 2]], "ko", markersize=5, label="start")
        ax.plot([pr0[-1, 0]], [pr0[-1, 1]], [pr0[-1, 2]], "kx", markersize=6, label="end")
        for c_name, _sk, _kd, _tn, _tr, _t, p_act, _v, _a, _pr, _vr, _ar, _sm, _it in entries:
            ax.plot(p_act[:, 0], p_act[:, 1], p_act[:, 2], label=c_name)
            ax.plot([p_act[0, 0]], [p_act[0, 1]], [p_act[0, 2]], "ko", markersize=5)
            ax.plot([p_act[-1, 0]], [p_act[-1, 1]], [p_act[-1, 2]], "kx", markersize=6)
        ax.set_xlabel(f"x ({u_p})")
        ax.set_ylabel(f"y ({u_p})")
        ax.set_zlabel(f"z ({u_p})")
        ax.legend(fontsize=8)

    _apply_figure_name(fig, f"Tracking Plots: {traj_name} Path ({d}D)", runtag)
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.88])
    _finish_tracking_fig(fig, save_path, is_agg)
    return fig


@beartype
class TrackingScenario(Scenario):
    track_ref: TrackingReference | Trajectory | None

    def __init__(
        self,
        *,
        name: str | None = None,
        tag: str | None = None,
        track_ref: TrackingReference | Trajectory | None = None,
        plant: Plant | None = None,
        plant_opt: PlantOpt | None = None,
        iotimespec: IoTimeSpec | None = None,
        controller: Controller | None = None,
        engine_cls: type[PhysicalEngine] | None = None,
        engine_opt: PhysEngOpt | None = None,
        runopt: RunOpt | None = None,
    ) -> None:
        super().__init__(
            name=name,
            tag=tag,
            plant=plant,
            plant_opt=plant_opt,
            iotimespec=iotimespec,
            controller=controller,
            engine_cls=engine_cls,
            engine_opt=engine_opt,
            runopt=runopt,
        )
        self.track_ref = track_ref

    def print_tracking_kpi(self) -> None:
        from dynsysutils.datalib.utils.runrec_utils import format_ascii_table

        rows: list[tuple[str, ...]] = []
        for idx, (cname, c) in enumerate(self.cases.items(), start=1):
            ctrl = c.controller
            if c.runrec is None or not isinstance(ctrl, TrackerController):
                continue
            rms, mean, passed = ctrl.tracking_kpi(c.runrec, verbose=False)
            status = "PASSED" if passed else "FAILED"
            rows.append(
                (
                    str(idx),
                    cname,
                    str(c.runrec.tag),
                    f"{float(rms):.6g}",
                    f"{float(mean):.6g}",
                    status,
                )
            )
        headers = ("No.", "Case", "Tag", "RMS", "Mean", "Status")
        title = f"Tracking KPI ({self.name or self.tag or 'scenario'})"
        print(format_ascii_table(title=title, headers=headers, rows=rows))

    def plot_tracking(
        self,
        *,
        case: ScenarioCases | None = None,
        save_dir: Path | None = None,
    ) -> None:
        self.plot_tracking_results(case=case, save_dir=save_dir)

    def plot_tracking_results(
        self,
        *,
        case: ScenarioCases | None = None,
        save_dir: Path | None = None,
    ) -> None:
        target_cases = [case] if case is not None else list(self.cases.values())
        grouped: dict[str, list[tuple]] = {}
        for c in target_cases:
            ctrl = c.controller
            if not isinstance(ctrl, TrackerController):
                continue
            for sec in _extract_case_sections(ctrl, c):
                skey = sec[0]
                if skey not in grouped:
                    grouped[skey] = []
                grouped[skey].append((c.name, *sec))

        if len(grouped) == 0:
            raise TypeError("TrackingScenario: no tracked output or state indices in cases")

        is_agg = plt.get_backend().lower() == "agg"
        runtag = case.tag if case is not None else self.tag
        for sec_idx, (_skey, entries) in enumerate(grouped.items()):
            grid_path = None if save_dir is None else (save_dir / f"tracking_grid_{sec_idx}.png")
            _plot_section_grid(entries, runtag, grid_path, is_agg)
            path_save = None if save_dir is None else (save_dir / f"tracking_path_{sec_idx}.png")
            _plot_section_path(entries, runtag, path_save, is_agg)

    def plot_state_estimation(self, *, case: ScenarioCases) -> list:
        return self.plot_observation_results(case=case)

    def plot_observation_results(self, *, case: ScenarioCases) -> list:
        runrec = case.runrec
        t = runrec.timespan
        x = runrec.get_data("x_plnt.x_plnt", bag="sys")
        if "desc" in runrec.ctrl:
            xhat = runrec.get_data("desc.x_desc", bag="ctrl")
        elif "x_ctrl" in runrec.sys:
            xhat = runrec.get_data("x_ctrl.x_ctrl", bag="sys")
        else:
            return []
        n = min(x.shape[1], xhat.shape[1])
        fig, axes = plt.subplots(n, 1, sharex=True, figsize=(8, max(2, n)))
        if n == 1:
            axes = [axes]
        for i in range(n):
            axes[i].plot(t, x[:, i], label="x")
            axes[i].plot(t, xhat[:, i], "--", label="xhat")
            axes[i].set_ylabel(rf"$x_{{{i}}}$")
            axes[i].grid(True, alpha=0.3)
        axes[0].legend()
        axes[-1].set_xlabel("t (s)")
        fig.suptitle(f"observation {case.name}")
        if plt.get_backend().lower() != "agg":
            plt.show(block=False)
        return [fig]
