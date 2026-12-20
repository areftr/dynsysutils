from pathlib import Path

import numpy as np
from beartype import beartype

from dynsysutils.controller.by_objective.tracker.trackingreference import (
    RefIndexMapEntry,
    TrackingReference,
    TrackingReferenceType,
)
from dynsysutils.controller.controller import (
    ControlParam,
    Controller,
    ControllerOpt,
    CtrlConf,
    CtrlInitCondAutoSetType,
    CtrlInternal,
    CtrlRuntime,
    CtrlTrackerConf,
)
from dynsysutils.controller.iotimespec import IoTimeSpec
from dynsysutils.datalib.runrec import RunRec
from dynsysutils.datalib.signal import MixedSignal, Signal, SignalBase
from dynsysutils.datalib.timeseries import TimeSeriesBus
from dynsysutils.enums import TimeDomain


def _sys_signal_map(rec: RunRec, key: str) -> dict[int, SignalBase] | None:
    if key not in rec.sys:
        return None
    bus = rec.sys[key]
    if not bus.has_sig(key):
        return None
    sig = bus.get_sig(key)
    if isinstance(sig, MixedSignal):
        return sig.to_signal_map()
    return None


@beartype
class TrackerController(Controller):
    def __init__(
        self,
        name: str,
        nu_plnt: int | None = None,
        ny_plnt: int | None = None,
        iotimespec: IoTimeSpec | None = None,
        n_plnt: int | None = None,
        n: int = 0,
        td_update: TimeDomain | None = None,
        ts_update: float | np.float64 | None = None,
        use_desc_step: bool | None = None,
        conf: CtrlConf | None = None,
        param: ControlParam | None = None,
        opt: ControllerOpt | None = None,
        internal: CtrlInternal | None = None,
        runtime: CtrlRuntime | None = None,
        tracker: CtrlTrackerConf | None = None,
        tracker_print_tracking: bool = True,
        x0_plnt: np.ndarray | None = None,
        **kwargs,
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
            conf=conf,
            param=param,
            opt=opt,
            internal=internal,
            runtime=runtime,
            **kwargs,
        )
        tr = (
            tracker
            if tracker is not None
            else (CtrlTrackerConf() if self.conf.tracker is None else self.conf.tracker)
        )
        self.conf.tracker = tr
        self.conf.x0_plnt = None if x0_plnt is None else x0_plnt.copy()
        if self.conf.x0_plnt is not None and self.conf.n == int(self.conf.x0_plnt.size):
            self.opt.initcond.auto_set_type = CtrlInitCondAutoSetType.ByPlant
            self.opt.initcond.ctrlinitcondbyplant = self.conf.x0_plnt.copy()
            self.opt.initcond.ctrlinitcondcustom = None
            self.configure_initcond()
        if tracker_print_tracking and tr.track_ref is not None and not tr.track_ref.is_empty():
            self.print_tracking_map()

    def gen_recdata_list(self) -> list[TimeSeriesBus]:
        buses = super().gen_recdata_list()
        has_x = self.conf.n_plnt is not None and int(self.conf.n_plnt) > 0
        has_y = self.conf.ny_plnt > 0
        if has_x or has_y:
            des = TimeSeriesBus(name="des")
            if has_x:
                n_p = int(self.conf.n_plnt)
                des.add_sig(Signal(name="x_des", shape=(n_p,)))
                des.add_sig(Signal(name="xdot_des", shape=(n_p,)))
            if has_y:
                des.add_sig(Signal(name="y_des", shape=(int(self.conf.ny_plnt),)))
            buses.append(des)
        return buses

    def _print_ref_entries(
        self,
        label: str,
        prefix: str,
        entries: list[RefIndexMapEntry],
        tref: TrackingReference,
    ) -> None:
        if len(entries) == 0:
            return
        print(f"--- Tracking Map ({self.name}: {label}) ---")
        for e_idx, entry in enumerate(entries):
            item = tref.get_item(entry.ref_type, entry.ref_idx)
            desc = item.describe() if hasattr(item, "describe") else item.name
            print(
                f"  [{e_idx + 1}/{len(entries)}] {entry.ref_type.value}[{entry.ref_idx}] "
                f"(deriv={entry.deriv_order}): {desc}"
            )
            for k in range(int(entry.idx_ref.size)):
                ir = int(entry.idx_ref[k])
                it = int(entry.idx_target[k])
                tsuf = " (target)" if bool(entry.is_target[k]) else ""
                print(f"      ref[{ir}] -> {prefix}[{it}]{tsuf}")

    def print_tracking_map(self) -> None:
        tr = self.conf.tracker
        if tr is None or tr.track_ref is None:
            return
        tref = tr.track_ref
        self._print_ref_entries("idx_ref_to_y", "y", tref.idx_ref_to_y, tref)
        self._print_ref_entries("idx_ref_to_x", "x", tref.idx_ref_to_x, tref)
        self._print_ref_entries("idx_ref_to_xdot", "xdot", tref.idx_ref_to_xdot, tref)

    def task_to_plant_u(self, u_task: np.ndarray) -> np.ndarray:
        u = np.zeros(self.conf.nu_plnt, dtype=np.float64)
        n = min(u_task.size, self.conf.nu_plnt)
        u[:n] = u_task[:n]
        return u

    def set_track_ref(self, track_ref: TrackingReference) -> None:
        if self.conf.tracker is None:
            self.conf.tracker = CtrlTrackerConf()
        self.conf.tracker.track_ref = track_ref

    @staticmethod
    def _eval_entries_at(
        sig_vec: np.ndarray,
        t: np.float64,
        tref: TrackingReference,
        entries: list[RefIndexMapEntry],
        deriv_order: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        sig_parts: list[np.ndarray] = []
        ref_parts: list[np.ndarray] = []
        for entry in entries:
            if entry.deriv_order != deriv_order:
                continue
            mask = entry.is_target
            if not np.any(mask):
                continue
            raw = tref.eval_item(entry.ref_type, entry.ref_idx, t, deriv_order=deriv_order)
            sig_parts.append(sig_vec[entry.idx_target[mask]])
            ref_parts.append(raw[entry.idx_ref[mask]])
        if len(sig_parts) == 0:
            return np.zeros((0,), dtype=np.float64), np.zeros((0,), dtype=np.float64)
        return np.concatenate(sig_parts), np.concatenate(ref_parts)

    def tracked_pos_vel(
        self,
        y: np.ndarray,
        t: np.float64,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        tr = self.conf.tracker
        assert tr is not None and tr.track_ref is not None
        tref = tr.track_ref
        p, p_ref = self._eval_entries_at(y, t, tref, tref.idx_ref_to_y, 0)
        v, v_ref = self._eval_entries_at(y, t, tref, tref.idx_ref_to_y, 1)
        return p, v, p_ref, v_ref

    def tracked_state_pos_vel(
        self,
        x: np.ndarray,
        t: np.float64,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        tr = self.conf.tracker
        assert tr is not None and tr.track_ref is not None
        tref = tr.track_ref
        p, p_ref = self._eval_entries_at(x, t, tref, tref.idx_ref_to_x, 0)
        v, v_ref = self._eval_entries_at(x, t, tref, tref.idx_ref_to_x, 1)
        return p, v, p_ref, v_ref

    def _entries_error_series(
        self,
        runrec: RunRec,
        sig_key: str,
        entries: list[RefIndexMapEntry],
    ) -> tuple[np.ndarray, np.ndarray]:
        tr = self.conf.tracker
        assert tr is not None and tr.track_ref is not None
        tref = tr.track_ref
        arr = runrec.get_data(f"{sig_key}.{sig_key}", bag="sys")
        tspan = runrec.timespan
        n = arr.shape[0]
        t_out = np.zeros(n, dtype=np.float64)
        e_norm = np.zeros(n, dtype=np.float64)
        active = [e for e in entries if e.deriv_order == 0 and np.any(e.is_target)]
        if len(active) == 0:
            active = [e for e in entries if e.deriv_order == 1 and np.any(e.is_target)]
        if len(active) == 0:
            raise RuntimeError(f"{self.name}: no target tracking entries for {sig_key}")
        d_order = active[0].deriv_order
        for i in range(n):
            t_i = np.float64(tspan[i])
            t_out[i] = t_i
            act, ref = self._eval_entries_at(arr[i, :], t_i, tref, active, d_order)
            d = act - ref
            e_norm[i] = np.sqrt(np.dot(d, d))
        return t_out, e_norm

    def tracking_error_series(self, runrec: RunRec) -> tuple[np.ndarray, np.ndarray]:
        tr = self.conf.tracker
        if tr is None or tr.track_ref is None:
            raise RuntimeError(f"{self.name}: no tracking reference configured")
        tref = tr.track_ref
        has_out = any(e.deriv_order in (0, 1) and np.any(e.is_target) for e in tref.idx_ref_to_y)
        has_st = any(e.deriv_order in (0, 1) and np.any(e.is_target) for e in tref.idx_ref_to_x)
        if has_out and has_st:
            t_y, e_y = self._entries_error_series(runrec, "y_plnt", tref.idx_ref_to_y)
            _t_x, e_x = self._entries_error_series(runrec, "x_plnt", tref.idx_ref_to_x)
            return t_y, np.hypot(e_y, e_x)
        if has_out:
            return self._entries_error_series(runrec, "y_plnt", tref.idx_ref_to_y)
        if has_st:
            return self._entries_error_series(runrec, "x_plnt", tref.idx_ref_to_x)
        raise RuntimeError(f"{self.name}: no output or state tracking indices configured")

    def tracking_kpi(
        self,
        runrec: RunRec,
        verbose: bool = True,
    ) -> tuple[np.float64, np.float64, bool]:
        tr = self.conf.tracker
        assert tr is not None
        _t_out, e_norm = self.tracking_error_series(runrec)
        rms = np.float64(np.sqrt(np.mean(e_norm * e_norm)))
        mean = np.float64(np.mean(e_norm))
        passed = bool(rms <= tr.err_rms_max and mean <= tr.err_mean_max)
        if verbose:
            print(
                f"[TrackerController] kpi tag={runrec.tag} rms={rms:.6g} mean={mean:.6g} "
                f"thr_rms={tr.err_rms_max} thr_mean={tr.err_mean_max} passed={passed}"
            )
        return rms, mean, passed

    @staticmethod
    def plot_desired_signals(
        des_cases: list[tuple[str, Controller | None, RunRec]],
        save_dir: Path | None = None,
        runtag: str | None = None,
    ) -> list:
        from matplotlib import pyplot as plt

        from dynsysutils.physmdl.mechanical.utils.plot import _apply_figure_name, _show_if_interactive

        figs: list = []
        if len(des_cases) == 0:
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

        def _plot_des_vec(
            sig_key: str,
            sys_key: str,
            sub_cat: str,
            fname: str,
            sym: str,
        ) -> None:
            n_comp = 0
            for _cname, _ctrl, rec in des_cases:
                if "des" not in rec.ctrl or not rec.ctrl["des"].has_sig(sig_key):
                    continue
                arr = np.asarray(rec.ctrl["des"].get_sig(sig_key).data, dtype=np.float64)
                if not np.any(np.isfinite(arr)):
                    continue
                if arr.ndim == 1:
                    arr = arr.reshape(-1, 1)
                n_comp = max(n_comp, int(arr.shape[1]))
            if n_comp <= 0:
                return
            all_idx = list(range(n_comp))
            if n_comp > 6:
                n_cols = 2
                n_grid_rows = (n_comp + 1) // 2
                fig_h = 1.85 * n_grid_rows
                fig_v, axes_grid = plt.subplots(n_grid_rows, n_cols, sharex=True, figsize=(10.5, fig_h), squeeze=False)
                axes_all = list(axes_grid.ravel())
                axes_v = axes_all[:n_comp]
                for unused_ax in axes_all[n_comp:]:
                    unused_ax.set_visible(False)
            else:
                n_cols = 1
                n_grid_rows = n_comp
                fig_h = 1.9 * n_comp
                fig_v, axes_grid = plt.subplots(n_comp, 1, sharex=True, figsize=(8, fig_h), squeeze=False)
                axes_v = list(axes_grid.ravel())

            smap = _sys_signal_map(des_cases[0][2], sys_key)
            for case_name, ctrl, rec in des_cases:
                if "des" not in rec.ctrl or not rec.ctrl["des"].has_sig(sig_key):
                    continue
                t = np.asarray(rec.timespan, dtype=np.float64).reshape(-1)
                d_arr = np.asarray(rec.ctrl["des"].get_sig(sig_key).data, dtype=np.float64)
                if not np.any(np.isfinite(d_arr)):
                    continue
                if d_arr.ndim == 1:
                    d_arr = d_arr.reshape(-1, 1)
                act_arr = None
                if sys_key in rec.sys:
                    act_arr = np.asarray(rec.sys[sys_key].get_sig(sys_key).data, dtype=np.float64)
                    if act_arr.ndim == 1:
                        act_arr = act_arr.reshape(-1, 1)
                n = min(t.size, d_arr.shape[0])
                if act_arr is not None:
                    n = min(n, act_arr.shape[0])
                if n == 0:
                    continue
                pfx = f"{case_name}:" if len(des_cases) > 1 else ""
                c_smap = _sys_signal_map(rec, sys_key) or smap
                ref_entries: list[RefIndexMapEntry] = []
                tref = None
                if isinstance(ctrl, TrackerController) and ctrl.conf.tracker is not None and ctrl.conf.tracker.track_ref is not None:
                    tref = ctrl.conf.tracker.track_ref
                    if sig_key == "x_des":
                        ref_entries = tref.idx_ref_to_x
                    elif sig_key == "xdot_des":
                        ref_entries = tref.idx_ref_to_xdot
                    elif sig_key == "y_des":
                        ref_entries = tref.idx_ref_to_y

                for st_i in all_idx:
                    sig_obj = None if (c_smap is None or st_i not in c_smap) else c_smap[st_i]
                    if act_arr is not None and st_i < act_arr.shape[1] and np.any(np.isfinite(act_arr[:n, st_i])):
                        y_act = act_arr[:n, st_i] if sig_obj is None else sig_obj.to_plot_data(act_arr[:n, st_i])
                        axes_v[st_i].plot(t[:n], y_act, "-", label=f"{pfx}actual")
                    if tref is not None:
                        for entry in ref_entries:
                            matches = np.flatnonzero(entry.idx_target == st_i)
                            if matches.size == 0:
                                continue
                            ir = int(entry.idx_ref[int(matches[0])])
                            ref_vals = np.array(
                                [
                                    tref.eval_item(entry.ref_type, entry.ref_idx, np.float64(t[ii]), deriv_order=entry.deriv_order)[ir]
                                    for ii in range(n)
                                ],
                                dtype=np.float64,
                            )
                            y_ref = ref_vals if sig_obj is None else sig_obj.to_plot_data(ref_vals)
                            axes_v[st_i].plot(t[:n], y_ref, "--", label=f"{pfx}ref")
                    if st_i < d_arr.shape[1] and np.any(np.isfinite(d_arr[:n, st_i])):
                        y_des = d_arr[:n, st_i] if sig_obj is None else sig_obj.to_plot_data(d_arr[:n, st_i])
                        axes_v[st_i].plot(t[:n], y_des, "-.", label=f"{pfx}desired")

            for st_i in all_idx:
                sig_obj = None if (smap is None or st_i not in smap) else smap[st_i]
                if sig_obj is not None:
                    u_str = sig_obj.plotunit
                    title_txt = f"{sig_obj.name} ({u_str})" if u_str else sig_obj.name
                    axes_v[st_i].set_title(title_txt, fontsize=9)
                axes_v[st_i].set_ylabel(rf"${sym}_{{{st_i + 1}}}$")
                axes_v[st_i].grid(True, alpha=0.3)
                handles, _labs = axes_v[st_i].get_legend_handles_labels()
                if len(handles) > 0:
                    axes_v[st_i].legend(fontsize=7, ncol=3)
            if n_cols == 1:
                axes_v[-1].set_xlabel("t (s)")
            else:
                for col in range(n_cols):
                    last_row_in_col = n_grid_rows - 1
                    while last_row_in_col * n_cols + col >= n_comp and last_row_in_col > 0:
                        last_row_in_col -= 1
                    axes_v[last_row_in_col * n_cols + col].set_xlabel("t (s)")
            _apply_figure_name(fig_v, f"Controller Plots: {sub_cat}", runtag)
            top_rect = max(0.84, 1.0 - 0.75 / max(fig_h, 1.0))
            fig_v.tight_layout(rect=[0.0, 0.0, 1.0, top_rect])
            figs.append(fig_v)
            _finish(fig_v, fname)

        _plot_des_vec("x_des", "x_plnt", "Desired State", "ctrl_des_x.png", "x")
        _plot_des_vec("xdot_des", "xdot_plnt", "Desired State Derivative", "ctrl_des_xdot.png", r"\dot{x}")
        _plot_des_vec("y_des", "y_plnt", "Desired Output", "ctrl_des_y.png", "y")
        return figs


TrajectoryTrackerController = TrackerController
