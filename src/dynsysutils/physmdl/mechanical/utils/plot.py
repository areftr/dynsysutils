"""Model-level plot / animate from RunRecord (no live plant runtime state)."""

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.gridspec import GridSpec

from dynsysutils.datalib.runrec import RunRec
from dynsysutils.datalib.signal import MixedSignal
from dynsysutils.physmdl.iomap import ActuatorInputMapEntry, SensorOutputMapEntry, StateMapEntry
from dynsysutils.physmdl.mechanical.mechanism.body.body import RigidBody
from dynsysutils.physmdl.mechanical.mechanism.body.cubic import CubicBody
from dynsysutils.physmdl.mechanical.mechanism.joint.cartesian import CartesianJoint
from dynsysutils.physmdl.mechanical.mechanism.joint.gimbal import GimbalJoint
from dynsysutils.physmdl.mechanical.mechanism.joint.prismatic import PrismaticJoint
from dynsysutils.physmdl.mechanical.mechanism.joint.revolute import RevoluteJoint
from dynsysutils.physmdl.mechanical.mechanism.joint.spherical import SphericalJoint
from dynsysutils.physmdl.mechanical.mechanism.utility.spatialcontact.spatialcontact import (
    SpatialContact,
)
from dynsysutils.physmdl.utils.opt.anmopt import ModelAnmOpt
from dynsysutils.physmdl.utils.opt.visopt import ModelVisOpt

_ACTIVE_ANIM = None
_YLIM_MIN_SPAN = 2e-5
_YLIM_HALF = 1e-5


def floor_ylim_figs(figs: list) -> None:
    for fig in figs:
        for ax in fig.axes:
            if getattr(ax, "name", "") == "3d":
                continue
            y_parts: list[np.ndarray] = []
            for line in ax.get_lines():
                y = np.asarray(line.get_ydata(), dtype=np.float64).reshape(-1)
                y = y[np.isfinite(y)]
                if y.size > 0:
                    y_parts.append(y)
            if len(y_parts) == 0:
                continue
            ycat = np.concatenate(y_parts)
            lo = float(np.min(ycat))
            hi = float(np.max(ycat))
            mid = float(np.mean(ycat))
            if hi - lo < _YLIM_MIN_SPAN:
                ax.set_ylim(mid - _YLIM_HALF, mid + _YLIM_HALF)
                ax.set_autoscaley_on(False)

_XYZ = ("x", "y", "z")
_QUAT = ("w", "x", "y", "z")
_XYZ_TEX = (r"$x$", r"$y$", r"$z$")
_QUAT_TEX = (r"$w$", r"$x$", r"$y$", r"$z$")

_INPUT_CHANNEL_PATHS: dict[str, tuple[str, ...]] = {
    "eff": ("cmd.frc", "cmd.trq"),
    "q": ("cmd.pos", "cmd.theta", "cmd.lin.pos", "cmd.quat", "cmd.rot.quat"),
    "qd": ("cmd.vel", "cmd.omega", "cmd.lin.vel", "cmd.rot.omega"),
    "qdd": ("cmd.acc", "cmd.alpha", "cmd.lin.acc", "cmd.rot.alpha"),
}

_OUTPUT_PATHS_EXTRA: tuple[str, ...] = (
    "kin.pos",
    "kin.vel",
    "kin.acc",
    "kin.theta",
    "kin.omega",
    "kin.alpha",
    "kin.lin.pos",
    "kin.lin.vel",
    "kin.lin.acc",
    "kin.rot.quat",
    "kin.rot.omega",
    "kin.rot.alpha",
    "kin.quat",
)


def _as_2d(arr: np.ndarray) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float64)
    if a.ndim == 0:
        result = a.reshape(1, 1)
        return result
    if a.ndim == 1:
        result = a.reshape(-1, 1)
        return result
    if a.ndim > 2:
        result = a.reshape(a.shape[0], -1)
        return result
    return a


def _safe_legend(ax) -> None:
    handles, _labs = ax.get_legend_handles_labels()
    if len(handles) == 0:
        return
    ax.legend(fontsize=8)


def _legend_top_right(axes_rows) -> None:
    if len(axes_rows) == 0:
        return
    chosen = None
    for ax in reversed(list(axes_rows[0])):
        if ax.get_visible():
            chosen = ax
            break
    if chosen is None:
        return
    _safe_legend(chosen)


def _apply_figure_name(fig, base: str, runtag: str | None = None) -> None:
    tag = "" if runtag is None else str(runtag)
    if tag == "":
        shown = base
        window = base
    else:
        shown = f"{tag}\n{base}"
        window = f"{tag} | {base}"
    fig.suptitle(shown)
    if fig.canvas.manager is not None:
        fig.canvas.manager.set_window_title(window)


def _coord_title(sig, col: int) -> str:
    n_shape = 1
    if sig.shape is not None and len(sig.shape) > 0:
        n_shape = int(np.prod(sig.shape))
    if n_shape == 4 and col < 4:
        result = _QUAT_TEX[col]
        return result
    if n_shape == 3 and col < 3:
        result = _XYZ_TEX[col]
        return result
    result = ""
    return result


def _plot_series(ax, t: np.ndarray, y: np.ndarray, label: str, sig=None) -> None:
    yy = y
    if sig is not None:
        yy = sig.to_plot_data(y)
    n = min(int(t.size), int(yy.size))
    if n <= 0:
        return
    ax.plot(t[:n], yy[:n], label=label)


def _add_row_separator(fig, ax_top, ax_bot) -> None:
    fig.canvas.draw()
    y = 0.5 * (ax_top.get_position().y0 + ax_bot.get_position().y1)
    x0 = min(ax_top.get_position().x0, ax_bot.get_position().x0)
    x1 = max(ax_top.get_position().x1, ax_bot.get_position().x1)
    fig.add_artist(
        plt.Line2D(
            [x0, x1],
            [y, y],
            transform=fig.transFigure,
            color="0.35",
            lw=0.9,
            clip_on=False,
        )
    )


def _show_if_interactive(figs: list) -> None:
    if len(figs) == 0:
        return
    backend = plt.get_backend().lower()
    if backend == "agg":
        return
    if "inline" in backend:
        plt.show()
        return
    if "ipympl" in backend or "nbagg" in backend:
        if plt.isinteractive():
            return
        from IPython.display import display

        for fig in figs:
            display(fig.canvas)
        return
    plt.show(block=False)


def _plnt_sen(rec: RunRec, component: str):
    if component in rec.plnt:
        result = rec.plnt[component]
        return result
    key = f"{component}_sen"
    if key in rec.plnt:
        result = rec.plnt[key]
        return result
    return None


def _first_sig(sen, paths: tuple[str, ...] | list[str]):
    for path in paths:
        if sen.has_sig(path):
            sig = sen.get_sig(path)
            if sig.data is not None:
                result = (path, sig)
                return result
    return None


def _state_entries(mdl) -> list[StateMapEntry]:
    entries: list[StateMapEntry] = []
    for jnt in mdl.mechanism.ordered_joints():
        uname = jnt.uname
        if isinstance(jnt, (RevoluteJoint, GimbalJoint)):
            p_name, v_name, p_unit, v_unit = "theta", "omega", "rad", "rad/s"
        elif isinstance(jnt, (PrismaticJoint, CartesianJoint)):
            p_name, v_name, p_unit, v_unit = "pos", "vel", "m", "m/s"
        elif isinstance(jnt, SphericalJoint):
            p_name, v_name, p_unit, v_unit = "quat", "omega", "1", "rad/s"
        else:
            p_name, v_name, p_unit, v_unit = "q", "qd", "", ""
        q_p_idx = np.asarray(jnt.conf.q_p_state__coor, dtype=np.int64).reshape(-1)
        q_v_idx = np.asarray(jnt.conf.q_v_state__coor, dtype=np.int64).reshape(-1)
        for i_loc, idx in enumerate(q_p_idx):
            suffix = "" if q_p_idx.size == 1 else f"[{int(i_loc)}]"
            entries.append(
                StateMapEntry(
                    x_index=int(idx),
                    component=uname,
                    signal=p_name,
                    name=f"{uname}.{p_name}{suffix}",
                    unit=p_unit,
                )
            )
        for i_loc, idx in enumerate(q_v_idx):
            suffix = "" if q_v_idx.size == 1 else f"[{int(i_loc)}]"
            entries.append(
                StateMapEntry(
                    x_index=int(idx),
                    component=uname,
                    signal=v_name,
                    name=f"{uname}.{v_name}{suffix}",
                    unit=v_unit,
                )
            )
    return entries


def _state_sensor_col(sen, signal: str, loc: int):
    found = _first_sig(
        sen,
        (
            f"kin.{signal}",
            f"kin.lin.{signal}",
            f"kin.rot.{signal}",
            signal,
        ),
    )
    if found is None:
        return None
    path, sig = found
    y = _as_2d(sig.data)
    if loc < 0 or loc >= y.shape[1]:
        return None
    result = (path, sig, y[:, loc], y.shape[1])
    return result


def _channel_local_index(entries: list[ActuatorInputMapEntry], i: int) -> int:
    e = entries[i]
    k = 0
    for j in range(i):
        if entries[j].component == e.component and entries[j].channel == e.channel:
            k += 1
    result = k
    return result


def _mapped_input_col(sen, channel: str, loc: int):
    paths = _INPUT_CHANNEL_PATHS.get(channel, ())
    found = _first_sig(sen, paths)
    if found is None:
        return None
    path, sig = found
    y = _as_2d(sig.data)
    if loc < 0 or loc >= y.shape[1]:
        if y.shape[1] == 1 and loc == 0:
            result = (path, sig, y[:, 0], 1)
            return result
        return None
    result = (path, sig, y[:, loc], y.shape[1])
    return result


def _mapped_output_col(sen, signal: str):
    candidates = [signal, f"kin.{signal}", f"kin.lin.{signal}", f"kin.rot.{signal}"]
    candidates.extend(_OUTPUT_PATHS_EXTRA)
    seen: set[str] = set()
    uniq: list[str] = []
    for p in candidates:
        if p in seen:
            continue
        seen.add(p)
        uniq.append(p)
    found = _first_sig(sen, uniq)
    if found is None:
        return None
    path, sig = found
    y = _as_2d(sig.data)
    result = (path, sig, y)
    return result


def _concat_joint_row(sen, paths: tuple[str, ...]):
    cols: list[np.ndarray] = []
    meta: list[tuple] = []
    for path in paths:
        if not sen.has_sig(path):
            continue
        sig = sen.get_sig(path)
        if sig.data is None:
            continue
        y = _as_2d(sig.data)
        for j in range(int(y.shape[1])):
            cols.append(y[:, j])
            meta.append((sig, j, int(y.shape[1])))
    if len(cols) == 0:
        return None, []
    n = min(int(c.size) for c in cols)
    arr = np.column_stack([c[:n] for c in cols])
    result = (arr, meta)
    return result


def _quat_to_rotvec_angle(q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    qq = _as_2d(q)
    n = int(qq.shape[0])
    rotvec = np.zeros((n, 3), dtype=np.float64)
    ang = np.zeros((n,), dtype=np.float64)
    for i in range(n):
        qi = np.asarray(qq[i], dtype=np.float64).reshape(-1)
        if qi.size < 4:
            continue
        nrm = float(np.linalg.norm(qi))
        if nrm < 1e-16:
            continue
        qi = qi / nrm
        if qi[0] < 0.0:
            qi = -qi
        w = float(np.clip(qi[0], -1.0, 1.0))
        a = 2.0 * float(np.arccos(w))
        ang[i] = a
        s = float(np.sqrt(max(1.0 - w * w, 0.0)))
        if s < 1e-12:
            axis = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        else:
            axis = qi[1:4] / s
        rotvec[i, :] = axis * a
    result = (rotvec, ang)
    return result


def plot_model(
    mdl,
    recdata_dict: dict[str, RunRec],
    visopt: ModelVisOpt | None = None,
    runtag: str | None = None,
) -> list:
    plt.rcParams["figure.max_open_warning"] = 0
    if visopt is None:
        visopt = ModelVisOpt()
    figs: list = []
    if not visopt.plot_results:
        return figs
    if visopt.ss.input:
        _plot_mdl_ss_input(mdl, recdata_dict, figs, runtag)
    if visopt.ss.state:
        _plot_mdl_ss_state(mdl, recdata_dict, figs, runtag)
    if visopt.ss.state_derivatives:
        _plot_mdl_ss_xdot(mdl, recdata_dict, figs, runtag)
    if visopt.joint.kin or visopt.joint.eff:
        _plot_joint_kinematics(mdl, recdata_dict, figs, runtag)
    if visopt.joint.con:
        _plot_joint_constraint_wrench(mdl, recdata_dict, figs, runtag)
    if visopt.body.org or visopt.body.com or visopt.body.rot:
        _plot_body_figures(mdl, recdata_dict, visopt, figs, runtag)
    if visopt.cntc:
        _plot_contact_sensors_overlay(mdl, recdata_dict, figs, runtag)
    floor_ylim_figs(figs)
    _show_if_interactive(figs)
    return figs


def _plot_mapped_rows(
    recdata_dict: dict[str, RunRec],
    base: str,
    row_specs: list,
    figs: list,
    runtag: str | None = None,
) -> None:
    if len(row_specs) == 0:
        return
    has_data = False
    for rec in recdata_dict.values():
        for spec in row_specs:
            y = spec["get"](rec)
            if y is not None and np.any(np.isfinite(y)):
                has_data = True
                break
        if has_data:
            break
    if not has_data:
        return
    n_row = len(row_specs)
    fig_h = 1.9 * max(n_row, 1)
    fig, axes = plt.subplots(n_row, 1, sharex=True, figsize=(8, fig_h))
    if n_row == 1:
        axes = [axes]
    _apply_figure_name(fig, base, runtag)
    for tag, rec in recdata_dict.items():
        t = rec.timespan
        for ax, spec in zip(axes, row_specs):
            y = spec["get"](rec)
            if y is None or not np.any(np.isfinite(y)):
                continue
            _plot_series(ax, t, y, tag, sig=spec["sig"])
    for ax, spec in zip(axes, row_specs):
        ax.set_title(spec["title"])
        ax.set_ylabel(spec["ylabel"])
        ax.grid(True, alpha=0.3)
        lo, hi = ax.get_ylim()
        if hi - lo < 2e-5:
            mid = 0.5 * (lo + hi)
            ax.set_ylim(mid - 1e-5, mid + 1e-5)
    _legend_top_right([list(axes)])
    axes[-1].set_xlabel("t (s)")
    top_rect = max(0.84, 1.0 - 0.75 / max(fig_h, 1.0))
    fig.tight_layout(rect=[0.0, 0.0, 1.0, top_rect])
    figs.append(fig)


def _peek_rec(recdata_dict: dict[str, RunRec]):
    if len(recdata_dict) == 0:
        return None
    result = next(iter(recdata_dict.values()))
    return result


def _ss_ylabel(sym: str, index: int, sig) -> str:
    if sig is None:
        return rf"${sym}_{{{index}}}$"
    unit = sig.plot_unit_tex()
    if unit == "":
        return rf"${sym}_{{{index}}}$"
    result = rf"${sym}_{{{index}}}\ ({unit})$"
    return result


def _label_sensor(label: str) -> tuple[str, str, int | None]:
    comp, _, rest = label.partition(".")
    col = None
    path = rest
    if rest.endswith("]") and "[" in rest:
        path, _, idx_s = rest.rpartition("[")
        col = int(idx_s[:-1])
    result = (comp, path, col)
    return result


def _sensor_series(rec, label: str):
    comp, path, col = _label_sensor(label)
    sen = _plnt_sen(rec, comp)
    if sen is None or path == "" or not sen.has_sig(path):
        return None
    sig = sen.get_sig(path)
    if sig.data is None:
        return None
    y = np.asarray(sig.data, dtype=np.float64)
    if col is None:
        result = y.reshape(-1)
        return result
    y2 = y.reshape(y.shape[0], -1) if y.ndim > 1 else y.reshape(-1, 1)
    if col < 0 or col >= y2.shape[1]:
        return None
    result = y2[:, col]
    return result


def _sensor_sig(rec, label: str):
    comp, path, _col = _label_sensor(label)
    sen = _plnt_sen(rec, comp)
    if sen is None or path == "" or not sen.has_sig(path):
        return None
    result = sen.get_sig(path)
    return result


def _mixed_sys_sig(rec, sys_key: str, idx: int):
    if rec is None or sys_key not in rec.sys:
        return None
    bus = rec.sys[sys_key]
    if not bus.has_sig(sys_key):
        return None
    ms = bus.get_sig(sys_key)
    if isinstance(ms, MixedSignal) and 0 <= int(idx) < len(ms):
        return ms.element(int(idx))
    return None


def _plot_sensor_map(recdata_dict, rows, sym: str, base: str, figs, runtag, sys_key: str | None = None) -> None:
    if len(rows) == 0:
        return
    peek = _peek_rec(recdata_dict)
    row_specs: list = []
    for idx, label in rows:
        sig_i = None if (peek is None or sys_key is None) else _mixed_sys_sig(peek, sys_key, int(idx))
        if sig_i is None and peek is not None:
            sig_i = _sensor_sig(peek, label)

        def _get(rec, lab=label):
            return _sensor_series(rec, lab)

        row_specs.append(
            {
                "get": _get,
                "title": label,
                "ylabel": _ss_ylabel(sym, int(idx) + 1, sig_i),
                "sig": sig_i,
            }
        )
    _plot_mapped_rows(recdata_dict, base, row_specs, figs, runtag)


def _plot_mdl_ss_input(mdl, recdata_dict, figs, runtag) -> None:
    _plot_sensor_map(
        recdata_dict,
        mdl.map_u_to_sensor,
        "u",
        "Model State-Space Figures: Input",
        figs,
        runtag,
        sys_key="u_plnt",
    )


def _plot_mdl_ss_state(mdl, recdata_dict, figs, runtag) -> None:
    _plot_sensor_map(
        recdata_dict,
        mdl.map_x_to_sensor,
        "x",
        "Model State-Space Figures: State",
        figs,
        runtag,
        sys_key="x_plnt",
    )


def _plot_mdl_ss_xdot(mdl, recdata_dict, figs, runtag) -> None:
    if len(mdl.map_xdot_to_sensor) == 0:
        return
    peek = _peek_rec(recdata_dict)
    row_specs: list = []
    for idx, label in mdl.map_xdot_to_sensor:
        sig_i = None if peek is None else _mixed_sys_sig(peek, "xdot_plnt", int(idx))
        if sig_i is None and peek is not None:
            sig_i = _sensor_sig(peek, label)

        def _get(rec, lab=label, x_i=int(idx)):
            val = _sensor_series(rec, lab)
            if val is not None and np.any(np.isfinite(val)):
                return val
            if "xdot_plnt" in rec.sys:
                xd = np.asarray(rec.sys["xdot_plnt"].get_sig("xdot_plnt").data, dtype=np.float64)
                if xd.ndim == 1:
                    xd = xd.reshape(-1, 1)
                if x_i < xd.shape[1] and np.any(np.isfinite(xd[:, x_i])):
                    return xd[:, x_i]
            return val

        row_specs.append(
            {
                "get": _get,
                "title": label,
                "ylabel": _ss_ylabel(r"\dot{x}", int(idx) + 1, sig_i),
                "sig": sig_i,
            }
        )
    _plot_mapped_rows(
        recdata_dict,
        "Model State-Space Figures: State Derivative",
        row_specs,
        figs,
        runtag,
    )


def plot_ss_output_from_map(
    recdata_dict: dict[str, RunRec],
    output_map: list[SensorOutputMapEntry],
    runtag: str | None = None,
) -> list:
    figs: list = []
    if len(output_map) == 0:
        result = figs
        return result
    peek = _peek_rec(recdata_dict)
    ordered = sorted(output_map, key=lambda e: int(e.y_index))
    row_specs: list = []
    for entry in ordered:
        title = f"{entry.component}.{entry.signal}"
        sig_i = None if peek is None else _mixed_sys_sig(peek, "y_plnt", int(entry.y_index))
        if sig_i is not None and sig_i.name:
            title = sig_i.name
        elif peek is not None:
            sen = _plnt_sen(peek, entry.component)
            if sen is not None:
                mapped = _mapped_output_col(sen, entry.signal)
                if mapped is not None:
                    path, sig_i, y = mapped
                    title = f"{entry.component}.{path}"
        if entry.axis is not None and f"[{int(entry.axis)}]" not in title:
            title = f"{title}[{int(entry.axis)}]"

        def _get(rec, e=entry):
            sen = _plnt_sen(rec, e.component)
            if sen is None:
                return None
            mapped = _mapped_output_col(sen, e.signal)
            if mapped is None:
                return None
            _path, _sig, y = mapped
            col = 0 if e.axis is None else int(e.axis)
            return y[:, col]

        row_specs.append(
            {
                "get": _get,
                "title": title,
                "ylabel": _ss_ylabel("y", int(entry.y_index) + 1, sig_i),
                "sig": sig_i,
            }
        )
    _plot_mapped_rows(
        recdata_dict,
        "Model State-Space Figures: Output",
        row_specs,
        figs,
        runtag,
    )
    result = figs
    return result


def _plot_joint_kinematics(mdl, recdata_dict, figs, runtag) -> None:
    if mdl.mechanism is None:
        return
    parts = (
        (
            "translational",
            (
                ("Position", ("kin.pos", "kin.lin.pos")),
                ("Velocity", ("kin.vel", "kin.lin.vel")),
                ("Acceleration", ("kin.acc", "kin.lin.acc")),
                ("Effort", ("eff.frc",)),
                ("Command effort", ("cmd.frc",)),
                ("Command position", ("cmd.pos", "cmd.lin.pos")),
                ("Command velocity", ("cmd.vel", "cmd.lin.vel")),
                ("Command acceleration", ("cmd.acc", "cmd.lin.acc")),
            ),
        ),
        (
            "rotational",
            (
                ("Position", ("kin.theta", "kin.quat", "kin.rot.quat")),
                ("Velocity", ("kin.omega", "kin.rot.omega")),
                ("Acceleration", ("kin.alpha", "kin.rot.alpha")),
                ("Effort", ("eff.trq",)),
                ("Command effort", ("cmd.trq",)),
                ("Command position", ("cmd.theta", "cmd.quat", "cmd.rot.quat")),
                ("Command velocity", ("cmd.omega", "cmd.rot.omega")),
                ("Command acceleration", ("cmd.alpha", "cmd.rot.alpha")),
            ),
        ),
    )
    for jnt in mdl.mechanism.joint_dict.values():
        name = jnt.uname
        sample = None
        sen_key = name
        for rec in recdata_dict.values():
            if name in rec.plnt:
                sample = rec.plnt[name]
                sen_key = name
                break
            slist = jnt.gen_recdata_list()
            if len(slist) > 0 and slist[0].name in rec.plnt:
                sample = rec.plnt[slist[0].name]
                sen_key = slist[0].name
                break
        if sample is None:
            continue
        axis_name = ""
        if isinstance(jnt, RevoluteJoint):
            axis_name = _XYZ_TEX[int(jnt.param.free_axis_index) - 3]
        elif isinstance(jnt, PrismaticJoint):
            axis_name = _XYZ_TEX[int(jnt.param.free_axis_index)]
        for part_name, row_defs in parts:
            live_rows: list[tuple[str, tuple[str, ...], np.ndarray, list]] = []
            for row_name, paths in row_defs:
                has_finite = False
                sample_arr = None
                sample_meta: list = []
                for rec in recdata_dict.values():
                    if sen_key not in rec.plnt:
                        continue
                    arr_r, meta_r = _concat_joint_row(rec.plnt[sen_key], paths)
                    if arr_r is not None and np.any(np.isfinite(arr_r)):
                        has_finite = True
                        if sample_arr is None:
                            sample_arr = arr_r
                            sample_meta = meta_r
                if not has_finite or sample_arr is None:
                    continue
                live_rows.append((row_name, paths, sample_arr, sample_meta))
            if len(live_rows) == 0:
                continue
            n_rows = len(live_rows)
            ncols_row = [int(item[2].shape[1]) for item in live_rows]
            max_c = max(ncols_row)
            fig = plt.figure(figsize=(3.2 * max_c, 2.15 * n_rows))
            _apply_figure_name(
                fig,
                f"Model Joint Figures: {name} {part_name} kinematics (1/2)",
                runtag,
            )
            gs = GridSpec(n_rows, max_c, figure=fig, hspace=0.35, wspace=0.35)
            axes_rows: list[list] = []
            share = None
            for i_row in range(n_rows):
                nc = ncols_row[i_row]
                row_axes = []
                for j in range(nc):
                    if share is None:
                        ax = fig.add_subplot(gs[i_row, j])
                        share = ax
                    else:
                        ax = fig.add_subplot(gs[i_row, j], sharex=share)
                    row_axes.append(ax)
                axes_rows.append(row_axes)
            for tag, rec in recdata_dict.items():
                if sen_key not in rec.plnt:
                    continue
                sen = rec.plnt[sen_key]
                t = np.asarray(rec.timespan, dtype=np.float64).reshape(-1)
                for i_row, (_row_name, paths, _arr0, _meta0) in enumerate(live_rows):
                    arr, meta = _concat_joint_row(sen, paths)
                    if arr is None:
                        continue
                    for j in range(int(arr.shape[1])):
                        _plot_series(axes_rows[i_row][j], t, arr[:, j], tag, sig=meta[j][0])
            for i_row, (row_name, _paths, arr0, meta0) in enumerate(live_rows):
                is_cmd = row_name.startswith("Command")
                is_eff = row_name.startswith("Effort")
                for j in range(int(arr0.shape[1])):
                    ax = axes_rows[i_row][j]
                    ax.grid(True, alpha=0.3)
                    sig, loc, _n_col = meta0[j]
                    if j == 0:
                        ax.set_ylabel(sig.plot_ylabel(cmd=is_cmd, index="eff" if is_eff else ""))
                    if i_row == 0:
                        coord = _coord_title(sig, loc)
                        if coord == "":
                            coord = axis_name
                        ax.set_title(coord)
            if n_rows > 0:
                for ax in axes_rows[-1]:
                    ax.set_xlabel("t (s)")
            _legend_top_right(axes_rows)
            figs.append(fig)


def _plot_joint_constraint_wrench(mdl, recdata_dict, figs, runtag) -> None:
    if mdl.mechanism is None:
        return
    for jnt in mdl.mechanism.joint_dict.values():
        name = jnt.uname
        if not any(name in rec.plnt and rec.plnt[name].has_sig("con.frc") for rec in recdata_dict.values()):
            if not any(name in rec.plnt and rec.plnt[name].has_sig("con.trq") for rec in recdata_dict.values()):
                continue
        fig, axes = plt.subplots(2, 3, sharex=True, figsize=(10, 5.6), squeeze=False)
        _apply_figure_name(fig, f"Model Joint Figures: {name} constraint wrench (2/2)", runtag)
        for tag, rec in recdata_dict.items():
            if name not in rec.plnt:
                continue
            sen = rec.plnt[name]
            t = rec.timespan
            if sen.has_sig("con.frc") and sen.get_sig("con.frc").data is not None:
                frc_sig = sen.get_sig("con.frc")
                frc = _as_2d(frc_sig.data)
                for i in range(min(3, frc.shape[1])):
                    _plot_series(axes[0, i], t, frc[:, i], tag, sig=frc_sig)
            if sen.has_sig("con.trq") and sen.get_sig("con.trq").data is not None:
                trq_sig = sen.get_sig("con.trq")
                trq = _as_2d(trq_sig.data)
                for i in range(min(3, trq.shape[1])):
                    _plot_series(axes[1, i], t, trq[:, i], tag, sig=trq_sig)
        frc_sig = None
        trq_sig = None
        for rec in recdata_dict.values():
            if name not in rec.plnt:
                continue
            sen = rec.plnt[name]
            if sen.has_sig("con.frc"):
                frc_sig = sen.get_sig("con.frc")
            if sen.has_sig("con.trq"):
                trq_sig = sen.get_sig("con.trq")
            break
        for i in range(3):
            axes[0, i].set_title(_XYZ_TEX[i])
            axes[1, i].set_title(_XYZ_TEX[i])
            axes[0, i].grid(True, alpha=0.3)
            axes[1, i].grid(True, alpha=0.3)
            axes[1, i].set_xlabel("t (s)")
        _legend_top_right([list(axes[0, :]), list(axes[1, :])])
        if frc_sig is not None:
            axes[0, 0].set_ylabel(frc_sig.plot_ylabel())
        if trq_sig is not None:
            axes[1, 0].set_ylabel(trq_sig.plot_ylabel().replace(r"\tau", "T"))
        fig.subplots_adjust(left=0.10, right=0.98, top=0.90, bottom=0.10, hspace=0.35, wspace=0.30)
        _add_row_separator(fig, axes[0, 0], axes[1, 0])
        figs.append(fig)


def _plot_trans_3x3(
    recdata_dict,
    sen_key: str,
    paths: tuple[str, str, str],
    base: str,
    figs: list,
    runtag: str | None = None,
) -> None:
    if not any(sen_key in rec.plnt for rec in recdata_dict.values()):
        return
    have = False
    for rec in recdata_dict.values():
        if sen_key not in rec.plnt:
            continue
        sen = rec.plnt[sen_key]
        if any(
            sen.has_sig(p) and sen.get_sig(p).data is not None and np.any(np.isfinite(sen.get_sig(p).data))
            for p in paths
        ):
            have = True
            break
    if not have:
        return
    fig, axes = plt.subplots(3, 3, sharex=True, figsize=(10, 7.5), squeeze=False)
    _apply_figure_name(fig, base, runtag)
    sample_sigs = [None, None, None]
    for rec in recdata_dict.values():
        if sen_key not in rec.plnt:
            continue
        sen = rec.plnt[sen_key]
        for i, p in enumerate(paths):
            if sen.has_sig(p):
                sample_sigs[i] = sen.get_sig(p)
        break
    for tag, rec in recdata_dict.items():
        if sen_key not in rec.plnt:
            continue
        sen = rec.plnt[sen_key]
        t = np.asarray(rec.timespan, dtype=np.float64).reshape(-1)
        for i, p in enumerate(paths):
            if not sen.has_sig(p) or sen.get_sig(p).data is None:
                continue
            y = _as_2d(sen.get_sig(p).data)
            for j in range(min(3, y.shape[1])):
                _plot_series(axes[i, j], t, y[:, j], tag, sig=sen.get_sig(p))
    for i in range(3):
        for j in range(3):
            ax = axes[i, j]
            ax.grid(True, alpha=0.3)
        if sample_sigs[i] is not None:
            axes[i, 0].set_ylabel(sample_sigs[i].plot_ylabel())
    _legend_top_right([list(axes[0, :]), list(axes[1, :]), list(axes[2, :])])
    for j in range(3):
        axes[0, j].set_title(_XYZ_TEX[j])
        axes[2, j].set_xlabel("t (s)")
    figs.append(fig)


def _plot_body_rot(recdata_dict, sen_key: str, base: str, figs: list, runtag: str | None = None) -> None:
    if not any(sen_key in rec.plnt for rec in recdata_dict.values()):
        return
    quat_path = "org.rot.quat"
    om_path = "org.rot.omega"
    al_path = "org.rot.alpha"
    if not any(
        sen_key in rec.plnt and rec.plnt[sen_key].has_sig(quat_path) for rec in recdata_dict.values()
    ):
        return
    fig = plt.figure(figsize=(12, 8))
    _apply_figure_name(fig, base, runtag)
    gs = GridSpec(3, 12, figure=fig, hspace=0.42, wspace=0.45)
    ax_q = [
        fig.add_subplot(gs[0, 0:3]),
        fig.add_subplot(gs[0, 3:6]),
        fig.add_subplot(gs[0, 6:9]),
        fig.add_subplot(gs[0, 9:12]),
    ]
    ax_w = [
        fig.add_subplot(gs[1, 0:4], sharex=ax_q[0]),
        fig.add_subplot(gs[1, 4:8], sharex=ax_q[0]),
        fig.add_subplot(gs[1, 8:12], sharex=ax_q[0]),
    ]
    ax_a = [
        fig.add_subplot(gs[2, 0:4], sharex=ax_q[0]),
        fig.add_subplot(gs[2, 4:8], sharex=ax_q[0]),
        fig.add_subplot(gs[2, 8:12], sharex=ax_q[0]),
    ]
    q_sig = None
    om_sig = None
    al_sig = None
    for tag, rec in recdata_dict.items():
        if sen_key not in rec.plnt:
            continue
        sen = rec.plnt[sen_key]
        t = rec.timespan
        if sen.has_sig(quat_path) and sen.get_sig(quat_path).data is not None:
            q_sig = sen.get_sig(quat_path)
            q = _as_2d(q_sig.data)
            for j in range(min(4, q.shape[1])):
                _plot_series(ax_q[j], t, q[:, j], tag, sig=q_sig)
        if sen.has_sig(om_path) and sen.get_sig(om_path).data is not None:
            om_sig = sen.get_sig(om_path)
            om = _as_2d(om_sig.data)
            for j in range(min(3, om.shape[1])):
                _plot_series(ax_w[j], t, om[:, j], tag, sig=om_sig)
        if sen.has_sig(al_path) and sen.get_sig(al_path).data is not None:
            al_sig = sen.get_sig(al_path)
            al = _as_2d(al_sig.data)
            for j in range(min(3, al.shape[1])):
                _plot_series(ax_a[j], t, al[:, j], tag, sig=al_sig)
    for j, ax in enumerate(ax_q):
        ax.set_title(_QUAT_TEX[j])
        ax.grid(True, alpha=0.3)
    if q_sig is not None:
        ax_q[0].set_ylabel(q_sig.plot_ylabel())
    for j in range(3):
        ax_w[j].set_title(_XYZ_TEX[j])
        ax_w[j].grid(True, alpha=0.3)
        ax_a[j].grid(True, alpha=0.3)
        ax_a[j].set_xlabel("t (s)")
    if om_sig is not None:
        ax_w[0].set_ylabel(om_sig.plot_ylabel())
    if al_sig is not None:
        ax_a[0].set_ylabel(al_sig.plot_ylabel())
    _legend_top_right([ax_q, ax_w, ax_a])
    fig.subplots_adjust(left=0.08, right=0.98, top=0.90, bottom=0.08, hspace=0.42, wspace=0.45)
    _add_row_separator(fig, ax_q[0], ax_w[0])
    figs.append(fig)


def _plot_body_figures(mdl, recdata_dict, visopt, figs, runtag) -> None:
    if mdl.mechanism is None:
        return
    for body in mdl.mechanism.body_dict.values():
        key = f"{body.uname}_sen"
        bname = body.uname
        if visopt.body.org:
            _plot_trans_3x3(
                recdata_dict,
                key,
                ("org.lin.pos", "org.lin.vel", "org.lin.acc"),
                f"Model Body Figures: {bname} origin translational",
                figs,
                runtag,
            )
        if visopt.body.com:
            _plot_trans_3x3(
                recdata_dict,
                key,
                ("com.pos", "com.vel", "com.acc"),
                f"Model Body Figures: {bname} com translational",
                figs,
                runtag,
            )
        if visopt.body.rot:
            _plot_body_rot(
                recdata_dict,
                key,
                f"Model Body Figures: {bname} rotational",
                figs,
                runtag,
            )


def _plot_contact_sensors_overlay(
    mdl,
    recdata_dict: dict[str, RunRec],
    figs: list,
    runtag: str | None = None,
) -> None:
    cntc_list = list(mdl.mechanism.cntc_list)
    if len(cntc_list) == 0:
        return
    for cntc in cntc_list:
        key = cntc.uname or "cntc"
        if not any(key in rec.plnt for rec in recdata_dict.values()):
            continue
        contact_model = None
        if isinstance(cntc, SpatialContact):
            contact_model = cntc.forcemdl
        fig_arr: list | None = None
        axis_list: dict | None = None
        for tag, rec in recdata_dict.items():
            if key not in rec.plnt:
                continue
            sen = rec.plnt[key]
            if not hasattr(sen, "plot"):
                continue
            fig_arr, axis_list = sen.plot(
                fig_arr=fig_arr,
                axis_list=axis_list,
                label=tag,
                timespan=np.asarray(rec.timespan, dtype=np.float64).reshape(-1),
                linetype=None,
                contact_model=contact_model,
            )
        if fig_arr is not None:
            tag = "" if runtag is None else str(runtag)
            if tag != "":
                for fig in fig_arr:
                    base = fig.get_suptitle()
                    fig.suptitle(f"{tag}\n{base}")
                    if fig.canvas.manager is not None:
                        fig.canvas.manager.set_window_title(f"{tag} | {base}")
            figs.extend(fig_arr)


def _field_vis_bodies(mech) -> tuple[list, list]:
    field = getattr(mech, "field", None)
    if field is None:
        return [], []
    seen = {id(b) for b in mech.body_dict.values()}
    g_extra = [g for g in field.ground if id(g) not in seen]
    o_extra = [o for o in field.obstacle_geometricals if id(o) not in seen]
    return g_extra, o_extra


def _ground_bounds(
    ground_bodies: list,
    xlim: list[float],
    ylim: list[float],
    zlim: list[float],
) -> tuple[list[float], list[float], list[float]]:
    if len(ground_bodies) == 0:
        return xlim, ylim, zlim
    g_pts: list[np.ndarray] = []
    for gbody in ground_bodies:
        gpos = np.asarray(gbody.runtime.frame.runtime.r_o, dtype=np.float64).reshape(3)
        gR = np.asarray(gbody.runtime.frame.runtime.R, dtype=np.float64).reshape(3, 3)
        if isinstance(gbody, CubicBody) and gbody.dim is not None:
            hx, hy, hz = 0.5 * np.asarray(gbody.dim, dtype=np.float64).reshape(3)
            local = np.array(
                [
                    [-hx, -hy, -hz],
                    [hx, -hy, -hz],
                    [hx, hy, -hz],
                    [-hx, hy, -hz],
                    [-hx, -hy, hz],
                    [hx, -hy, hz],
                    [hx, hy, hz],
                    [-hx, hy, hz],
                ],
                dtype=np.float64,
            )
            g_pts.append((gR @ local.T).T + gpos)
        else:
            g_pts.append(gpos.reshape(1, 3))
    gcloud = np.vstack(g_pts)
    gmin = np.min(gcloud, axis=0)
    gmax = np.max(gcloud, axis=0)
    return (
        [min(xlim[0], float(gmin[0])), max(xlim[1], float(gmax[0]))],
        [min(ylim[0], float(gmin[1])), max(ylim[1], float(gmax[1]))],
        [min(zlim[0], float(gmin[2])), max(zlim[1], float(gmax[2]))],
    )


def animate_model(
    mdl,
    recdata_dict: dict[str, RunRec],
    anmopt: ModelAnmOpt | None = None,
):
    if anmopt is None:
        anmopt = ModelAnmOpt()
    if len(recdata_dict) == 0:
        raise ValueError("animate_model requires at least one RunRecord")
    series: list[tuple[str, RunRec, np.ndarray]] = []
    for tag, rec in recdata_dict.items():
        if "x_plnt" not in rec.sys:
            continue
        x_all = np.asarray(rec.sys["x_plnt"].get_sig("x_plnt").data, dtype=np.float64)
        series.append((tag, rec, x_all))
    if len(series) == 0:
        raise ValueError("animate_model requires sys.x_plnt in RunRecord")
    n_frames = max(int(x.shape[0]) for _tag, _rec, x in series)
    if mdl.mechanism is None:
        raise RuntimeError("animate_model: mechanism is None")
    bodies: list[RigidBody] = [
        b for b in mdl.mechanism.body_dict.values() if b.uname != "ground"
    ]
    ground_bodies: list = [
        b for b in mdl.mechanism.body_dict.values() if b.uname == "ground"
    ]
    g_extra, o_extra = _field_vis_bodies(mdl.mechanism)
    ground_bodies.extend(g_extra)
    colors = plt.rcParams["axes.prop_cycle"].by_key().get("color", ["C0", "C1", "C2", "C3"])

    fig = plt.figure(figsize=(7, 5))
    tags_title = ", ".join(tag for tag, _rec, _x in series)
    _apply_figure_name(fig, f"{mdl.name} animation", tags_title)
    ax = fig.add_subplot(111, projection="3d")
    pts: list[np.ndarray] = []
    for _tag, rec, x_all in series:
        x0 = np.asarray(x_all[0], dtype=np.float64).reshape(-1)
        mdl._update_primitive(x0, np.zeros(int(mdl.nu), dtype=np.float64))
        mdl._update_external()
        for body in bodies:
            pts.append(np.asarray(body.runtime.frame.runtime.r_o, dtype=np.float64).reshape(3))
    if len(pts) == 0:
        origin = np.zeros(3, dtype=np.float64)
        span = 1.0
    else:
        cloud = np.vstack(pts)
        origin = 0.5 * (np.min(cloud, axis=0) + np.max(cloud, axis=0))
        span = float(np.max(np.max(cloud, axis=0) - np.min(cloud, axis=0)))
        if span < 0.4:
            span = 0.4
    half = 0.6 * span + 0.4

    xlim = [float(origin[0]) - half, float(origin[0]) + half]
    ylim = [float(origin[1]) - half, float(origin[1]) + half]
    zlim = [float(origin[2]) - half, float(origin[2]) + half]

    xlim, ylim, zlim = _ground_bounds([*ground_bodies, *o_extra], xlim, ylim, zlim)

    def _draw(i: int) -> None:
        ax.cla()
        ax.set_xlabel("X")
        ax.set_ylabel("Y")
        ax.set_zlabel("Z")
        t_show = 0.0
        for k, (tag, rec, x_all) in enumerate(series):
            idx = min(i, int(x_all.shape[0]) - 1)
            x_i = np.asarray(x_all[idx], dtype=np.float64).reshape(-1)
            mdl._update_primitive(x_i, np.zeros(int(mdl.nu), dtype=np.float64))
            mdl._update_external()
            color = colors[k % len(colors)]
            labeled = False
            for body in bodies:
                pos = np.asarray(body.runtime.frame.runtime.r_o, dtype=np.float64).reshape(3)
                R = np.asarray(body.runtime.frame.runtime.R, dtype=np.float64).reshape(3, 3)
                body.plot_geometry(ax, pos=pos, R=R, color=color)
                if not labeled:
                    ax.plot([pos[0]], [pos[1]], [pos[2]], color=color, label=tag)
                    labeled = True
            t_show = float(rec.timespan[idx])
        for gbody in ground_bodies:
            pos = np.asarray(gbody.runtime.frame.runtime.r_o, dtype=np.float64).reshape(3)
            R = np.asarray(gbody.runtime.frame.runtime.R, dtype=np.float64).reshape(3, 3)
            gbody.plot_geometry(ax, pos=pos, R=R, color="gray")
        for obody in o_extra:
            pos = np.asarray(obody.runtime.frame.runtime.r_o, dtype=np.float64).reshape(3)
            R = np.asarray(obody.runtime.frame.runtime.R, dtype=np.float64).reshape(3, 3)
            obody.plot_geometry(ax, pos=pos, R=R, color="tab:red")
        ax.set_xlim(xlim[0], xlim[1])
        ax.set_ylim(ylim[0], ylim[1])
        ax.set_zlim(zlim[0], zlim[1])
        ax.set_title(f"t = {t_show:.2f} s")
        handles, _labs = ax.get_legend_handles_labels()
        if len(handles) > 0:
            ax.legend(fontsize=8)

    _draw(0)
    interval = max(10.0, 30.0 / max(float(anmopt.speed), 1e-6))
    anim = FuncAnimation(fig, _draw, frames=n_frames, interval=interval, blit=False)
    global _ACTIVE_ANIM
    _ACTIVE_ANIM = anim
    fig._mdl_anim = anim
    if plt.get_backend().lower() != "agg":
        plt.show(block=False)
    return fig
