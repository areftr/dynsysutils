import numpy as np
from matplotlib import pyplot as plt
from matplotlib.animation import FuncAnimation

from dynsysutils.controller.by_objective.tracker.tracker import TrackerController
from dynsysutils.physmdl.mechanical.utils.plot import (
    _field_vis_bodies,
    _ground_bounds,
    _show_if_interactive,
)
from dynsysutils.scenario.core import Scenario
from dynsysutils.scenario.visualization.anmopt import AnmOpt

_ACTIVE_ANIM = None


def _resolve_track_ref(scenario: Scenario):
    scn_ref = getattr(scenario, "track_ref", None)
    if scn_ref is not None:
        return scn_ref
    for case_item in scenario.cases.values():
        case_ref = getattr(case_item, "track_ref", None)
        if case_ref is not None:
            return case_ref
        if isinstance(case_item.controller, TrackerController):
            ctrl = case_item.controller
            if ctrl.track_ref_output is not None:
                return ctrl.track_ref_output
            if ctrl.track_ref_state is not None:
                return ctrl.track_ref_state
            if ctrl.track_ref is not None:
                return ctrl.track_ref
    return None


def animate(scenario: Scenario, anmopt: AnmOpt | None = None) -> None:
    if anmopt is None:
        anmopt = AnmOpt()
    colors = ["tab:blue", "tab:orange", "tab:green", "tab:red"]
    pts: list[np.ndarray] = []
    mdl_name = ""
    tags_title_parts: list[str] = []
    tspan_ref = None
    ref = _resolve_track_ref(scenario)
    for case_name in scenario.cases:
        case = scenario.cases[case_name]
        rec = case.runrec
        mdl = case.plant.mdlbase
        mdl_name = mdl.name
        tags_title_parts.append(case_name)
        x_all = np.asarray(rec.sys["x_plnt"].get_sig("x_plnt").data, dtype=np.float64)
        tspan_ref = np.asarray(rec.timespan, dtype=np.float64).reshape(-1)
        n_rows = int(x_all.shape[0])
        if n_rows > 0:
            n_samp = min(10, n_rows)
            sample_idx = np.unique(np.linspace(0, n_rows - 1, n_samp, dtype=np.int64))
            u0 = np.zeros(int(mdl.nu), dtype=np.float64)
            for idx in sample_idx:
                x_s = np.asarray(x_all[int(idx)], dtype=np.float64).reshape(-1)
                mdl._update_primitive(x_s, u0)
                mdl._update_external()
                for body in mdl.mechanism.body_dict.values():
                    if body.uname == "ground":
                        continue
                    pts.append(np.asarray(body.runtime.frame.runtime.r_o, dtype=np.float64).reshape(3))
    if ref is not None and tspan_ref is not None and tspan_ref.size > 0:
        z_est = float(pts[0][2]) if len(pts) > 0 else 0.0
        t_samp = np.linspace(float(tspan_ref[0]), float(tspan_ref[-1]), 20, dtype=np.float64)
        for t_s in t_samp:
            p_s = ref.pos(np.float64(t_s))
            z_val = float(p_s[2]) if p_s.size >= 3 else z_est
            pts.append(np.array([float(p_s[0]), float(p_s[1]), z_val], dtype=np.float64))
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
    for case in scenario.cases.values():
        mdl = case.plant.mdlbase
        if mdl.mechanism is not None:
            g_bodies = [b for b in mdl.mechanism.body_dict.values() if b.uname == "ground"]
            g_extra, o_extra = _field_vis_bodies(mdl.mechanism)
            xlim, ylim, zlim = _ground_bounds([*g_bodies, *g_extra, *o_extra], xlim, ylim, zlim)
            break

    fig = plt.figure(figsize=(7, 5))
    tag = "" if scenario.tag is None else str(scenario.tag)
    base = f"{mdl_name} animation"
    if tag == "":
        shown = base
        window = base
    else:
        shown = f"{tag}\n{base}"
        window = f"{tag} | {base}"
    fig.suptitle(shown)
    if fig.canvas.manager is not None:
        fig.canvas.manager.set_window_title(window)
    ax = fig.add_subplot(111, projection="3d")
    fig.subplots_adjust(top=0.82)

    interval_ms = 33.0
    speed = max(float(anmopt.speed), 1e-6)
    if tspan_ref is None or tspan_ref.size == 0:
        t0 = 0.0
        tf = 0.0
        n_frames = 1
    else:
        t0 = float(tspan_ref[0])
        tf = float(tspan_ref[-1])
        dt_wall = interval_ms / 1000.0
        n_frames = int(np.floor((tf - t0) / (dt_wall * speed))) + 1
        if n_frames < 1:
            n_frames = 1

    def _draw(i_frame: int) -> None:
        ax.cla()
        ax.set_xlabel("X")
        ax.set_ylabel("Y")
        ax.set_zlabel("Z")
        t_sim = t0 + float(i_frame) * (interval_ms / 1000.0) * speed
        if t_sim > tf:
            t_sim = tf
        t_show = 0.0
        k = 0
        for case_name in scenario.cases:
            case = scenario.cases[case_name]
            rec = case.runrec
            mdl = case.plant.mdlbase
            tspan = np.asarray(rec.timespan, dtype=np.float64).reshape(-1)
            i_step = int(np.searchsorted(tspan, t_sim, side="right") - 1)
            if i_step < 0:
                i_step = 0
            if i_step > tspan.size - 1:
                i_step = tspan.size - 1
            color = colors[k % len(colors)]
            t_show = float(
                mdl.picture(
                    rec,
                    i_step,
                    ax,
                    color=color,
                    label=case_name,
                )
            )
            k = k + 1
        if ref is not None:
            n_ref = 240
            t_ref = np.linspace(t0, tf, n_ref)
            p_0 = ref.pos(np.float64(t_ref[0]))
            n_dim = 3 if p_0.size >= 3 else 2
            p_ref = np.zeros((n_ref, n_dim), dtype=np.float64)
            for i_ref in range(n_ref):
                p_ref[i_ref, :] = ref.pos(np.float64(t_ref[i_ref]))[:n_dim]
            z_ref = p_ref[:, 2] if n_dim == 3 else np.full(n_ref, float(origin[2]), dtype=np.float64)
            ax.plot(p_ref[:, 0], p_ref[:, 1], z_ref, "k--", linewidth=1.0, label="ref")
        ax.set_xlim(xlim[0], xlim[1])
        ax.set_ylim(ylim[0], ylim[1])
        ax.set_zlim(zlim[0], zlim[1])
        ax.set_title(f"t = {t_show:.2f} s", pad=6)
        handles, _labs = ax.get_legend_handles_labels()
        if len(handles) > 0:
            ax.legend(fontsize=8)

    _draw(0)
    anim = FuncAnimation(
        fig,
        _draw,
        frames=n_frames,
        interval=interval_ms,
        blit=False,
        repeat=True,
        repeat_delay=500,
    )
    global _ACTIVE_ANIM
    _ACTIVE_ANIM = anim
    fig._mdl_anim = anim
    if "inline" in plt.get_backend().lower():
        from IPython.display import HTML, display

        display(HTML(anim.to_jshtml()))
        plt.close(fig)
    else:
        _show_if_interactive([fig])
