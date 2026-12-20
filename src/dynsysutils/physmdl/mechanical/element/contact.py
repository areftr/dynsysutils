from abc import ABC

import numpy as np
from beartype import beartype
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from dynsysutils.enums import GeometryTypes
from dynsysutils.physmdl.element import (
    PhysicalElementConf,
    PhysicalElementParam,
    PhysicalElementRuntime,
    SensibleComp,
)
from dynsysutils.physmdl.mechanical.element.element import MechanicalElement
from dynsysutils.physmdl.mechanical.element.frame import Frame
from dynsysutils.physmdl.mechanical.element.geometry import (
    CubicGeometry,
    Geometry,
    GridSurfaceGeometry,
    SphericalGeometry,
)
from dynsysutils.physmdl.mechanical.sensor import MechanicalSensor, MechanicalSignal
from dynsysutils.physmdl.sensor import Sensor
from sciutils.geometry.plane import Plane
from sciutils.linalg import cross


class ContactSensor(MechanicalSensor):
    def __init__(self, N_max: int | None = None, name: str = "cntc") -> None:
        super().__init__(N_max=N_max, name=name)
        self.add_sig(MechanicalSignal(name="cntc_sig", unit="1"))
        self.add_sig(MechanicalSignal(name="d_pen", unit="m"))
        self.add_sig(MechanicalSignal(name="Fn_cntc_mag", unit="N"))
        self.add_sig(MechanicalSignal(name="Ff_cntc_mag", unit="N"))
        self.add_sig(MechanicalSignal(name="vn_rel_cntc_mag", unit="m/s"))
        self.add_sig(MechanicalSignal(name="r_cntc", shape=(3,), unit="m"))
        self.add_sig(MechanicalSignal(name="v_rel_cntc", shape=(3,), unit="m/s"))
        self.add_sig(MechanicalSignal(name="vn_rel_cntc", shape=(3,), unit="m/s"))
        self.add_sig(MechanicalSignal(name="vt_rel_cntc", shape=(3,), unit="m/s"))
        self.add_sig(MechanicalSignal(name="vt_rel_cntc_mag", unit="m/s"))
        self.add_sig(MechanicalSignal(name="Fn_cntc", shape=(3,), unit="N"))
        self.add_sig(MechanicalSignal(name="Ff_cntc", shape=(3,), unit="N"))
        self.add_sig(MechanicalSignal(name="F_cntc", shape=(3,), unit="N"))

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
        fig: Figure | None,
        axes: Axes | np.ndarray | None,
        label: str | None,
        timespan: np.ndarray | None,
        linetype: str | None,
        fig_name: str,
        var_name: str,
        symbol: str,
        unit: str,
    ) -> tuple[Figure, Axes | np.ndarray]:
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
        fig: Figure | None,
        axes: Axes | np.ndarray | None,
        label: str | None,
        timespan: np.ndarray | None,
        linetype: str | None,
    ) -> tuple[Figure, Axes | np.ndarray]:
        import matplotlib.pyplot as plt

        t = self._timespan_plot(timespan)
        n = int(t.size)
        cntc_sig = np.asarray(self.get_sig("cntc_sig").data, dtype=np.float64).reshape(-1)[:n]
        d_pen = np.asarray(self.get_sig("d_pen").data, dtype=np.float64).reshape(-1)[:n]
        vn = np.asarray(self.get_sig("vn_rel_cntc").data, dtype=np.float64)
        if vn.ndim == 1:
            vn_plot = vn.reshape(-1)[:n]
        else:
            vn_plot = np.linalg.norm(vn[:n], axis=1)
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
            axes[2].set_ylabel(r"$|v_n|$ (m/s)")
            axes[2].grid(True)
            axes[2].set_xlabel("Time (s)")
        axes[0].plot(t, cntc_sig, linestyle=ls, label=plot_label)
        axes[1].plot(t, d_pen, linestyle=ls, label=plot_label)
        axes[2].plot(t, vn_plot, linestyle=ls, label=plot_label)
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
        contact_model=None,
    ) -> tuple[list, dict]:
        _ = contact_model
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
        axis_list["F_cntc"] = list(axes_f)
        if fig_f not in fig_arr:
            fig_arr.append(fig_f)

        axes_v = axis_list.get("v_rel_cntc")
        fig_v = axes_v[0].figure if axes_v is not None else None
        fig_v, axes_v = self._plot_vec3(
            key="v_rel_cntc",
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
        axis_list["v_rel_cntc"] = list(axes_v)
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
        axis_list["normal"] = list(axes_n)
        if fig_n not in fig_arr:
            fig_arr.append(fig_n)

        return fig_arr, axis_list


@beartype
class ContactConf(PhysicalElementConf):
    sensed: bool

    def __init__(self, sensed: bool = True) -> None:
        self.sensed = bool(sensed)


@beartype
class ContactParam(PhysicalElementParam):
    pass


@beartype
class ContactRuntime(PhysicalElementRuntime):
    t: np.float64
    cntc_sig: bool
    d_pen: np.float64 | None
    plane: Plane | None
    r_cntc: np.ndarray
    v_rel: np.ndarray
    vn_rel: np.ndarray
    vt_rel: np.ndarray
    vn_rel_mag: np.float64
    vt_rel_mag: np.float64
    r_dBody1: np.ndarray
    r_dBody2: np.ndarray
    F: np.ndarray
    Ff: np.ndarray
    Ff_mag: np.float64
    Fn: np.ndarray
    Fn_mag: np.float64

    def __init__(self) -> None:
        self.t = np.float64(0.0)
        self.reset()

    def reset(self) -> None:
        self.cntc_sig = False
        self.d_pen = None
        self.plane = None
        self.r_cntc = np.full(3, np.nan, dtype=np.float64)
        self.v_rel = np.full(3, np.nan, dtype=np.float64)
        self.vn_rel = np.full(3, np.nan, dtype=np.float64)
        self.vt_rel = np.full(3, np.nan, dtype=np.float64)
        self.vn_rel_mag = np.float64(np.nan)
        self.vt_rel_mag = np.float64(np.nan)
        self.r_dBody1 = np.full(3, np.nan, dtype=np.float64)
        self.r_dBody2 = np.full(3, np.nan, dtype=np.float64)
        self.F = np.zeros(3, dtype=np.float64)
        self.Ff = np.zeros(3, dtype=np.float64)
        self.Ff_mag = np.float64(0.0)
        self.Fn = np.zeros(3, dtype=np.float64)
        self.Fn_mag = np.float64(0.0)


class Contact(SensibleComp, MechanicalElement, ABC):
    conf: ContactConf
    param: ContactParam
    runtime: ContactRuntime
    geo1: Geometry
    geo2: Geometry

    def __init__(
        self,
        geo1: Geometry,
        geo2: Geometry,
        uname: str = "cntc",
        sensed: bool = True,
        conf: ContactConf | None = None,
        param: ContactParam | None = None,
        runtime: ContactRuntime | None = None,
    ) -> None:
        MechanicalElement.__init__(
            self,
            name=uname,
            conf=ContactConf(sensed=sensed) if conf is None else conf,
            param=ContactParam() if param is None else param,
            runtime=ContactRuntime() if runtime is None else runtime,
        )
        self.uname = uname
        self.geo1 = geo1
        self.geo2 = geo2

    def gen_recdata_list(self) -> list[Sensor]:
        if not self.conf.sensed:
            return []
        sen = ContactSensor(name=self.uname)
        sen.attach = self.uname
        return [sen]

    @staticmethod
    def _cube_sphere_contact_points(
        cube_geo: CubicGeometry,
        cube_frame: Frame,
        sphr_geo: SphericalGeometry,
        sphr_frame: Frame,
    ) -> tuple[np.ndarray, np.ndarray]:
        if sphr_geo.rad is None:
            raise ValueError("spherical geometry missing rad")
        if cube_geo.dim is None:
            raise ValueError("cubic geometry missing dim")
        rad_sphr = float(sphr_geo.rad)
        dim_cube = np.asarray(cube_geo.dim, dtype=np.float64).reshape(3)
        n_cube = cube_frame.runtime.R @ np.array([0.0, 0.0, 1.0], dtype=np.float64)
        r_face = cube_frame.runtime.r_o + cube_frame.runtime.R @ np.array([0.0, 0.0, dim_cube[2] / 2.0], dtype=np.float64)
        r_dSphr = sphr_frame.runtime.r_o - rad_sphr * n_cube
        alpha = float(np.dot(sphr_frame.runtime.r_o - r_face, n_cube))
        r_dCube = sphr_frame.runtime.r_o - alpha * n_cube
        return r_dCube, r_dSphr

    @staticmethod
    def _grid_sphere_contact_points(
        grid_geo: GridSurfaceGeometry,
        grid_frame: Frame,
        sphr_geo: SphericalGeometry,
        sphr_frame: Frame,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if sphr_geo.rad is None:
            raise ValueError("spherical geometry missing rad")
        rad_sphr = float(sphr_geo.rad)
        p_loc = grid_frame.runtime.R.T @ (sphr_frame.runtime.r_o - grid_frame.runtime.r_o)
        xc, yc = float(p_loc[0]), float(p_loc[1])
        for _ in range(3):
            z_surf, n_loc = grid_geo.height_and_normal(xc, yc)
            diff = np.array([xc - p_loc[0], yc - p_loc[1], z_surf - p_loc[2]], dtype=np.float64)
            # Project onto tangent plane along normal to find closest point on surface
            d_n = float(np.dot(diff, n_loc))
            p_proj = np.array([p_loc[0], p_loc[1], p_loc[2]], dtype=np.float64) + d_n * n_loc
            xc, yc = float(p_proj[0]), float(p_proj[1])
        z_surf, n_loc = grid_geo.height_and_normal(xc, yc)
        n_world = grid_frame.runtime.R @ n_loc
        r_dGrid = grid_frame.runtime.r_o + grid_frame.runtime.R @ np.array([xc, yc, z_surf], dtype=np.float64)
        r_dSphr = sphr_frame.runtime.r_o - rad_sphr * n_world
        return r_dGrid, r_dSphr, n_world

    def _calculate_contact_geo(
        self, frame1: Frame, frame2: Frame
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        r_dBody1: np.ndarray = np.full(3, np.nan, dtype=np.float64)
        r_dBody2: np.ndarray = np.full(3, np.nan, dtype=np.float64)
        n_out_override: np.ndarray | None = None

        t1 = self.geo1.type
        t2 = self.geo2.type
        if t1 == GeometryTypes.Cubic and t2 == GeometryTypes.Spherical:
            r_dBody1, r_dBody2 = self._cube_sphere_contact_points(
                self.geo1, frame1, self.geo2, frame2  # type: ignore[arg-type]
            )
        elif t1 == GeometryTypes.Spherical and t2 == GeometryTypes.Cubic:
            r_dCube, r_dSphr = self._cube_sphere_contact_points(
                self.geo2, frame2, self.geo1, frame1  # type: ignore[arg-type]
            )
            r_dBody1 = r_dSphr
            r_dBody2 = r_dCube
        elif t1 == GeometryTypes.GridSurface and t2 == GeometryTypes.Spherical:
            r_dBody1, r_dBody2, n_out_override = self._grid_sphere_contact_points(
                self.geo1, frame1, self.geo2, frame2  # type: ignore[arg-type]
            )
        elif t1 == GeometryTypes.Spherical and t2 == GeometryTypes.GridSurface:
            r_dGrid, r_dSphr, n_world = self._grid_sphere_contact_points(
                self.geo2, frame2, self.geo1, frame1  # type: ignore[arg-type]
            )
            r_dBody1 = r_dSphr
            r_dBody2 = r_dGrid
            n_out_override = -n_world
        elif t1 == GeometryTypes.Cubic:
            raise NotImplementedError(
                f"Body 2 Contact geometry type {self.geo2.type} not implemented"
            )
        elif t1 == GeometryTypes.Spherical:
            raise NotImplementedError(
                f"Body 2 Contact geometry type {self.geo2.type} not implemented"
            )
        else:
            raise NotImplementedError(
                f"Body 1 Contact geometry type {self.geo1.type} not implemented"
            )
        return r_dBody1, r_dBody2, n_out_override

    @staticmethod
    def _point_in_geo(geo: Geometry, frame: Frame, r_world: np.ndarray) -> bool:
        r_local = frame.runtime.R.T @ (np.asarray(r_world, dtype=np.float64).reshape(3) - frame.runtime.r_o)
        result = geo.collides(r_local)
        return result

    def _calculate_contact_plane(
        self,
        frame1: Frame,
        frame2: Frame,
        r_dBody1: np.ndarray,
        r_dBody2: np.ndarray,
        n_out_override: np.ndarray | None = None,
    ) -> None:
        if self.geo1.type == GeometryTypes.GridSurface:
            r_cntc = np.asarray(r_dBody2, dtype=np.float64).reshape(3)
        elif self.geo2.type == GeometryTypes.GridSurface:
            r_cntc = np.asarray(r_dBody1, dtype=np.float64).reshape(3)
        else:
            r_cntc = 0.5 * (r_dBody1 + r_dBody2)
        r_cntc_rel_body2 = r_cntc - frame2.runtime.r_o
        v_cntc_body2 = frame2.runtime.v_o + cross(frame2.runtime.omega, r_cntc_rel_body2)
        r_cntc_rel_body1 = r_cntc - frame1.runtime.r_o
        v_cntc_body1 = frame1.runtime.v_o + cross(frame1.runtime.omega, r_cntc_rel_body1)
        v_rel = v_cntc_body2 - v_cntc_body1
        rt = self.runtime
        rt.reset()
        rt.r_dBody1 = np.asarray(r_dBody1, dtype=np.float64).reshape(3)
        rt.r_dBody2 = np.asarray(r_dBody2, dtype=np.float64).reshape(3)
        rt.r_cntc = np.asarray(r_cntc, dtype=np.float64).reshape(3)
        rt.v_rel = np.asarray(v_rel, dtype=np.float64).reshape(3)
        in_body1 = self._point_in_geo(self.geo1, frame1, r_cntc)
        in_body2 = self._point_in_geo(self.geo2, frame2, r_cntc)
        if n_out_override is not None:
            n_out = np.asarray(n_out_override, dtype=np.float64).reshape(3)
            r_dRel = np.asarray(r_dBody2, dtype=np.float64).reshape(3) - np.asarray(r_dBody1, dtype=np.float64).reshape(3)
            d_pen = np.float64(max(float(-np.dot(r_dRel, n_out)), 0.0))
            n_hat = -n_out
        else:
            n_out = frame1.runtime.R @ np.array([0.0, 0.0, 1.0], dtype=np.float64)
            r_dRel = np.asarray(r_dBody2, dtype=np.float64).reshape(3) - np.asarray(r_dBody1, dtype=np.float64).reshape(3)
            d_pen = np.float64(max(float(-np.dot(r_dRel, n_out)), 0.0))
            if float(np.linalg.norm(r_dRel)) < 1e-15:
                n_hat = n_out
            else:
                n_hat = r_dRel / float(np.linalg.norm(r_dRel))
        plane = Plane(
            normal=n_hat,
            origin=r_cntc,
        )
        vn_rel = float(np.dot(v_rel, plane.normal)) * plane.normal
        vt_rel = v_rel - vn_rel
        if in_body1 and in_body2:
            rt.cntc_sig = True
            rt.d_pen = d_pen
            rt.plane = plane
            rt.vn_rel = vn_rel
            rt.vt_rel = vt_rel
            rt.vn_rel_mag = np.linalg.norm(vn_rel)
            rt.vt_rel_mag = np.linalg.norm(vt_rel)
        else:
            rt.cntc_sig = False
            rt.d_pen = np.float64(0.0)
            rt.r_cntc = np.zeros(3, dtype=np.float64)
            rt.v_rel = np.zeros(3, dtype=np.float64)
            rt.plane = plane
            rt.vn_rel = np.zeros(3, dtype=np.float64)
            rt.vt_rel = np.zeros(3, dtype=np.float64)
            rt.vn_rel_mag = np.float64(0.0)
            rt.vt_rel_mag = np.float64(0.0)

    def _calculate_kinematics(self, frame1: Frame, frame2: Frame) -> None:
        r_dBody1, r_dBody2, n_out_override = self._calculate_contact_geo(frame1, frame2)
        self._calculate_contact_plane(
            frame1, frame2, r_dBody1, r_dBody2, n_out_override=n_out_override
        )

    def set_time(self, t: np.float64) -> None:
        self.runtime.t = np.float64(t)

    def update_kinematics(self, frame1: Frame, frame2: Frame) -> None:
        self._calculate_kinematics(frame1, frame2)

    def update_primitive(self, frame1: Frame, frame2: Frame) -> None:
        self.update_kinematics(frame1, frame2)

    def update_force(self) -> None:
        return None
