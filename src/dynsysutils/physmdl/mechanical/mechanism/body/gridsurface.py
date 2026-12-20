from __future__ import annotations

import numpy as np

from dynsysutils.physmdl.mechanical.element.geometry import GridSurfaceGeometry
from dynsysutils.physmdl.mechanical.mechanism.body.body import BodyParam, RigidBody


class GridSurfaceBodyParam(BodyParam):
    x_grid: np.ndarray | None
    y_grid: np.ndarray | None
    z_heights: np.ndarray | None

    def __init__(
        self,
        x_grid: np.ndarray | None = None,
        y_grid: np.ndarray | None = None,
        z_heights: np.ndarray | None = None,
        mass: np.float64 | float | None = None,
        r_c_rel_o_fBody: np.ndarray | None = None,
        I_c_prnc_fBody: np.ndarray | None = None,
        I_c_prdc_fBody: np.ndarray | None = None,
    ) -> None:
        super().__init__(
            mass=np.float64(0.0) if mass is None else mass,
            r_c_rel_o_fBody=r_c_rel_o_fBody,
            I_c_prnc_fBody=np.zeros(3, dtype=np.float64) if I_c_prnc_fBody is None else I_c_prnc_fBody,
            I_c_prdc_fBody=np.zeros(3, dtype=np.float64) if I_c_prdc_fBody is None else I_c_prdc_fBody,
        )
        self.x_grid = None if x_grid is None else np.asarray(x_grid, dtype=np.float64).reshape(-1)
        self.y_grid = None if y_grid is None else np.asarray(y_grid, dtype=np.float64).reshape(-1)
        self.z_heights = None if z_heights is None else np.asarray(z_heights, dtype=np.float64)


class GridSurfaceBody(RigidBody):
    def __init__(
        self,
        uname: str = "grid_surface",
        param: GridSurfaceBodyParam | None = None,
        vis: dict | None = None,
        sense: bool = False,
        sense_com: bool = False,
    ) -> None:
        p = GridSurfaceBodyParam() if param is None else param
        geo = GridSurfaceGeometry(x_grid=p.x_grid, y_grid=p.y_grid, z_heights=p.z_heights)
        super().__init__(
            uname=uname,
            param=p,
            geo=geo,
            vis=vis,
            sense=sense,
            sense_com=sense_com,
        )

    def plot_geometry(
        self,
        ax,
        pos: np.ndarray | None = None,
        R: np.ndarray | None = None,
        color: str | None = None,
    ) -> None:
        geo = self.geo
        if not isinstance(geo, GridSurfaceGeometry) or geo.x_grid is None or geo.y_grid is None or geo.z_heights is None:
            return
        r0 = np.zeros(3, dtype=np.float64) if pos is None else np.asarray(pos, dtype=np.float64).reshape(3)
        R0 = np.eye(3, dtype=np.float64) if R is None else np.asarray(R, dtype=np.float64).reshape(3, 3)
        X, Y = np.meshgrid(geo.x_grid, geo.y_grid, indexing="ij")
        Z = geo.z_heights
        pts = np.stack([X, Y, Z], axis=-1) @ R0.T + r0
        c = "gray" if color is None else color
        alpha = 0.45
        if isinstance(self.vis, dict) and "opacity" in self.vis:
            alpha = min(max(float(self.vis["opacity"]), 0.1), 1.0)
        ax.plot_surface(
            pts[:, :, 0],
            pts[:, :, 1],
            pts[:, :, 2],
            color=c,
            alpha=alpha,
            rstride=max(1, geo.x_grid.size // 20),
            cstride=max(1, geo.y_grid.size // 20),
            linewidth=0.3,
            edgecolor="k",
        )
