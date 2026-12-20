import numpy as np

from dynsysutils.enums import GeometryTypes
from dynsysutils.physmdl.mechanical.element.element import MechanicalElement


class Geometry(MechanicalElement):
    type: GeometryTypes

    def __init__(self) -> None:
        self.type = GeometryTypes.Undefined

    def collides(self, r_local: np.ndarray) -> bool:
        _ = r_local
        raise NotImplementedError


class CubicGeometry(Geometry):
    dim: np.ndarray | None

    def __init__(self, dim: np.ndarray | None = None) -> None:
        super().__init__()
        self.type = GeometryTypes.Cubic
        self.dim = dim

    def collides(self, r_local: np.ndarray) -> bool:
        if self.dim is None:
            result = False
            return result
        half = 0.5 * self.dim
        result = bool(np.all(np.abs(r_local) <= half + 1e-12))
        return result


class SphericalGeometry(Geometry):
    rad: np.float64 | None

    def __init__(self, rad: np.float64 | None = None) -> None:
        super().__init__()
        self.type = GeometryTypes.Spherical
        self.rad = rad

    def collides(self, r_local: np.ndarray) -> bool:
        if self.rad is None:
            result = False
            return result
        result = bool(np.linalg.norm(r_local) <= self.rad + 1e-12)
        return result


class EllipsoidalGeometry(Geometry):
    radii: np.ndarray | None

    def __init__(self, radii: np.ndarray | None = None) -> None:
        super().__init__()
        self.type = GeometryTypes.Ellipsoidal
        self.radii = radii

    def collides(self, r_local: np.ndarray) -> bool:
        if self.radii is None:
            result = False
            return result
        result = bool(np.sum((r_local / self.radii) ** 2) <= 1.0 + 1e-12)
        return result


class GridSurfaceGeometry(Geometry):
    x_grid: np.ndarray | None
    y_grid: np.ndarray | None
    z_heights: np.ndarray | None

    def __init__(
        self,
        x_grid: np.ndarray | None = None,
        y_grid: np.ndarray | None = None,
        z_heights: np.ndarray | None = None,
    ) -> None:
        super().__init__()
        self.type = GeometryTypes.GridSurface
        self.x_grid = None if x_grid is None else np.asarray(x_grid, dtype=np.float64).reshape(-1)
        self.y_grid = None if y_grid is None else np.asarray(y_grid, dtype=np.float64).reshape(-1)
        self.z_heights = None if z_heights is None else np.asarray(z_heights, dtype=np.float64)

    def height_and_normal(self, x: float, y: float) -> tuple[float, np.ndarray]:
        if self.x_grid is None or self.y_grid is None or self.z_heights is None:
            return 0.0, np.array([0.0, 0.0, 1.0], dtype=np.float64)
        xg = self.x_grid
        yg = self.y_grid
        zg = self.z_heights
        xc = float(np.clip(x, xg[0], xg[-1]))
        yc = float(np.clip(y, yg[0], yg[-1]))
        ix = int(np.clip(np.searchsorted(xg, xc, side="right") - 1, 0, xg.size - 2))
        iy = int(np.clip(np.searchsorted(yg, yc, side="right") - 1, 0, yg.size - 2))
        x0, x1 = float(xg[ix]), float(xg[ix + 1])
        y0, y1 = float(yg[iy]), float(yg[iy + 1])
        xm, ym = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        z00 = float(zg[ix, iy])
        z10 = float(zg[ix + 1, iy])
        z01 = float(zg[ix, iy + 1])
        z11 = float(zg[ix + 1, iy + 1])
        zm = 0.25 * (z00 + z10 + z01 + z11)
        u = (xc - x0) / (x1 - x0) if x1 != x0 else 0.0
        v = (yc - y0) / (y1 - y0) if y1 != y0 else 0.0
        # Simscape Grid Surface subdivides each cell into 4 planar triangles meeting at the cell center.
        if v <= u and u + v <= 1.0:
            ax, ay, az = x0, y0, z00
            bx, by, bz = x1, y0, z10
        elif v <= u and u + v > 1.0:
            ax, ay, az = x1, y0, z10
            bx, by, bz = x1, y1, z11
        elif v > u and u + v > 1.0:
            ax, ay, az = x1, y1, z11
            bx, by, bz = x0, y1, z01
        else:
            ax, ay, az = x0, y1, z01
            bx, by, bz = x0, y0, z00
        ux, uy, uz = bx - ax, by - ay, bz - az
        vx, vy, vz = xm - ax, ym - ay, zm - az
        nx = uy * vz - uz * vy
        ny = uz * vx - ux * vz
        nz = ux * vy - uy * vx
        if nz < 0.0:
            nx, ny, nz = -nx, -ny, -nz
        n = np.array([nx, ny, nz], dtype=np.float64)
        n /= float(np.linalg.norm(n))
        z_val = az - (n[0] * (xc - ax) + n[1] * (yc - ay)) / n[2]
        return float(z_val), n

    def collides(self, r_local: np.ndarray) -> bool:
        if self.x_grid is None or self.y_grid is None or self.z_heights is None:
            return False
        rl = np.asarray(r_local, dtype=np.float64).reshape(3)
        if rl[0] < self.x_grid[0] - 1e-12 or rl[0] > self.x_grid[-1] + 1e-12:
            return False
        if rl[1] < self.y_grid[0] - 1e-12 or rl[1] > self.y_grid[-1] + 1e-12:
            return False
        z_s, _ = self.height_and_normal(float(rl[0]), float(rl[1]))
        return bool(rl[2] <= z_s + 1e-12)
