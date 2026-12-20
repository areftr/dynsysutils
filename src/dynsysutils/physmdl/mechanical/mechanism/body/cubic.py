import numpy as np
from beartype import beartype
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

from dynsysutils.physmdl.mechanical.mechanism.body.body import BodyParam, RigidBody
from dynsysutils.physmdl.mechanical.element.geometry import CubicGeometry


@beartype
class CubicBodyParam(BodyParam):
    dim: np.ndarray | None

    def __init__(
        self,
        dim: np.ndarray | None = None,
        mass: np.float64 | None = None,
        r_c_rel_o_fBody: np.ndarray | None = None,
        I_c_prnc_fBody: np.ndarray | None = None,
        I_c_prdc_fBody: np.ndarray | None = None,
    ) -> None:
        super().__init__(
            mass=mass,
            r_c_rel_o_fBody=r_c_rel_o_fBody,
            I_c_prnc_fBody=I_c_prnc_fBody,
            I_c_prdc_fBody=I_c_prdc_fBody,
        )
        self.dim = None if dim is None else np.asarray(dim, dtype=np.float64).reshape(3)


@beartype
class CubicBody(RigidBody):
    geo: CubicGeometry

    def __init__(
        self,
        uname: str,
        param: CubicBodyParam,
        vis: dict | None = None,
        sense: bool = True,
        sense_com: bool = True,
        sense_deriv: bool = False,
    ) -> None:
        super().__init__(
            uname=uname,
            param=param,
            vis=vis,
            geo=CubicGeometry(dim=param.dim),
            sense=sense,
            sense_com=sense_com,
            sense_deriv=sense_deriv,
        )

    @property
    def dim(self) -> np.ndarray | None:
        return self.geo.dim

    def plot_geometry(self, ax, pos: np.ndarray | None = None, R: np.ndarray | None = None, color: str | None = None) -> None:
        if pos is None:
            pos = np.zeros(3, dtype=np.float64)
        else:
            pos = np.asarray(pos, dtype=np.float64).reshape(3)
        if R is None:
            R = np.eye(3, dtype=np.float64)
        else:
            R = np.asarray(R, dtype=np.float64).reshape(3, 3)
        dim = self.geo.dim
        c = "k" if color is None else color
        if dim is None:
            ax.scatter(pos[0], pos[1], pos[2], marker="s", color=c)
            return
        hx, hy, hz = 0.5 * np.asarray(dim, dtype=np.float64).reshape(3)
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
        corners = (R @ local.T).T + pos
        faces = [
            [corners[0], corners[1], corners[2], corners[3]],
            [corners[4], corners[5], corners[6], corners[7]],
            [corners[0], corners[1], corners[5], corners[4]],
            [corners[2], corners[3], corners[7], corners[6]],
            [corners[0], corners[3], corners[7], corners[4]],
            [corners[1], corners[2], corners[6], corners[5]],
        ]
        poly = Poly3DCollection(faces, facecolor=c, edgecolor="none", alpha=0.18)
        ax.add_collection3d(poly)
        edges = [
            (0, 1), (1, 2), (2, 3), (3, 0),
            (4, 5), (5, 6), (6, 7), (7, 4),
            (0, 4), (1, 5), (2, 6), (3, 7),
        ]
        for i0, i1 in edges:
            p0 = corners[i0]
            p1 = corners[i1]
            ax.plot([p0[0], p1[0]], [p0[1], p1[1]], [p0[2], p1[2]], "-", color=c)
