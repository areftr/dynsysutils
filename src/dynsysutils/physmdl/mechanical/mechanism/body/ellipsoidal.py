import numpy as np

from dynsysutils.physmdl.mechanical.mechanism.body.body import BodyParam, RigidBody
from dynsysutils.physmdl.mechanical.element.geometry import EllipsoidalGeometry
from beartype import beartype


@beartype
class EllipsoidalBodyParam(BodyParam):
    radii: np.ndarray | None

    def __init__(
        self,
        radii: np.ndarray | None = None,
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
        self.radii = None if radii is None else np.asarray(radii, dtype=np.float64).reshape(3)


@beartype
class EllipsoidalBody(RigidBody):
    geo: EllipsoidalGeometry

    def __init__(
        self,
        uname: str,
        param: EllipsoidalBodyParam,
        vis: dict | None = None,
        sense: bool = True,
        sense_com: bool = True,
        sense_deriv: bool = False,
    ) -> None:
        super().__init__(
            uname=uname,
            param=param,
            vis=vis,
            geo=EllipsoidalGeometry(radii=param.radii),
            sense=sense,
            sense_com=sense_com,
            sense_deriv=sense_deriv,
        )

    @property
    def radii(self) -> np.ndarray | None:
        return self.geo.radii

    def plot_geometry(self, ax, pos: np.ndarray | None = None, R: np.ndarray | None = None, color: str | None = None) -> None:
        if pos is None:
            pos = np.zeros(3, dtype=np.float64)
        else:
            pos = np.asarray(pos, dtype=np.float64).reshape(3)
        if R is None:
            R = np.eye(3, dtype=np.float64)
        else:
            R = np.asarray(R, dtype=np.float64).reshape(3, 3)
        radii = self.geo.radii
        c = None if color is None else color
        if radii is None:
            ax.scatter(pos[0], pos[1], pos[2], marker="o", color=("C0" if c is None else c))
            return
        ra, rb, rc = np.asarray(radii, dtype=np.float64).reshape(3)
        u = np.linspace(0.0, 2.0 * np.pi, 16)
        v = np.linspace(0.0, np.pi, 12)
        local = np.stack(
            [
                ra * np.outer(np.cos(u), np.sin(v)),
                rb * np.outer(np.sin(u), np.sin(v)),
                rc * np.outer(np.ones_like(u), np.cos(v)),
            ],
            axis=0,
        )
        xyz = (R @ local.reshape(3, -1)).reshape(3, *local.shape[1:])
        if c is None:
            ax.plot_surface(pos[0] + xyz[0], pos[1] + xyz[1], pos[2] + xyz[2], alpha=0.35)
        else:
            ax.plot_surface(pos[0] + xyz[0], pos[1] + xyz[1], pos[2] + xyz[2], alpha=0.35, color=c)
