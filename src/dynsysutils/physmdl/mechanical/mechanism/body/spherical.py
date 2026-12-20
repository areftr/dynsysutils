import numpy as np

from dynsysutils.physmdl.mechanical.mechanism.body.body import BodyParam, RigidBody
from dynsysutils.physmdl.mechanical.element.geometry import SphericalGeometry
from beartype import beartype


@beartype
class SphericalBodyParam(BodyParam):
    rad: np.float64 | None

    def __init__(
        self,
        rad: np.float64 | None = None,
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
        self.rad = None if rad is None else np.float64(rad)


@beartype
class SphericalBody(RigidBody):
    geo: SphericalGeometry

    def __init__(
        self,
        uname: str,
        param: SphericalBodyParam,
        vis: dict | None = None,
        sense_deriv: bool = False,
    ) -> None:
        super().__init__(
            uname=uname,
            param=param,
            vis=vis,
            geo=SphericalGeometry(rad=param.rad),
            sense_deriv=sense_deriv,
        )

    @property
    def rad(self) -> np.float64 | None:
        return self.geo.rad

    def plot_geometry(self, ax, pos: np.ndarray | None = None, R: np.ndarray | None = None, color: str | None = None) -> None:
        if pos is None:
            pos = np.zeros(3, dtype=np.float64)
        else:
            pos = np.asarray(pos, dtype=np.float64).reshape(3)
        rad = self.geo.rad
        c = None if color is None else color
        if rad is None:
            ax.scatter(pos[0], pos[1], pos[2], marker="o", color=("C0" if c is None else c))
            return
        u = np.linspace(0.0, 2.0 * np.pi, 16)
        v = np.linspace(0.0, np.pi, 12)
        x = pos[0] + rad * np.outer(np.cos(u), np.sin(v))
        y = pos[1] + rad * np.outer(np.sin(u), np.sin(v))
        z = pos[2] + rad * np.outer(np.ones_like(u), np.cos(v))
        if c is None:
            ax.plot_surface(x, y, z, alpha=0.35)
        else:
            ax.plot_surface(x, y, z, alpha=0.35, color=c)
