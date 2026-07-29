import numpy as np

from dynsysutils.enums import GeometryTypes

from dynsysutils.physmdl.mechanical.mechanical import MechanicalModelComponent
from dynsysutils.physmdl.mechanical.multibody.types import Geometry
from sciutils.rotation.inertia import cal_I_mat, cal_I_shift

class RigidBody(MechanicalModelComponent):
    name: str | None
    id: int | None
    _mass: np.float64 | None
    _r_c_rel_o_fBody: np.ndarray | None
    _I_c_prnc_fBody: np.ndarray | None
    _I_c_prdc_fBody: np.ndarray | None
    r_o_rel_oPrnt_fPrnt_list: list[np.ndarray] | None
    R_base_rel_prnt_list: list[np.ndarray] | None
    id_chld_list: list[int] | None
    id_prnt_list: list[int] | None
    vis: object | None
    geo: Geometry
    k: np.float64 | None
    c: np.float64 | None
    _I_c_fBody: np.ndarray | None
    _I_o_fBody: np.ndarray | None

    def __init__(
        self,
        name: str | None = None,
        id: int | None = None,
        mass: float | None = None,
        r_c_rel_o_fBody: np.ndarray | None = None,
        I_c_prnc_fBody: np.ndarray | None = None,
        I_c_prdc_fBody: np.ndarray | None = None,
        r_o_rel_oPrnt_fPrnt_list: list[np.ndarray] | None = None,
        R_base_rel_prnt_list: list[np.ndarray] | None = None,
        id_chld_list: list[int] | None = None,
        id_prnt_list: list[int] | None = None,
        vis: object | None = None,
        k: float | None = None,
        c: float | None = None,
    ) -> None:
        self.name = name
        self.id = None if id is None else int(id)
        self._mass = None if mass is None else np.float64(mass)
        self._r_c_rel_o_fBody = None if r_c_rel_o_fBody is None else np.asarray(
            r_c_rel_o_fBody, dtype=np.float64,
        ).reshape(3)
        self._I_c_prnc_fBody = None if I_c_prnc_fBody is None else np.asarray(
            I_c_prnc_fBody, dtype=np.float64,
        ).reshape(3)
        self._I_c_prdc_fBody = None if I_c_prdc_fBody is None else np.asarray(
            I_c_prdc_fBody, dtype=np.float64,
        ).reshape(3)
        self.r_o_rel_oPrnt_fPrnt_list = r_o_rel_oPrnt_fPrnt_list
        self.R_base_rel_prnt_list = R_base_rel_prnt_list
        self.id_chld_list = id_chld_list
        self.id_prnt_list = id_prnt_list
        self.vis = vis
        self.geo = Geometry()
        self.k = None if k is None else np.float64(k)
        self.c = None if c is None else np.float64(c)
        self._I_c_fBody = None
        self._I_o_fBody = None
        self._set_I_c_fBody()
        self._set_I_o_fBody()

    @property
    def mass(self) -> np.float64 | None:
        return self._mass

    @mass.setter
    def mass(self, mass: float | None) -> None:
        self._mass = None if mass is None else np.float64(mass)
        self._set_I_c_fBody()
        self._set_I_o_fBody()

    @property
    def r_c_rel_o_fBody(self) -> np.ndarray | None:
        return self._r_c_rel_o_fBody

    @r_c_rel_o_fBody.setter
    def r_c_rel_o_fBody(self, r_c_rel_o_fBody: np.ndarray | None) -> None:
        self._r_c_rel_o_fBody = None if r_c_rel_o_fBody is None else np.asarray(
            r_c_rel_o_fBody, dtype=np.float64,
        ).reshape(3)
        self._set_I_c_fBody()
        self._set_I_o_fBody()

    @property
    def I_c_prnc_fBody(self) -> np.ndarray | None:
        return self._I_c_prnc_fBody

    @I_c_prnc_fBody.setter
    def I_c_prnc_fBody(self, I_c_prnc_fBody: np.ndarray | None) -> None:
        self._I_c_prnc_fBody = None if I_c_prnc_fBody is None else np.asarray(
            I_c_prnc_fBody, dtype=np.float64,
        ).reshape(3)
        self._set_I_c_fBody()
        self._set_I_o_fBody()

    @property
    def I_c_prdc_fBody(self) -> np.ndarray | None:
        return self._I_c_prdc_fBody

    @I_c_prdc_fBody.setter
    def I_c_prdc_fBody(self, I_c_prdc_fBody: np.ndarray | None) -> None:
        self._I_c_prdc_fBody = None if I_c_prdc_fBody is None else np.asarray(
            I_c_prdc_fBody, dtype=np.float64,
        ).reshape(3)
        self._set_I_c_fBody()
        self._set_I_o_fBody()

    def _set_I_c_fBody(self) -> None:
        if self._I_c_prnc_fBody is None or self._I_c_prdc_fBody is None:
            self._I_c_fBody = None
            return
        self._I_c_fBody = cal_I_mat(self._I_c_prnc_fBody, self._I_c_prdc_fBody)

    def _set_I_o_fBody(self) -> None:
        if self._I_c_fBody is None or self._mass is None or self._r_c_rel_o_fBody is None:
            self._I_o_fBody = None
            return
        self._I_o_fBody = self._I_c_fBody + self._mass * cal_I_shift(self._r_c_rel_o_fBody)

    @property
    def I_c_fBody(self) -> np.ndarray | None:
        return self._I_c_fBody

    @property
    def I_o_fBody(self) -> np.ndarray | None:
        return self._I_o_fBody

    @property
    def r_c_rel_o(self) -> np.ndarray | None:
        return self.r_c_rel_o_fBody

    @property
    def I_c(self) -> np.ndarray | None:
        return self.I_c_fBody

    @property
    def I_o(self) -> np.ndarray | None:
        return self.I_o_fBody

    @property
    def R_base_rel_prnt(self) -> np.ndarray | None:
        if self.R_base_rel_prnt_list is None or len(self.R_base_rel_prnt_list) == 0:
            return None
        return self.R_base_rel_prnt_list[0]

    @property
    def r_o_rel_oPrnt_fPrnt(self) -> np.ndarray | None:
        if self.r_o_rel_oPrnt_fPrnt_list is None or len(self.r_o_rel_oPrnt_fPrnt_list) == 0:
            return None
        return self.r_o_rel_oPrnt_fPrnt_list[0]

    @property
    def child(self) -> int:
        if self.id_chld_list is None or len(self.id_chld_list) == 0:
            return 0
        return int(self.id_chld_list[0])

    @property
    def parent(self) -> int:
        if self.id_prnt_list is None or len(self.id_prnt_list) == 0:
            return 0
        return int(self.id_prnt_list[0])


class SphericalBody(RigidBody):
    rad: np.float64 | None

    def __init__(
        self,
        rad: float | None = None,
        name: str | None = None,
        id: int | None = None,
        mass: float | None = None,
        r_c_rel_o_fBody: np.ndarray | None = None,
        I_c_prnc_fBody: np.ndarray | None = None,
        I_c_prdc_fBody: np.ndarray | None = None,
        r_o_rel_oPrnt_fPrnt_list: list[np.ndarray] | None = None,
        R_base_rel_prnt_list: list[np.ndarray] | None = None,
        id_chld_list: list[int] | None = None,
        id_prnt_list: list[int] | None = None,
        vis: object | None = None,
        k: float | None = None,
        c: float | None = None,
    ) -> None:
        super().__init__(
            name=name,
            id=id,
            mass=mass,
            r_c_rel_o_fBody=r_c_rel_o_fBody,
            I_c_prnc_fBody=I_c_prnc_fBody,
            I_c_prdc_fBody=I_c_prdc_fBody,
            r_o_rel_oPrnt_fPrnt_list=r_o_rel_oPrnt_fPrnt_list,
            R_base_rel_prnt_list=R_base_rel_prnt_list,
            id_chld_list=id_chld_list,
            id_prnt_list=id_prnt_list,
            vis=vis,
            k=k,
            c=c,
        )
        self.rad = None if rad is None else np.float64(rad)
        self.geo.type = GeometryTypes.Spherical


class CubicBody(RigidBody):
    dim: np.ndarray | None

    def __init__(
        self,
        dim: np.ndarray | None = None,
        name: str | None = None,
        id: int | None = None,
        mass: float | None = None,
        r_c_rel_o_fBody: np.ndarray | None = None,
        I_c_prnc_fBody: np.ndarray | None = None,
        I_c_prdc_fBody: np.ndarray | None = None,
        r_o_rel_oPrnt_fPrnt_list: list[np.ndarray] | None = None,
        R_base_rel_prnt_list: list[np.ndarray] | None = None,
        id_chld_list: list[int] | None = None,
        id_prnt_list: list[int] | None = None,
        vis: object | None = None,
        k: float | None = None,
        c: float | None = None,
    ) -> None:
        super().__init__(
            name=name,
            id=id,
            mass=mass,
            r_c_rel_o_fBody=r_c_rel_o_fBody,
            I_c_prnc_fBody=I_c_prnc_fBody,
            I_c_prdc_fBody=I_c_prdc_fBody,
            r_o_rel_oPrnt_fPrnt_list=r_o_rel_oPrnt_fPrnt_list,
            R_base_rel_prnt_list=R_base_rel_prnt_list,
            id_chld_list=id_chld_list,
            id_prnt_list=id_prnt_list,
            vis=vis,
            k=k,
            c=c,
        )
        self.dim = None if dim is None else np.asarray(dim, dtype=np.float64).reshape(3)
        self.geo.type = GeometryTypes.Cubic