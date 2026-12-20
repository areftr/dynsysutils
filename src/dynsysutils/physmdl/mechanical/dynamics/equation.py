import numpy as np

from dynsysutils.physmdl.mechanical.mechanical import MechanicalEntity
from dynsysutils.utils.t1_t2 import T1_fun
from dynsysutils.physmdl.mechanical.mechanism.body.body import RigidBody
from dynsysutils.physmdl.mechanical.mechanism.joint.joint import Joint


class MechanicalDynEquation(MechanicalEntity):
    ne: int
    nx: int
    nu: int


    M: np.ndarray
    C: np.ndarray
    G: np.ndarray
    K: np.ndarray
    D: np.ndarray
    F: np.ndarray
    E: np.ndarray

    def __init__(self, ne: int, nx: int | None = None, nu: int = 0) -> None:
        self.ne = ne
        self.nx = ne if nx is None else nx
        self.nu = nu

        self.M = np.zeros((ne, self.nx), dtype=np.float64)
        self.C = np.zeros(ne, dtype=np.float64)
        self.G = np.zeros(ne, dtype=np.float64)
        self.K = np.zeros(ne, dtype=np.float64)
        self.D = np.zeros(ne, dtype=np.float64)
        self.F = np.zeros((ne, nu), dtype=np.float64)
        self.E = np.zeros(ne, dtype=np.float64)


    @property
    def A(self) -> np.ndarray:
        return self.M

    @property
    def H(self) -> np.ndarray:
        result = self.C + self.G + self.K  + self.D
        return result

    @property
    def B(self) -> np.ndarray:
        result = self.E - self.H
        return result

    def x(self, u: np.ndarray, l: np.ndarray | None = None) -> np.ndarray:
        rhs = self.B + self.F @ u
        if l is not None:
            rhs = rhs + l
        result = np.linalg.solve(self.A, rhs)
        return result

    def x_partial(
        self,
        u: np.ndarray,
        x_solved: np.ndarray,
        i_solved: np.ndarray,
        i_unknown: np.ndarray,
    ) -> np.ndarray:
        rhs = self.B + self.F @ u - self.M[:, i_solved] @ x_solved
        result = np.linalg.solve(self.M[:, i_unknown], rhs)
        return result

    def row_section(self, rows: np.ndarray, dst: "MechanicalDynEquation | None" = None) -> "MechanicalDynEquation":
        n_row = int(rows.size)
        if dst is None or dst.ne != n_row or dst.nx != self.nx or dst.nu != self.nu:
            eq = MechanicalDynEquation(ne=n_row, nx=self.nx, nu=self.nu)
        else:
            eq = dst
        eq.pull(np.arange(eq.ne), self, rows)
        return eq

    def l(self, x: np.ndarray, u: np.ndarray) -> np.ndarray:
        result = self.A @ x - (self.B + self.F @ u)
        return result

    def u(self, x: np.ndarray, l: np.ndarray | None = None) -> np.ndarray:
        rhs = self.A @ x - self.B
        if l is not None:
            rhs = rhs - l
        result = np.linalg.solve(self.F, rhs)
        return result

    def res(self, x: np.ndarray, u: np.ndarray) -> np.ndarray:
        result = self.l(x, u)
        return result

    def pull(
        self,
        dst_row: np.ndarray,
        src: "MechanicalDynEquation",
        src_row: np.ndarray,
    ) -> None:
        if self.nx != src.nx:
            raise ValueError(
                f"pull nx mismatch: dst nx={self.nx} src nx={src.nx}"
            )
        if self.nu != src.nu:
            raise ValueError(
                f"pull nu mismatch: dst nu={self.nu} src nu={src.nu}"
            )
        if dst_row.size == 0:
            return None
        self.M[dst_row, :] = src.M[src_row, :]
        self.C[dst_row] = src.C[src_row]
        self.G[dst_row] = src.G[src_row]
        self.K[dst_row] = src.K[src_row]
        self.D[dst_row] = src.D[src_row]
        self.F[dst_row, :] = src.F[src_row, :]
        self.E[dst_row] = src.E[src_row]
        return None

    def reduce_unknown(
        self,
        *,
        solved_indices: np.ndarray,
        solved_value: np.ndarray,
    ) -> tuple["MechanicalDynEquation", "MechanicalDynEquation"]:
        if solved_indices.size != solved_value.size:
            raise ValueError("solved_indices size must equal solved_value size")
        if np.any(solved_indices < 0) or np.any(solved_indices >= self.nx):
            raise ValueError("solved_indices must lie in [0, n_unknown)")
        msk_keep = np.ones(self.nx, dtype=bool)
        msk_keep[solved_indices] = False

        n_extracted = int(solved_indices.size)
        eq_extracted = MechanicalDynEquation(ne=self.ne, nx=n_extracted, nu=self.nu)
        eq_extracted.M[:, :] = self.M[:, solved_indices]
        eq_extracted.C[:] = self.C
        eq_extracted.G[:] = self.G
        eq_extracted.K[:] = self.K
        eq_extracted.D[:] = self.D
        eq_extracted.F[:, :] = self.F
        eq_extracted.E[:] = self.E

        n_unknown = np.count_nonzero(msk_keep)
        msk_row = np.ones(self.ne, dtype=bool)
        msk_row[solved_indices] = False
        n_eq_reduced = np.count_nonzero(msk_row)
        eq_reduced = MechanicalDynEquation(ne=n_eq_reduced, nx=n_unknown, nu=self.nu)
        E_virt = self.M[:, solved_indices] @ solved_value
        eq_reduced.M[:, :] = self.M[np.ix_(msk_row, msk_keep)]
        eq_reduced.C[:] = self.C[msk_row]
        eq_reduced.G[:] = self.G[msk_row]
        eq_reduced.K[:] = self.K[msk_row]
        eq_reduced.D[:] = self.D[msk_row]
        eq_reduced.F[:, :] = self.F[np.ix_(msk_row, np.arange(self.nu))] if self.nu > 0 else eq_reduced.F
        eq_reduced.E[:] = (self.E - E_virt)[msk_row]
        return eq_extracted, eq_reduced

    def _schur_reduce(
        self, *,
        sec1: np.ndarray,
        sec2: np.ndarray,
        eq1: "MechanicalDynEquation | None" = None,
        eq2: "MechanicalDynEquation | None" = None,
    ) -> tuple["MechanicalDynEquation", "MechanicalDynEquation"]:
        nu = self.nu
        neq1 = sec1.size
        neq2 = sec2.size
        if eq1 is None or eq1.ne != neq1 or eq1.nx != neq1 or eq1.nu != nu:
            eq1 = MechanicalDynEquation(ne=neq1, nx=neq1, nu=nu)
        if eq2 is None or eq2.ne != neq2 or eq2.nx != neq2 or eq2.nu != nu:
            eq2 = MechanicalDynEquation(ne=neq2, nx=neq2, nu=nu)
        M11 = self.M[np.ix_(sec1, sec1)]
        M12 = self.M[np.ix_(sec1, sec2)]
        M21 = self.M[np.ix_(sec2, sec1)]
        M22 = self.M[np.ix_(sec2, sec2)]
        eq1.M[:, :] = M11
        eq1.C[:] = self.C[sec1]
        eq1.G[:] = self.G[sec1]
        eq1.K[:] = self.K[sec1]
        eq1.D[:] = self.D[sec1]
        eq1.F[:, :] = self.F[sec1, :]
        eq1.E[:] = self.E[sec1]


        A = np.linalg.inv(M11)
        M21A = M21 @ A
        eq2.M[:, :] = M22 - M21A @ M12
        eq2.C[:] = self.C[sec2] - M21A @ self.C[sec1]
        eq2.G[:] = self.G[sec2] - M21A @ self.G[sec1]
        eq2.K[:] = self.K[sec2] - M21A @ self.K[sec1]
        eq2.D[:] = self.D[sec2] - M21A @ self.D[sec1]
        eq2.F[:, :] = self.F[sec2, :] - M21A @ self.F[sec1, :]
        eq2.E[:] = self.E[sec2] - M21A @ self.E[sec1]


        return eq1, eq2

    def convert(
        self,
        R: np.ndarray | None = None,
        r: np.ndarray | None = None,
        joint: Joint | None = None,
        dst: "MechanicalDynEquation | None" = None,
    ) -> "MechanicalDynEquation":
        if dst is None or dst.ne != self.ne or dst.nx != self.nx or dst.nu != self.nu:
            if joint is None:
                eq: MechanicalDynEquation = self._blank()
            else:
                eq = BodySummedDynEquation(joint, self.nx, self.nu)
        else:
            eq = dst
            if isinstance(eq, BodySummedDynEquation):
                if joint is not None:
                    eq.joint = joint
                elif isinstance(self, BodySummedDynEquation):
                    eq.joint = self.joint
        if R is None:
            eq.M[:, :] = self.M
            eq.C[:] = self.C
            eq.G[:] = self.G
            eq.K[:] = self.K
            eq.D[:] = self.D
            eq.E[:] = self.E
            eq.F[:, :] = self.F
        else:
            eq.M[0:3, :] = R @ self.M[0:3, :]
            eq.M[3:6, :] = R @ self.M[3:6, :]
            eq.C[0:3] = R @ self.C[0:3]
            eq.C[3:6] = R @ self.C[3:6]
            eq.G[0:3] = R @ self.G[0:3]
            eq.G[3:6] = R @ self.G[3:6]
            eq.K[0:3] = R @ self.K[0:3]
            eq.K[3:6] = R @ self.K[3:6]
            eq.D[0:3] = R @ self.D[0:3]
            eq.D[3:6] = R @ self.D[3:6]
            eq.E[0:3] = R @ self.E[0:3]
            eq.E[3:6] = R @ self.E[3:6]
            eq.F[0:3, :] = R @ self.F[0:3, :]
            eq.F[3:6, :] = R @ self.F[3:6, :]
        if r is not None:
            rx = T1_fun(r)
            eq.M[3:6, :] = eq.M[3:6, :] - rx @ eq.M[0:3, :]
            eq.C[3:6] = eq.C[3:6] - rx @ eq.C[0:3]
            eq.G[3:6] = eq.G[3:6] - rx @ eq.G[0:3]
            eq.K[3:6] = eq.K[3:6] - rx @ eq.K[0:3]
            eq.D[3:6] = eq.D[3:6] - rx @ eq.D[0:3]
            eq.E[3:6] = eq.E[3:6] - rx @ eq.E[0:3]
            eq.F[3:6, :] = eq.F[3:6, :] - rx @ eq.F[0:3, :]
        return eq

    def sum(self, other: "MechanicalDynEquation") -> None:
        self.M[:, :] = self.M + other.M
        self.C[:] = self.C + other.C
        self.G[:] = self.G + other.G
        self.K[:] = self.K + other.K
        self.D[:] = self.D + other.D
        self.E[:] = self.E + other.E
        self.F[:, :] = self.F + other.F
        return None


class BodyPureDynEquation(MechanicalDynEquation):
    body: RigidBody

    def __init__(self, body: RigidBody, nx: int, nu: int = 0) -> None:
        super().__init__(ne=6, nx=nx, nu=nu)
        self.body = body

    def _blank(self) -> "BodyPureDynEquation":
        result = BodyPureDynEquation(self.body, self.nx, self.nu)
        return result

    def change_coor(self, R: np.ndarray) -> "BodyPureDynEquation":
        self.M[0:3, :] = R @ self.M[0:3, :]
        self.M[3:6, :] = R @ self.M[3:6, :]
        self.C[0:3] = R @ self.C[0:3]
        self.C[3:6] = R @ self.C[3:6]
        self.G[0:3] = R @ self.G[0:3]
        self.G[3:6] = R @ self.G[3:6]
        self.K[0:3] = R @ self.K[0:3]
        self.K[3:6] = R @ self.K[3:6]
        self.D[0:3] = R @ self.D[0:3]
        self.D[3:6] = R @ self.D[3:6]
        self.E[0:3] = R @ self.E[0:3]
        self.E[3:6] = R @ self.E[3:6]
        self.F[0:3, :] = R @ self.F[0:3, :]
        self.F[3:6, :] = R @ self.F[3:6, :]
        return self

    def convert_to_summed(self) -> "BodySummedDynEquation":
        eq = BodySummedDynEquation(None, self.nx, self.nu)
        eq.M[:, :] = self.M
        eq.C[:] = self.C
        eq.G[:] = self.G
        eq.K[:] = self.K
        eq.D[:] = self.D
        eq.E[:] = self.E
        eq.F[:, :] = self.F
        return eq


class BodySummedDynEquation(MechanicalDynEquation):
    joint: Joint | None

    def __init__(self, joint: Joint | None, nx: int, nu: int = 0) -> None:
        super().__init__(ne=6, nx=nx, nu=nu)
        self.joint = joint

    def _blank(self) -> "BodySummedDynEquation":
        result = BodySummedDynEquation(self.joint, self.nx, self.nu)
        return result


class MechanicalEquations:
    tag: str
    x: np.ndarray | None
    u: np.ndarray | None
    motcal_aug: MechanicalDynEquation | None
    motcal_aug_uncon: MechanicalDynEquation | None
    motcal_aug_con: MechanicalDynEquation | None
    con: MechanicalDynEquation | None
    motcal: MechanicalDynEquation | None
    motcmd: MechanicalDynEquation | None
    pure_dict: dict[str, BodyPureDynEquation]
    summed_fBase_dict: dict[str, BodySummedDynEquation]
    pure_body_dyneq_dict: dict[str, BodyPureDynEquation]
    summed_body_dyneq_dict: dict[str, BodySummedDynEquation]
    summed_fBase: dict[str, BodySummedDynEquation]
    body_work_dict: dict[str, BodyPureDynEquation]

    def __init__(self) -> None:
        self.tag = ""
        self.x = None
        self.u = None
        self.motcal_aug = None
        self.motcal_aug_uncon = None
        self.motcal_aug_con = None
        self.con = None
        self.motcal = None
        self.motcmd = None
        self.pure_dict = {}
        self.summed_fBase_dict = {}
        self.pure_body_dyneq_dict = self.pure_dict
        self.summed_body_dyneq_dict = {}
        self.summed_fBase = self.summed_fBase_dict
        self.body_work_dict = {}
