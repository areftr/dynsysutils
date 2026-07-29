from __future__ import annotations

import numpy as np

from dynsysutils.physmdl.mechanical.mechanical import MechanicalModelComponent


class JointInternal(MechanicalModelComponent):
    k: np.float64 | None
    c: np.float64 | None

    def __init__(self, k: float | None = None, c: float | None = None) -> None:
        self.k = None if k is None else np.float64(k)
        self.c = None if c is None else np.float64(c)


class JointInitCond(MechanicalModelComponent):
    pos: np.ndarray | None
    vel: np.ndarray | None

    def __init__(
        self,
        pos: np.ndarray | None = None,
        vel: np.ndarray | None = None,
    ) -> None:
        self.pos = None if pos is None else np.asarray(pos, dtype=np.float64).reshape(-1)
        self.vel = None if vel is None else np.asarray(vel, dtype=np.float64).reshape(-1)


class Joint(MechanicalModelComponent):
    name: str | None
    id: int | None
    nDof: int
    dof: np.ndarray
    actuated: bool
    sensed: bool
    initcond: JointInitCond
    internal: JointInternal
    r_o_rel_prnt_fPrnt: np.ndarray | None
    R_rel_prnt_fPrnt: np.ndarray | None
    id_prnt: int | None
    id_chld: int | None

    def __init__(
        self,
        name: str | None = None,
        id: int | None = None,
        nDof: int = 0,
        dof: np.ndarray | None = None,
        actuated: bool = False,
        sensed: bool = False,
        initcond: JointInitCond | None = None,
        internal: JointInternal | None = None,
        r_o_rel_prnt_fPrnt: np.ndarray | None = None,
        R_rel_prnt_fPrnt: np.ndarray | None = None,
        id_prnt: int | None = None,
        id_chld: int | None = None,
    ) -> None:
        self.name = name
        self.id = None if id is None else int(id)
        self.nDof = int(nDof)
        if dof is None:
            self.dof = np.zeros(6, dtype=bool)
        else:
            self.dof = np.asarray(dof, dtype=bool).reshape(6)
        self.actuated = bool(actuated)
        self.sensed = bool(sensed)
        self.initcond = JointInitCond() if initcond is None else initcond
        self.internal = JointInternal() if internal is None else internal
        self.r_o_rel_prnt_fPrnt = None if r_o_rel_prnt_fPrnt is None else np.asarray(
            r_o_rel_prnt_fPrnt, dtype=np.float64,
        ).reshape(3)
        self.R_rel_prnt_fPrnt = None if R_rel_prnt_fPrnt is None else np.asarray(
            R_rel_prnt_fPrnt, dtype=np.float64,
        ).reshape(3, 3)
        self.id_prnt = None if id_prnt is None else int(id_prnt)
        self.id_chld = None if id_chld is None else int(id_chld)


class SphericalJoint(Joint):
    def __init__(
        self,
        name: str | None = None,
        id: int | None = None,
        actuated: bool = False,
        sensed: bool = True,
        initcond: JointInitCond | None = None,
        internal: JointInternal | None = None,
        r_o_rel_prnt_fPrnt: np.ndarray | None = None,
        R_rel_prnt_fPrnt: np.ndarray | None = None,
        id_prnt: int | None = None,
        id_chld: int | None = None,
    ) -> None:
        dof = np.array([False, False, False, True, True, True], dtype=bool)
        super().__init__(
            name=name,
            id=id,
            nDof=3,
            dof=dof,
            actuated=actuated,
            sensed=sensed,
            initcond=initcond,
            internal=internal,
            r_o_rel_prnt_fPrnt=r_o_rel_prnt_fPrnt,
            R_rel_prnt_fPrnt=R_rel_prnt_fPrnt,
            id_prnt=id_prnt,
            id_chld=id_chld,
        )


class RevoluteJoint(Joint):
    free_axis_index: int

    def __init__(
        self,
        free_axis_index: int = 0,
        name: str | None = None,
        id: int | None = None,
        actuated: bool = True,
        sensed: bool = True,
        initcond: JointInitCond | None = None,
        internal: JointInternal | None = None,
        r_o_rel_prnt_fPrnt: np.ndarray | None = None,
        R_rel_prnt_fPrnt: np.ndarray | None = None,
        id_prnt: int | None = None,
        id_chld: int | None = None,
    ) -> None:
        axis = int(free_axis_index)
        if axis < 0 or axis > 2:
            raise ValueError("RevoluteJoint free_axis_index must be in {0,1,2}")
        dof = np.zeros(6, dtype=bool)
        dof[3 + axis] = True
        super().__init__(
            name=name,
            id=id,
            nDof=1,
            dof=dof,
            actuated=actuated,
            sensed=sensed,
            initcond=initcond,
            internal=internal,
            r_o_rel_prnt_fPrnt=r_o_rel_prnt_fPrnt,
            R_rel_prnt_fPrnt=R_rel_prnt_fPrnt,
            id_prnt=id_prnt,
            id_chld=id_chld,
        )
        self.free_axis_index = axis


class PrismaticJoint(Joint):
    free_axis_index: int

    def __init__(
        self,
        free_axis_index: int = 0,
        name: str | None = None,
        id: int | None = None,
        actuated: bool = True,
        sensed: bool = True,
        initcond: JointInitCond | None = None,
        internal: JointInternal | None = None,
        r_o_rel_prnt_fPrnt: np.ndarray | None = None,
        R_rel_prnt_fPrnt: np.ndarray | None = None,
        id_prnt: int | None = None,
        id_chld: int | None = None,
    ) -> None:
        axis = int(free_axis_index)
        if axis < 0 or axis > 2:
            raise ValueError("PrismaticJoint free_axis_index must be in {0,1,2}")
        dof = np.zeros(6, dtype=bool)
        dof[axis] = True
        super().__init__(
            name=name,
            id=id,
            nDof=1,
            dof=dof,
            actuated=actuated,
            sensed=sensed,
            initcond=initcond,
            internal=internal,
            r_o_rel_prnt_fPrnt=r_o_rel_prnt_fPrnt,
            R_rel_prnt_fPrnt=R_rel_prnt_fPrnt,
            id_prnt=id_prnt,
            id_chld=id_chld,
        )
        self.free_axis_index = axis


class WeldJoint(Joint):
    def __init__(
        self,
        name: str | None = None,
        id: int | None = None,
        actuated: bool = False,
        sensed: bool = False,
        initcond: JointInitCond | None = None,
        internal: JointInternal | None = None,
        r_o_rel_prnt_fPrnt: np.ndarray | None = None,
        R_rel_prnt_fPrnt: np.ndarray | None = None,
        id_prnt: int | None = None,
        id_chld: int | None = None,
    ) -> None:
        super().__init__(
            name=name,
            id=id,
            nDof=0,
            dof=np.zeros(6, dtype=bool),
            actuated=actuated,
            sensed=sensed,
            initcond=initcond,
            internal=internal,
            r_o_rel_prnt_fPrnt=r_o_rel_prnt_fPrnt,
            R_rel_prnt_fPrnt=R_rel_prnt_fPrnt,
            id_prnt=id_prnt,
            id_chld=id_chld,
        )


class FreeJoint(Joint):
    def __init__(
        self,
        name: str | None = None,
        id: int | None = None,
        actuated: bool = False,
        sensed: bool = True,
        initcond: JointInitCond | None = None,
        internal: JointInternal | None = None,
        r_o_rel_prnt_fPrnt: np.ndarray | None = None,
        R_rel_prnt_fPrnt: np.ndarray | None = None,
        id_prnt: int | None = None,
        id_chld: int | None = None,
    ) -> None:
        super().__init__(
            name=name,
            id=id,
            nDof=6,
            dof=np.ones(6, dtype=bool),
            actuated=actuated,
            sensed=sensed,
            initcond=initcond,
            internal=internal,
            r_o_rel_prnt_fPrnt=r_o_rel_prnt_fPrnt,
            R_rel_prnt_fPrnt=R_rel_prnt_fPrnt,
            id_prnt=id_prnt,
            id_chld=id_chld,
        )
