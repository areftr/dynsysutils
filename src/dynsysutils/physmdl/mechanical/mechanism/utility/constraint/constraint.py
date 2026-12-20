import numpy as np

from dynsysutils.enums import ConstraintKind
from dynsysutils.physmdl.element import PhysicalElementConf, PhysicalElementParam, PhysicalElementRuntime
from dynsysutils.physmdl.mechanical.mechanical import MechanicalEntity
from dynsysutils.physmdl.mechanical.mechanism.component import MechanismComponent
from dynsysutils.physmdl.mechanical.mechanism.joint.joint import Joint
from beartype import beartype


@beartype
class ConstraintData(MechanicalEntity):
    J_cnst: np.ndarray
    Jdot_qd_cnst: np.ndarray
    lambda_cnst: np.ndarray
    g_cnst: np.ndarray | None
    active: bool
    kind: ConstraintKind
    n_aug: int
    A_qddot: np.ndarray
    A_aug_unk: np.ndarray
    b_qddot: np.ndarray
    lin_dof_indices: np.ndarray | None
    free_dof_indices: np.ndarray | None

    def __init__(
        self,
        n_cnst: int = 0,
        nDof: int = 0,
        kind: ConstraintKind = ConstraintKind.Nonholonomic,
        n_aug: int = 0,
    ) -> None:
        self.J_cnst = np.zeros((n_cnst, nDof), dtype=np.float64)
        self.Jdot_qd_cnst = np.zeros(n_cnst, dtype=np.float64)
        self.lambda_cnst = np.zeros(n_cnst, dtype=np.float64)
        self.g_cnst = None
        self.active = False
        self.kind = kind
        self.n_aug = int(n_aug) if n_aug else int(n_cnst)
        self.A_qddot = np.zeros((n_cnst, nDof), dtype=np.float64)
        self.A_aug_unk = np.zeros((n_cnst, self.n_aug), dtype=np.float64)
        self.b_qddot = np.zeros(n_cnst, dtype=np.float64)
        self.lin_dof_indices = None
        self.free_dof_indices = None


@beartype
class ConstraintConf(PhysicalElementConf):
    n_cnst: int
    nDof: int
    n_aug: int
    enabled: bool
    kind: ConstraintKind
    np_constrained: int
    nv_constrained: int

    def __init__(
        self,
        n_cnst: int = 0,
        nDof: int = 0,
        n_aug: int | None = None,
        enabled: bool = True,
        kind: ConstraintKind = ConstraintKind.Nonholonomic,
        np_constrained: int = 0,
        nv_constrained: int = 0,
    ) -> None:
        self.n_cnst = int(n_cnst)
        self.nDof = int(nDof)
        self.n_aug = int(n_cnst) if n_aug is None else int(n_aug)
        self.enabled = bool(enabled)
        self.kind = kind
        self.np_constrained = int(np_constrained)
        self.nv_constrained = int(nv_constrained)


@beartype
class ConstraintParam(PhysicalElementParam):
    pass


@beartype
class ConstraintRuntime(PhysicalElementRuntime):
    eq: "dynsysutils.physmdl.mechanical.dynamics.equation.MechanicalDynEquation"
    A_p_constraint: np.ndarray
    A_v_constraint: np.ndarray
    l: np.ndarray

    def __init__(
        self,
        eq: "dynsysutils.physmdl.mechanical.dynamics.equation.MechanicalDynEquation",
        A_p_constraint: np.ndarray | None = None,
        A_v_constraint: np.ndarray | None = None,
        l: np.ndarray | None = None,
    ) -> None:
        self.eq = eq
        self.A_p_constraint = np.zeros((0, 0), dtype=np.float64) if A_p_constraint is None else A_p_constraint
        self.A_v_constraint = np.zeros((0, 0), dtype=np.float64) if A_v_constraint is None else A_v_constraint
        self.l = np.zeros(0, dtype=np.float64) if l is None else l


@beartype
class ConstraintComp(MechanismComponent):
    conf: ConstraintConf
    param: ConstraintParam
    runtime: ConstraintRuntime
    name: str | None
    joint: Joint
    related_joints: list[Joint]
    aug_sol_indices: np.ndarray
    constrained__coor: np.ndarray
    q_p_constrained__coor: np.ndarray
    q_v_constrained__coor: np.ndarray
    q_v_motcal__coor: np.ndarray
    qdot_p_constrained__coor: np.ndarray
    qdot_v_constrained__coor: np.ndarray

    def __init__(
        self,
        joint: Joint,
        name: str | None = None,
        n_cnst: int = 0,
        nDof: int = 0,
        enabled: bool = True,
        kind: ConstraintKind = ConstraintKind.Nonholonomic,
        n_aug: int | None = None,
        conf: ConstraintConf | None = None,
        param: ConstraintParam | None = None,
        runtime: ConstraintRuntime | None = None,
    ) -> None:
        uname = "constraint" if name is None else str(name)
        MechanismComponent.__init__(self, uname=uname)
        self.name = name
        self.joint = joint
        self.related_joints = []
        self.conf = (
            ConstraintConf(
                n_cnst=n_cnst,
                nDof=nDof,
                n_aug=n_aug,
                enabled=enabled,
                kind=kind,
            )
            if conf is None
            else conf
        )
        self.param = ConstraintParam() if param is None else param
        from dynsysutils.physmdl.mechanical.dynamics.equation import MechanicalDynEquation
        self.runtime = (
            ConstraintRuntime(
                eq=MechanicalDynEquation(ne=int(self.conf.n_cnst), nx=int(joint.conf.nv_motcal)),
            )
            if runtime is None
            else runtime
        )
        self.aug_sol_indices = np.zeros(0, dtype=np.int64)
        self.constrained__coor = np.zeros(0, dtype=np.int64)
        self.q_p_constrained__coor = np.zeros(0, dtype=np.int64)
        self.q_v_constrained__coor = np.zeros(0, dtype=np.int64)
        self.q_v_motcal__coor = np.zeros(0, dtype=np.int64)
        self.qdot_p_constrained__coor = np.zeros(0, dtype=np.int64)
        self.qdot_v_constrained__coor = np.zeros(0, dtype=np.int64)

    def configure(self) -> None:
        jnt = self.joint
        n_v = int(self.conf.nv_constrained) if self.conf.nv_constrained > 0 else int(self.conf.n_cnst)
        jnt.conf.q_v_motcal_con__coor = jnt.conf.q_v_motcal__coor[:n_v]
        jnt.conf.q_v_motcal_uncon__coor = jnt.conf.q_v_motcal__coor[n_v:]
        jnt.conf.nv_motcal_con = int(jnt.conf.q_v_motcal_con__coor.size)
        jnt.conf.nv_motcal_uncon = int(jnt.conf.q_v_motcal_uncon__coor.size)
        n_p = int(self.conf.np_constrained)
        jnt.conf.q_p_motcal_con__coor = jnt.conf.q_p_motcal__coor[:n_p]
        jnt.conf.q_p_motcal_uncon__coor = jnt.conf.q_p_motcal__coor[n_p:]
        jnt.conf.np_motcal_con = int(jnt.conf.q_p_motcal_con__coor.size)
        jnt.conf.np_motcal_uncon = int(jnt.conf.q_p_motcal_uncon__coor.size)
        jnt.conf.dof_motcal_con = list(jnt.conf.dof_motcal)[:n_v]
        jnt.conf.dof_motcal_uncon = list(jnt.conf.dof_motcal)[n_v:]
        jnt.conf.constrained_dof = np.zeros(6, dtype=bool)
        for i in jnt.conf.dof_motcal_con:
            jnt.conf.constrained_dof[int(i)] = True
        self.q_v_constrained__coor = jnt.conf.q_v_motcal_con__coor
        self.qdot_v_constrained__coor = jnt.conf.q_v_motcal_con__coor
        self.q_p_constrained__coor = jnt.conf.q_p_motcal_con__coor
        self.qdot_p_constrained__coor = jnt.conf.q_p_motcal_con__coor
        self.constrained__coor = jnt.conf.q_v_motcal_con__coor

    def create_equation(
        self,
        nx: int,
        nu: int,
    ) -> "dynsysutils.physmdl.mechanical.dynamics.equation.MechanicalDynEquation":
        from dynsysutils.physmdl.mechanical.dynamics.equation import MechanicalDynEquation
        eq = MechanicalDynEquation(ne=self.conf.n_cnst, nx=nx, nu=nu)
        self.runtime.eq = eq
        return eq

    def update_primitive(self) -> None:
        return None

    def calculate_jacobian(self, q: np.ndarray, qd: np.ndarray) -> ConstraintData:
        data = ConstraintData(
            n_cnst=self.conf.n_cnst,
            nDof=self.conf.nDof,
            kind=self.conf.kind,
            n_aug=self.conf.n_aug,
        )
        data.active = self.conf.enabled
        return data

    def qddot_relation(self, q: np.ndarray, qd: np.ndarray) -> ConstraintData:
        """Acceleration-level relation A_qddot qddot = b_qddot (+ A_aug lambda for nonholonomic)."""
        data = self.calculate_jacobian(q, qd)
        data.A_qddot = data.J_cnst.copy()
        data.b_qddot = -np.asarray(data.Jdot_qd_cnst, dtype=np.float64).reshape(-1)
        if self.conf.kind == ConstraintKind.Nonholonomic and self.conf.n_aug > 0:
            data.A_aug_unk = np.eye(self.conf.n_cnst, self.conf.n_aug, dtype=np.float64)
        return data

    def apply_to_initcond(self, q: np.ndarray, qd: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        q_out = np.asarray(q, dtype=np.float64).reshape(-1).copy()
        qd_out = np.asarray(qd, dtype=np.float64).reshape(-1).copy()
        return q_out, qd_out

    def apply_dyneq_sol(self, l: np.ndarray) -> None:
        self.runtime.l = l[self.aug_sol_indices]
        return None

    def mark_constrained_dofs(self) -> None:
        return None

    def check_state(self, tol: float = 1e-6) -> None:
        _ = tol
        return None


@beartype
class JointDofConstraint(ConstraintComp):
    """Constraint relating selected DoFs of two joints (acceleration-level for nonholonomic)."""

    joint1: Joint
    joint2: Joint | None
    dof_mask1: np.ndarray
    dof_mask2: np.ndarray

    def __init__(
        self,
        joint1: Joint,
        joint2: Joint | None = None,
        dof_mask1: np.ndarray | None = None,
        dof_mask2: np.ndarray | None = None,
        name: str | None = None,
        n_cnst: int = 0,
        nDof: int = 0,
        enabled: bool = True,
        kind: ConstraintKind = ConstraintKind.Nonholonomic,
        n_aug: int | None = None,
    ) -> None:
        super().__init__(
            joint=joint1,
            name=name,
            n_cnst=n_cnst,
            nDof=nDof,
            enabled=enabled,
            kind=kind,
            n_aug=n_aug,
        )
        self.joint1 = joint1
        self.joint2 = joint2
        if joint2 is not None:
            self.related_joints = [joint2]
        if dof_mask1 is None:
            self.dof_mask1 = np.zeros(6, dtype=bool)
        else:
            self.dof_mask1 = np.asarray(dof_mask1, dtype=bool).reshape(6)
        if dof_mask2 is None:
            self.dof_mask2 = np.zeros(6, dtype=bool)
        else:
            self.dof_mask2 = np.asarray(dof_mask2, dtype=bool).reshape(6)
        self.mark_constrained_dofs()

    def mark_constrained_dofs(self) -> None:
        self.joint1.conf.constrained_dof = np.logical_or(self.joint1.conf.constrained_dof, self.dof_mask1)
        if self.joint2 is not None:
            self.joint2.conf.constrained_dof = np.logical_or(self.joint2.conf.constrained_dof, self.dof_mask2)
