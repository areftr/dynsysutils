import numpy as np

from dynsysutils.enums import ConstraintKind
from dynsysutils.physmdl.mechanical.mechanism.utility.constraint.constraint import (
    ConstraintComp,
    ConstraintConf,
    ConstraintParam,
    ConstraintRuntime,
)
from dynsysutils.physmdl.mechanical.element.contact import (
    Contact,
    ContactConf,
    ContactParam,
    ContactRuntime,
)
from dynsysutils.physmdl.mechanical.mechanism.body import RigidBody
from dynsysutils.physmdl.mechanical.mechanism.body.cubic import CubicBody
from dynsysutils.physmdl.mechanical.mechanism.body.spherical import SphericalBody
from dynsysutils.physmdl.mechanical.mechanism.joint.cartesian import CartesianJoint
from dynsysutils.physmdl.mechanical.mechanism.joint.free import FreeJoint
from dynsysutils.physmdl.mechanical.mechanism.joint.joint import Joint
from dynsysutils.physmdl.mechanical.mechanism.joint.spherical import SphericalJoint
from dynsysutils.physmdl.mechanical.mechanism.utility.transformation import (
    Transformation,
    TransformationParam,
)
from sciutils.geometry.plane import Plane
from sciutils.linalg import cross
from beartype import beartype


@beartype
class IdealRotationConf(ConstraintConf, ContactConf):
    def __init__(
        self,
        n_cnst: int = 0,
        nDof: int = 0,
        n_aug: int | None = None,
        enabled: bool = True,
        kind: ConstraintKind = ConstraintKind.Holonomic,
        np_constrained: int = 0,
        nv_constrained: int = 0,
        sensed: bool = False,
    ) -> None:
        ConstraintConf.__init__(
            self,
            n_cnst=n_cnst,
            nDof=nDof,
            n_aug=n_aug,
            enabled=enabled,
            kind=kind,
            np_constrained=np_constrained,
            nv_constrained=nv_constrained,
        )
        ContactConf.__init__(self, sensed=sensed)


@beartype
class IdealRotationParam(ConstraintParam, ContactParam):
    r_cntc_rel_oBody1_fBody1: np.ndarray
    axis_rot_fBody1: np.ndarray
    rad: np.float64

    def __init__(
        self,
        r_cntc_rel_oBody1_fBody1: np.ndarray | None = None,
        axis_rot_fBody1: np.ndarray | None = None,
        rad: float | None = None,
    ) -> None:
        if r_cntc_rel_oBody1_fBody1 is None:
            r0 = np.array([0.0, 0.0, -1.0], dtype=np.float64)
        else:
            r0 = np.asarray(r_cntc_rel_oBody1_fBody1, dtype=np.float64).reshape(3)
        self.r_cntc_rel_oBody1_fBody1 = r0
        self.axis_rot_fBody1 = (
            np.array([0.0, 1.0, 0.0], dtype=np.float64)
            if axis_rot_fBody1 is None
            else np.asarray(axis_rot_fBody1, dtype=np.float64).reshape(3)
        )
        if rad is None:
            self.rad = np.float64(abs(float(r0[2]))) if abs(float(r0[2])) > 0 else np.float64(1.0)
        else:
            self.rad = np.float64(rad)


@beartype
class IdealRotationRuntime(ConstraintRuntime, ContactRuntime):
    def __init__(
        self,
        eq: "dynsysutils.physmdl.mechanical.dynamics.equation.MechanicalDynEquation",
        A_p_constraint: np.ndarray | None = None,
        A_v_constraint: np.ndarray | None = None,
        l: np.ndarray | None = None,
    ) -> None:
        ConstraintRuntime.__init__(
            self,
            eq=eq,
            A_p_constraint=A_p_constraint,
            A_v_constraint=A_v_constraint,
            l=l,
        )
        ContactRuntime.__init__(self)


@beartype
class IdealRotationConstraint(Contact, ConstraintComp):
    conf: IdealRotationConf
    param: IdealRotationParam
    runtime: IdealRotationRuntime
    body1: RigidBody
    body2: RigidBody

    def __init__(
        self,
        body1: RigidBody,
        body2: RigidBody,
        joint: Joint | None = None,
        name: str | None = None,
        r_cntc_rel_oBody1_fBody1: np.ndarray | None = None,
        axis_rot_fBody1: np.ndarray | None = None,
        n_cnst: int = 0,
        nDof: int = 0,
        enabled: bool = True,
        rad: float | None = None,
        sensed: bool = False,
        sense_deriv: bool = False,
    ) -> None:
        _ = sensed
        cname = name if name is not None else "ideal_rotation"
        if not isinstance(body1, RigidBody) or not isinstance(body2, SphericalBody):
            raise TypeError("for now only this type of ideal rotation is implemented")
        ir_param = IdealRotationParam(
            r_cntc_rel_oBody1_fBody1=r_cntc_rel_oBody1_fBody1,
            axis_rot_fBody1=axis_rot_fBody1,
            rad=rad,
        )
        ir_conf = IdealRotationConf(
            n_cnst=n_cnst,
            nDof=nDof,
            enabled=enabled,
            kind=ConstraintKind.Holonomic,
            np_constrained=0,
            nv_constrained=int(n_cnst),
            sensed=False,
        )
        z_surf = abs(float(ir_param.r_cntc_rel_oBody1_fBody1[2]))
        if isinstance(body1, CubicBody) and body1.dim is not None:
            z_surf = float(body1.dim[2]) * 0.5
        self.xf_surf = Transformation(
            uname=f"{cname}_xf_surf",
            param=TransformationParam(
                r_rel_prnt_fPrnt=np.array([0.0, 0.0, z_surf], dtype=np.float64)
            ),
        )
        self.cartesian = CartesianJoint(
            uname="sjnt_cart",
            sensed=True,
            sense_deriv=sense_deriv,
        )
        self.xf_z = Transformation(
            uname=f"{cname}_xf_z",
            param=TransformationParam(
                r_rel_prnt_fPrnt=np.array([0.0, 0.0, float(ir_param.rad)], dtype=np.float64)
            ),
        )
        self.spherical = SphericalJoint(
            uname="sjnt_sphr",
            sensed=True,
            sense_deriv=sense_deriv,
        )
        if joint is None:
            joint = self.cartesian
        if not isinstance(joint, (CartesianJoint, FreeJoint)):
            raise ValueError(
                "IdealRotationConstraint constrained joint is cartesian "
                "(sphrrbt may pass the existing FreeJoint)"
            )
        from dynsysutils.physmdl.mechanical.dynamics.equation import MechanicalDynEquation
        ir_runtime = IdealRotationRuntime(
            eq=MechanicalDynEquation(ne=int(n_cnst), nx=int(joint.conf.nv_motcal)),
            A_p_constraint=np.zeros((0, 0), dtype=np.float64),
            A_v_constraint=np.zeros((int(n_cnst), 0), dtype=np.float64),
        )
        Contact.__init__(
            self,
            geo1=body1.geo,
            geo2=body2.geo,
            uname=cname,
            sensed=False,
            conf=ir_conf,
            param=ir_param,
            runtime=ir_runtime,
        )
        self.body1 = body1
        self.body2 = body2
        ConstraintComp.__init__(
            self,
            joint=joint,
            name=cname,
            n_cnst=n_cnst,
            nDof=nDof,
            enabled=enabled,
            kind=ConstraintKind.Holonomic,
            conf=ir_conf,
            param=ir_param,
            runtime=ir_runtime,
        )
        self.uname = cname
        self.name = cname
        self.related_joints = [self.spherical]
        self.mark_constrained_dofs()

    def owned_unames(self) -> set[str]:
        result = {
            self.xf_surf.uname,
            self.cartesian.uname,
            self.xf_z.uname,
            self.spherical.uname,
            self.joint.uname,
        }
        return result

    def wire_chain(self) -> None:
        from dynsysutils.physmdl.mechanical.element.frame import Frame

        f_surf = Frame(uname=f"{self.uname}_fSurf")
        self.xf_surf.connect_B(self.body1.runtime.frame)
        self.body1.register_child(self.xf_surf.uname)
        self.xf_surf.connect_F(f_surf)
        self.cartesian.connect_B(f_surf)
        self.xf_surf.register_child(self.cartesian.uname)
        f_cart = Frame(uname=f"{self.uname}_fCart")
        self.cartesian.connect_F(f_cart)
        self.xf_z.connect_B(f_cart)
        self.cartesian.register_child(self.xf_z.uname)
        f_origin = Frame(uname=f"{self.uname}_fOrigin")
        self.xf_z.connect_F(f_origin)
        self.spherical.connect_B(f_origin)
        self.xf_z.register_child(self.spherical.uname)
        self.spherical.connect_F(self.body2.runtime.frame)

    def mark_constrained_dofs(self) -> None:
        self.cartesian.conf.sensed = True
        self.spherical.conf.sensed = True
        self.joint.conf.constrained_dof[0:3] = True
        self.related_joints = [self.spherical]
        for rel in self.related_joints:
            rel.conf.need_acc_port = True

    def configure(self) -> None:
        self.mark_constrained_dofs()
        self.conf.nv_constrained = int(self.conf.n_cnst)
        ConstraintComp.configure(self)

    def create_equation(
        self,
        nx: int,
        nu: int,
    ) -> "dynsysutils.physmdl.mechanical.dynamics.equation.MechanicalDynEquation":
        from dynsysutils.physmdl.mechanical.dynamics.equation import MechanicalDynEquation
        from dynsysutils.utils.t1_t2 import T1_fun

        eq = MechanicalDynEquation(ne=self.conf.n_cnst, nx=nx, nu=nu)
        r = np.array([0.0, 0.0, -float(self.param.rad)], dtype=np.float64)
        eq.M[:, self.q_v_constrained__coor] = np.eye(3, dtype=np.float64)
        eq.M[:, self.spherical.conf.q_v_motcal__coor] = -T1_fun(r)
        self.runtime.eq = eq
        return eq

    def update_primitive(self) -> None:
        self.update_kinematics()

    def update_kinematics(self, frame1=None, frame2=None) -> None:
        _ = frame1
        st = self.body2.runtime.frame if frame2 is None else frame2
        r_o = np.asarray(st.runtime.r_o, dtype=np.float64).reshape(3)
        v_o = np.asarray(st.runtime.v_o, dtype=np.float64).reshape(3)
        omega = np.asarray(st.runtime.omega, dtype=np.float64).reshape(3)
        rad = float(self.param.rad)
        r_cntc_rel = np.array([0.0, 0.0, -rad], dtype=np.float64)
        r_cntc = r_o + r_cntc_rel
        v_cntc = v_o + cross(omega, r_cntc_rel)
        n = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        plane = Plane(normal=n, origin=r_cntc.copy())
        rt = self.runtime
        rt.cntc_sig = True
        rt.d_pen = np.float64(0.0)
        rt.plane = plane
        rt.r_cntc = r_cntc.copy()
        rt.v_rel = v_cntc.copy()
        rt.vn_rel = np.array([0.0, 0.0, float(v_cntc[2])], dtype=np.float64)
        rt.vt_rel = np.array([float(v_cntc[0]), float(v_cntc[1]), 0.0], dtype=np.float64)
        rt.vn_rel_mag = np.float64(np.linalg.norm(rt.vn_rel))
        rt.vt_rel_mag = np.float64(np.linalg.norm(rt.vt_rel))

    def calculate(self) -> None:
        self.update_kinematics()

    def check_state(self, tol: float = 1e-6) -> None:
        if not self.conf.enabled:
            return None
        v_err = float(np.linalg.norm(self.runtime.v_rel))
        if v_err > tol:
            raise ValueError(
                f"IdealRotationConstraint {self.uname!r} velocity constraint violated: "
                f"||v_rel||={v_err:.3e} > tol={tol:.3e}, v_rel={self.runtime.v_rel}"
            )
        z_err = abs(float(self.joint.runtime.motion.q.reshape(-1)[2]))
        if z_err > tol:
            raise ValueError(
                f"IdealRotationConstraint {self.uname!r} position constraint violated: "
                f"|z|={z_err:.3e} > tol={tol:.3e}"
            )

    def set_contact_force(self, F_cntc: np.ndarray) -> None:
        F = np.asarray(F_cntc, dtype=np.float64).reshape(3)
        rt = self.runtime
        if rt.plane is None:
            n = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        else:
            n = rt.plane.normal
        Fn = float(np.dot(F, n)) * n
        Ff = F - Fn
        rt.F = F.copy()
        rt.Fn = Fn.copy()
        rt.Ff = Ff.copy()
        rt.Fn_mag = np.float64(np.linalg.norm(Fn))
        rt.Ff_mag = np.float64(np.linalg.norm(Ff))
