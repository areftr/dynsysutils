import numpy as np
from sciutils.linalg import cross

from dynsysutils.physmdl.mechanical.element.frame import Frame
from dynsysutils.physmdl.mechanical.mechanism.body import RigidBody
from dynsysutils.physmdl.mechanical.element.contact import Contact, ContactConf, ContactSensor
from dynsysutils.physmdl.element import SensibleComp
from dynsysutils.physmdl.sensor import Sensor
from dynsysutils.utils.subfields_repr import SubfieldsReprMixin
from beartype import beartype


@beartype
class CntcForceModel(SubfieldsReprMixin):
    def calculate_force(
        self,
        *,
        d_pen: np.float64,
        vn_mag: np.float64,
        vt_mag: np.float64,
    ) -> tuple[np.float64, np.float64, np.float64]:
        raise NotImplementedError

    def update_force(
        self,
        *,
        d_pen: np.float64,
        vn_mag: np.float64,
        vt_mag: np.float64,
    ) -> tuple[np.float64, np.float64]:
        fn_mag, ft_mag, _mu_eff = self.calculate_force(
            d_pen=d_pen,
            vn_mag=vn_mag,
            vt_mag=vt_mag,
        )
        return fn_mag, ft_mag

    def make_sensor(self, name: str) -> ContactSensor | None:
        return None


@beartype
class SpatialContactConf(ContactConf):
    sense_deriv: bool

    def __init__(self, sensed: bool = True, sense_deriv: bool = False) -> None:
        super().__init__(sensed=sensed)
        self.sense_deriv = sense_deriv


@beartype
class SpatialContact(Contact):
    conf: SpatialContactConf
    body1: RigidBody
    body2: RigidBody
    _eval__in_progress: bool
    _eval__F_cntc: np.ndarray | None
    _eval__r_cntc_rel_cBody1: np.ndarray | None
    _eval__r_cntc_rel_cBody2: np.ndarray | None
    forcemdl: CntcForceModel | None

    def __init__(
        self,
        body1: RigidBody,
        body2: RigidBody,
        forcemdl: CntcForceModel | None = None,
        uname: str = "cntc",
        sensed: bool = True,
        sense_deriv: bool = False,
    ) -> None:
        Contact.__init__(
            self,
            geo1=body1.geo,
            geo2=body2.geo,
            uname=uname,
            conf=SpatialContactConf(sensed=sensed, sense_deriv=sense_deriv),
        )
        self.body1 = body1
        self.body2 = body2
        self._eval__in_progress = False
        self._eval__F_cntc = None
        self._eval__r_cntc_rel_cBody1 = None
        self._eval__r_cntc_rel_cBody2 = None
        self.forcemdl = forcemdl
        self._use_sensor_force = False

    def gen_recdata_list(self) -> list[Sensor]:
        if not (self.conf.sensed and self.conf.sense_deriv):
            return []
        sen = ContactSensor(name=self.uname)
        if self.forcemdl is not None:
            forcemdl_sen = self.forcemdl.make_sensor(self.uname)
            if forcemdl_sen is not None:
                sen = forcemdl_sen
        sen.attach = self.uname
        return [sen]

    def update_kinematics(
        self,
        frame1: Frame | None = None,
        frame2: Frame | None = None,
    ) -> None:
        f1 = self.body1.runtime.frame if frame1 is None else frame1
        f2 = self.body2.runtime.frame if frame2 is None else frame2
        Contact.update_kinematics(self, f1, f2)

    def update_primitive(self) -> None:
        self.update_kinematics()

    def project_force(
        self,
        *,
        fn_mag: np.float64,
        ft_mag: np.float64,
        vt_mag: np.float64,
        n: np.ndarray,
        vt: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        _ = vt_mag
        n_a = np.asarray(n, dtype=np.float64).reshape(3)
        vt_a = np.asarray(vt, dtype=np.float64).reshape(3)
        Fn_cntc = -np.float64(fn_mag) * n_a
        vt_n = float(np.linalg.norm(vt_a))
        if vt_n > np.finfo(np.float64).eps:
            Ft_cntc = -vt_a / vt_n * np.float64(ft_mag)
        else:
            Ft_cntc = np.zeros(3, dtype=np.float64)
        F_cntc = Fn_cntc + Ft_cntc
        return F_cntc, Fn_cntc, Ft_cntc

    def update_force(self) -> None:
        rt = self.runtime
        n = np.asarray(rt.plane.normal, dtype=np.float64).reshape(3)
        vn_rel_mag = np.float64(float(-np.dot(rt.v_rel, n)))
        fn_mag, ft_mag = self.forcemdl.update_force(
            d_pen=np.float64(rt.d_pen),
            vn_mag=vn_rel_mag,
            vt_mag=np.float64(rt.vt_rel_mag),
        )
        F_cntc, Fn_cntc, Ft_cntc = self.project_force(
            fn_mag=fn_mag,
            ft_mag=ft_mag,
            vt_mag=np.float64(rt.vt_rel_mag),
            n=n,
            vt=np.asarray(rt.vt_rel, dtype=np.float64).reshape(3),
        )
        rt.Fn_mag = fn_mag
        rt.Ff_mag = ft_mag
        rt.Fn = Fn_cntc
        rt.Ff = Ft_cntc
        rt.F = F_cntc

    def contribute_body_wrench(self, pure_dyn_dict: dict) -> None:
        from dynsysutils.physmdl.mechanical.dynamics.common import body_com_world, body_key

        def wrench_fBody(body, F_world: np.ndarray, r_world: np.ndarray) -> np.ndarray:
            R = np.asarray(body.runtime.frame.runtime.R, dtype=np.float64).reshape(3, 3)
            F_b = R.T @ np.asarray(F_world, dtype=np.float64).reshape(3)
            r_b = R.T @ np.asarray(r_world, dtype=np.float64).reshape(3)
            result = np.concatenate([F_b, cross(r_b, F_b)])
            return result

        if self._eval__in_progress:
            F2 = np.asarray(self._eval__F_cntc, dtype=np.float64).reshape(3)
            pairs = (
                (self.body2, F2, self._eval__r_cntc_rel_cBody2),
                (self.body1, -F2, self._eval__r_cntc_rel_cBody1),
            )
        else:
            rt = self.runtime
            F = np.asarray(rt.F, dtype=np.float64).reshape(-1)
            if F.size < 3 or rt.r_cntc is None:
                return None
            F3 = F[:3]
            pairs = []
            for body, frc in ((self.body2, F3), (self.body1, -F3)):
                if body is None:
                    continue
                r = np.asarray(rt.r_cntc, dtype=np.float64).reshape(3) - body_com_world(body)
                pairs.append((body, frc, r))
        for body, frc, r in pairs:
            if body is None:
                continue
            blk = pure_dyn_dict.get(body_key(body))
            if blk is None:
                continue
            blk.E = blk.E.reshape(-1) + wrench_fBody(body, frc, r)
        return None


@beartype
def require_contact_body_sensing(cntc: SpatialContact) -> None:
    pairs = (("body1", cntc.body1), ("body2", cntc.body2))
    for role, body in pairs:
        if body is not None and float(0.0 if body.param.mass is None else body.param.mass) <= 0.0:
            continue
        missing = body is None or not bool(body.conf.sense)
        if not missing:
            slist = body.gen_recdata_list()
            sen = slist[0] if len(slist) > 0 else None
            missing = (
                sen is None
                or not sen.has_sig("org.lin.pos")
                or not sen.has_sig("org.lin.vel")
                or not sen.has_sig("org.rot.quat")
            )
        if missing:
            uname = cntc.uname or "cntc"
            raise ValueError(
                f"{uname} {role} must be sensed for translation and rotation"
            )
