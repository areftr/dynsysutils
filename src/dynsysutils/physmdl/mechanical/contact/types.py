import numpy as np

from dynsysutils.enums import GeometryTypes, SurfaceContactType
from dynsysutils.physmdl.mechanical.contact.cntcforce.smoothstickslip.sensor import (
    StickSlipContactMechanicalSensor,
)
from dynsysutils.physmdl.mechanical.contact.sensor import SpatialContactSensor
from dynsysutils.physmdl.mechanical.multibody import RigidBody
from dynsysutils.utils.subfields_repr import SubfieldsReprMixin


class SphrCubeCntcData(SubfieldsReprMixin):
    cntc_sig: bool
    d_pen: np.float64
    r_cntc: np.ndarray
    r_cntc_rel_oSphr: np.ndarray
    vn_cntc_mag: np.float64
    vt_cntc_mag: np.ndarray
    vn_cntc: np.float64
    vt_cntc: np.ndarray
    v_cntc: np.ndarray
    Fn_cntc_mag: np.float64
    Ff_cntc_mag: np.float64
    Fn_cntc: np.float64
    Ff_cntc: np.ndarray
    F_cntc: np.ndarray
    mu_eff: np.float64

    def __init__(
        self,
        cntc_sig: bool,
        d_pen: np.float64,
        r_cntc: np.ndarray,
        r_cntc_rel_oSphr: np.ndarray,
        vn_cntc_mag: np.float64,
        vt_cntc_mag: np.ndarray,
        vn_cntc: np.float64,
        vt_cntc: np.ndarray,
        v_cntc: np.ndarray,
        Fn_cntc_mag: np.float64,
        Ff_cntc_mag: np.float64,
        Fn_cntc: np.float64,
        Ff_cntc: np.ndarray,
        F_cntc: np.ndarray,
        mu_eff: np.float64,
    ) -> None:
        self.cntc_sig = cntc_sig
        self.d_pen = d_pen
        self.r_cntc = r_cntc
        self.r_cntc_rel_oSphr = r_cntc_rel_oSphr
        self.vn_cntc_mag = vn_cntc_mag
        self.vt_cntc_mag = vt_cntc_mag
        self.vn_cntc = vn_cntc
        self.vt_cntc = vt_cntc
        self.v_cntc = v_cntc
        self.Fn_cntc_mag = Fn_cntc_mag
        self.Ff_cntc_mag = Ff_cntc_mag
        self.Fn_cntc = Fn_cntc
        self.Ff_cntc = Ff_cntc
        self.F_cntc = F_cntc
        self.mu_eff = mu_eff


class RigidBodyRigidBodyContact(SubfieldsReprMixin):
    body1: RigidBody | None
    body2: RigidBody | None
    sensor: SpatialContactSensor | StickSlipContactMechanicalSensor | None

    def __init__(self) -> None:
        self.body1 = None
        self.body2 = None
        self.sensor = None

    def plot_friction_characteristic(
        self,
        fig=None,
        ax=None,
        vt_span_end_coef: float = 5.0,
        windowname: str | None = None,
    ):
        raise NotImplementedError


class SphericalCubeContact(RigidBodyRigidBodyContact):
    contactType: SurfaceContactType
    contactModel: object

    def __init__(
        self,
        body1: RigidBody,
        body2: RigidBody,
        contactType: SurfaceContactType,
        contactModel: object,
        sensor: SpatialContactSensor | StickSlipContactMechanicalSensor | None = None,
    ) -> None:
        super().__init__()
        geo1 = body1.geo.type
        geo2 = body2.geo.type
        if geo1 == GeometryTypes.Spherical and geo2 == GeometryTypes.Cubic:
            self.body1 = body1
            self.body2 = body2
        elif geo1 == GeometryTypes.Cubic and geo2 == GeometryTypes.Spherical:
            self.body1 = body2
            self.body2 = body1
        else:
            raise ValueError("SphericalCubeContact needs one Spherical and one Cubic body")
        self.contactType = contactType
        self.contactModel = contactModel
        if sensor is None:
            if contactType == SurfaceContactType.SmoothStickSlip:
                sensor = StickSlipContactMechanicalSensor(name="cntc")
                print("[SphericalCubeContact] sensor set to StickSlipContactMechanicalSensor")
            else:
                sensor = SpatialContactSensor(name="cntc")
                print("[SphericalCubeContact] sensor set to SurfaceContactSensor")
        self.sensor = sensor

    def dyn_cntc(
        self,
        r_oSphr: np.ndarray,
        r_cntc_rel_oSphr: np.ndarray,
        v_oSphr: np.ndarray,
        omega_sphr: np.ndarray,
    ) -> SphrCubeCntcData:
        r_oSphr = np.asarray(r_oSphr, dtype=float).reshape(3)
        r_cntc_rel_oSphr = np.asarray(r_cntc_rel_oSphr, dtype=float).reshape(3)
        v_oSphr = np.asarray(v_oSphr, dtype=float).reshape(3)
        omega_sphr = np.asarray(omega_sphr, dtype=float).reshape(3)

        r_cntc = r_oSphr + r_cntc_rel_oSphr
        v_cntc = v_oSphr + np.cross(omega_sphr, r_cntc_rel_oSphr)
        cntc_sig = bool(r_cntc[2] < 0)
        if cntc_sig:
            d_pen = float(-r_cntc[2] * 2.0)
            vn_cntc = float(v_cntc[2])
            vt_cntc = v_cntc[:2].copy()
        else:
            d_pen = 0.0
            vn_cntc = 0.0
            vt_cntc = np.zeros(2)

        vn_cntc_mag = float(np.linalg.norm(vn_cntc))
        vt_cntc_mag = float(np.linalg.norm(vt_cntc))

        model = self.contactModel
        fn_mag, ff_mag, mu_eff = model.cal_force(d_pen, vn_cntc, vt_cntc)
        ff_cntc = model.proj_ff(ff_mag, vt_cntc)
        fn_cntc = float(fn_mag)
        F_cntc = np.concatenate([np.asarray(ff_cntc, dtype=float).reshape(-1), [fn_cntc]])

        return SphrCubeCntcData(
            cntc_sig=cntc_sig,
            r_cntc_rel_oSphr=r_cntc_rel_oSphr,
            r_cntc=r_cntc,
            d_pen=d_pen,
            vn_cntc_mag=vn_cntc_mag,
            vt_cntc_mag=vt_cntc_mag,
            vn_cntc=vn_cntc,
            vt_cntc=vt_cntc,
            v_cntc=v_cntc,
            Fn_cntc=fn_cntc,
            Ff_cntc=ff_cntc,
            mu_eff=mu_eff,
            Fn_cntc_mag=fn_mag,
            Ff_cntc_mag=ff_mag,
            F_cntc=F_cntc,
        )

    def plot_friction_characteristic(
        self,
        fig=None,
        ax=None,
        vt_span_end_coef: float = 5.0,
        windowname: str | None = None,
    ):
        import matplotlib.pyplot as plt

        if self.contactType != SurfaceContactType.SmoothStickSlip:
            raise NotImplementedError("plot_friction_characteristic requires SmoothStickSlip")
        cntc_params = self.contactModel.params
        v_crit = float(cntc_params["frictional"]["v_crit"])
        vt_mag_span = np.linspace(0.0, vt_span_end_coef * v_crit, 1003)
        if fig is None or ax is None:
            fig = plt.figure(figsize=(8, 5))
            ax = fig.add_subplot(111)
            win = windowname if windowname is not None else "Contact Friction Data:2"
            fig.suptitle(win)
            if fig.canvas.manager is not None:
                fig.canvas.manager.set_window_title(win)
            ax.grid(True)
            ax.set_title("Effective Coefficient of friction (general)")
            ax.set_ylabel(r"$\mu_{\mathrm{eff}}$")
            ax.set_xlabel(
                rf"Relative Tangential Velocity $[0,\ {vt_span_end_coef:g}\,v_{{\mathrm{{crit}}}}]$"
            )
        mu_analytic = np.asarray(self.contactModel.cal_mu_eff(vt_mag_span), dtype=float)
        ax.plot(vt_mag_span, mu_analytic, linestyle=":", linewidth=2, label="Analytic")
        ax.plot(
            vt_mag_span,
            np.full(vt_mag_span.size, cntc_params["frictional"]["mu_dynamic"]),
            linestyle=":",
            linewidth=2,
            label=r"$\mu_d$",
        )
        ax.plot(
            vt_mag_span,
            np.full(vt_mag_span.size, cntc_params["frictional"]["mu_static"]),
            linestyle=":",
            linewidth=2,
            label=r"$\mu_s$",
        )
        ax.plot(v_crit, self.contactModel.cal_mu_eff(v_crit), marker="o", linestyle="None", label=r"$v_{\mathrm{crit}}$")
        ax.legend(loc="best")
        fig.tight_layout()
        return fig, ax
