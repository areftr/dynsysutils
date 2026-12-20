from collections.abc import Callable

import numpy as np
from sciutils.linalg import cross

from dynsysutils.datalib.runrec import RunRec
from dynsysutils.enums import PrintMode
from dynsysutils.datalib.utils.runrec_utils import (
    fmt_cmp_block,
    fmt_max_cell,
    fmt_tol_num,
    format_ascii_table,
    print_major_banner,
)
from dynsysutils.physmdl.mechanical.mechanism.joint.cartesian import CartesianJoint
from dynsysutils.physmdl.mechanical.mechanism.joint.free import FreeJoint
from dynsysutils.physmdl.mechanical.mechanism.joint.gimbal import GimbalJoint
from dynsysutils.physmdl.mechanical.mechanism.joint.joint import Joint
from dynsysutils.physmdl.mechanical.mechanism.joint.prismatic import PrismaticJoint
from dynsysutils.physmdl.mechanical.mechanism.joint.revolute import RevoluteJoint
from dynsysutils.physmdl.mechanical.mechanism.joint.spherical import SphericalJoint
from dynsysutils.physmdl.mechanical.mechanism.utility.spatialcontact.spatialcontact import (
    SpatialContact,
)

NdArray = np.ndarray


def set_state_by_sen(
    mdl,
    recdata: RunRec,
    i_step: int | None = None,
) -> np.ndarray:
    if i_step is None:
        i = int(recdata.timespan.size) - 1
    else:
        i = int(i_step)
    x = np.zeros(mdl.n, dtype=np.float64)
    n_p = mdl.np
    for uname, indices in mdl.map_comp_to_x.items():
        jnt = mdl.comp_dict[uname]
        if not isinstance(jnt, Joint):
            continue
        if uname not in recdata.plnt:
            continue
        sen = recdata.plnt[uname]
        paths = mdl.map_sensor_to_path.get(uname, {})
        if isinstance(jnt, RevoluteJoint):
            theta_path = paths.get("theta", "kin.theta")
            omega_path = paths.get("omega", "kin.omega")
            theta = float(np.asarray(sen.get_sig(theta_path).data[i], dtype=np.float64).reshape(-1)[0])
            omega = float(np.asarray(sen.get_sig(omega_path).data[i], dtype=np.float64).reshape(-1)[0])
            if jnt.conf.q_p_state__coor.size > 0:
                x[jnt.conf.q_p_state__coor[0]] = theta
            if jnt.conf.q_v_state__coor.size > 0:
                x[jnt.conf.q_v_state__coor[0]] = omega
        elif isinstance(jnt, PrismaticJoint):
            pos_path = paths.get("pos", "kin.pos")
            vel_path = paths.get("vel", "kin.vel")
            pos_arr = np.asarray(sen.get_sig(pos_path).data[i], dtype=np.float64).reshape(-1)
            vel_arr = np.asarray(sen.get_sig(vel_path).data[i], dtype=np.float64).reshape(-1)
            axis = int(jnt.param.free_axis_index)
            pos = float(pos_arr[axis] if pos_arr.size > axis else pos_arr[0])
            vel = float(vel_arr[axis] if vel_arr.size > axis else vel_arr[0])
            if jnt.conf.q_p_state__coor.size > 0:
                x[jnt.conf.q_p_state__coor[0]] = pos
            if jnt.conf.q_v_state__coor.size > 0:
                x[jnt.conf.q_v_state__coor[0]] = vel
        elif isinstance(jnt, CartesianJoint):
            pos_path = paths.get("pos", "kin.pos")
            vel_path = paths.get("vel", "kin.vel")
            pos_arr = np.asarray(sen.get_sig(pos_path).data[i], dtype=np.float64).reshape(-1)
            vel_arr = np.asarray(sen.get_sig(vel_path).data[i], dtype=np.float64).reshape(-1)
            n_p = min(int(jnt.conf.q_p_state__coor.size), int(pos_arr.size))
            n_v = min(int(jnt.conf.q_v_state__coor.size), int(vel_arr.size))
            x[jnt.conf.q_p_state__coor[:n_p]] = pos_arr[:n_p]
            x[jnt.conf.q_v_state__coor[:n_v]] = vel_arr[:n_v]
        elif isinstance(jnt, SphericalJoint):
            quat_path = paths.get("quat", "kin.quat")
            omega_path = paths.get("omega", "kin.omega")
            quat = np.asarray(sen.get_sig(quat_path).data[i], dtype=np.float64).reshape(-1)
            omega = np.asarray(sen.get_sig(omega_path).data[i], dtype=np.float64).reshape(-1)
            n_p = min(int(jnt.conf.q_p_state__coor.size), int(quat.size))
            n_v = min(int(jnt.conf.q_v_state__coor.size), int(omega.size))
            x[jnt.conf.q_p_state__coor[:n_p]] = quat[:n_p]
            x[jnt.conf.q_v_state__coor[:n_v]] = omega[:n_v]
        else:
            _ = indices
            _ = n_p
    if hasattr(mdl, "_set_time") and recdata.timespan is not None and i < len(recdata.timespan):
        mdl.runtime.time = np.float64(recdata.timespan[i])
    mdl._update_primitive(x, np.zeros(int(mdl.nu), dtype=np.float64))
    mdl._update_external()
    mdl._create_equations()
    return x


def _body_org_recorder(recdata: RunRec, body_uname: str):
    keys = [f"{body_uname}_sen", f"{body_uname}_org", body_uname]
    if body_uname == "sphere":
        keys = ["sphr", "sphr_sen", "sphere_sen", "sphere"] + keys
    for key in keys:
        if key in recdata.plnt:
            return recdata.plnt[key]
    return None


def _body_display_name(body_uname: str) -> str:
    if body_uname == "sphere":
        return "sphr"
    return body_uname


def _sig_vec(sen, paths: tuple[str, ...], i: int) -> np.ndarray | None:
    for path in paths:
        if not sen.has_sig(path):
            continue
        arr = np.asarray(sen.get_sig(path).data[i, :], dtype=np.float64).reshape(-1)
        if arr.size == 0 or np.any(np.isnan(arr)):
            return None
        result = arr
        return result
    return None


def _sig_scalar(sen, path: str, i: int) -> float | None:
    if not sen.has_sig(path):
        return None
    arr = np.asarray(sen.get_sig(path).data[i], dtype=np.float64).reshape(-1)
    if arr.size == 0 or np.any(np.isnan(arr)):
        return None
    result = float(arr[0])
    return result


def evaluate_kinematics(
    mdl,
    recdata: RunRec,
    i: int,
    tol: float,
) -> tuple[dict[str, float], dict[str, str], dict[str, np.ndarray]]:
    """Compare recorded body org kinematics to live frames at step ``i``.

    Returns ``(errs, skips, vecs)`` where ``errs`` is ``{body: err}`` for numeric
    checks, ``skips`` is ``{body: reason}`` when a check cannot run, and
    ``vecs`` is ``{body: (sen, cal, err)}`` stacked columns at that step.
    """
    _ = tol
    results: dict[str, float] = {}
    skips: dict[str, str] = {}
    vecs: dict[str, np.ndarray] = {}
    for body in mdl.mechanism.body_dict.values():
        if body.uname == "ground":
            continue
        name = _body_display_name(body.uname)
        sen = _body_org_recorder(recdata, body.uname)
        if sen is None:
            skips[name] = "no body sensor in plnt"
            continue
        pos_sen = _sig_vec(sen, ("lin.pos", "org.lin.pos"), i)
        if pos_sen is None:
            skips[name] = "missing lin.pos/org.lin.pos"
            continue
        pos_sen = pos_sen.reshape(3) if pos_sen.size >= 3 else np.pad(pos_sen, (0, 3 - pos_sen.size))
        pos_mdl = np.asarray(body.runtime.frame.runtime.r_o, dtype=np.float64).reshape(3)
        pos_err = pos_sen[:3] - pos_mdl
        err = float(np.linalg.norm(pos_err))
        vel_sen = _sig_vec(sen, ("lin.vel", "org.lin.vel"), i)
        vel_err = np.zeros(3, dtype=np.float64)
        vel_mdl = np.asarray(body.runtime.frame.runtime.v_o, dtype=np.float64).reshape(3)
        vel_s = np.zeros(3, dtype=np.float64)
        if vel_sen is not None:
            vel_s = vel_sen.reshape(3) if vel_sen.size >= 3 else np.pad(vel_sen, (0, 3 - vel_sen.size))
            vel_err = vel_s[:3] - vel_mdl
            err = max(err, float(np.linalg.norm(vel_err)))
        sen_6 = np.concatenate([pos_sen[:3], vel_s[:3]])
        cal_6 = np.concatenate([pos_mdl, vel_mdl])
        err_6 = np.concatenate([pos_err, vel_err])
        results[name] = err
        vecs[name] = np.column_stack((sen_6, cal_6, err_6))
    return results, skips, vecs


def _assign_contact_vec(cntc, attr: str, cur: np.ndarray) -> None:
    rt = cntc.runtime
    if attr == "r_cntc":
        rt.r_cntc = cur
    elif attr == "v_rel":
        rt.v_rel = cur
    elif attr == "vn_rel":
        rt.vn_rel = cur
    elif attr == "vt_rel":
        rt.vt_rel = cur


def _contact_vec(cntc, attr: str) -> np.ndarray:
    rt = cntc.runtime
    if attr == "r_cntc":
        return rt.r_cntc
    if attr == "v_rel":
        return rt.v_rel
    if attr == "vn_rel":
        return rt.vn_rel
    if attr == "vt_rel":
        return rt.vt_rel
    if attr == "Fn":
        return rt.Fn
    if attr == "Ff":
        return rt.Ff
    if attr == "F":
        return rt.F
    raise ValueError(f"unknown contact vector attr: {attr}")


def _contact_mag(cntc, attr: str) -> float | None:
    rt = cntc.runtime
    if attr == "vn_rel_mag":
        return float(rt.vn_rel_mag)
    if attr == "vt_rel_mag":
        return float(rt.vt_rel_mag)
    return None


def _assign_contact_from_sensors(mdl, recdata: RunRec, i: int) -> None:
    _ = recdata
    _ = i
    for cntc in mdl.mechanism.cntc_list:
        if isinstance(cntc, SpatialContact):
            cntc._use_sensor_force = False


def _free_body_external_wrench(
    mdl,
    recdata: RunRec,
    i: int,
    body,
    jnt: FreeJoint,
) -> np.ndarray | None:
    """Prefer contact ``F_cntc`` wrench; else Free-joint ``con`` sensors."""
    for cntc in mdl.mechanism.cntc_list:
        if not isinstance(cntc, SpatialContact):
            continue
        if cntc.body2 is not body and cntc.body2.uname != body.uname:
            continue
        F = cntc.runtime.F.reshape(-1)
        if F.size < 3 or np.any(np.isnan(F[:3])):
            continue
        r_o = body.runtime.frame.runtime.r_o
        r_cntc = cntc.runtime.r_cntc
        if np.any(np.isnan(r_cntc)):
            continue
        r = r_cntc - r_o
        F3 = F[:3]
        trq = cross(r, F3)
        result = np.concatenate([F3, trq])
        return result
    jname = jnt.name if jnt.name is not None else jnt.uname
    if jname not in recdata.plnt:
        return None
    sen = recdata.plnt[jname]
    if not sen.has_sig("con.frc") or not sen.has_sig("con.trq"):
        return None
    frc = np.asarray(sen.get_sig("con.frc").data[i, :], dtype=np.float64).reshape(3)
    trq = np.asarray(sen.get_sig("con.trq").data[i, :], dtype=np.float64).reshape(3)
    if np.any(np.isnan(frc)) or np.any(np.isnan(trq)):
        return None
    fr = jnt.runtime.frame_F if jnt.runtime.frame_F is not None else jnt.runtime.frame_B
    if fr is None:
        return None
    R = fr.R
    result = np.concatenate([R @ frc, R @ trq])
    return result


def _body_dyn_skip_all(
    mdl,
    reason: str,
    body_skips: dict[str, str],
) -> None:
    if mdl.mechanism is None:
        return
    from dynsysutils.physmdl.mechanical.dynamics.common import body_key

    for body in mdl.mechanism.body_dict.values():
        if body.uname == "ground":
            continue
        body_skips[f"dyn_eq_{body_key(body)}"] = reason


def _joint_total(jnt, sen, i: int) -> np.ndarray:
    w = np.zeros(6, dtype=np.float64)
    if sen.has_sig("con.frc"):
        frc = np.asarray(sen.get_sig("con.frc").data[i], dtype=np.float64).reshape(-1)
        w[: min(3, int(frc.size))] = frc[:3]
    if sen.has_sig("con.trq"):
        trq = np.asarray(sen.get_sig("con.trq").data[i], dtype=np.float64).reshape(-1)
        w[3: 3 + min(3, int(trq.size))] = trq[:3]
    if sen.has_sig("eff.frc"):
        eff_f = np.asarray(sen.get_sig("eff.frc").data[i], dtype=np.float64).reshape(-1)
        if int(eff_f.size) == 1 and np.isfinite(float(eff_f[0])):
            for ax in jnt.conf.dof_structural:
                if int(ax) < 3:
                    w[int(ax)] = w[int(ax)] + float(eff_f[0])
        elif int(eff_f.size) >= 3:
            for ax in jnt.conf.dof_structural:
                ia = int(ax)
                if ia < 3 and np.isfinite(float(eff_f[ia])):
                    w[ia] = w[ia] + float(eff_f[ia])
    if sen.has_sig("eff.trq"):
        eff_t = np.asarray(sen.get_sig("eff.trq").data[i], dtype=np.float64).reshape(-1)
        if int(eff_t.size) == 1 and np.isfinite(float(eff_t[0])):
            for ax in jnt.conf.dof_structural:
                if int(ax) >= 3:
                    w[int(ax)] = w[int(ax)] + float(eff_t[0])
        elif int(eff_t.size) >= 3:
            for ax in jnt.conf.dof_structural:
                ia = int(ax)
                if ia >= 3 and ia < 6 and np.isfinite(float(eff_t[ia - 3])):
                    w[ia] = w[ia] + float(eff_t[ia - 3])
    return w


def evaluate_dynamics(
    mdl,
    recdata: RunRec,
    i: int,
    tol: float,
) -> dict[str, tuple[dict[str, float], dict[str, str], dict[str, np.ndarray]]]:
    _ = tol
    aug_errs: dict[str, float] = {}
    aug_skips: dict[str, str] = {}
    aug_vecs: dict[str, np.ndarray] = {}
    mot_errs: dict[str, float] = {}
    mot_skips: dict[str, str] = {}
    mot_vecs: dict[str, np.ndarray] = {}
    dyn_errs: dict[str, float] = {}
    dyn_skips: dict[str, str] = {}
    dyn_vecs: dict[str, np.ndarray] = {}
    body_errs: dict[str, float] = {}
    body_skips: dict[str, str] = {}
    body_vecs: dict[str, np.ndarray] = {}
    joint_errs: dict[str, float] = {}
    joint_skips: dict[str, str] = {}
    joint_vecs: dict[str, np.ndarray] = {}
    empty = {
        "augmented equation": (aug_errs, aug_skips, aug_vecs),
        "motion commanded": (mot_errs, mot_skips, mot_vecs),
        "dynamic equation": (dyn_errs, dyn_skips, dyn_vecs),
        "joint dynamic": (joint_errs, joint_skips, joint_vecs),
        "body dynamic": (body_errs, body_skips, body_vecs),
    }
    if not mdl.conf.sense_deriv_dependent:
        reason = "derivative sensors are not stored"
        aug_skips["motcal_aug"] = reason
        mot_skips["motcmd"] = reason
        dyn_skips["motcal"] = reason
        joint_skips["joints"] = reason
        body_skips["bodies"] = reason
        return empty
    if "x_plnt" not in recdata.sys or "xdot_plnt" not in recdata.sys:
        reason = "missing sys signal x_plnt/xdot_plnt"
        aug_skips["motcal_aug"] = reason
        return empty
    x = np.asarray(recdata.sys["x_plnt"].get_sig("x_plnt").data[i, :], dtype=np.float64)
    xd = np.asarray(recdata.sys["xdot_plnt"].get_sig("xdot_plnt").data[i, :], dtype=np.float64)
    u = np.zeros(mdl.nu, dtype=np.float64)
    if "u_plnt" in recdata.sys:
        u = np.asarray(recdata.sys["u_plnt"].get_sig("u_plnt").data[i, :], dtype=np.float64).reshape(-1)
    mdl._create_equations()
    if mdl.conf.sense_deriv_dependent:
        xdot_sol = mdl._solve_equation(u)
        mdl._sense_deriv(u, xdot_sol)
    eqs = mdl.runtime.equations
    if eqs.motcal_aug is None:
        aug_skips["motcal_aug"] = "equations.motcal_aug is None"
        return empty
    x_aug = _x_aug_with_qddot(mdl, eqs, xd, recdata, i)
    u_e = u[: int(eqs.motcal_aug.nu)]
    res_aug = np.asarray(eqs.motcal_aug.res(x_aug, u_e), dtype=np.float64).reshape(-1)
    err_aug = res_aug
    aug_errs["motcal_aug"] = float(np.linalg.norm(err_aug))
    aug_vecs["motcal_aug"] = err_aug.reshape(-1, 1)
    nv_dyn = int(mdl.nv_motcal())
    res_dyn = res_aug[:nv_dyn]
    dyn_errs["motcal"] = float(np.linalg.norm(res_dyn))
    dyn_vecs["motcal"] = res_dyn.reshape(-1, 1)
    if eqs.motcmd is not None and int(eqs.motcmd.ne) > 0:
        res_mot = np.asarray(eqs.motcmd.res(x_aug, u_e), dtype=np.float64).reshape(-1)
        ref_mot = np.zeros_like(res_mot)
        for jnt in mdl.mechanism.ordered_joints():
            rows = np.asarray(jnt.conf.q_v_motcmd__coor, dtype=np.int64).reshape(-1)
            if int(rows.size) == 0:
                continue
            if jnt.uname not in recdata.plnt:
                mot_skips[jnt.uname] = "no joint sensor"
                continue
            sen = recdata.plnt[jnt.uname]
            if sen.has_sig("eff.frc"):
                eff = np.asarray(sen.get_sig("eff.frc").data[i], dtype=np.float64).reshape(-1)
            elif sen.has_sig("eff.trq"):
                eff = np.asarray(sen.get_sig("eff.trq").data[i], dtype=np.float64).reshape(-1)
            else:
                mot_skips[jnt.uname] = "no effort sensor"
                continue
            n = min(int(rows.size), int(eff.size))
            ref_mot[rows[:n]] = eff[:n]
        err_mot = res_mot - ref_mot
        mot_errs["motcmd"] = float(np.linalg.norm(err_mot))
        mot_vecs["motcmd"] = np.column_stack((ref_mot, res_mot, err_mot))
    for body in mdl.mechanism.body_dict.values():
        if body.uname == "ground" or body.uname not in eqs.pure_dict:
            continue
        eq = eqs.pure_dict[body.uname]
        u_b = u[: int(eq.nu)] if int(eq.nu) > 0 else np.zeros(0, dtype=np.float64)
        test = np.asarray(eq.res(x_aug, u_b), dtype=np.float64).reshape(-1)
        ref = _neighbor_ref(mdl, body.uname, recdata, i)
        err = ref - test
        body_errs[body.uname] = float(np.linalg.norm(err))
        body_vecs[body.uname] = np.column_stack((ref, test, err))
    for uname, eq in eqs.summed_fBase_dict.items():
        jnt = eq.joint
        if jnt is None or uname not in recdata.plnt:
            joint_skips[uname] = "no joint sensor"
            continue
        sen = recdata.plnt[uname]
        u_j = u[: int(eq.nu)] if int(eq.nu) > 0 else np.zeros(0, dtype=np.float64)
        test = np.asarray(eq.res(x_aug, u_j), dtype=np.float64).reshape(-1)
        ref = _joint_total(jnt, sen, i)
        for row in range(int(test.size)):
            _related, residual = _body_related(eq, row)
            if residual in ("", "(err)", "err"):
                ref[row] = 0.0
        err = ref - test
        joint_errs[uname] = float(np.linalg.norm(err))
        joint_vecs[uname] = np.column_stack((ref, test, err))
    return empty


def evaluate_contact_kinematics(
    mdl,
    recdata: RunRec,
    i: int,
    tol: float,
) -> tuple[dict[str, float], dict[str, str], dict[str, np.ndarray]]:
    """Per-signal contact kinematics: ``cntc.<sig>`` vs live contact state."""
    _ = tol
    results: dict[str, float] = {}
    skips: dict[str, str] = {}
    vecs: dict[str, np.ndarray] = {}
    cntc_list = list(mdl.mechanism.cntc_list)
    spatial = [c for c in cntc_list if isinstance(c, SpatialContact)]
    if len(spatial) == 0:
        return results, skips, vecs
    from dynsysutils.physmdl.mechanical.mechanism.utility.constraint.constraint import ConstraintComp

    constraints = []
    if mdl.mechanism is not None:
        for c in mdl.mechanism.component_list:
            if isinstance(c, ConstraintComp):
                constraints.append(c)
    field = getattr(mdl.mechanism, "field", None)
    if field is not None and recdata.timespan is not None and i < len(recdata.timespan):
        field.update_kinematics(float(recdata.timespan[i]))
    for cnst in constraints:
        cnst.update_kinematics()
    for cntc in cntc_list:
        cntc.update_kinematics()
    core_sigs = (
        ("r_cntc", "r_cntc"),
        ("v_rel_cntc", "v_rel"),
        ("vn_rel_cntc", "vn_rel"),
        ("vt_rel_cntc", "vt_rel"),
    )
    for cntc in cntc_list:
        if not isinstance(cntc, SpatialContact):
            continue
        key = cntc.uname or "cntc"
        if key not in recdata.plnt:
            skips[key] = "no contact sensor in plnt"
            continue
        sen = recdata.plnt[key]
        for sig, attr in core_sigs:
            check = f"{key}.{sig}"
            if not sen.has_sig(sig):
                skips[check] = f"missing sensor signal {sig}"
                continue
            sen_v = np.asarray(sen.get_sig(sig).data[i], dtype=np.float64).reshape(-1)
            mdl_v = _contact_vec(cntc, attr).reshape(-1)
            n = min(sen_v.size, mdl_v.size, 3)
            if n == 0 or np.any(np.isnan(sen_v[:n])) or np.any(np.isnan(mdl_v[:n])):
                skips[check] = f"{sig} is NaN/empty"
                continue
            err_v = sen_v[:n] - mdl_v[:n]
            results[check] = float(np.linalg.norm(err_v))
            vecs[check] = np.column_stack((sen_v[:n], mdl_v[:n], err_v))
        d_sen = _sig_scalar(sen, "d_pen", i)
        if d_sen is not None and cntc.runtime.d_pen is not None:
            d_mdl = float(cntc.runtime.d_pen)
            d_err = d_sen - d_mdl
            results[f"{key}.d_pen"] = abs(d_err)
            vecs[f"{key}.d_pen"] = np.column_stack((np.array([d_sen]), np.array([d_mdl]), np.array([d_err])))
        c_sen = _sig_scalar(sen, "cntc_sig", i)
        if c_sen is not None:
            c_mdl = 1.0 if bool(cntc.runtime.cntc_sig) else 0.0
            c_err = c_sen - c_mdl
            results[f"{key}.cntc_sig"] = abs(c_err)
            vecs[f"{key}.cntc_sig"] = np.column_stack((np.array([c_sen]), np.array([c_mdl]), np.array([c_err])))
        for sig, attr in (
            ("vn_rel_cntc_mag", "vn_rel_mag"),
            ("vt_rel_cntc_mag", "vt_rel_mag"),
        ):
            s_sen = _sig_scalar(sen, sig, i)
            if s_sen is None:
                continue
            mdl_attr = _contact_mag(cntc, attr)
            if mdl_attr is None or np.isnan(mdl_attr):
                continue
            mag_err = s_sen - mdl_attr
            results[f"{key}.{sig}"] = abs(mag_err)
            vecs[f"{key}.{sig}"] = np.column_stack(
                (np.array([s_sen]), np.array([mdl_attr]), np.array([mag_err]))
            )
    return results, skips, vecs


def evaluate_contact_dynamics(
    mdl,
    recdata: RunRec,
    i: int,
    tol: float,
) -> tuple[dict[str, float], dict[str, str], dict[str, np.ndarray]]:
    """Compare contact forces from calculate_force and project_force, without storing them."""
    _ = tol
    results: dict[str, float] = {}
    skips: dict[str, str] = {}
    vecs: dict[str, np.ndarray] = {}
    cntc_list = list(mdl.mechanism.cntc_list)
    spatial = [c for c in cntc_list if isinstance(c, SpatialContact)]
    if len(spatial) == 0:
        return results, skips, vecs
    from dynsysutils.physmdl.mechanical.mechanism.utility.spatialcontact.cntcforce.smoothstickslip.smoothstickslip import (
        SmoothStickSlip,
    )
    from dynsysutils.physmdl.mechanical.mechanism.utility.constraint.constraint import ConstraintComp
    from dynsysutils.physmdl.mechanical.mechanism.utility.constraint.idealrotation import IdealRotationConstraint

    constraints = []
    if mdl.mechanism is not None:
        for c in mdl.mechanism.component_list:
            if isinstance(c, ConstraintComp):
                constraints.append(c)
    _assign_contact_from_sensors(mdl, recdata, i)
    for cntc in cntc_list:
        if isinstance(cntc, SpatialContact) and not isinstance(cntc.forcemdl, SmoothStickSlip):
            cntc._use_sensor_force = False
    for cnst in constraints:
        if isinstance(cnst, IdealRotationConstraint):
            continue
        cnst.update_force()
    for cntc in cntc_list:
        if isinstance(cntc, SpatialContact):
            continue
        cntc.update_force()
    for cntc in cntc_list:
        if not isinstance(cntc, SpatialContact):
            continue
        key = cntc.uname or "cntc"
        if key not in recdata.plnt:
            skips[key] = "no contact sensor in plnt"
            continue
        sen = recdata.plnt[key]
        rt = cntc.runtime
        n_hat = np.asarray(rt.plane.normal, dtype=np.float64).reshape(3)
        vn_mag = np.float64(float(-np.dot(rt.v_rel, n_hat)))
        fn_mag, ft_mag, mu_mdl = cntc.forcemdl.calculate_force(
            d_pen=np.float64(rt.d_pen),
            vn_mag=vn_mag,
            vt_mag=np.float64(rt.vt_rel_mag),
        )
        F_cntc, Fn_cntc, Ft_cntc = cntc.project_force(
            fn_mag=fn_mag,
            ft_mag=ft_mag,
            vt_mag=np.float64(rt.vt_rel_mag),
            n=n_hat,
            vt=np.asarray(rt.vt_rel, dtype=np.float64).reshape(3),
        )
        mdl_vecs = {
            "Fn_cntc": np.asarray(Fn_cntc, dtype=np.float64).reshape(-1),
            "Ff_cntc": np.asarray(Ft_cntc, dtype=np.float64).reshape(-1),
            "F_cntc": np.asarray(F_cntc, dtype=np.float64).reshape(-1),
        }
        for sig in ("Fn_cntc", "Ff_cntc", "F_cntc"):
            check = f"{key}.{sig}"
            if not sen.has_sig(sig):
                skips[check] = f"missing sensor signal {sig}"
                continue
            sen_v = np.asarray(sen.get_sig(sig).data[i], dtype=np.float64).reshape(-1)
            mdl_v = mdl_vecs[sig]
            n = min(sen_v.size, mdl_v.size, 3)
            if n == 0 or np.any(np.isnan(sen_v[:n])):
                skips[check] = f"{sig} is NaN/empty"
                continue
            err_v = sen_v[:n] - mdl_v[:n]
            results[check] = float(np.linalg.norm(err_v))
            vecs[check] = np.column_stack((sen_v[:n], mdl_v[:n], err_v))
        mag_mdl = {"Fn_cntc_mag": float(fn_mag), "Ff_cntc_mag": float(ft_mag)}
        for sig, mdl_s in mag_mdl.items():
            s_sen = _sig_scalar(sen, sig, i)
            if s_sen is None:
                continue
            mag_err = s_sen - mdl_s
            results[f"{key}.{sig}"] = abs(mag_err)
            vecs[f"{key}.{sig}"] = np.column_stack(
                (np.array([s_sen]), np.array([mdl_s]), np.array([mag_err]))
            )
        mu_sen = _sig_scalar(sen, "mu_eff", i)
        if mu_sen is not None and not np.isnan(float(mu_mdl)):
            mu_err = mu_sen - float(mu_mdl)
            results[f"{key}.mu_eff"] = abs(mu_err)
            vecs[f"{key}.mu_eff"] = np.column_stack(
                (np.array([mu_sen]), np.array([float(mu_mdl)]), np.array([mu_err]))
            )
    return results, skips, vecs


_NUM_W = 10


def _fmt_num(v: float, tol: float) -> str:
    result = fmt_tol_num(v, tol, _NUM_W)
    return result


def _fmt_num_col(vec: np.ndarray, tol: float) -> str:
    a = np.asarray(vec, dtype=np.float64).reshape(-1)
    result = "\n".join(_fmt_num(v, tol) for v in a)
    return result


def _fmt_sen_cal_err(mat: np.ndarray, tol: float) -> str:
    a = np.asarray(mat, dtype=np.float64)
    if a.ndim == 1:
        result = _fmt_num_col(a, tol)
        return result
    if a.ndim != 2 or a.shape[1] < 3:
        result = _fmt_num_col(a, tol)
        return result
    result = fmt_cmp_block(a[:, 0], a[:, 1], a[:, 2], tol, names=("sen", "cal", "err"))
    return result


def _fmt_first_err(vec: np.ndarray, as_cmp: bool, tol: float) -> str:
    if as_cmp:
        result = _fmt_sen_cal_err(vec, tol)
        return result
    result = _fmt_num_col(vec, tol)
    return result


def _print_table(headers: tuple[str, ...], rows: list[tuple[str, ...]]) -> None:
    table = format_ascii_table("", headers, rows)
    print(table)


def _print_mode(print_mode: PrintMode | None) -> PrintMode:
    mode = PrintMode.Basic if print_mode is None else print_mode
    return mode


def _err_lines(mat: np.ndarray, tol: float) -> str:
    a = np.asarray(mat, dtype=np.float64)
    if a.ndim == 2 and a.shape[1] >= 3:
        col = a[:, 2]
    else:
        col = a.reshape(-1)
    result = "\n".join(fmt_tol_num(float(v), tol) for v in col)
    return result


def _sen_mdl_err(mat: np.ndarray, tol: float) -> str:
    a = np.asarray(mat, dtype=np.float64)
    if a.ndim == 2 and a.shape[1] >= 3:
        result = fmt_cmp_block(
            a[:, 0], a[:, 1], a[:, 2], tol, names=("sen", "mdl", "err"),
        )
        return result
    result = _err_lines(a, tol)
    return result


def _ref_test_err(mat: np.ndarray, tol: float) -> str:
    a = np.asarray(mat, dtype=np.float64)
    if a.ndim == 2 and a.shape[1] >= 3:
        result = fmt_cmp_block(a[:, 0], a[:, 1], a[:, 2], tol)
        return result
    result = _err_lines(a, tol)
    return result


_EVAL_CAT_TITLE = {
    "augmented equation": ("Augmented Dynamic Equation", "single"),
    "motion commanded": ("Motion Commanded Equation", "single"),
    "dynamic equation": ("Dynamic Equation", "single"),
    "joint dynamic": ("Dynamic Equation of Joints", "single"),
    "body dynamic": ("Dynamic Equation of Bodies", "single"),
    "contact kinematics": ("contact kinematics", "single"),
    "contact dynamics": ("contact dynamics", "single"),
}


def _category_title(
    category: str,
    sq: dict[str, list[float]],
    maxima: dict[str, float],
    skips: dict[str, str],
    tol: float,
) -> str:
    mapped = _EVAL_CAT_TITLE.get(category)
    label = mapped[0] if mapped is not None else category
    style = mapped[1] if mapped is not None else "ratio"
    n_total = len(sq)
    n_bad = sum(1 for name in sq if maxima.get(name, 0.0) > tol)
    if n_total == 0:
        if len(skips) > 0:
            title = f"{label}: Unknown"
            return title
        title = f"{label}: Passed"
        return title
    if n_bad == 0:
        title = f"{label}: Passed"
        return title
    if style == "single":
        title = f"{label}: Failed"
        return title
    title = f"{label}: Failed"
    return title


def _eval_banner_extra(
    tag: str,
    tol: float,
    n_fail: int,
    na_items: list[str],
) -> tuple[str, ...]:
    rule = "-" * 82
    n_unknown = len(na_items)
    if n_fail > 0:
        st_name = "Failed"
    elif n_unknown > 0:
        st_name = "Unknown"
    else:
        st_name = "Passed"
    extra = (
        f"Reference Run Record Tag: {tag}",
        rule,
        f"Tolerance: {tol}",
        rule,
        f"Verdict: {st_name}  (n_failed={n_fail}, n_unknown={n_unknown})",
    )
    return extra


def _na_names(dyn_slot: dict, *skip_dicts: dict[str, str]) -> list[str]:
    names: list[str] = []
    for bucket in dyn_slot.values():
        names.extend(sorted(bucket["skips"].keys()))
    for skips in skip_dicts:
        names.extend(sorted(skips.keys()))
    result = names
    return result


def _print_eval_category(
    category: str,
    sq: dict[str, list[float]],
    first: dict[str, tuple[float, int]],
    maxima: dict[str, float],
    max_idx: dict[str, int],
    tol: float,
    name_prefix: str,
    skips: dict[str, str] | None = None,
    first_vec: dict[str, np.ndarray] | None = None,
    full: bool = False,
    do_print: bool = True,
    err_names: tuple[str, str, str] | None = None,
) -> dict:
    skip_map = skips if skips is not None else {}
    vec_map = first_vec if first_vec is not None else {}
    title = _category_title(category, sq, maxima, skip_map, tol)
    line = "-" * max(len(title), 80)
    if do_print:
        print(line)
        print(title)
    if len(sq) == 0 and len(skip_map) == 0:
        return {"title": title, "headers": (), "rows": []}
    rows: list[tuple[str, ...]] = []
    for name in sorted(sq.keys()):
        errs = sq[name]
        rms = float(np.sqrt(np.mean(errs))) if len(errs) > 0 else float("nan")
        maxerr = maxima.get(name, 0.0)
        midx = max_idx.get(name, 0)
        ok = maxerr <= tol
        rms_s = fmt_tol_num(rms, tol)
        max_s = fmt_max_cell(maxerr, midx, tol, False)
        vec_s = "-"
        if ok:
            first_s = "-"
        else:
            err0, idx0 = first[name]
            first_s = f"{fmt_tol_num(err0, tol)} [{idx0}]"
            if full and name in vec_map:
                if err_names is None:
                    vec_s = _ref_test_err(vec_map[name], tol)
                else:
                    block = np.asarray(vec_map[name], dtype=np.float64)
                    vec_s = fmt_cmp_block(
                        block[:, 0], block[:, 1], block[:, 2], tol, names=err_names,
                    )
        st = "p" if ok else "FAILED"
        row = (f"{name_prefix}{name}", rms_s, max_s, first_s)
        if full:
            rows.append(row + (vec_s, st))
        else:
            rows.append(row + (st,))
    for name in sorted(skip_map.keys()):
        row = (f"{name_prefix}{name}", "NA", "NA", "NA")
        if full:
            rows.append(row + ("NA", "unknown"))
        else:
            rows.append(row + ("unknown",))
    headers = (
        "check",
        "||err|| rms",
        "max ||err|| [idx]",
        "first ||err|| [idx]",
    )
    if full:
        headers = headers + ("ref / test / err", "status")
    else:
        headers = headers + ("status",)
    if do_print:
        _print_table(headers, rows)
    result = {"title": title, "headers": headers, "rows": rows}
    return result


def _print_eval_step_category(
    category: str,
    sq: dict[str, list[float]],
    maxima: dict[str, float],
    first: dict[str, tuple[float, int]],
    tol: float,
    i_step: int,
    first_vec: dict[str, np.ndarray] | None = None,
    skips: dict[str, str] | None = None,
    full: bool = False,
    do_print: bool = True,
) -> dict:
    skip_map = skips if skips is not None else {}
    vec_map = first_vec if first_vec is not None else {}
    title = _category_title(category, sq, maxima, skip_map, tol)
    line = "-" * max(len(title), 80)
    if do_print:
        print(line)
        print(title)
    if len(sq) == 0 and len(skip_map) == 0:
        return {"title": title, "headers": (), "rows": []}
    rows: list[tuple[str, ...]] = []
    for name in sorted(sq.keys()):
        err = maxima.get(name, 0.0)
        norm_s = fmt_tol_num(err, tol)
        if name not in first:
            vec_s = "-"
        elif name in vec_map:
            vec_s = _sen_mdl_err(vec_map[name], tol)
        else:
            vec_s = "-"
        ok = err <= tol
        st = "p" if ok else "FAILED"
        rows.append((name, norm_s, vec_s, st))
    for name in sorted(skip_map.keys()):
        rows.append((name, "NA", "NA", "unknown"))
    headers = (
        "check",
        f"||err|| [step={i_step}]",
        "err",
        "status",
    )
    if do_print and ": Passed" not in title and ": Unknown" not in title:
        _print_table(headers, rows)
    result = {"title": title, "headers": headers, "rows": rows}
    return result


def evaluate(
    mdl,
    runrec_ref: RunRec,
    tag: str,
    evlopt,
    print_mode: PrintMode | None = None,
    i_eval: int | None = None,
    i_last: int | None = None,
):
    n = int(runrec_ref.timespan.size)
    body_kin_first: dict[str, tuple[float, int]] = {}
    body_dyn_first: dict[str, tuple[float, int]] = {}
    mech_dyn_first: dict[str, tuple[float, int]] = {}
    cntc_kin_first: dict[str, tuple[float, int]] = {}
    cntc_dyn_first: dict[str, tuple[float, int]] = {}
    body_kin_first_vec: dict[str, np.ndarray] = {}
    body_dyn_first_vec: dict[str, np.ndarray] = {}
    mech_dyn_first_vec: dict[str, np.ndarray] = {}
    body_kin_sq: dict[str, list[float]] = {}
    body_dyn_sq: dict[str, list[float]] = {}
    mech_dyn_sq: dict[str, list[float]] = {}
    cntc_kin_sq: dict[str, list[float]] = {}
    cntc_dyn_sq: dict[str, list[float]] = {}
    body_kin_max: dict[str, float] = {}
    body_dyn_max: dict[str, float] = {}
    mech_dyn_max: dict[str, float] = {}
    cntc_kin_max: dict[str, float] = {}
    cntc_dyn_max: dict[str, float] = {}
    body_kin_max_idx: dict[str, int] = {}
    body_dyn_max_idx: dict[str, int] = {}
    mech_dyn_max_idx: dict[str, int] = {}
    cntc_kin_max_idx: dict[str, int] = {}
    cntc_dyn_max_idx: dict[str, int] = {}
    body_kin_skips: dict[str, str] = {}
    body_dyn_skips: dict[str, str] = {}
    mech_dyn_skips: dict[str, str] = {}
    cntc_kin_skips: dict[str, str] = {}
    cntc_dyn_skips: dict[str, str] = {}
    cntc_kin_first_vec: dict[str, np.ndarray] = {}
    cntc_dyn_first_vec: dict[str, np.ndarray] = {}
    if i_eval is not None:
        i0 = int(i_eval)
        if i0 < 0 or i0 >= n:
            raise ValueError(f"evaluate i_eval={i0} out of range [0, {n})")
        step_indices = range(i0, i0 + 1)
    elif i_last is not None:
        i1 = int(i_last)
        if i1 < 0 or i1 >= n:
            raise ValueError(f"evaluate i_last={i1} out of range [0, {n})")
        step_indices = range(0, i1 + 1)
    else:
        step_indices = range(n)
    dyn_slot = {}
    for cat in (
        "augmented equation",
        "motion commanded",
        "dynamic equation",
        "joint dynamic",
        "body dynamic",
    ):
        dyn_slot[cat] = {
            "sq": {},
            "first": {},
            "vec": {},
            "max": {},
            "max_idx": {},
            "skips": {},
        }
    for i in step_indices:
        u_eval = np.zeros(mdl.nu, dtype=np.float64)
        if "u_plnt" in runrec_ref.sys:
            u_eval = np.asarray(
                runrec_ref.sys["u_plnt"].get_sig("u_plnt").data[i, :],
                dtype=np.float64,
            ).reshape(-1)
        x = np.asarray(
            runrec_ref.sys["x_plnt"].get_sig("x_plnt").data[i, :],
            dtype=np.float64,
        ).reshape(-1)
        if hasattr(mdl, "_set_time") and runrec_ref.timespan is not None and i < len(runrec_ref.timespan):
            mdl.runtime.time = np.float64(runrec_ref.timespan[i])
        mdl._update_primitive(x, u_eval)
        mdl._update_external()
        for sc in mdl.mechanism.cntc_list:
            if not isinstance(sc, SpatialContact):
                continue
            sen_cntc = sc.gen_recdata_list()
            sen_b1 = sc.body1.gen_recdata_list()
            sen_b2 = sc.body2.gen_recdata_list()
            if len(sen_cntc) == 0 or len(sen_b1) == 0 or len(sen_b2) == 0:
                continue
            name_sen1 = sen_b1[0].name
            name_sen2 = sen_b2[0].name
            r_cBody1 = runrec_ref.bag_dict["mdl"][name_sen1].get_sig("com.pos").data[i, :]
            r_cBody2 = runrec_ref.bag_dict["mdl"][name_sen2].get_sig("com.pos").data[i, :]
            r_cntc = runrec_ref.bag_dict["mdl"][sen_cntc[0].name].get_sig("r_cntc").data[i, :]
            F_cntc = runrec_ref.bag_dict["mdl"][sen_cntc[0].name].get_sig("F_cntc").data[i, :]
            sc._eval__in_progress = True
            sc._eval__F_cntc = F_cntc
            sc._eval__r_cntc_rel_cBody2 = r_cntc - r_cBody2
            sc._eval__r_cntc_rel_cBody1 = r_cntc - r_cBody1
        kin_errs, kin_skips, kin_vecs = evaluate_kinematics(mdl, runrec_ref, i, evlopt.tol)
        dyn = evaluate_dynamics(mdl, runrec_ref, i, evlopt.tol)
        for sc in mdl.mechanism.cntc_list:
            if isinstance(sc, SpatialContact):
                sc._eval__in_progress = False
        cntc_kin_errs, cntc_kin_step_skips, cntc_kin_vecs = evaluate_contact_kinematics(
            mdl, runrec_ref, i, evlopt.tol
        )
        cntc_dyn_errs, cntc_dyn_step_skips, cntc_dyn_vecs = evaluate_contact_dynamics(
            mdl, runrec_ref, i, evlopt.tol
        )
        for name, err in kin_errs.items():
            body_kin_sq.setdefault(name, []).append(float(err) ** 2)
            if float(err) >= body_kin_max.get(name, -1.0):
                body_kin_max[name] = float(err)
                body_kin_max_idx[name] = i
            if float(err) > evlopt.tol and name not in body_kin_first:
                body_kin_first[name] = (float(err), i)
                body_kin_first_vec[name] = np.asarray(kin_vecs[name], dtype=np.float64).copy()
        for cat, (errs, skips, vecs) in dyn.items():
            bucket = dyn_slot[cat]
            for name, err in errs.items():
                bucket["sq"].setdefault(name, []).append(float(err) ** 2)
                if float(err) >= bucket["max"].get(name, -1.0):
                    bucket["max"][name] = float(err)
                    bucket["max_idx"][name] = i
                if float(err) > evlopt.tol and name not in bucket["first"]:
                    bucket["first"][name] = (float(err), i)
                    if name in vecs:
                        bucket["vec"][name] = np.asarray(vecs[name], dtype=np.float64).copy()
            for name, reason in skips.items():
                if name not in bucket["sq"]:
                    bucket["skips"][name] = reason
        for name, err in cntc_kin_errs.items():
            cntc_kin_sq.setdefault(name, []).append(float(err) ** 2)
            if float(err) >= cntc_kin_max.get(name, -1.0):
                cntc_kin_max[name] = float(err)
                cntc_kin_max_idx[name] = i
            if float(err) > evlopt.tol and name not in cntc_kin_first:
                cntc_kin_first[name] = (float(err), i)
                if name in cntc_kin_vecs:
                    cntc_kin_first_vec[name] = np.asarray(cntc_kin_vecs[name], dtype=np.float64).copy()
        for name, err in cntc_dyn_errs.items():
            cntc_dyn_sq.setdefault(name, []).append(float(err) ** 2)
            if float(err) >= cntc_dyn_max.get(name, -1.0):
                cntc_dyn_max[name] = float(err)
                cntc_dyn_max_idx[name] = i
            if float(err) > evlopt.tol and name not in cntc_dyn_first:
                cntc_dyn_first[name] = (float(err), i)
                if name in cntc_dyn_vecs:
                    cntc_dyn_first_vec[name] = np.asarray(cntc_dyn_vecs[name], dtype=np.float64).copy()
        for name, reason in kin_skips.items():
            if name not in body_kin_sq:
                body_kin_skips[name] = reason
        for name, reason in cntc_kin_step_skips.items():
            if name not in cntc_kin_sq:
                cntc_kin_skips[name] = reason
        for name, reason in cntc_dyn_step_skips.items():
            if name not in cntc_dyn_sq:
                cntc_dyn_skips[name] = reason
    for name in list(body_kin_skips.keys()):
        if name in body_kin_sq:
            del body_kin_skips[name]
    for name in list(cntc_kin_skips.keys()):
        if name in cntc_kin_sq:
            del cntc_kin_skips[name]
    for name in list(cntc_dyn_skips.keys()):
        if name in cntc_dyn_sq:
            del cntc_dyn_skips[name]
    result = {
        "body_kin_sq": body_kin_sq,
        "body_dyn_sq": body_dyn_sq,
        "mech_dyn_sq": mech_dyn_sq,
        "cntc_kin_sq": cntc_kin_sq,
        "cntc_dyn_sq": cntc_dyn_sq,
        "body_kin_first": body_kin_first,
        "body_dyn_first": body_dyn_first,
        "mech_dyn_first": mech_dyn_first,
        "cntc_kin_first": cntc_kin_first,
        "cntc_dyn_first": cntc_dyn_first,
        "body_kin_max": body_kin_max,
        "body_dyn_max": body_dyn_max,
        "mech_dyn_max": mech_dyn_max,
        "cntc_kin_max": cntc_kin_max,
        "cntc_dyn_max": cntc_dyn_max,
        "body_kin_max_idx": body_kin_max_idx,
        "body_dyn_max_idx": body_dyn_max_idx,
        "mech_dyn_max_idx": mech_dyn_max_idx,
        "cntc_kin_max_idx": cntc_kin_max_idx,
        "cntc_dyn_max_idx": cntc_dyn_max_idx,
        "body_kin_first_vec": body_kin_first_vec,
        "body_dyn_first_vec": body_dyn_first_vec,
        "mech_dyn_first_vec": mech_dyn_first_vec,
        "body_kin_skips": body_kin_skips,
        "body_dyn_skips": body_dyn_skips,
        "mech_dyn_skips": mech_dyn_skips,
        "dyn_slot": dyn_slot,
        "cntc_kin_skips": cntc_kin_skips,
        "cntc_dyn_skips": cntc_dyn_skips,
        "cntc_kin_first_vec": cntc_kin_first_vec,
        "cntc_dyn_first_vec": cntc_dyn_first_vec,
    }
    mode = _print_mode(print_mode)
    full = True
    shown = runrec_ref.tag if runrec_ref.tag != "" else tag
    n_fail = (
        len(body_kin_first)
        + len(cntc_kin_first)
        + len(cntc_dyn_first)
        + sum(len(bucket["first"]) for bucket in dyn_slot.values())
    )
    na_items = _na_names(
        dyn_slot, body_kin_skips, cntc_kin_skips, cntc_dyn_skips,
    )
    tables = []
    tables.append(_print_eval_category(
        "body kinematics", body_kin_sq, body_kin_first, body_kin_max, body_kin_max_idx,
        evlopt.tol, "", body_kin_skips, first_vec=body_kin_first_vec, full=full, do_print=False,
    ))
    for cat, bucket in dyn_slot.items():
        tables.append(_print_eval_category(
            cat, bucket["sq"], bucket["first"], bucket["max"], bucket["max_idx"],
            evlopt.tol, "", bucket["skips"], first_vec=bucket["vec"], full=full, do_print=False,
        ))
    tables.append(_print_eval_category(
        "contact kinematics", cntc_kin_sq, cntc_kin_first, cntc_kin_max, cntc_kin_max_idx,
        evlopt.tol, "", cntc_kin_skips, first_vec=cntc_kin_first_vec, full=full, do_print=False,
        err_names=("sen", "mdl", "err"),
    ))
    tables.append(_print_eval_category(
        "contact dynamics", cntc_dyn_sq, cntc_dyn_first, cntc_dyn_max, cntc_dyn_max_idx,
        evlopt.tol, "", cntc_dyn_skips, first_vec=cntc_dyn_first_vec, full=full, do_print=False,
        err_names=("sen", "mdl", "err"),
    ))
    result["tables"] = tables

    for sc in mdl.mechanism.cntc_list:
        if not isinstance(sc, SpatialContact):
            continue
        sc._eval__in_progress = False
        sc._eval__F_cntc = None
        sc._eval__r_cntc_rel_cBody1 = None
        sc._eval__r_cntc_rel_cBody2 = None
    from dynsysutils.physmdl.mechanical.utils.evaluate.res import EvalData, MdlEvlRes

    evdata = EvalData(result)
    evdata.tag = shown
    evdata.tol = evlopt.tol
    evdata.n_fail = n_fail
    evdata.na_items = na_items
    evdata.tables = tables
    res_eval = MdlEvlRes(data=evdata, res_print_mode=mode)
    if mode != PrintMode.none:
        res_eval.print(print_mode=mode)
    return res_eval


_DOF_NAME = {
    0: "lin.x",
    1: "lin.y",
    2: "lin.z",
    3: "rot.x",
    4: "rot.y",
    5: "rot.z",
}
_CMP_TOL = 1e-6


def _x_aug_from_joints(mdl, eqs) -> np.ndarray:
    eq = eqs.motcal_aug
    x_aug = np.zeros(0 if eq is None else int(eq.nx), dtype=np.float64)
    if eq is None:
        return x_aug
    for jnt in mdl.mechanism.ordered_joints():
        q = jnt.qdot_v_state()
        co = np.asarray(jnt.conf.q_v_motcal__coor, dtype=np.int64).reshape(-1)
        n = min(int(q.size), int(co.size))
        if n > 0:
            x_aug[co[:n]] = q[:n]
    nv = int(mdl.nv_motcal())
    k = 0
    for jnt in mdl.mechanism.ordered_joints():
        co = np.asarray(jnt.conf.q_v_motcal_con__coor, dtype=np.int64).reshape(-1)
        n = int(co.size)
        if n == 0:
            continue
        eff = np.asarray(jnt.runtime.effort, dtype=np.float64).reshape(-1)
        take = min(n, int(eff.size))
        x_aug[nv + k: nv + k + take] = eff[:take]
        k += n
    return x_aug


def _print_group_rule(name: str) -> None:
    line = "-" * 88
    print(line)
    print(name)
    print(line)


def _fmt_cmp(v: float) -> str:
    x = float(v)
    if not np.isfinite(x):
        return "nan"
    if x == 0.0:
        return "0."
    if abs(x) <= _CMP_TOL:
        return "~0."
    return f"{x:.1e}"


def _require_same(name: str, a: np.ndarray, b: np.ndarray) -> None:
    if a.shape != b.shape:
        raise ValueError(f"{name} shape {a.shape} vs {b.shape}")


def _vec(a: np.ndarray) -> np.ndarray:
    result = np.asarray(a, dtype=np.float64).reshape(-1)
    return result


def _cell(a: float, b: float, full: bool) -> str:
    err = a - b
    if full:
        return f"{_fmt_cmp(a)}\n{_fmt_cmp(b)}\n{_fmt_cmp(err)}"
    return _fmt_cmp(err)


def _print_sizes(eq, x: np.ndarray, u: np.ndarray, n_rows: int | None = None) -> None:
    n_eq = int(eq.A.shape[0]) if n_rows is None else int(n_rows)
    labels = ["A", "*", "x", "+", "C", "+", "G", "+", "K", "+", "D", "=", "F", "*", "u", "+", "E"]
    sizes = {
        "A": f"({n_eq}*{eq.A.shape[1]})",
        "x": f"({x.size},)",
        "C": f"({n_eq},)",
        "G": f"({n_eq},)",
        "K": f"({n_eq},)",
        "D": f"({n_eq},)",
        "F": f"({n_eq}*{eq.F.shape[1]})",
        "u": f"({u.size},)",
        "E": f"({n_eq},)",
        "*": "",
        "+": "",
        "=": "",
    }
    widths = [max(len(lab), len(sizes[lab])) for lab in labels]
    print("equation:")
    print("  ".join(lab.center(w) for lab, w in zip(labels, widths)))
    print("  ".join(sizes[lab].center(w) for lab, w in zip(labels, widths)))


def _print_matrix(name: str, a: np.ndarray, b: np.ndarray, full: bool) -> None:
    _require_same(name, a, b)
    aa = np.atleast_2d(np.asarray(a, dtype=np.float64))
    bb = np.atleast_2d(np.asarray(b, dtype=np.float64))
    print(f"## {name}")
    if full:
        print("cell rows: ref, test, err")
    headers = tuple(str(j + 1) for j in range(aa.shape[1]))
    rows: list[tuple[str, ...]] = []
    for i in range(aa.shape[0]):
        cells = [str(i + 1)]
        for j in range(aa.shape[1]):
            cells.append(_cell(float(aa[i, j]), float(bb[i, j]), full))
        rows.append(tuple(cells))
    _print_table(("i",) + headers, rows)


def _print_columns(eq_ref, eq_test, x_ref: np.ndarray, x_test: np.ndarray, full: bool) -> None:
    c_ref = _vec(eq_ref.C)
    c_test = _vec(eq_test.C)
    _require_same("C", c_ref, c_test)
    cols_all = (
        ("x", _vec(x_ref), _vec(x_test)),
        ("C", c_ref, c_test),
        ("G", _vec(eq_ref.G), _vec(eq_test.G)),
        ("K", _vec(eq_ref.K), _vec(eq_test.K)),
        ("D", _vec(eq_ref.D), _vec(eq_test.D)),
        ("E", _vec(eq_ref.E), _vec(eq_test.E)),
    )
    cols = tuple(item for item in cols_all if item[1].size == c_ref.size)
    n = c_ref.size
    for name, a, b in cols:
        _require_same(name, a, b)
    print("## x C G K D E")
    if full:
        print("cell rows: ref, test, err")
    rows = []
    for i in range(n):
        cells = [str(i + 1)]
        for _name, a, b in cols:
            cells.append(_cell(float(a[i]), float(b[i]), full))
        rows.append(tuple(cells))
    _print_table(("i",) + tuple(name for name, _a, _b in cols), rows)


def _dof_name(i: int) -> str:
    return _DOF_NAME.get(int(i), str(int(i)))


def _qddot_name(mdl, index: int) -> str:
    for uname, idxs in mdl.map_comp_to_qddot.items():
        flat = np.asarray(idxs, dtype=np.int64).reshape(-1)
        hits = np.flatnonzero(flat == int(index))
        if hits.size > 0:
            return f"{uname}[{int(hits[0]) + 1}]"
    return str(int(index))


def _filled_by_state(mdl, q_index: int) -> str:
    for uname, idxs in mdl.map_comp_to_x.items():
        flat = np.asarray(idxs, dtype=np.int64).reshape(-1)
        if int(q_index) in set(int(i) for i in flat):
            return uname
    return _qddot_name(mdl, q_index)


def _filled_by_input(mdl, u_index: int) -> str:
    for name, sl in mdl.map_comp_to_u.items():
        idxs = np.arange(mdl.nu, dtype=np.int64)[sl]
        if int(u_index) in set(int(i) for i in np.asarray(idxs).reshape(-1)):
            return str(name)
    return str(int(u_index))


def _print_xu_split(mdl, x_ref: np.ndarray, x_test: np.ndarray, u_ref: np.ndarray, u_test: np.ndarray) -> None:
    _require_same("x", x_ref, x_test)
    _require_same("u", u_ref, u_test)
    nv = int(mdl.nv_motcal())
    ncon = int(mdl.nv_motcal_con())
    print("## x")
    rows: list[tuple[str, ...]] = []
    q_names: list[tuple[int, str]] = []
    for jnt in mdl.mechanism.ordered_joints():
        for q in np.asarray(jnt.conf.q_v_motcal__coor, dtype=np.int64).reshape(-1):
            q_names.append((int(q), _qddot_name(mdl, int(q))))
    for i, (q, qname) in enumerate(q_names):
        if i >= nv:
            break
        a = float(x_ref[i])
        b = float(x_test[i])
        rows.append((
            "qdot_v_motcal",
            "(1, 1)",
            _fmt_cmp(a),
            _fmt_cmp(b),
            _fmt_cmp(a - b),
            qname,
            _filled_by_state(mdl, q),
        ))
    i0 = nv
    for cnst in mdl.mechanism.constraint_list:
        n_eq = int(cnst.runtime.eq.ne)
        for k in range(n_eq):
            i = i0 + k
            if i >= x_ref.size:
                break
            a = float(x_ref[i])
            b = float(x_test[i])
            rows.append((
                "eff_motcal_con",
                "(1, 1)",
                _fmt_cmp(a),
                _fmt_cmp(b),
                _fmt_cmp(a - b),
                f"{cnst.uname}[{k + 1}]",
                str(cnst.uname),
            ))
        i0 += n_eq
    _print_table(("description", "dim", "ref", "test", "err", "map", "filled by"), rows)
    print("## u")
    urows: list[tuple[str, ...]] = []
    for entry in mdl.map_u_to_actuator:
        i = int(entry.u_index)
        if i >= u_ref.size:
            continue
        a = float(u_ref[i])
        b = float(u_test[i])
        urows.append((
            f"{entry.component}.{entry.channel}",
            "(1, 1)",
            _fmt_cmp(a),
            _fmt_cmp(b),
            _fmt_cmp(a - b),
            f"{entry.component}[{i + 1}]",
            _filled_by_input(mdl, i),
        ))
    _print_table(("description", "dim", "ref", "test", "err", "map", "filled by"), urows)


def _aug_row_desc(mdl) -> list[str]:
    desc = {}
    for jnt in mdl.mechanism.ordered_joints():
        rows = np.asarray(jnt.conf.q_v_motcal__coor, dtype=np.int64).reshape(-1)
        dofs = np.asarray(jnt.conf.dof__coor_motcal, dtype=np.int64).reshape(-1)
        n = min(int(rows.size), int(dofs.size))
        for k in range(n):
            desc[int(rows[k])] = f"{jnt.uname} {_dof_name(int(dofs[k]))}"
    nv = int(mdl.nv_motcal())
    i_row = nv
    for cnst in mdl.mechanism.constraint_list:
        n_eq = int(cnst.runtime.eq.ne)
        for k in range(n_eq):
            desc[i_row + k] = f"{cnst.uname} {k + 1}"
        i_row += n_eq
    n = i_row
    result = [desc.get(i, str(i + 1)) for i in range(n)]
    return result


def _motcmd_row_desc(mdl) -> list[str]:
    desc = {}
    for jnt in mdl.mechanism.ordered_joints():
        rows = np.asarray(jnt.conf.q_v_motcmd__coor, dtype=np.int64).reshape(-1)
        dofs = np.asarray(jnt.conf.dof__coor_motcmd, dtype=np.int64).reshape(-1)
        n = min(int(rows.size), int(dofs.size))
        for k in range(n):
            desc[int(rows[k])] = f"{jnt.uname} {_dof_name(int(dofs[k]))}"
    if len(desc) == 0:
        return []
    n = max(desc) + 1
    result = [desc.get(i, str(i + 1)) for i in range(n)]
    return result


def _res_vecs(eq_ref, eq_test, x_ref: np.ndarray, x_test: np.ndarray, u_ref: np.ndarray, u_test: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    xr = x_ref[: int(eq_ref.nx)]
    xt = x_test[: int(eq_test.nx)]
    ur = u_ref[: int(eq_ref.nu)]
    ut = u_test[: int(eq_test.nu)]
    ref = np.asarray(eq_ref.res(xr, ur), dtype=np.float64).reshape(-1)
    test = np.asarray(eq_test.res(xt, ut), dtype=np.float64).reshape(-1)
    err = ref - test
    return ref, test, err


def _res_cell(vec: np.ndarray, i: int) -> str:
    if i >= int(vec.size):
        return ""
    return _fmt_cmp(float(vec[i]))


def _print_desc(title: str, lines: list[str], eq_ref, eq_test, x_ref, x_test, u_ref, u_test) -> None:
    print(f"## {title}")
    ref, test, err = _res_vecs(eq_ref, eq_test, x_ref, x_test, u_ref, u_test)
    rows = []
    for i, text in enumerate(lines):
        rows.append((
            str(i + 1),
            text,
            "",
            _res_cell(ref, i),
            _res_cell(test, i),
            _res_cell(err, i),
        ))
    _print_table(("i", "description", "residual", "ref res", "test res", "res err"), rows)


def _sensor_residual(jnt, row: int) -> str:
    if int(row) < 3:
        return f"{jnt.uname}.con.frc[{int(row)}]"
    return f"{jnt.uname}.con.trq[{int(row) - 3}]"


def _effort_residual(jnt, row: int) -> str:
    axes = np.asarray(jnt.conf.dof__coor_motcmd, dtype=np.int64).reshape(-1)
    hits = np.flatnonzero(axes == int(row))
    k = 0 if hits.size == 0 else int(hits[0])
    if isinstance(jnt, (PrismaticJoint, CartesianJoint)):
        result = f"{jnt.uname}.eff.frc[{k}]"
        return result
    result = f"{jnt.uname}.eff.trq[{k}]"
    return result


def _body_related(eq, row: int) -> tuple[str, str]:
    from dynsysutils.physmdl.mechanical.dynamics.equation import BodySummedDynEquation

    parents = [eq.joint] if isinstance(eq, BodySummedDynEquation) else []
    for jnt in parents:
        dofs = np.asarray(jnt.conf.dof__coor_motcal, dtype=np.int64).reshape(-1)
        qs = np.asarray(jnt.conf.q_v_motcal__coor, dtype=np.int64).reshape(-1)
        con = set(int(i) for i in np.asarray(jnt.conf.q_v_motcal_con__coor, dtype=np.int64).reshape(-1))
        hits = np.flatnonzero(dofs == int(row))
        if hits.size > 0 and int(hits[0]) < int(qs.size):
            q = int(qs[int(hits[0])])
            kind = "constrained dof" if q in con else "structural dof"
            residual = ""
            if q in con:
                axes_m = np.asarray(jnt.conf.dof__coor_motcal, dtype=np.int64).reshape(-1)
                hits_m = np.flatnonzero(axes_m == int(row))
                k_m = 0 if hits_m.size == 0 else int(hits_m[0])
                if isinstance(jnt, (PrismaticJoint, CartesianJoint)):
                    residual = f"{jnt.uname}.eff.frc[{k_m}]"
                else:
                    residual = f"{jnt.uname}.eff.trq[{k_m}]"
            return f"related to {jnt.uname} {_dof_name(row)} ({kind})", residual
        motcmd = np.asarray(jnt.conf.dof__coor_motcmd, dtype=np.int64).reshape(-1)
        if int(row) in set(int(i) for i in motcmd):
            return (
                f"related to {jnt.uname} {_dof_name(row)} (motion constraint)",
                _effort_residual(jnt, row),
            )
        if not bool(jnt.structural_dof[int(row)]):
            return (
                f"related to {jnt.uname} {_dof_name(row)} (structural constraint)",
                _sensor_residual(jnt, row),
            )
    if len(parents) == 0:
        return "related to constraint", ""
    jnt = parents[0]
    return (
        f"related to {jnt.uname} {_dof_name(row)} (structural constraint)",
        _sensor_residual(jnt, row),
    )


def _print_body_desc(key: str, eq_ref, eq_test, x_ref, x_test, u_ref, u_test) -> None:
    ref, test, err = _res_vecs(eq_ref, eq_test, x_ref, x_test, u_ref, u_test)
    rows = []
    n = int(eq_ref.ne)
    for i in range(n):
        related, residual = _body_related(eq_ref, i)
        rows.append((
            str(i + 1),
            f"{key} {_dof_name(i)}",
            related,
            residual,
            _res_cell(ref, i),
            _res_cell(test, i),
            _res_cell(err, i),
        ))
    _print_table(("i", "body", "related", "residual", "ref res", "test res", "res err"), rows)


def _print_equation_group(
    title: str,
    eq_ref,
    eq_test,
    x_ref: np.ndarray,
    x_test: np.ndarray,
    u_ref: np.ndarray,
    u_test: np.ndarray,
    full: bool,
    mdl,
    desc: list[str] | None,
    with_xu: bool,
    body_key: str | None,
) -> None:
    if eq_ref is None or eq_test is None:
        raise ValueError(f"{title} missing")
    if int(eq_ref.ne) == 0 and int(eq_test.ne) == 0:
        print(f"## {title} (no equation)")
        return
    print(f"## {title}")
    if eq_ref.A.shape != eq_test.A.shape or eq_ref.F.shape != eq_test.F.shape:
        raise ValueError(
            f"{title} shape A {eq_ref.A.shape} vs {eq_test.A.shape}, F {eq_ref.F.shape} vs {eq_test.F.shape}"
        )
    _print_sizes(eq_ref, x_ref, u_ref)
    if desc is not None:
        _print_desc("equation description", desc, eq_ref, eq_test, x_ref, x_test, u_ref, u_test)
    if body_key is not None:
        _print_body_desc(body_key, eq_ref, eq_test, x_ref, x_test, u_ref, u_test)
    if with_xu:
        _print_xu_split(mdl, x_ref, x_test, u_ref, u_test)
    _print_matrix("A", eq_ref.A, eq_test.A, full)
    _print_columns(eq_ref, eq_test, x_ref, x_test, full)
    _print_matrix("F", eq_ref.F, eq_test.F, full)


def _print_edge_table(headers: tuple[str, ...], rows: list[tuple[str, ...]]) -> None:
    n_col = len(headers)
    display = list(rows) if len(rows) > 0 else [tuple(["(empty)"] + [""] * (n_col - 1))]
    widths = [len(headers[j]) for j in range(n_col)]
    cells = [[str(row[j]) if j < len(row) else "" for j in range(n_col)] for row in display]
    for row in cells:
        for j in range(n_col):
            widths[j] = max(widths[j], len(row[j]))
    rest_w = sum(widths[1:]) + max(0, n_col - 2)
    top = "+" + "=" * (widths[0] + 2) + "+" + "=" * (rest_w + 2) + "+"
    mid = "+" + "-" * (widths[0] + 2) + "+" + "-" * (rest_w + 2) + "+"
    head_rest = " ".join(headers[j].ljust(widths[j]) for j in range(1, n_col))
    print(top)
    print("| " + headers[0].ljust(widths[0]) + " | " + head_rest.ljust(rest_w) + " |")
    print(mid)
    for row in cells:
        rest = " ".join(row[j].ljust(widths[j]) for j in range(1, n_col))
        print("| " + row[0].ljust(widths[0]) + " | " + rest.ljust(rest_w) + " |")
    print(top)


def _print_matrix_val(name: str, a: np.ndarray, n_rows: int | None = None) -> None:
    aa = np.atleast_2d(np.asarray(a, dtype=np.float64))
    if n_rows is not None:
        aa = aa[: int(n_rows), :]
    print(f"## {name}")
    headers = tuple(["i"] + [str(j + 1) for j in range(aa.shape[1])])
    rows: list[tuple[str, ...]] = []
    for i in range(aa.shape[0]):
        cells = [str(i + 1)]
        for j in range(aa.shape[1]):
            cells.append(_fmt_cmp(float(aa[i, j])))
        rows.append(tuple(cells))
    _print_edge_table(headers, rows)


def _print_columns_val(eq, n_rows: int | None = None) -> None:
    cols = (
        ("C", _vec(eq.C)),
        ("G", _vec(eq.G)),
        ("K", _vec(eq.K)),
        ("D", _vec(eq.D)),
        ("E", _vec(eq.E)),
    )
    n = int(_vec(eq.C).size) if n_rows is None else int(n_rows)
    print("## C G K D E")
    rows = []
    for i in range(n):
        cells = [str(i + 1)]
        for _name, a in cols:
            cells.append(_fmt_cmp(float(a[i])) if i < int(a.size) else "")
        rows.append(tuple(cells))
    _print_table(("i",) + tuple(name for name, _a in cols), rows)


def _fmt_vec_cell(v: np.ndarray) -> str:
    result = " ".join(_fmt_cmp(float(a)) for a in np.asarray(v, dtype=np.float64).reshape(-1))
    return result


def _kin_names(jnt, accel: bool) -> str:
    if isinstance(jnt, (RevoluteJoint, GimbalJoint, SphericalJoint)):
        result = "kin.alpha" if accel else "kin.omega"
        return result
    result = "kin.acc" if accel else "kin.vel"
    return result


def _xdot_rows(mdl) -> list[tuple[int, str]]:
    rows: list[tuple[int, str]] = []
    for uname, idxs in mdl.map_comp_to_xdot.items():
        flat = np.asarray(idxs, dtype=np.int64).reshape(-1)
        jnt = mdl.comp_dict[uname]
        if not isinstance(jnt, Joint):
            continue
        vel = set(int(i) for i in np.asarray(jnt.conf.q_v_state__coor, dtype=np.int64).reshape(-1))
        sig = _kin_names(jnt, True)
        k_acc = 0
        for idx in flat:
            if int(idx) not in vel:
                continue
            rows.append((int(idx), f"{uname}.{sig}[{k_acc}]"))
            k_acc += 1
    rows.sort(key=lambda item: item[0])
    return rows


def _con_unknown_names(mdl) -> dict[int, str]:
    names: dict[int, str] = {}
    nv = int(mdl.nv_motcal())
    k = 0
    for jnt in mdl.mechanism.ordered_joints():
        n = int(np.asarray(jnt.conf.q_v_motcal_con__coor, dtype=np.int64).size)
        dofs = list(jnt.conf.dof_motcal_con)
        take = min(n, len(dofs))
        for j in range(take):
            ax = int(dofs[j])
            if ax < 3:
                names[nv + k + j] = f"{jnt.uname}.eff.frc[{ax}]"
            else:
                names[nv + k + j] = f"{jnt.uname}.eff.trq[{ax - 3}]"
        k += n
    return names


def _print_eq_unknowns(mdl, x_ref: np.ndarray, x_test: np.ndarray, n: int) -> None:
    print("## unknows description")
    state_of = _solved_state_index(mdl)
    sen_of = {idx: sen for idx, sen in _xdot_rows(mdl)}
    con_names = _con_unknown_names(mdl)
    rows: list[tuple[str, ...]] = []
    for i in range(n):
        a = float(x_ref[i]) if i < int(x_ref.size) else float("nan")
        b = float(x_test[i]) if i < int(x_test.size) else float("nan")
        if i in state_of:
            sen = sen_of.get(state_of[i], "")
        else:
            sen = con_names.get(i, "")
        rows.append((str(i + 1), _fmt_cmp(a), _fmt_cmp(b), _fmt_cmp(a - b), sen))
    _print_table(("i", "ref", "test", "err", "sen"), rows)


def _print_xdot_unknowns(mdl, xdot_ref: np.ndarray, xdot_test: np.ndarray) -> None:
    print("## unknows description")
    rows: list[tuple[str, ...]] = []
    for i_row, (idx, sen) in enumerate(_xdot_rows(mdl)):
        a = float(xdot_ref[idx]) if idx < int(xdot_ref.size) else float("nan")
        b = float(xdot_test[idx]) if idx < int(xdot_test.size) else float("nan")
        rows.append((str(i_row + 1), _fmt_cmp(a), _fmt_cmp(b), _fmt_cmp(a - b), sen))
    _print_table(("i", "ref", "test", "err", "sen"), rows)


def _solved_state_index(mdl) -> dict[int, int]:
    state_of: dict[int, int] = {}
    for jnt in mdl.mechanism.ordered_joints():
        co = np.asarray(jnt.conf.q_v_motcal__coor, dtype=np.int64).reshape(-1)
        st = np.asarray(jnt.conf.q_v_state__coor, dtype=np.int64).reshape(-1)
        n = min(int(co.size), int(st.size))
        for k in range(n):
            state_of[int(co[k])] = int(st[k])
    return state_of


def _print_solved_unknowns(mdl, x_ref: np.ndarray, x_test: np.ndarray, n: int) -> None:
    print("## solved Unknowd descirption")
    state_of = _solved_state_index(mdl)
    rows: list[tuple[str, ...]] = []
    for i in range(n):
        a = float(x_ref[i]) if i < int(x_ref.size) else float("nan")
        b = float(x_test[i]) if i < int(x_test.size) else float("nan")
        sen = _xdot_sen(mdl, state_of[i]) if i in state_of else ""
        rows.append((str(i + 1), _fmt_cmp(a), _fmt_cmp(b), _fmt_cmp(a - b), sen))
    _print_table(("i", "ref", "test", "err", "sen"), rows)


def _print_u_groups(mdl, u_ref: np.ndarray, u_test: np.ndarray) -> None:
    print("## u")
    urows: list[tuple[str, ...]] = []
    seen: dict[str, int] = {}
    i_row = 1
    for entry in mdl.map_u_to_actuator:
        i = int(entry.u_index)
        if i >= int(u_ref.size):
            continue
        k = seen.get(entry.component, 0)
        seen[entry.component] = k + 1
        jnt = mdl.comp_dict[entry.component]
        if isinstance(jnt, (PrismaticJoint, CartesianJoint)):
            sen = f"{entry.component}.eff.frc[{k}]"
        else:
            sen = f"{entry.component}.eff.trq[{k}]"
        a = float(u_ref[i]) if i < int(u_ref.size) else float("nan")
        b = float(u_test[i]) if i < int(u_test.size) else float("nan")
        urows.append((str(i_row), _fmt_cmp(a), _fmt_cmp(b), _fmt_cmp(a - b), sen))
        i_row += 1
    _print_table(("i", "ref", "test", "err", "sen"), urows)


def _aug_joint_dof(mdl) -> list[tuple[str, str]]:
    desc: dict[int, tuple[str, str]] = {}
    for jnt in mdl.mechanism.ordered_joints():
        rows = np.asarray(jnt.conf.q_v_motcal__coor, dtype=np.int64).reshape(-1)
        dofs = np.asarray(jnt.conf.dof__coor_motcal, dtype=np.int64).reshape(-1)
        n = min(int(rows.size), int(dofs.size))
        for k in range(n):
            desc[int(rows[k])] = (jnt.uname, _dof_name(int(dofs[k])))
    nv = int(mdl.nv_motcal())
    i_row = nv
    for cnst in mdl.mechanism.constraint_list:
        n_eq = int(cnst.runtime.eq.ne)
        for k in range(n_eq):
            desc[i_row + k] = (cnst.uname, str(k + 1))
        i_row += n_eq
    result = [desc.get(i, (str(i + 1), "")) for i in range(i_row)]
    return result


def _motcmd_joint_dof(mdl) -> list[tuple[str, str]]:
    desc: dict[int, tuple[str, str]] = {}
    for jnt in mdl.mechanism.ordered_joints():
        rows = np.asarray(jnt.conf.q_v_motcmd__coor, dtype=np.int64).reshape(-1)
        dofs = np.asarray(jnt.conf.dof__coor_motcmd, dtype=np.int64).reshape(-1)
        n = min(int(rows.size), int(dofs.size))
        for k in range(n):
            desc[int(rows[k])] = (jnt.uname, _dof_name(int(dofs[k])))
    if len(desc) == 0:
        return []
    n = max(desc) + 1
    result = [desc.get(i, (str(i + 1), "")) for i in range(n)]
    return result


def _constraint_effort(jnt, sen, i_step: int, ax: int) -> float:
    if int(ax) < 3:
        if not sen.has_sig("eff.frc"):
            raise ValueError(f"{jnt.uname} is constrained and has no effort sensor")
        sig = sen.get_sig("eff.frc")
        if sig.shape == ():
            value = float(sig.data[i_step])
        else:
            value = float(sig.data[i_step, int(ax)])
        return value
    if not sen.has_sig("eff.trq"):
        raise ValueError(f"{jnt.uname} is constrained and has no effort sensor")
    sig = sen.get_sig("eff.trq")
    if sig.shape == ():
        value = float(sig.data[i_step])
    else:
        value = float(sig.data[i_step, int(ax) - 3])
    return value


def _x_aug_with_qddot(
    mdl,
    eqs,
    qddot_state: np.ndarray,
    runrec: RunRec | None = None,
    i_step: int = 0,
) -> np.ndarray:
    x_aug = _x_aug_from_joints(mdl, eqs)
    qd = np.asarray(qddot_state, dtype=np.float64).reshape(-1)
    for jnt in mdl.mechanism.ordered_joints():
        co = np.asarray(jnt.conf.q_v_motcal__coor, dtype=np.int64).reshape(-1)
        st = np.asarray(jnt.conf.q_v_state__coor, dtype=np.int64).reshape(-1)
        n = min(int(co.size), int(st.size))
        for k in range(n):
            i_st = int(st[k])
            if i_st < int(qd.size):
                x_aug[int(co[k])] = float(qd[i_st])
    if runrec is None:
        return x_aug
    nv = int(mdl.nv_motcal())
    k_lam = 0
    for jnt in mdl.mechanism.ordered_joints():
        dofs = list(jnt.conf.dof_motcal_con)
        n = int(len(dofs))
        if n == 0:
            continue
        if jnt.uname not in runrec.plnt:
            raise ValueError(f"{jnt.uname} is constrained and has no effort sensor")
        sen = runrec.plnt[jnt.uname]
        for j in range(n):
            x_aug[nv + k_lam + j] = _constraint_effort(jnt, sen, i_step, int(dofs[j]))
        k_lam += n
    return x_aug


def _effort_sen(jnt, k: int) -> str:
    if isinstance(jnt, (PrismaticJoint, CartesianJoint)):
        result = f"{jnt.uname}.eff.frc[{k}]"
        return result
    result = f"{jnt.uname}.eff.trq[{k}]"
    return result


def _motcmd_residual(mdl) -> list[str]:
    residual: dict[int, str] = {}
    for jnt in mdl.mechanism.ordered_joints():
        rows = np.asarray(jnt.conf.q_v_motcmd__coor, dtype=np.int64).reshape(-1)
        n = int(rows.size)
        for k in range(n):
            residual[int(rows[k])] = _effort_sen(jnt, k)
    if len(residual) == 0:
        return []
    n = max(residual) + 1
    result = [residual.get(i, "(err)") for i in range(n)]
    return result


def _desc_sensor_value(runrec: RunRec | None, cell: str, i_step: int) -> float:
    if cell in ("(err)", "err", ""):
        return 0.0
    if runrec is None:
        raise ValueError(f"residual {cell} has no record")
    path = cell
    idx = 0
    if path.endswith("]") and "[" in path:
        path, idx_s = path[:-1].rsplit("[", 1)
        idx = int(idx_s)
    uname, sig = path.split(".", 1)
    data = np.asarray(runrec.plnt[uname].get_sig(sig).data[i_step], dtype=np.float64).reshape(-1)
    return float(data[idx])


def _print_desc_jd(
    lines: list[tuple[str, str]],
    eq,
    x_ref: np.ndarray,
    x_test: np.ndarray,
    u: np.ndarray,
    residual: list[str] | None = None,
    n_rows: int | None = None,
    runrec_ref: RunRec | None = None,
    runrec_test: RunRec | None = None,
    i_step: int = 0,
) -> None:
    _ = x_test
    n = int(eq.ne) if n_rows is None else int(n_rows)
    lines = lines[:n]
    _ref, eq_res, _err = _res_vecs(eq, eq, x_ref, x_ref, u, u)
    sen_ref = np.zeros(n, dtype=np.float64)
    sen_test = np.zeros(n, dtype=np.float64)
    rows = []
    for i, (joint, dof) in enumerate(lines):
        cell = "(err)" if residual is None or i >= len(residual) else residual[i]
        eq_i = float(eq_res[i]) if i < int(eq_res.size) else 0.0
        if cell in ("(err)", "err", ""):
            sen_ref_s = "-"
            sen_test_s = "-"
            sen_err_s = "-"
            eq_err_s = _fmt_cmp(0.0 - eq_i)
        else:
            sen_ref[i] = _desc_sensor_value(runrec_ref, cell, i_step)
            sen_test[i] = _desc_sensor_value(runrec_test, cell, i_step)
            sen_ref_s = _fmt_cmp(sen_ref[i])
            sen_test_s = _fmt_cmp(sen_test[i])
            sen_err_s = _fmt_cmp(sen_test[i] - sen_ref[i])
            eq_err_s = _fmt_cmp(sen_ref[i] - eq_i)
        st = "p" if eq_err_s in ("0.", "~0.") else "FAILED"
        rows.append((
            str(i + 1),
            joint,
            dof,
            cell,
            sen_ref_s,
            _fmt_cmp(eq_i),
            eq_err_s,
            sen_test_s,
            sen_err_s,
            st,
        ))
    _print_table(
        ("i", "joint", "dof", "res desc", "sen res (ref)", "eq res", "eq err", "sen res (test)", "sen err\n(ref vs test)", "status"),
        rows,
    )


def _joint_wrench(jnt) -> np.ndarray:
    w = np.zeros(6, dtype=np.float64)
    frc = np.asarray(jnt.runtime.constraint_force, dtype=np.float64).reshape(-1)
    trq = np.asarray(jnt.runtime.constraint_torque, dtype=np.float64).reshape(-1)
    w[: min(3, int(frc.size))] = frc[:3]
    w[3: 3 + min(3, int(trq.size))] = trq[:3]
    return w


def _body_interaction(mdl, key: str) -> tuple[np.ndarray, str]:
    from dynsysutils.physmdl.mechanical.dynamics.common import _upstream_body, joint_of_body

    body = mdl.comp_dict[key]
    w = np.zeros(6, dtype=np.float64)
    names: list[str] = []
    parent = joint_of_body(mdl.mechanism, body)
    if parent is not None:
        names.append(parent.uname)
        w = w + _joint_wrench(parent)
    for jnt in mdl.mechanism.ordered_joints():
        if jnt is parent or jnt.runtime.frame_B is None:
            continue
        up = _upstream_body(mdl.mechanism, jnt.runtime.frame_B)
        if up is body:
            names.append(jnt.uname)
            w = w - _joint_wrench(jnt)
    label = "+".join(names)
    return w, label


def _neighbor_ref(mdl, key: str, runrec_ref: RunRec, i_step: int) -> np.ndarray:
    from dynsysutils.physmdl.mechanical.dynamics.common import joint_motion_subspace
    body = mdl.comp_dict[key]
    R_body = np.asarray(body.runtime.frame.runtime.R, dtype=np.float64).reshape(3, 3)
    pairs = []
    if body.conf.attached_prnt_jnt_key is not None:
        pairs.append((mdl.comp_dict[body.conf.attached_prnt_jnt_key], True))
    if body.conf.attached_chld_jnt_keys is not None:
        for chld_name in body.conf.attached_chld_jnt_keys:
            pairs.append((mdl.comp_dict[chld_name], False))
    F_sum = np.zeros(3, dtype=np.float64)
    T_sum = np.zeros(3, dtype=np.float64)
    for jnt, is_parent in pairs:
        sen = runrec_ref.plnt[jnt.uname]
        F_base = np.asarray(sen.get_sig("con.frc").data[i_step], dtype=np.float64).reshape(3)
        T_base = np.asarray(sen.get_sig("con.trq").data[i_step], dtype=np.float64).reshape(3)
        R_base = np.asarray(jnt.runtime.frame_B.runtime.R, dtype=np.float64).reshape(3, 3)
        S = joint_motion_subspace(jnt)
        F_world = R_base @ F_base
        T_world = R_base @ T_base
        if sen.has_sig("eff.frc"):
            eff_f = np.asarray(sen.get_sig("eff.frc").data[i_step], dtype=np.float64).reshape(-1)
            if eff_f.size > 0 and bool(np.all(np.isfinite(eff_f))):
                if eff_f.size == 1:
                    F_world = F_world + S[:3, 0] * float(eff_f[0])
                else:
                    F_world = F_world + R_base @ eff_f[:3]
        if sen.has_sig("eff.trq"):
            eff_t = np.asarray(sen.get_sig("eff.trq").data[i_step], dtype=np.float64).reshape(-1)
            if eff_t.size > 0 and bool(np.all(np.isfinite(eff_t))):
                if eff_t.size == 1:
                    T_world = T_world + S[3:6, 0] * float(eff_t[0])
                else:
                    T_world = T_world + R_base @ eff_t[:3]
        k_j = 0.0 if jnt.param.k is None else float(jnt.param.k)
        c_j = 0.0 if jnt.param.c is None else float(jnt.param.c)
        q_eq_raw = jnt.param.q_eq
        q_eq = None if np.ndim(q_eq_raw) != 0 else float(q_eq_raw)
        if q_eq is not None and sen.has_sig("kin.pos"):
            q_j = float(np.asarray(sen.get_sig("kin.pos").data[i_step], dtype=np.float64).reshape(-1)[0])
            qd_j = float(np.asarray(sen.get_sig("kin.vel").data[i_step], dtype=np.float64).reshape(-1)[0])
            internal = -(k_j * (q_j - q_eq) + c_j * qd_j)
            F_world = F_world + S[:3, 0] * internal
        elif q_eq is not None and sen.has_sig("kin.theta"):
            q_j = float(np.asarray(sen.get_sig("kin.theta").data[i_step], dtype=np.float64).reshape(-1)[0])
            qd_j = float(np.asarray(sen.get_sig("kin.omega").data[i_step], dtype=np.float64).reshape(-1)[0])
            internal = -(k_j * (q_j - q_eq) + c_j * qd_j)
            T_world = T_world + S[3:6, 0] * internal
        if not is_parent:
            F_world = -F_world
            T_world = -T_world
        F_fBody = R_body.T @ F_world
        T_fBody = R_body.T @ T_world
        r_jnt_rel_cBody = np.asarray(jnt.runtime.frame_B.runtime.r_o, dtype=np.float64).reshape(3) - np.asarray(body.runtime.frame_com.runtime.r_o, dtype=np.float64).reshape(3)
        r_jnt_rel_cBody_fBody = R_body.T @ r_jnt_rel_cBody
        F_sum = F_sum + F_fBody
        T_sum = T_sum + T_fBody + cross(r_jnt_rel_cBody_fBody, F_fBody)
    ref = np.zeros(6, dtype=np.float64)
    ref[:3] = F_sum
    ref[3:6] = T_sum
    return ref


def _print_body_eval(key: str, eq, x_ref, x_test, u, wrench: np.ndarray | None, wrench_name: str, mdl=None, runrec_ref: RunRec | None = None, i_step: int = 0, store: dict | None = None, runrec_test: RunRec | None = None, print_mode: PrintMode = PrintMode.Basic) -> None:
    _ = x_test
    _ = wrench
    _eq_ref, eq_res_ref, _err = _res_vecs(eq, eq, x_ref, x_ref, u, u)
    ref_res_value = _eq_ref
    test_res_value = np.zeros_like(eq_res_ref)
    if wrench_name == "joint interaction" and mdl is not None and runrec_ref is not None:
        ref_res_value = _neighbor_ref(mdl, key, runrec_ref, i_step)
        if runrec_test is not None:
            test_res_value = _neighbor_ref(mdl, key, runrec_test, i_step)
    if wrench_name == "joint total" and runrec_ref is not None and eq.joint is not None:
        ref_res_value = _joint_total(eq.joint, runrec_ref.plnt[key], i_step)
        if runrec_test is not None:
            test_res_value = _joint_total(eq.joint, runrec_test.plnt[key], i_step)
    if wrench_name == "joint interaction" and mdl is not None:
        body = mdl.comp_dict[key]
    rows = []
    n = int(eq.ne)
    desc: list[str] = []
    related_col: list[str] = []
    for i in range(n):
        related, residual = _body_related(eq, i)
        if related.startswith("related to "):
            related = related[len("related to "):]
        if residual == "":
            residual = "(err)"
        if wrench_name == "joint interaction":
            residual = "jnt interact"
        desc.append(residual)
        kind = related
        if "(" in related and related.endswith(")"):
            kind = related[related.rfind("(") + 1 : -1]
        kind = (
            kind.replace("structural constraint", "strct con")
            .replace("motion constraint", "mot con")
            .replace("constrained dof", "con dof")
            .replace("structural dof", "strct dof")
        )
        related_col.append(kind)
    eq_err = ref_res_value - eq_res_ref
    sen_err = test_res_value - ref_res_value
    tail = ("res desc", "sen res (ref)", "eq res", "eq err", "sen res (test)", "sen err\n(ref vs test)", "status")
    if wrench_name == "joint interaction":
        if print_mode == PrintMode.Full:
            att_prnt = "" if body.conf.attached_prnt_jnt_key is None else body.conf.attached_prnt_jnt_key
            att_chld = "" if body.conf.attached_chld_jnt_keys is None else ", ".join(body.conf.attached_chld_jnt_keys)
            print(f"attached parent joint: {att_prnt}")
            print(f"attached child joints: {att_chld}")
        headers = ("i", "dof", *tail)
        for i in range(n):
            no_sen = desc[i] in ("(err)", "err", "")
            eq_err_s = _res_cell(eq_err, i)
            st = "p" if eq_err_s in ("0.", "~0.") else "FAILED"
            rows.append((
                str(i + 1),
                _dof_name(i),
                desc[i],
                "-" if no_sen else _res_cell(ref_res_value, i),
                _res_cell(eq_res_ref, i),
                eq_err_s,
                "-" if no_sen else _res_cell(test_res_value, i),
                "-" if no_sen else _res_cell(sen_err, i),
                st,
            ))
    else:
        child_name = ""
        if mdl is not None and eq.joint is not None:
            for comp in mdl.mechanism.body_dict.values():
                chain = comp.conf.prnt_jnt_chain_keys
                if eq.joint.uname not in chain:
                    continue
                parent_chain: list[str] = []
                if comp.conf.attached_prnt_body_key is not None:
                    parent_chain = mdl.mechanism.body_dict[comp.conf.attached_prnt_body_key].conf.prnt_jnt_chain_keys
                if eq.joint.uname not in parent_chain:
                    child_name = comp.uname
                    break
        if print_mode == PrintMode.Full:
            print(f"child body: {child_name}")
        headers = ("i", "coor", "coor desc", *tail)
        for i in range(n):
            no_sen = desc[i] in ("(err)", "err", "")
            eq_i = float(eq_res_ref[i]) if i < int(eq_res_ref.size) else 0.0
            if no_sen:
                sen_ref_s = "-"
                sen_test_s = "-"
                sen_err_s = "-"
                eq_err_s = _fmt_cmp(0.0 - eq_i)
            else:
                sen_r = _desc_sensor_value(runrec_ref, desc[i], i_step)
                sen_t = _desc_sensor_value(runrec_test, desc[i], i_step)
                sen_ref_s = _fmt_cmp(sen_r)
                sen_test_s = _fmt_cmp(sen_t)
                sen_err_s = _fmt_cmp(sen_t - sen_r)
                eq_err_s = _fmt_cmp(sen_r - eq_i)
            st = "p" if eq_err_s in ("0.", "~0.") else "FAILED"
            rows.append((
                str(i + 1),
                _dof_name(i),
                related_col[i],
                desc[i],
                sen_ref_s,
                _fmt_cmp(eq_i),
                eq_err_s,
                sen_test_s,
                sen_err_s,
                st,
            ))
    ref = ref_res_value
    test = eq_res_ref
    err = eq_err
    _print_table(headers, rows)
    if store is not None and wrench_name in ("joint interaction", "joint total"):
        store[key] = {
            "ref": ref.copy(),
            "test": test.copy(),
            "err": err.copy(),
            "headers": headers,
            "rows": rows,
        }


def _print_eval_group(
    title: str,
    eq,
    x_ref: np.ndarray,
    x_test: np.ndarray,
    u: np.ndarray,
    mdl,
    desc: list[tuple[str, str]] | None,
    with_xu: bool,
    body_key: str | None,
    xdot_ref: np.ndarray | None = None,
    xdot_test: np.ndarray | None = None,
    solved: bool = False,
    wrench: np.ndarray | None = None,
    wrench_name: str = "",
    residual: list[str] | None = None,
    u_cmp: np.ndarray | None = None,
    runrec_ref: RunRec | None = None,
    i_step: int = 0,
    store: dict | None = None,
    heading: str | None = None,
    n_rows: int | None = None,
    runrec_test: RunRec | None = None,
    print_mode: PrintMode = PrintMode.Basic,
) -> None:
    if heading is not None:
        print(f"## {heading}")
    if eq is None:
        raise ValueError(f"{title} missing")
    n_show = int(eq.ne) if n_rows is None else int(n_rows)
    if n_show == 0:
        return
    if print_mode == PrintMode.Full:
        _print_sizes(eq, x_test, u, n_rows)
    if desc is not None:
        _print_desc_jd(desc, eq, x_ref, x_test, u, residual, n_rows, runrec_ref, runrec_test, i_step)
    if body_key is not None:
        _print_body_eval(body_key, eq, x_ref, x_test, u, wrench, wrench_name, mdl, runrec_ref, i_step, store, runrec_test, print_mode)
    if with_xu and print_mode == PrintMode.Full:
        n_unk = int(eq.nx) if n_rows is None else int(n_rows)
        _print_eq_unknowns(mdl, x_ref, x_test, n_unk)
        if n_rows is None and xdot_ref is not None and xdot_test is not None:
            _print_u_groups(mdl, u, u if u_cmp is None else u_cmp)
    if solved and print_mode == PrintMode.Full:
        _print_solved_unknowns(mdl, x_ref, x_test, int(eq.nx))
    if print_mode == PrintMode.Full:
        _print_matrix_val("A", eq.A, n_rows)
        _print_columns_val(eq, n_rows)
        _print_matrix_val("F", eq.F, n_rows)


def _section_max_err(
    eq,
    x_ref: np.ndarray,
    u: np.ndarray,
    n_rows: int | None,
    desc,
    residual: list[str] | None,
    body_key: str | None,
    mdl,
    wrench_name: str,
    runrec_ref: RunRec | None,
    runrec_test: RunRec | None,
    i_step: int,
) -> float:
    if eq is None:
        return 0.0
    n = int(eq.ne) if n_rows is None else int(n_rows)
    if n == 0:
        return 0.0
    _ref_v, eq_res, _err_v = _res_vecs(eq, eq, x_ref, x_ref, u, u)
    eq_res = np.asarray(eq_res, dtype=np.float64).reshape(-1)
    max_e = 0.0
    if desc is not None:
        lines = list(desc)[:n]
        for i, _jd in enumerate(lines):
            cell = "(err)" if residual is None or i >= len(residual) else residual[i]
            eq_i = float(eq_res[i]) if i < int(eq_res.size) else 0.0
            if cell in ("(err)", "err", ""):
                max_e = max(max_e, abs(eq_i))
            else:
                sr = _desc_sensor_value(runrec_ref, cell, i_step)
                st = _desc_sensor_value(runrec_test, cell, i_step)
                max_e = max(max_e, abs(sr - eq_i), abs(st - sr))
        return max_e
    if body_key is not None and wrench_name == "joint total":
        for i in range(n):
            _related, residual = _body_related(eq, i)
            if residual == "":
                residual = "(err)"
            eq_i = float(eq_res[i]) if i < int(eq_res.size) else 0.0
            if residual in ("(err)", "err"):
                max_e = max(max_e, abs(eq_i))
            else:
                sr = _desc_sensor_value(runrec_ref, residual, i_step)
                st = _desc_sensor_value(runrec_test, residual, i_step)
                max_e = max(max_e, abs(sr - eq_i), abs(st - sr))
        return max_e
    if body_key is not None:
        ref_res = eq_res.copy()
        test_res = np.zeros_like(eq_res)
        if wrench_name == "joint interaction" and mdl is not None and runrec_ref is not None:
            ref_res = _neighbor_ref(mdl, body_key, runrec_ref, i_step)
            if runrec_test is not None:
                test_res = _neighbor_ref(mdl, body_key, runrec_test, i_step)
        if wrench_name == "joint total" and runrec_ref is not None and eq.joint is not None:
            ref_res = _joint_total(eq.joint, runrec_ref.plnt[body_key], i_step)
            if runrec_test is not None:
                test_res = _joint_total(eq.joint, runrec_test.plnt[body_key], i_step)
        ref_v = np.asarray(ref_res, dtype=np.float64).reshape(-1)
        test_v = np.asarray(test_res, dtype=np.float64).reshape(-1)
        n_use = min(n, int(eq_res.size), int(ref_v.size))
        if n_use > 0:
            max_e = max(max_e, float(np.nanmax(np.abs(ref_v[:n_use] - eq_res[:n_use]))))
        n_sen = min(n, int(ref_v.size), int(test_v.size))
        if n_sen > 0:
            max_e = max(max_e, float(np.nanmax(np.abs(test_v[:n_sen] - ref_v[:n_sen]))))
        return max_e
    if int(eq_res.size) > 0:
        max_e = float(np.nanmax(np.abs(eq_res[:n])))
    return max_e


def evaluate_eq_singlestep(
    mdl,
    runrec_ref: RunRec,
    runrec_test: RunRec,
    i_step: int,
    print_mode: PrintMode | None = None,
    invalid_only: bool = False,
):
    import contextlib
    import io

    from dynsysutils.physmdl.mechanical.utils.evaluate.res import (
        MdlEvlEqSection,
        MdlEvlEqSingleStepRes,
    )

    pure_store: dict = {}
    mode = PrintMode.Basic if print_mode is None else print_mode
    if not mdl.conf.sense_deriv_dependent:
        res_eq = MdlEvlEqSingleStepRes(
            i_step=i_step,
            tag_ref=runrec_ref.tag,
            tag_test=runrec_test.tag,
            note="derivative sensors are not stored",
            sections=[],
            n_fail=0,
            res_print_mode=mode,
        )
        if mode != PrintMode.none:
            res_eq.print(print_mode=mode)
        return res_eq
    x = np.asarray(runrec_ref.sys["x_plnt"].get_sig("x_plnt").data[i_step, :], dtype=np.float64)
    u_plnt = np.asarray(runrec_ref.sys["u_plnt"].get_sig("u_plnt").data[i_step, :], dtype=np.float64)
    x_other = np.asarray(runrec_test.sys["x_plnt"].get_sig("x_plnt").data[i_step, :], dtype=np.float64)
    u_other = np.asarray(runrec_test.sys["u_plnt"].get_sig("u_plnt").data[i_step, :], dtype=np.float64)
    note = ""
    if np.max(np.abs(x - x_other)) > _CMP_TOL or np.max(np.abs(u_plnt - u_other)) > _CMP_TOL:
        note = "evaluate_eq_singlestep: x/u differ between ref and test; printing equations anyway"
    xdot_ref = np.asarray(runrec_ref.sys["xdot_plnt"].get_sig("xdot_plnt").data[i_step, :], dtype=np.float64)
    t = np.float64(runrec_ref.timespan[i_step])
    xdot_test = np.asarray(mdl.xdot_fcn(t, x, u_plnt), dtype=np.float64).reshape(-1)
    for sc in mdl.mechanism.cntc_list:
        if not isinstance(sc, SpatialContact):
            continue
        sen_cntc = sc.gen_recdata_list()
        sen_b1 = sc.body1.gen_recdata_list()
        sen_b2 = sc.body2.gen_recdata_list()
        if len(sen_cntc) == 0 or len(sen_b1) == 0 or len(sen_b2) == 0:
            continue
        name_sen1 = sen_b1[0].name
        name_sen2 = sen_b2[0].name
        r_cBody1 = runrec_ref.bag_dict["mdl"][name_sen1].get_sig("com.pos").data[i_step, :]
        r_cBody2 = runrec_ref.bag_dict["mdl"][name_sen2].get_sig("com.pos").data[i_step, :]
        r_cntc = runrec_ref.bag_dict["mdl"][sen_cntc[0].name].get_sig("r_cntc").data[i_step, :]
        F_cntc = runrec_ref.bag_dict["mdl"][sen_cntc[0].name].get_sig("F_cntc").data[i_step, :]
        sc._eval__in_progress = True
        sc._eval__F_cntc = F_cntc
        sc._eval__r_cntc_rel_cBody2 = r_cntc - r_cBody2
        sc._eval__r_cntc_rel_cBody1 = r_cntc - r_cBody1
    mdl._create_equations()
    if mdl.conf.sense_deriv_dependent:
        xdot_sol = mdl._solve_equation(u_plnt)
        mdl._sense_deriv(u_plnt, xdot_sol)
    for sc in mdl.mechanism.cntc_list:
        if isinstance(sc, SpatialContact):
            sc._eval__in_progress = False
    eqs = mdl.runtime.equations
    nu = 0 if eqs.motcal_aug is None else int(eqs.motcal_aug.nu)
    u = np.asarray(u_plnt[:nu], dtype=np.float64).reshape(-1)
    x_ref = _x_aug_with_qddot(mdl, eqs, xdot_ref, runrec_ref, i_step)
    x_test = _x_aug_with_qddot(mdl, eqs, xdot_test)
    nv_dyn = int(mdl.nv_motcal())
    sections: list[MdlEvlEqSection] = []
    n_fail = 0

    def _section_is_invalid(
        eq,
        n_rows: int | None,
        desc,
        residual: list[str] | None,
        body_key: str | None,
        wrench_name: str,
    ) -> bool:
        max_e = _section_max_err(
            eq, x_ref, u, n_rows, desc, residual, body_key, mdl,
            wrench_name, runrec_ref, runrec_test, i_step,
        )
        result = max_e > _CMP_TOL
        return result

    def _store_printed(invalid: bool, group: str, fn: Callable[[PrintMode], None]) -> None:
        nonlocal n_fail
        buf_b = io.StringIO()
        with contextlib.redirect_stdout(buf_b):
            fn(PrintMode.Basic)
        buf_f = io.StringIO()
        with contextlib.redirect_stdout(buf_f):
            fn(PrintMode.Full)
        sections.append(
            MdlEvlEqSection(
                text=buf_b.getvalue(),
                invalid=invalid,
                group=group,
                text_full=buf_f.getvalue(),
            )
        )
        if invalid:
            n_fail = n_fail + 1

    invalid = _section_is_invalid(eqs.motcal_aug, None, _aug_joint_dof(mdl), None, None, "")
    def _print_aug(pm: PrintMode) -> None:
        _print_eval_group(
            "augment equation",
            eqs.motcal_aug,
            x_ref, x_test, u, mdl,
            _aug_joint_dof(mdl),
            True,
            None,
            xdot_ref=xdot_ref,
            xdot_test=xdot_test,
            u_cmp=u_other,
            runrec_ref=runrec_ref,
            runrec_test=runrec_test,
            i_step=i_step,
            print_mode=pm,
        )
    _store_printed(invalid, "augment equation", _print_aug)

    mot_ne = 0 if eqs.motcmd is None else int(eqs.motcmd.ne)
    if mot_ne == 0:
        sections.append(
            MdlEvlEqSection(text="", invalid=False, group="motion commanded equation (no equation)")
        )
    else:
        invalid = _section_is_invalid(
            eqs.motcmd, None, _motcmd_joint_dof(mdl), _motcmd_residual(mdl), None, "",
        )
        def _print_mot(pm: PrintMode) -> None:
            _print_eval_group(
                "motion commanded equation",
                eqs.motcmd,
                x_ref, x_test, u, mdl,
                _motcmd_joint_dof(mdl),
                False,
                None,
                residual=_motcmd_residual(mdl),
                runrec_ref=runrec_ref,
                runrec_test=runrec_test,
                i_step=i_step,
                print_mode=pm,
            )
        _store_printed(invalid, "motion commanded equation", _print_mot)

    invalid = _section_is_invalid(eqs.motcal_aug, nv_dyn, _aug_joint_dof(mdl), None, None, "")
    def _print_dyn(pm: PrintMode) -> None:
        _print_eval_group(
            "dynamic equation",
            eqs.motcal_aug,
            x_ref, x_test, u, mdl,
            _aug_joint_dof(mdl),
            True,
            None,
            n_rows=nv_dyn,
            runrec_ref=runrec_ref,
            runrec_test=runrec_test,
            i_step=i_step,
            print_mode=pm,
        )
    _store_printed(invalid, "dynamic equation", _print_dyn)

    joint_store: dict = {}
    for key in sorted(eqs.summed_fBase_dict):
        invalid = _section_is_invalid(
            eqs.summed_fBase_dict[key], None, None, None, key, "joint total",
        )
        def _print_sum(pm: PrintMode, key=key) -> None:
            _print_eval_group(
                f"summed {key}",
                eqs.summed_fBase_dict[key],
                x_ref, x_test, u, mdl,
                None,
                False,
                key,
                wrench_name="joint total",
                runrec_ref=runrec_ref,
                i_step=i_step,
                store=joint_store,
                heading=key,
                runrec_test=runrec_test,
                print_mode=pm,
            )
        _store_printed(invalid, "summed equation", _print_sum)
    for key in sorted(eqs.pure_dict):
        invalid = _section_is_invalid(
            eqs.pure_dict[key], None, None, None, key, "joint interaction",
        )
        def _print_pure(pm: PrintMode, key=key) -> None:
            _print_eval_group(
                f"pure {key}",
                eqs.pure_dict[key],
                x_ref, x_test, u, mdl,
                None,
                False,
                key,
                wrench_name="joint interaction",
                runrec_ref=runrec_ref,
                i_step=i_step,
                store=pure_store,
                heading=key,
                runrec_test=runrec_test,
                print_mode=pm,
            )
        _store_printed(invalid, "pure equations", _print_pure)
    pure_store["joint_total"] = joint_store
    res_eq = MdlEvlEqSingleStepRes(
        i_step=i_step,
        tag_ref=runrec_ref.tag,
        tag_test=runrec_test.tag,
        note=note,
        sections=sections,
        n_fail=n_fail,
        res_print_mode=mode,
    )
    if mode != PrintMode.none:
        res_eq.print(print_mode=mode, invalid_only=invalid_only)
    return res_eq


def evaluate_singlestep(
    mdl,
    recdata: RunRec,
    tag: str,
    evlopt,
    i_step: int,
    print_mode: PrintMode | None = None,
):
    mode = _print_mode(print_mode)
    summary = evaluate(
        mdl=mdl,
        runrec_ref=recdata,
        tag=tag,
        evlopt=evlopt,
        print_mode=PrintMode.none,
        i_eval=i_step,
    )
    dyn_slot = summary["dyn_slot"]
    shown = recdata.tag if recdata.tag != "" else tag
    n_fail = (
        len(summary["body_kin_first"])
        + len(summary["cntc_kin_first"])
        + len(summary["cntc_dyn_first"])
        + sum(len(bucket["first"]) for bucket in dyn_slot.values())
    )
    na_items = _na_names(
        dyn_slot,
        summary["body_kin_skips"],
        summary["cntc_kin_skips"],
        summary["cntc_dyn_skips"],
    )
    full = True
    step_tables = []
    step_tables.append(_print_eval_step_category(
        "body kinematics", summary["body_kin_sq"], summary["body_kin_max"],
        summary["body_kin_first"], evlopt.tol, i_step, summary["body_kin_first_vec"],
        summary["body_kin_skips"], full, do_print=False,
    ))
    for cat, bucket in dyn_slot.items():
        step_tables.append(_print_eval_step_category(
            cat, bucket["sq"], bucket["max"], bucket["first"],
            evlopt.tol, i_step, bucket["vec"], bucket["skips"], full, do_print=False,
        ))
    step_tables.append(_print_eval_step_category(
        "contact kinematics", summary["cntc_kin_sq"], summary["cntc_kin_max"],
        summary["cntc_kin_first"], evlopt.tol, i_step, summary["cntc_kin_first_vec"],
        summary["cntc_kin_skips"], full, do_print=False,
    ))
    step_tables.append(_print_eval_step_category(
        "contact dynamics", summary["cntc_dyn_sq"], summary["cntc_dyn_max"],
        summary["cntc_dyn_first"], evlopt.tol, i_step, summary["cntc_dyn_first_vec"],
        summary["cntc_dyn_skips"], full, do_print=False,
    ))
    from dynsysutils.physmdl.mechanical.utils.evaluate.res import EvalData, MdlEvlSingleStepRes

    raw = summary.data.raw
    raw["step_tables"] = step_tables
    evdata = EvalData(raw)
    evdata.tag = shown
    evdata.tol = evlopt.tol
    evdata.n_fail = n_fail
    evdata.na_items = na_items
    evdata.tables = list(summary.data.tables)
    evdata.step_tables = step_tables
    evdata.i_step = i_step
    res_evalstep = MdlEvlSingleStepRes(data=evdata, res_print_mode=mode)
    if mode != PrintMode.none:
        res_evalstep.print(print_mode=mode)
    return res_evalstep

