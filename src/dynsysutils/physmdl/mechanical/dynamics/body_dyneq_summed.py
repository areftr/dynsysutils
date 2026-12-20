import numpy as np

from dynsysutils.physmdl.mechanical.dynamics.equation import BodyPureDynEquation, BodySummedDynEquation
from dynsysutils.physmdl.mechanical.mechanism.body.body import RigidBody
from dynsysutils.physmdl.mechanical.mechanism.mechanism import Mechanism


def _copy_body_eq(
    eq: BodyPureDynEquation,
    nu: int,
    out: BodyPureDynEquation | None = None,
) -> BodyPureDynEquation:
    if out is None or out.nx != eq.nx or out.nu != nu or out.body is not eq.body:
        out = BodyPureDynEquation(eq.body, eq.nx, nu)
    out.M[:, :] = eq.M
    out.C[:] = eq.C
    out.G[:] = eq.G
    out.K[:] = eq.K
    out.D[:] = eq.D
    out.E[:] = eq.E
    out.F[:, :] = 0.0
    n_copy = min(int(eq.nu), int(nu))
    if n_copy > 0:
        out.F[:, :n_copy] = eq.F[:, :n_copy]
    return out


def calculate_summed_dyn_dict(
    mech: Mechanism,
    pure_dyn_dict: dict[str, BodyPureDynEquation],
    nv_motcal_aug: int,
    nu_effcmd: int,
    summed: dict[str, BodySummedDynEquation] | None = None,
    work: dict[str, BodyPureDynEquation] | None = None,
) -> dict[str, BodySummedDynEquation]:
    _ = nv_motcal_aug
    if summed is None:
        summed = {}
    if work is None:
        work = {}

    def fill_chain(eq_body_fBody: BodyPureDynEquation) -> BodySummedDynEquation:
        body = eq_body_fBody.body
        if len(body.conf.prnt_jnt_chain_keys) == 0:
            eq_jnt_fJntB = eq_body_fBody.convert_to_summed()
        parent_chain: list[str] = []
        if body.conf.attached_prnt_body_key is not None:
            parent_chain = mech.body_dict[body.conf.attached_prnt_body_key].conf.prnt_jnt_chain_keys
        for jnt_name in body.conf.prnt_jnt_chain_keys:
            if jnt_name in parent_chain:
                break
            jnt = mech.joint_dict[jnt_name]
            r_pJnt_rel_cBody = jnt.runtime.frame_B.runtime.r_o - body.runtime.frame_com.runtime.r_o
            R_fJntB_rel_fBody = jnt.runtime.frame_B.runtime.R.T @ body.runtime.frame.runtime.R
            r_fJnt = jnt.runtime.frame_B.runtime.R.T @ r_pJnt_rel_cBody
            held = summed.get(jnt.uname)
            eq_jnt_fJntB = eq_body_fBody.convert(
                R_fJntB_rel_fBody, r_fJnt, joint=jnt, dst=held,
            )
            K_int, D_int = jnt.calculate_internal()
            eq_jnt_fJntB.K[:] = K_int
            eq_jnt_fJntB.D[:] = D_int
            eq_jnt_fJntB.F[:, :] = 0.0
            for i_e, ax in enumerate(jnt.conf.dof_effcmd):
                eq_jnt_fJntB.F[int(ax), int(jnt.conf.u_effort_indices[i_e])] = np.float64(1.0)
            summed[jnt.uname] = eq_jnt_fJntB
        return eq_jnt_fJntB

    def recursive_sum(body: RigidBody) -> BodyPureDynEquation:
        eq_body_fBody = _copy_body_eq(
            pure_dyn_dict[body.uname], nu_effcmd, work.get(body.uname),
        )
        work[body.uname] = eq_body_fBody
        for attChildBody_name in body.conf.attached_chld_body_keys:
            eq_attChldBody_fAttChldbody = recursive_sum(mech.body_dict[attChildBody_name])
            eq_attchldJnt_fAttChldJntB = fill_chain(eq_attChldBody_fAttChldbody)
            attChldJnt = eq_attchldJnt_fAttChldJntB.joint
            R_fAttPjntB_rel_fBody = body.runtime.frame.runtime.R.T @ attChldJnt.runtime.frame_B.runtime.R
            r_cBody_rel_attChldJnt_fBody = body.runtime.frame.runtime.R.T @ (
                body.runtime.frame_com.runtime.r_o - attChldJnt.runtime.frame_B.runtime.r_o
            )
            eq_attchldJnt_fBody = eq_attchldJnt_fAttChldJntB.convert(
                R=R_fAttPjntB_rel_fBody,
                r=r_cBody_rel_attChldJnt_fBody,
            )
            eq_attchldJnt_fBody.F[:, :] = 0.0
            eq_body_fBody.sum(eq_attchldJnt_fBody)
        fill_chain(eq_body_fBody)
        return eq_body_fBody

    for root_body in mech.root_body_list():
        recursive_sum(root_body)
    return summed
