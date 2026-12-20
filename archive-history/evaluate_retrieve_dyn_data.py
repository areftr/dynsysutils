# Archived from physmdl/mechanical/utils/evaluate/core.py (unused live).
def _pack_equation(eq) -> dict[str, np.ndarray]:
    packed = {
        "M": eq.M.copy(),
        "C": eq.C.copy(),
        "G": eq.G.copy(),
        "K": eq.K.copy(),
        "D": eq.D.copy(),
        "F": eq.F.copy(),
        "E": eq.E.copy(),
    }
    return packed


def retrieve_dyn_data(mdl, recdata: RunRec, i_step: int = 0):
    import copy

    from dynsysutils.physmdl.mechanical.dynamics.equation import MechanicalEquations

    x = recdata.sys["x_plnt"].get_sig("x_plnt").data[i_step, :]
    u = recdata.sys["u_plnt"].get_sig("u_plnt").data[i_step, :]
    t = np.float64(recdata.timespan[i_step])
    mdl.xdot_fcn(t, x, u)
    eqs = copy.deepcopy(mdl.equations)
    eqs.tag = recdata.tag
    eqs.x = _x_aug_from_joints(mdl, eqs)
    nu = 0 if eqs.motcal_aug is None else int(eqs.motcal_aug.nu)
    eqs.u = np.asarray(u[:nu], dtype=np.float64).reshape(-1).copy()
    result: MechanicalEquations = eqs
    return result
