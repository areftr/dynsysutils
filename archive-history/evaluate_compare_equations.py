# Archived from physmdl/mechanical/utils/evaluate/core.py (unused live).
def compare_equations(
    dyneqs_ref,
    dyneqs_test,
    i_step: int,
    print_mode: PrintMode | None = None,
    mdl=None,
) -> None:
    mode = PrintMode.Basic if print_mode is None else print_mode
    if mode == PrintMode.Verdict:
        raise NotImplementedError("PrintMode.Verdict is not implemented")
    if mode == PrintMode.none:
        return
    if mdl is None:
        raise ValueError("compare_equations requires the model")
    full = mode == PrintMode.Full
    x_ref = _vec(dyneqs_ref.x)
    x_test = _vec(dyneqs_test.x)
    u_ref = _vec(dyneqs_ref.u)
    u_test = _vec(dyneqs_test.u)
    print_major_banner(
        f"Compare Equations in step {i_step}",
        (
            f"Reference Run Record Tag: {dyneqs_ref.tag}",
            f"Test Run Record Tag: {dyneqs_test.tag}",
            "-" * 82,
        ),
    )
    _print_equation_group(
        "augmented equation (eq_motcal_aug)",
        dyneqs_ref.motcal_aug,
        dyneqs_test.motcal_aug,
        x_ref, x_test, u_ref, u_test, full, mdl,
        _aug_row_desc(mdl),
        True,
        None,
    )
    _print_equation_group(
        "motion commanded equation (eq_motcmd)",
        dyneqs_ref.motcmd,
        dyneqs_test.motcmd,
        x_ref, x_test, u_ref, u_test, full, mdl,
        _motcmd_row_desc(mdl),
        False,
        None,
    )
    _print_equation_group(
        "dynamic equation (eq_motcal)",
        dyneqs_ref.motcal,
        dyneqs_test.motcal,
        x_ref, x_test, u_ref, u_test, full, mdl,
        None,
        False,
        None,
    )
    print("## summed body equation (fbase)")
    keys = sorted(set(dyneqs_ref.summed_fBase_dict) | set(dyneqs_test.summed_fBase_dict))
    for key in keys:
        _print_equation_group(
            f"summed fbase {key}",
            dyneqs_ref.summed_fBase_dict[key],
            dyneqs_test.summed_fBase_dict[key],
            x_ref, x_test, u_ref, u_test, full, mdl,
            None,
            False,
            key,
        )
    print("## pure body equation")
    keys = sorted(set(dyneqs_ref.pure_dict) | set(dyneqs_test.pure_dict))
    for key in keys:
        _print_equation_group(
            f"pure {key}",
            dyneqs_ref.pure_dict[key],
            dyneqs_test.pure_dict[key],
            x_ref, x_test, u_ref, u_test, full, mdl,
            None,
            False,
            key,
        )
