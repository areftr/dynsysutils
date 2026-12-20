from pymatlabutils.simulink.block import matlab_quote
from pymatlabutils.simulink.blockdiagram import BlockDiagram

from dynsysutils.physmdl.mechanical.mechanism.utility.constraint.idealrotation import (
    IdealRotationConstraint,
)
from beartype import beartype
from pymatlabutils.simulink.slx import Slx


@beartype
def ideal_rotation_owned_unames(mech) -> set[str]:
    names: set[str] = set()
    for cnst in mech.component_list:
        if isinstance(cnst, IdealRotationConstraint) and cnst.conf.enabled:
            names.update(cnst.owned_unames())
    return names


@beartype
def ideal_rotations(slx: Slx) -> list[IdealRotationConstraint]:
    found: list[IdealRotationConstraint] = []
    mech = slx._mechanical_mechanism()
    for cnst in mech.component_list:
        if isinstance(cnst, IdealRotationConstraint) and cnst.conf.enabled:
            found.append(cnst)
    return found


@beartype
def sensed_idealrotation_ports(slx: Slx) -> list[tuple[str, str, str]]:
    _ = slx
    ports: list[tuple[str, str, str]] = []
    return ports


@beartype
def named_io_port_number(bd: BlockDiagram, block: str, port_name: str) -> int:
    q_path = f"{bd.path}/{block}/{port_name}"
    bd.matlab.eval(
        f"py_io_port = str2double(get_param('{q_path}', 'Port'));\n"
        f"if isnan(py_io_port), py_io_port = 1; end\n"
    )
    result = int(bd.matlab.workspace["py_io_port"])
    return result


@beartype
def ensure_ideal_rotation(bd: BlockDiagram, cnst: IdealRotationConstraint) -> None:
    rad = float(cnst.param.rad)
    q0 = [float(v) for v in cnst.joint.runtime.motion.q.reshape(-1)[:3]]
    q0_s = f"[{q0[0]}; {q0[1]}; {q0[2]}]"
    v0 = [float(v) for v in cnst.joint.runtime.motion.qd.reshape(-1)[:3]]
    v0_s = f"[{v0[0]}; {v0[1]}; {v0[2]}]"
    a0_s = "[0; 0; 0]"
    j0_s = "[0; 0; 0]"
    wn = 7000.0
    roll = "R * [w(2); -w(1); 0]"
    vel_script = (
        "function vel_ref = fcn(omega)\n"
        f"R = {rad};\n"
        "w = omega(:);\n"
        f"vel_ref = {roll};\n"
        "end"
    )
    acc_script = (
        "function [acc_dot, jrk_dot] = fcn(alpha, vel_ref, vel, acc, jrk)\n"
        f"R = {rad};\n"
        "w = alpha(:);\n"
        f"acc_ref = {roll};\n"
        f"wn = {wn};\n"
        "ev = vel_ref(:) - vel(:);\n"
        "ea = acc_ref(:) - acc(:);\n"
        "acc_dot = jrk(:) + (3.0 * wn) * ea + (2.0 * wn * wn) * ev;\n"
        "jrk_dot = (wn * wn) * ea + (wn * wn * wn) * ev;\n"
        "end"
    )
    mot_script = (
        "function conmot = fcn(pos, vel, acc)\n"
        "conmot = [pos(1); vel(1); acc(1); pos(2); vel(2); acc(2); pos(3); vel(3); acc(3)];\n"
        "end"
    )
    first_rel = True
    for i, rel in enumerate(cnst.related_joints):
        if not bd.has_block(rel.uname):
            continue
        sel_y = 40 + i * 110
        if first_rel:
            omega_tag = "rel_omega"
            alpha_tag = "rel_alpha"
        else:
            omega_tag = f"rel_omega_{rel.uname}"
            alpha_tag = f"rel_alpha_{rel.uname}"
        bd.ensure_bus_selector(
            f"sel_{rel.uname}",
            [180, sel_y, 230, sel_y + 90],
            ["kin.omega", "kin.alpha"],
            in_tag=rel.uname,
            output_tags=[omega_tag, alpha_tag],
        )
        first_rel = False

        bd.ensure_matlab_function(
            "vel_fcn",
            [240, 80, 400, 160],
            inputs=["omega"],
            outputs=["vel_ref"],
            script=vel_script,
            input_tags=["rel_omega"],
            output_tags=["con_vel_ref"],
        )
        bd.ensure_matlab_function(
            "acc_fcn",
            [240, 200, 440, 340],
            inputs=["alpha", "vel_ref", "vel", "acc", "jrk"],
            outputs=["acc_dot", "jrk_dot"],
            script=acc_script,
            input_tags=["rel_alpha", "con_vel_ref", "con_vel", "con_acc", "con_jrk"],
            output_tags=["con_acc_dot", "con_jrk_dot"],
        )
    bd.ensure_integrator(
        "jrk_int",
        [520, 140, 580, 180],
        j0_s,
        in_tag="con_jrk_dot",
        out_tag="con_jrk",
        out_sig_name="jrk",
    )
    bd.ensure_integrator(
        "acc_int",
        [520, 240, 580, 280],
        a0_s,
        in_tag="con_acc_dot",
        out_tag="con_acc",
        out_sig_name="acc",
    )
    bd.ensure_integrator(
        "vel_int",
        [520, 360, 580, 400],
        v0_s,
        in_tag="con_acc",
        out_tag="con_vel",
        out_sig_name="vel",
    )
    bd.ensure_integrator(
        "pos_int",
        [520, 480, 580, 520],
        q0_s,
        in_tag="con_vel",
        out_tag="con_pos",
        out_sig_name="pos",
    )
    bd.ensure_matlab_function(
        "motcmd",
        [760, 280, 960, 400],
        inputs=["pos", "vel", "acc"],
        outputs=["conmot"],
        script=mot_script,
        input_tags=["con_pos", "con_vel", "con_acc"],
        output_tags=["conmot"],
    )
