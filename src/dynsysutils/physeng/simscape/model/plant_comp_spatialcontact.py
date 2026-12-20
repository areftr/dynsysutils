from pymatlabutils.simulink.blockdiagram import BlockDiagram

from dynsysutils.physeng.simscape.model.contact_force_bridge import bind_contact_force
from dynsysutils.physmdl.mechanical.mechanism.utility.spatialcontact.cntcforce.smoothstickslip import (
    SimscapeDefaultStickSlip,
    SmoothStickSlip,
)
from dynsysutils.physmdl.mechanical.mechanism.utility.spatialcontact.spatialcontact import (
    SpatialContact,
    require_contact_body_sensing,
)
from dynsysutils.physmdl.model import PhysicalModel
from beartype import beartype
from pymatlabutils.simulink.slx import Slx

@beartype
def contact_body_unames(physical_plant: PhysicalModel) -> set[str]:
    names: set[str] = set()
    mdl = physical_plant
    for cntc in list(mdl.mechanism.cntc_list):
        b1 = cntc.body1
        b2 = cntc.body2
        names.add(str(b1.uname))
        names.add(str(b2.uname))
    return names


@beartype
def contact_uname(cntc: SpatialContact, index: int) -> str:
    if cntc.uname:
        result = str(cntc.uname)
        return result
    result = f"scf_{index}"
    return result


@beartype
def spatial_contacts(slx: Slx) -> list[tuple[SpatialContact, int]]:
    found: list[tuple[SpatialContact, int]] = []
    mdl = slx.physical_plant
    for i_cntc, cntc in enumerate(list(mdl.mechanism.cntc_list)):
        if not isinstance(cntc, SpatialContact):
            continue
        forcemdl = getattr(cntc, "forcemdl", None)
        if isinstance(forcemdl, SmoothStickSlip):
            found.append((cntc, i_cntc))
    return found


@beartype
def contact_has_sensors(cntc: SpatialContact) -> bool:
    result = len(cntc.gen_recdata_list()) > 0
    return result


@beartype
def sensed_contact_ports(slx: Slx) -> list[tuple[str, str, str]]:
    ports: list[tuple[str, str, str]] = []
    for cntc, i_cntc in spatial_contacts(slx):
        if not contact_has_sensors(cntc):
            continue
        uname = contact_uname(cntc, i_cntc)
        tag = f"sen_{uname}"
        ports.append((uname, "sen", tag))
    return ports


_SCF_LIB = "sm_lib/Forces and Torques/Spatial Contact Force"
_SCF_SENSE = (
    (2, "cntc_sig"),
    (3, "d_pen"),
    (4, "Fn_cntc_mag"),
    (5, "Ff_cntc_mag"),
    (6, "vn_rel_cntc_mag"),
    (7, "vt_rel_cntc_2d_fCntc"),
    (8, "R_fCntc_rel_fBodyCntcB"),
    (9, "r_cntc_rel_oBodyCntcB_fBodyCntcB"),
)


def _ensure_block_param(bd: BlockDiagram, block: str, name: str, value: str) -> None:
    q_blk = bd.block_path(block).replace("'", "''")
    q_val = str(value).replace("'", "''")
    bd.matlab.eval(
        f"cur = get_param('{q_blk}', '{name}');\n"
        f"if ~strcmp(strtrim(char(string(cur))), '{q_val}')\n"
        f"  set_param('{q_blk}', '{name}', '{q_val}');\n"
        f"end"
    )


@beartype
def bind_spatial_contact_bridges(slx: Slx) -> None:
    """Bind Python contact force bridges for all non-default SpatialContacts."""
    for cntc, i_cntc in spatial_contacts(slx):
        forcemdl = getattr(cntc, "forcemdl", None)
        if forcemdl is None or isinstance(forcemdl, SimscapeDefaultStickSlip):
            continue
        uname = contact_uname(cntc, i_cntc)
        bridge_name = f"cntc_force_{uname}"
        bind_contact_force(
            slx.matlab,
            slx.dir,
            forcemdl,
            module_name=bridge_name,
            matlab_name=bridge_name,
        )


@beartype
def ensure_spatial_contact(
    bd: BlockDiagram,
    slx: Slx,
    cntc: SpatialContact,
    index: int,
) -> None:
    _ = slx
    _ = index
    require_contact_body_sensing(cntc)
    forcemdl = getattr(cntc, "forcemdl", None)
    is_simscape_default = isinstance(forcemdl, SimscapeDefaultStickSlip)
    params = getattr(forcemdl, "params", None) if forcemdl is not None else None
    normal = {}
    frictional = {}
    if isinstance(params, dict):
        normal = dict(params.get("normal", {}) or {})
        frictional = dict(params.get("frictional", {}) or {})
    k = float(normal.get("k", 5e4))
    b = float(normal.get("b", 1e4))
    w = float(normal.get("w", 1e-4))
    mu_s = float(frictional.get("mu_static", 0.5))
    mu_d = float(frictional.get("mu_dynamic", 0.3))
    v_crit = float(frictional.get("v_crit", 1e-3))
    path = bd.path
    bd.matlab.eval(
        f"sys = '{path}';\n"
        f"if isempty(find_system(sys, 'SearchDepth', 1, "
        f"'MatchFilter', @Simulink.match.allVariants, 'Name', 'scf'))\n"
        f"  add_block('{_SCF_LIB}', [sys '/scf']);\n"
        f"end\n"
        f"set_param([sys '/scf'], 'Position', [160 40 280 280]);"
    )
    if is_simscape_default:
        bd.matlab.eval(
            f"sys = '{path}';\n"
            f"for bname = {{'cntc_fcn', 'fn_ps', 'ff_ps', 'from_fn_cmd', 'from_ff_cmd'}}\n"
            f"  b = [sys '/' bname{{1}}];\n"
            f"  if ~isempty(find_system(sys, 'SearchDepth', 1, 'MatchFilter', @Simulink.match.allVariants, 'Name', bname{{1}}))\n"
            f"    lh = get_param(b, 'LineHandles');\n"
            f"    for f = fieldnames(lh)'\n"
            f"      for h = lh.(f{{1}})(:)', if h > 0, try, delete_line(h); catch, end, end, end\n"
            f"    end\n"
            f"    delete_block(b);\n"
            f"  end\n"
            f"end"
        )
        _ensure_block_param(bd, "scf", "NormalForceType", "SmoothSpringDamper")
        _ensure_block_param(bd, "scf", "NormalStiffness", str(k))
        _ensure_block_param(bd, "scf", "NormalStiffnessUnits", "N/m")
        _ensure_block_param(bd, "scf", "NormalDamping", str(b))
        _ensure_block_param(bd, "scf", "NormalDampingUnits", "N/(m/s)")
        _ensure_block_param(bd, "scf", "NormalTransitionRegionWidth", str(w))
        _ensure_block_param(bd, "scf", "NormalTransitionRegionWidthUnits", "m")
        _ensure_block_param(bd, "scf", "FrictionType", "SmoothStickSlip")
        _ensure_block_param(bd, "scf", "CoefficientOfStaticFriction", str(mu_s))
        _ensure_block_param(bd, "scf", "CoefficientOfDynamicFriction", str(mu_d))
        _ensure_block_param(bd, "scf", "FrictionalCriticalVelocity", str(v_crit))
        _ensure_block_param(bd, "scf", "FrictionalCriticalVelocityUnits", "m/s")
    else:
        _ensure_block_param(bd, "scf", "NormalForceType", "ProvidedByInput")
        _ensure_block_param(bd, "scf", "FrictionType", "ProvidedByInput")
    _ensure_block_param(bd, "scf", "SenseContactSignal", "on")
    _ensure_block_param(bd, "scf", "SensePenetrationDepth", "on")
    _ensure_block_param(bd, "scf", "SenseNormalForceMagnitude", "on")
    _ensure_block_param(bd, "scf", "SenseFrictionalForceMagnitude", "on")
    _ensure_block_param(bd, "scf", "SenseNormalVelocity", "on")
    _ensure_block_param(bd, "scf", "SenseTangentialVelocity", "on")
    _ensure_block_param(bd, "scf", "SenseContactBaseRotation", "on")
    _ensure_block_param(bd, "scf", "SenseContactBaseTranslation", "on")
    bd.ensure_line("geo_B/RConn1", "scf/LConn1")
    bd.ensure_line("scf/RConn1", "geo_F/RConn1")
    has_sen = bd.has_block("sen")
    if has_sen or not is_simscape_default:
        fields: list[str] = []
        for port_i, sig in _SCF_SENSE:
            bd.ensure_ps2sim("scf", "RConn", port_i, tag=sig, name=sig)
            fields.append(sig)
        if has_sen:
            bd.ensure_bus_creator(
                "sen_bus",
                fields,
                destination=None,
                x=720,
                y=40,
                tag="sen",
                out_sig_name="sen",
                input_tags=fields,
            )
            bd.ensure_from("sen", "Inport", 1, tag="sen")
    if not is_simscape_default:
        uname = contact_uname(cntc, index)
        bridge_name = f"cntc_force_{uname}"
        bind_contact_force(
            slx.matlab,
            slx.dir,
            forcemdl,
            module_name=bridge_name,
            matlab_name=bridge_name,
        )
        script = (
            "function [fn, ff] = fcn(d_pen, vn_mag, vt_2d)\n"
            f"coder.extrinsic('{bridge_name}');\n"
            "n_pts = numel(d_pen);\n"
            "fn = zeros(1, n_pts);\n"
            "ff = zeros(2, n_pts);\n"
            f"[fn, ff] = {bridge_name}(d_pen, vn_mag, vt_2d);\n"
            "end"
        )
        bd.ensure_matlab_function(
            "cntc_fcn",
            [420, 320, 620, 440],
            inputs=["d_pen", "vn_mag", "vt_2d"],
            outputs=["fn", "ff"],
            script=script,
            input_tags=["d_pen", "vn_rel_cntc_mag", "vt_rel_cntc_2d_fCntc"],
            output_tags=["fn_cmd", "ff_cmd"],
        )
        bd.matlab.eval(
            f"sys = '{path}';\n"
            f"specs = {{'fn_ps', 'from_fn_cmd', 'fn_cmd', 2, [40 130 90 160], [105 130 135 160]; "
            f"'ff_ps', 'from_ff_cmd', 'ff_cmd', 3, [40 185 90 215], [105 185 135 215]}};\n"
            f"for idx = 1:size(specs, 1)\n"
            f"  ps_name = specs{{idx, 1}};\n"
            f"  fr_name = specs{{idx, 2}};\n"
            f"  tag = specs{{idx, 3}};\n"
            f"  lconn = specs{{idx, 4}};\n"
            f"  fr_pos = specs{{idx, 5}};\n"
            f"  ps_pos = specs{{idx, 6}};\n"
            f"  q_ps = [sys '/' ps_name];\n"
            f"  q_fr = [sys '/' fr_name];\n"
            f"  if isempty(find_system(sys, 'SearchDepth', 1, 'MatchFilter', @Simulink.match.allVariants, 'Name', ps_name))\n"
            f"    add_block('nesl_utility/Simulink-PS Converter', q_ps);\n"
            f"  end\n"
            f"  set_param(q_ps, 'Position', ps_pos, 'Unit', 'N', 'FilteringAndDerivatives', 'zero');\n"
            f"  if isempty(find_system(sys, 'SearchDepth', 1, 'MatchFilter', @Simulink.match.allVariants, 'Name', fr_name))\n"
            f"    add_block('simulink/Signal Routing/From', q_fr);\n"
            f"  end\n"
            f"  set_param(q_fr, 'Position', fr_pos, 'GotoTag', tag);\n"
            f"  try, add_line(sys, [fr_name '/1'], [ps_name '/1'], 'autorouting', 'on'); catch, end\n"
            f"  try, add_line(sys, [ps_name '/RConn1'], ['scf/LConn' num2str(lconn)], 'autorouting', 'on'); catch, end\n"
            f"end"
        )


