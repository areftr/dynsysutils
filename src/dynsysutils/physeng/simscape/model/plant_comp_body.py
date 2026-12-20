from pathlib import Path

import numpy as np

from pymatlabutils.simulink.blockdiagram import BlockDiagram

from dynsysutils.physeng.simscape.model.plant_comp_spatialcontact import contact_body_unames
from dynsysutils.physmdl.mechanical.mechanism.body.body import RigidBody
from dynsysutils.physmdl.mechanical.mechanism.body.cubic import CubicBody
from dynsysutils.physmdl.mechanical.mechanism.body.ellipsoidal import EllipsoidalBody
from dynsysutils.physmdl.mechanical.mechanism.body.gridsurface import GridSurfaceBody
from dynsysutils.physmdl.mechanical.mechanism.body.spherical import SphericalBody
from beartype import beartype
from pymatlabutils.simulink.slx import Slx

@beartype
def _matlab_vec(arr: np.ndarray) -> str:
    vals = " ".join(repr(float(v)) for v in np.asarray(arr, dtype=np.float64).reshape(-1))
    return f"[{vals}]"


@beartype
def _matlab_mat(arr: np.ndarray) -> str:
    mat = np.asarray(arr, dtype=np.float64)
    rows = [
        " ".join(repr(float(v)) for v in mat[i, :])
        for i in range(mat.shape[0])
    ]
    return "[" + "; ".join(rows) + "]"


@beartype
def _needs_point_cloud_geo(slx: Slx, body: RigidBody) -> bool:
    if not isinstance(body, SphericalBody) or slx.physical_plant is None:
        return False
    mech = slx.physical_plant.mechanism
    for cntc in list(mech.cntc_list):
        if (cntc.body1 is body and isinstance(cntc.body2, GridSurfaceBody)) or (
            cntc.body2 is body and isinstance(cntc.body1, GridSurfaceBody)
        ):
            return True
    return False


@beartype
def _fibonacci_sphere_matrix(
    rad: float,
    n_pts: int = 256,
    extra_pt: np.ndarray | None = None,
) -> str:
    idx = np.arange(n_pts, dtype=np.float64) + 0.5
    phi = np.arccos(1.0 - 2.0 * idx / float(n_pts))
    theta = np.pi * (1.0 + np.sqrt(5.0)) * idx
    pts = rad * np.column_stack(
        [np.sin(phi) * np.cos(theta), np.sin(phi) * np.sin(theta), np.cos(phi)]
    )
    if extra_pt is not None:
        pts = np.vstack([np.asarray(extra_pt, dtype=np.float64).reshape(1, 3), pts])
    return _matlab_mat(pts)


@beartype
def ensure_body(
    bd: BlockDiagram,
    slx: Slx,
    body: RigidBody,
    has_follower: bool,
) -> None:
    path = bd.path
    mass = 1.0 if body.param.mass is None else float(body.param.mass)
    is_grid = isinstance(body, GridSurfaceBody)
    if is_grid:
        lib = "sm_lib/Curves and Surfaces/Grid Surface"
        xg = np.array([0.0, 1.0], dtype=np.float64) if body.geo.x_grid is None else body.geo.x_grid
        yg = np.array([0.0, 1.0], dtype=np.float64) if body.geo.y_grid is None else body.geo.y_grid
        zg = np.zeros((xg.size, yg.size), dtype=np.float64) if body.geo.z_heights is None else body.geo.z_heights
        geo = (
            f"set_param('{path}/solid', 'XGridVector', '{_matlab_vec(xg)}');\n"
            f"set_param('{path}/solid', 'YGridVector', '{_matlab_vec(yg)}');\n"
            f"set_param('{path}/solid', 'ZHeights', '{_matlab_mat(zg)}');"
        )
    elif isinstance(body, EllipsoidalBody):
        lib = "sm_lib/Body Elements/Ellipsoidal Solid"
        radii = (
            np.array([0.05, 0.05, 0.05], dtype=np.float64)
            if body.geo.radii is None
            else np.asarray(body.geo.radii, dtype=np.float64).reshape(3)
        )
        geo = (
            f"set_param('{path}/solid', 'EllipsoidRadii', "
            f"'[{float(radii[0])} {float(radii[1])} {float(radii[2])}]');"
        )
    elif isinstance(body, SphericalBody):
        lib = "sm_lib/Body Elements/Spherical Solid"
        rad = 0.05 if body.geo.rad is None else float(body.geo.rad)
        geo = f"set_param('{path}/solid', 'SphereRadius', '{rad}');"
    else:
        lib = "sm_lib/Body Elements/Brick Solid"
        if isinstance(body, CubicBody) and body.geo.dim is not None:
            dim = np.asarray(body.geo.dim, dtype=np.float64).reshape(3)
        else:
            dim = np.array([0.1, 0.1, 0.1], dtype=np.float64)
        geo = (
            f"set_param('{path}/solid', 'BrickDimensions', "
            f"'[{float(dim[0])} {float(dim[1])} {float(dim[2])}]');"
        )
    if is_grid:
        bd.matlab.eval(
            f"if isempty(find_system('{path}', 'SearchDepth', 1, 'MatchFilter', @Simulink.match.allVariants, 'Name', 'solid'))\n"
            f"  add_block('{lib}', '{path}/solid');\n"
            f"  set_param('{path}/solid', 'Position', [120 90 180 150]);\n"
            f"end\n"
            f"{geo}"
        )
    else:
        bd.matlab.eval(
            f"if isempty(find_system('{path}', 'SearchDepth', 1, 'MatchFilter', @Simulink.match.allVariants, 'Name', 'solid'))\n"
            f"  add_block('{lib}', '{path}/solid');\n"
            f"  set_param('{path}/solid', 'Position', [120 90 180 150]);\n"
            f"end\n"
            f"set_param('{path}/solid', 'InertiaType', 'Custom', 'Mass', '{mass}');\n"
            f"{geo}"
        )
    if (not is_grid) and mass > 0.0 and body.param.r_c_rel_o_fBody is not None:
        r_c = np.asarray(body.param.r_c_rel_o_fBody, dtype=np.float64).reshape(3)
        bd.matlab.eval(
            f"set_param('{path}/solid', 'CenterOfMass', "
            f"'[{float(r_c[0])} {float(r_c[1])} {float(r_c[2])}]');"
        )
    if (not is_grid) and mass > 0.0 and body.param.I_c_prdc_fBody is not None:
        iprd = np.asarray(body.param.I_c_prdc_fBody, dtype=np.float64).reshape(3)
        bd.matlab.eval(
            f"set_param('{path}/solid', 'ProductsOfInertia', "
            f"'[{float(iprd[0])} {float(iprd[1])} {float(iprd[2])}]');"
        )
    ensure_body_visual(bd, body)
    solid_frame_port = "solid/LConn1" if is_grid else "solid/RConn1"
    bd.ensure_line("B/RConn1", solid_frame_port)
    if has_follower:
        bd.ensure_line("F/RConn1", solid_frame_port)
    if (not is_grid) and mass > 0.0 and body.param.I_c_prnc_fBody is not None:
        ip = np.asarray(body.param.I_c_prnc_fBody, dtype=np.float64).reshape(3)
        bd.matlab.eval(
            f"set_param('{path}/solid', 'MomentsOfInertia', "
            f"'[{float(ip[0])} {float(ip[1])} {float(ip[2])}]');"
        )
    ensure_body_sensors(bd, body)
    if slx.physical_plant is not None and body.uname in contact_body_unames(slx.physical_plant):
        use_pc = _needs_point_cloud_geo(slx, body)
        pc_mat = None
        if use_pc:
            rad = 0.05 if body.geo.rad is None else float(body.geo.rad)
            extra_pt = None
            for cntc in list(slx.physical_plant.mechanism.cntc_list):
                if cntc.body2 is body and isinstance(cntc.body1, GridSurfaceBody):
                    cntc.update_kinematics()
                    if cntc.runtime.r_cntc is not None and not np.any(np.isnan(cntc.runtime.r_cntc)):
                        v_loc = body.runtime.frame.runtime.R.T @ (cntc.runtime.r_cntc - body.runtime.frame.runtime.r_o)
                        vn = float(np.linalg.norm(v_loc))
                        if vn > 1e-12:
                            extra_pt = rad * (v_loc / vn)
                    break
            pc_mat = _fibonacci_sphere_matrix(rad, extra_pt=extra_pt)
        ensure_body_geometry_port(bd, is_grid=is_grid, point_cloud_matrix=pc_mat)
        ensure_body_frame_port_sides(bd, has_follower=has_follower)


@beartype
def ensure_body_frame_port_sides(bd: BlockDiagram, has_follower: bool) -> None:
    """Keep B left, F/geo right — body layout must not flip frame/geometry ports."""
    path = bd.path
    bd.matlab.eval(
        f"if ~isempty(find_system('{path}', 'SearchDepth', 1, "
        f"'MatchFilter', @Simulink.match.allVariants, 'Name', 'B'))\n"
        f"  set_param('{path}/B', 'Side', 'Left');\n"
        f"end\n"
        f"if {1 if has_follower else 0}\n"
        f"  if ~isempty(find_system('{path}', 'SearchDepth', 1, "
        f"  'MatchFilter', @Simulink.match.allVariants, 'Name', 'F'))\n"
        f"    set_param('{path}/F', 'Side', 'Right', 'Port', '1');\n"
        f"  end\n"
        f"end\n"
        f"if ~isempty(find_system('{path}', 'SearchDepth', 1, "
        f"'MatchFilter', @Simulink.match.allVariants, 'Name', 'geo'))\n"
        f"  geoPort = '1';\n"
        f"  if {1 if has_follower else 0}, geoPort = '2'; end\n"
        f"  set_param('{path}/geo', 'Side', 'Right', 'Port', geoPort);\n"
        f"end"
    )


@beartype
def ensure_body_geometry_port(
    bd: BlockDiagram,
    *,
    is_grid: bool = False,
    point_cloud_matrix: str | None = None,
) -> None:
    """Export solid geometry and promote a Right Connection Port `geo` (after F)."""
    path = bd.path
    if point_cloud_matrix is not None:
        bd.matlab.eval(
            f"try, set_param('{path}/solid', 'ExportEntireGeometry', 'off'); catch, end\n"
            f"if isempty(find_system('{path}', 'SearchDepth', 1, 'MatchFilter', @Simulink.match.allVariants, 'Name', 'geo_pc'))\n"
            f"  add_block('sm_lib/Curves and Surfaces/Point Cloud', '{path}/geo_pc');\n"
            f"  set_param('{path}/geo_pc', 'Position', [120 180 180 230]);\n"
            f"end\n"
            f"set_param('{path}/geo_pc', 'CoordinatesMatrix', '{point_cloud_matrix}', 'GraphicType', 'None');\n"
            f"try, add_line('{path}', 'B/RConn1', 'geo_pc/LConn1', 'autorouting', 'on'); catch, end\n"
            f"if ~isempty(find_system('{path}', 'SearchDepth', 1, 'MatchFilter', @Simulink.match.allVariants, 'Name', 'F'))\n"
            f"  try, set_param('{path}/F', 'Port', '1'); catch, end\n"
            f"end\n"
            f"if ~isempty(find_system('{path}', 'SearchDepth', 1, 'MatchFilter', @Simulink.match.allVariants, 'Name', 'geo'))\n"
            f"  hasF = ~isempty(find_system('{path}', 'SearchDepth', 1, 'MatchFilter', @Simulink.match.allVariants, 'Name', 'F'));\n"
            f"  if hasF, try, set_param('{path}/geo', 'Port', '2'); catch, end; else, try, set_param('{path}/geo', 'Port', '1'); catch, end; end\n"
            f"  try, add_line('{path}', 'geo_pc/RConn1', 'geo/RConn1', 'autorouting', 'on'); catch, end\n"
            f"end"
        )
        return
    geo_src = "solid/RConn1" if is_grid else "solid/LConn1"
    bd.matlab.eval(
        f"try, set_param('{path}/solid', 'ExportEntireGeometry', 'on'); catch, end\n"
        f"if ~isempty(find_system('{path}', 'SearchDepth', 1, "
        f"'MatchFilter', @Simulink.match.allVariants, 'Name', 'F'))\n"
        f"  try, set_param('{path}/F', 'Port', '1'); catch, end\n"
        f"end\n"
        f"if ~isempty(find_system('{path}', 'SearchDepth', 1, "
        f"'MatchFilter', @Simulink.match.allVariants, 'Name', 'geo'))\n"
        f"  hasF = ~isempty(find_system('{path}', 'SearchDepth', 1, "
        f"  'MatchFilter', @Simulink.match.allVariants, 'Name', 'F'));\n"
        f"  if hasF\n"
        f"    try, set_param('{path}/geo', 'Port', '2'); catch, end\n"
        f"  else\n"
        f"    try, set_param('{path}/geo', 'Port', '1'); catch, end\n"
        f"  end\n"
        f"  try, add_line('{path}', '{geo_src}', 'geo/RConn1', 'autorouting', 'on'); catch, end\n"
        f"end"
    )


@beartype
def apply_body_subsystem_layout(
    bd: BlockDiagram,
    sense_org: bool,
    sense_com: bool,
) -> None:
    _ = bd
    _ = sense_org
    _ = sense_com
    return


@beartype
def ensure_body_visual(bd: BlockDiagram, body: RigidBody) -> None:
    vis = body.vis if isinstance(body.vis, dict) else {"opacity": 0.5}
    opacity = float(vis.get("opacity", 0.5))
    opacity = min(max(opacity, 0.0), 1.0)
    path = bd.path
    bd.matlab.eval(
        f"try\n"
        f"  set_param('{path}/solid', 'GraphicVisPropType', 'SimpleVisualProperties');\n"
        f"  set_param('{path}/solid', 'GraphicOpacity', '{opacity}');\n"
        f"catch\n"
        f"end"
    )


@beartype
def ensure_world_in_subsystem(bd: BlockDiagram, pos: str = "[20 200 60 240]") -> None:
    path = bd.path
    bd.matlab.eval(
        f"if isempty(find_system('{path}', 'SearchDepth', 1, 'MatchFilter', @Simulink.match.allVariants, 'Name', 'World'))\n"
        f"  add_block('sm_lib/Frames and Transforms/World Frame', '{path}/World');\n"
        f"  set_param('{path}/World', 'Position', {pos});\n"
        f"end"
    )


@beartype
def ensure_body_org_sensor(bd: BlockDiagram) -> None:
    bd.ensure_subsystem("org_sen", "[220 200 380 360]", format=True)
    org = bd.child_bd("org_sen")
    org.ensure_lconn("B")
    org.ensure_rconn("F")
    org.ensure_outport("sen")
    org.ensure_transform_sensor("sensor", global_=False, format=True)
    bd.ensure_line("World/RConn1", "org_sen/LConn1")
    bd.ensure_line("solid/RConn1", "org_sen/RConn1")


@beartype
def ensure_body_com_sensor(bd: BlockDiagram, body: RigidBody) -> None:
    path = bd.path
    r_c = np.zeros(3, dtype=np.float64)
    if body.param.r_c_rel_o_fBody is not None:
        r_c = np.asarray(body.param.r_c_rel_o_fBody, dtype=np.float64).reshape(3)
    bd.matlab.eval(
        f"if isempty(find_system('{path}', 'SearchDepth', 1, 'MatchFilter', @Simulink.match.allVariants, 'Name', 'tf_com'))\n"
        f"  add_block('sm_lib/Frames and Transforms/Rigid Transform', '{path}/tf_com');\n"
        f"  set_param('{path}/tf_com', 'Position', [220 280 300 320]);\n"
        f"end\n"
        f"set_param('{path}/tf_com', 'TranslationMethod', 'Cartesian', "
        f"'TranslationCartesianOffset', '[{float(r_c[0])} {float(r_c[1])} {float(r_c[2])}]', "
        f"'RotationMethod', 'None');\n"
    )
    bd.ensure_subsystem("com_sen", "[340 270 500 400]", format=True)
    com = bd.child_bd("com_sen")
    com.ensure_lconn("B")
    com.ensure_rconn("F")
    com.ensure_outport("sen")
    com.ensure_translation_sensor("sensor", global_=False, format=True)
    bd.ensure_line("solid/RConn1", "tf_com/LConn1")
    bd.ensure_line("World/RConn1", "com_sen/LConn1")
    bd.ensure_line("tf_com/RConn1", "com_sen/RConn1")


@beartype
def ensure_body_sen_outport(bd: BlockDiagram, sense_org: bool, sense_com: bool) -> None:
    if not bd.has_block("sen"):
        return
    if sense_org and sense_com:
        bd.ensure_goto("org_sen", "Outport", 1, tag="sen_org", sig_name="org")
        bd.ensure_goto("com_sen", "Outport", 1, tag="sen_com", sig_name="com")
        bd.ensure_bus_creator(
            "sen_bus",
            ["org", "com"],
            destination=None,
            x=440,
            y=80,
            tag="sen",
            out_sig_name="sen",
        )
        return
    if sense_org:
        bd.ensure_goto("org_sen", "Outport", 1, tag="sen_org", sig_name="org")
        bd.ensure_bus_creator(
            "sen_bus",
            ["org"],
            destination=None,
            x=440,
            y=80,
            tag="sen",
            out_sig_name="sen",
        )
        return
    bd.ensure_goto("com_sen", "Outport", 1, tag="sen", sig_name="com")


@beartype
def ensure_body_sensors(bd: BlockDiagram, body: RigidBody) -> None:
    if not body.conf.sense and not body.conf.sense_com:
        return
    sense_org = bool(body.conf.sense)
    sense_com = bool(body.conf.sense_com)
    if not sense_org and not sense_com:
        return
    ensure_world_in_subsystem(bd)
    if sense_org:
        ensure_body_org_sensor(bd)
    if sense_com:
        ensure_body_com_sensor(bd, body)
    ensure_body_sen_outport(bd, sense_org, sense_com)
    apply_body_subsystem_layout(bd, sense_org=sense_org, sense_com=sense_com)


@beartype
def sensed_body_ports(slx: Slx) -> list[tuple[str, str, str]]:
    mech = slx._mechanical_mechanism()
    ports: list[tuple[str, str, str]] = []
    for body in list(mech.body_dict.values()):
        if not body.conf.sense and not body.conf.sense_com:
            continue
        ports.append((body.uname, "sen", f"sen_{body.uname}"))
    return ports

