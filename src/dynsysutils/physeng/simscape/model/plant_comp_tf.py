import numpy as np

from pymatlabutils.simulink.blockdiagram import BlockDiagram

from dynsysutils.physmdl.mechanical.mechanism.utility.transformation import Transformation
from beartype import beartype


@beartype
def ensure_transformation(
    bd: BlockDiagram,
    xf: Transformation,
    has_follower: bool,
) -> None:
    path = bd.path
    t = np.asarray(xf.param.r_rel_prnt_fPrnt, dtype=np.float64).reshape(3)
    R = np.asarray(xf.param.R_rel_prnt_fPrnt, dtype=np.float64).reshape(3, 3)
    bd.matlab.eval(
        f"if ~isempty(find_system('{path}', 'SearchDepth', 1, 'MatchFilter', @Simulink.match.allVariants, 'Name', 'xf'))\n"
        f"  set_param('{path}/xf', 'Name', 'tf');\n"
        f"end\n"
        f"if isempty(find_system('{path}', 'SearchDepth', 1, 'MatchFilter', @Simulink.match.allVariants, 'Name', 'tf'))\n"
        f"  add_block('sm_lib/Frames and Transforms/Rigid Transform', '{path}/tf');\n"
        f"  set_param('{path}/tf', 'Position', [100 80 180 120]);\n"
        f"end\n"
        f"set_param('{path}/tf', 'TranslationMethod', 'Cartesian', "
        f"'TranslationCartesianOffset', '[{float(t[0])} {float(t[1])} {float(t[2])}]', "
        f"'RotationMethod', 'RotationMatrix', "
        f"'RotationMatrix', '[{float(R[0,0])} {float(R[0,1])} {float(R[0,2])}; "
        f"{float(R[1,0])} {float(R[1,1])} {float(R[1,2])}; "
        f"{float(R[2,0])} {float(R[2,1])} {float(R[2,2])}]');"
    )
    bd.ensure_line("B/RConn1", "tf/LConn1")
    if has_follower:
        bd.ensure_line("tf/RConn1", "F/RConn1")
