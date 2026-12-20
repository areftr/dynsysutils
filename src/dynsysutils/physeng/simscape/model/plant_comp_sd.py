from pymatlabutils.simulink.blockdiagram import BlockDiagram

from dynsysutils.physeng.simscape.model.plant_assembly import spring_dampers
from dynsysutils.physmdl.mechanical.mechanism.utility.springdamper import SpringDamper
from beartype import beartype
from pymatlabutils.simulink.slx import Slx


@beartype
def ensure_spring_damper(bd: BlockDiagram, sd: SpringDamper) -> None:
    if not isinstance(sd, SpringDamper):
        return
    path = bd.path
    k = float(sd.param.k)
    c = float(sd.param.c)
    L0 = float(sd.param.L0)
    bd.matlab.eval(
        f"load_system('sm_lib');\n"
        f"if isempty(find_system('{path}', 'SearchDepth', 1, 'MatchFilter', @Simulink.match.allVariants, 'Name', 'spring'))\n"
        f"  add_block('sm_lib/Forces and Torques/Spring and Damper Force', '{path}/spring');\n"
        f"  set_param('{path}/spring', 'Position', [100 70 220 150]);\n"
        f"end\n"
        f"set_param('{path}/spring', 'NaturalLength', '{L0}');\n"
        f"set_param('{path}/spring', 'SpringStiffness', '{k}');\n"
        f"set_param('{path}/spring', 'DampingCoefficient', '{c}');\n"
        f"set_param('{path}/spring', 'SenseForce', 'on');"
    )
    if bd.has_block("B"):
        bd.ensure_line("B/RConn1", "spring/LConn1")
    if bd.has_block("F"):
        bd.ensure_line("spring/RConn1", "F/RConn1")
    if bd.has_block("sen"):
        bd.ensure_ps2sim("spring", "RConn", 2, "sen", "sen")


@beartype
def sensed_spring_damper_ports(slx: Slx) -> list[tuple[str, str, str]]:
    ports: list[tuple[str, str, str]] = []
    for sd in spring_dampers(slx, slx._mechanical_mechanism()):
        u = str(sd.uname)
        tag = u if (u.startswith("sen_") or u.endswith("_sen")) else f"sen_{u}"
        ports.append((sd.uname, "sen", tag))
    return ports
