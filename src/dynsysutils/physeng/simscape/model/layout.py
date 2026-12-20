from dataclasses import dataclass, field

from pymatlabutils.simulink.layout_geom import DEFAULT_LAYOUT, BdLayoutGeom
from beartype import beartype


@beartype
class PlantLayoutGeom:
    """Mechanical-plant assembly sizes (body / joint / tf / ts) and I/O gaps."""

    body_w: int = 100
    body_h: int = 100
    joint_w: int = 40
    joint_h: int = 100
    tf_w: int = 60
    tf_h: int = 40
    ts_w: int = 120
    ts_h: int = 40
    ir_w: int = 200
    ir_h: int = 80
    kin_col_gap: int = 320
    sen_bus_gap: int = 360
    region_gap: int = 400
    block: BdLayoutGeom

    def __init__(self, block: BdLayoutGeom | None = None) -> None:
        self.block = DEFAULT_LAYOUT if block is None else block

    def component_size(self, kind: str) -> tuple[int, int]:
        k = str(kind).lower()
        if k == "body":
            return self.body_w, self.body_h
        if k == "joint":
            return self.joint_w, self.joint_h
        if k in ("tf", "transform", "transformation"):
            return self.tf_w, self.tf_h
        if k in ("ts", "transform_sensor", "transformsensor"):
            return self.ts_w, self.ts_h
        if k in ("ir", "idealrotation", "constraint"):
            return self.ir_w, self.ir_h
        return self.body_w, self.body_h

    def component_pos(self, x: int, y: int, kind: str) -> str:
        w, h = self.component_size(kind)
        result = f"[{x} {y} {x + w} {y + h}]"
        return result

    def kin_mux_chain_width(self, from_tag: str, goto_tag: str) -> int:
        g = self.block
        result = (
            g.goto_from_width(from_tag)
            + g.chain_gap
            + g.bus_sel_w
            + g.chain_gap
            + g.mux_w
            + g.chain_gap
            + g.goto_from_width(goto_tag)
        )
        return int(result)


DEFAULT_PLANT_LAYOUT = PlantLayoutGeom()


@beartype
@dataclass
class LayoutCell:
    name: str
    col: int
    row: int
    has_goto: bool = False
    n_in: int = 1
    n_out: int = 1
    kind: str = "body"


@beartype
@dataclass
class LayoutGrid:
    """Rectangular subsystem layout: depth = column; siblings = separate rows."""

    cells: list[LayoutCell] = field(default_factory=list)
    n_cols: int = 1
    n_rows: int = 1
    cell_w: int = 160
    cell_h: int = 120
    gap_x: int = 140
    gap_y: int = 100
    pad_in: int = 180
    pad_out: int = 220
    goto_extra_h: int = 70
    origin_x: int = 40
    origin_y: int = 100
    geom: PlantLayoutGeom = field(default_factory=lambda: DEFAULT_PLANT_LAYOUT)

    def position(self, cell: LayoutCell) -> str:
        w, h = self.geom.component_size(cell.kind)
        x0 = self.origin_x + self.pad_in + cell.col * (self.cell_w + self.gap_x)
        band_h = self.cell_h + self.gap_y + self.goto_extra_h
        band_y0 = self.origin_y + cell.row * band_h
        center_y = band_y0 + self.cell_h // 2
        y0 = center_y - h // 2
        result = f"[{x0} {y0} {x0 + w} {y0 + h}]"
        return result

    def band_mid_y(self, row_a: int, row_b: int) -> int:
        band_h = self.cell_h + self.gap_y + self.goto_extra_h
        ya = self.origin_y + row_a * band_h + self.cell_h // 2
        yb = self.origin_y + row_b * band_h + self.cell_h // 2
        result = (ya + yb) // 2
        return result

    def total_width(self) -> int:
        result = self.origin_x + self.pad_in + self.n_cols * (self.cell_w + self.gap_x) + self.pad_out
        return result


@beartype
def build_assembly_layout(
    edges: list[tuple[str, str]],
    order: list[str],
    goto_names: set[str] | None = None,
    kind_of: dict[str, str] | None = None,
    geom: PlantLayoutGeom | None = None,
) -> LayoutGrid:
    goto_names = set() if goto_names is None else goto_names
    kind_of = {} if kind_of is None else kind_of
    g = DEFAULT_PLANT_LAYOUT if geom is None else geom
    cell_w = max(g.body_w, g.joint_w, g.tf_w, g.ts_w, g.ir_w)
    cell_h = max(g.body_h, g.joint_h, g.tf_h, g.ts_h, g.ir_h)

    succ: dict[str, list[str]] = {}
    nodes: set[str] = set(order)
    for a, b in edges:
        succ.setdefault(a, []).append(b)
        nodes.add(a)
        nodes.add(b)
    for a in succ:
        kids = succ[a]
        kids.sort(key=lambda n: order.index(n) if n in order else len(order))

    root = order[0] if len(order) > 0 else (next(iter(nodes)) if len(nodes) > 0 else "")
    col_of: dict[str, int] = {}
    row_of: dict[str, int] = {}
    if root:
        col_of[root] = 0
        row_of[root] = 0
        queue: list[str] = [root]
        while len(queue) > 0:
            parent = queue.pop(0)
            kids = [k for k in succ.get(parent, []) if k not in col_of]
            for i_kid, kid in enumerate(kids):
                col_of[kid] = col_of[parent] + 1
                row_of[kid] = row_of[parent] if i_kid == 0 else (max(row_of.values()) + 1)
                queue.append(kid)
    for name in order:
        if name not in col_of:
            col_of[name] = max(col_of.values(), default=0) + 1
            row_of[name] = 0

    n_cols = max(col_of.values(), default=0) + 1
    n_rows = max(row_of.values(), default=0) + 1
    grid = LayoutGrid(n_cols=n_cols, n_rows=n_rows, cell_w=cell_w, cell_h=cell_h, geom=g)
    for name in order:
        cell = LayoutCell(
            name=name,
            col=int(col_of.get(name, 0)),
            row=int(row_of.get(name, 0)),
            has_goto=name in goto_names,
            kind=kind_of.get(name, "body"),
        )
        grid.cells.append(cell)
    return grid
