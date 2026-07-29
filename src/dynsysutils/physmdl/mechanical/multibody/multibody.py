from dynsysutils.physmdl.mechanical.mechanical import MechanicalModel, MechanicalModelComponent
from dynsysutils.physmdl.mechanical.multibody.body import RigidBody
from dynsysutils.physmdl.mechanical.multibody.joint import Joint
from dynsysutils.physmdl.mechanical.multibody.types import MechanicalEnvironment


class MultiBodyMechanism(MechanicalModelComponent):
    id: int | None
    name: str | None
    body_list: list[RigidBody]
    joint_list: list[Joint]

    def __init__(
        self,
        id: int | None = None,
        name: str | None = None,
        body_list: list[RigidBody] | None = None,
        joint_list: list[Joint] | None = None,
    ) -> None:
        self.id = id
        self.name = name
        self.body_list = [] if body_list is None else body_list
        self.joint_list = [] if joint_list is None else joint_list

    def __repr__(self) -> str:
        lines: list[str] = [
            f"{type(self).__name__}(id={self.id}, name={self.name!r}, "
            f"n_bodies={len(self.body_list)}, n_joints={len(self.joint_list)})",
            "  bodies:",
        ]
        by_id: dict[int, RigidBody] = {}
        for body in self.body_list:
            bid = -1 if body.id is None else int(body.id)
            by_id[bid] = body
            geo = body.geo.type.name if body.geo is not None else "?"
            mass_s = "None" if body.mass is None else f"{float(body.mass):.4g}"
            prnt = body.id_prnt_list
            chld = body.id_chld_list
            link_s = ""
            if prnt is not None or chld is not None:
                link_s = f"  parent={prnt}  child={chld}"
            lines.append(
                f"    [{bid}] {body.name}  geo={geo}  mass={mass_s}{link_s}"
            )

        lines.append("  joints:")
        if len(self.joint_list) == 0:
            lines.append("    (none)")
        for jnt in self.joint_list:
            jid = -1 if jnt.id is None else int(jnt.id)
            lines.append(
                f"    [{jid}] {jnt.name}  type={type(jnt).__name__}  "
                f"nDof={jnt.nDof}  prnt={jnt.id_prnt}  chld={jnt.id_chld}  "
                f"actuated={jnt.actuated}  sensed={jnt.sensed}"
            )

        children: dict[int, list[int]] = {}
        roots: list[int] = []
        for bid, body in by_id.items():
            prnt_list = body.id_prnt_list
            if prnt_list is None or len(prnt_list) == 0:
                roots.append(bid)
                continue
            attached = False
            for pid in prnt_list:
                if int(pid) in by_id:
                    children.setdefault(int(pid), []).append(bid)
                    attached = True
            if not attached:
                roots.append(bid)
        if not roots:
            roots = sorted(by_id.keys())

        lines.append("  assembly:")

        def walk(bid: int, prefix: str, is_last: bool) -> None:
            body = by_id.get(bid)
            label = f"{bid}:?" if body is None else f"{bid}:{body.name}"
            branch = "└─ " if is_last else "├─ "
            lines.append(prefix + branch + label)
            kids = sorted(children.get(bid, []))
            child_prefix = prefix + ("   " if is_last else "│  ")
            for i, kid in enumerate(kids):
                walk(kid, child_prefix, i == len(kids) - 1)

        for i, root in enumerate(sorted(set(roots))):
            body = by_id.get(root)
            label = f"{root}:?" if body is None else f"{root}:{body.name}"
            lines.append(f"    {label}")
            kids = sorted(children.get(root, []))
            for j, kid in enumerate(kids):
                walk(kid, "    ", j == len(kids) - 1)
        return "\n".join(lines)

    def plot_diagram(self, fig=None, ax=None):
        import matplotlib.pyplot as plt

        created = fig is None
        if created:
            fig = plt.figure(figsize=(8, 5))
            if fig.canvas.manager is not None:
                fig.canvas.manager.set_window_title(self.name or "MultiBodyMechanism")
            fig.suptitle(self.name or "MultiBodyMechanism")
        if ax is None:
            ax = fig.add_subplot(111)
        ax.set_axis_off()

        by_id: dict[int, RigidBody] = {}
        for body in self.body_list:
            bid = -1 if body.id is None else int(body.id)
            by_id[bid] = body

        children: dict[int, list[int]] = {}
        roots: list[int] = []
        for bid, body in by_id.items():
            prnt_list = body.id_prnt_list
            if prnt_list is None or len(prnt_list) == 0:
                roots.append(bid)
                continue
            attached = False
            for pid in prnt_list:
                if int(pid) in by_id:
                    children.setdefault(int(pid), []).append(bid)
                    attached = True
            if not attached:
                roots.append(bid)
        if not roots:
            roots = sorted(by_id.keys())

        positions: dict[int, tuple[float, float]] = {}
        x_cursor = [0.0]

        def layout(bid: int, depth: int) -> None:
            kids = sorted(children.get(bid, []))
            if not kids:
                positions[bid] = (float(x_cursor[0]), -float(depth))
                x_cursor[0] += 1.0
                return
            for kid in kids:
                layout(kid, depth + 1)
            xs = [positions[k][0] for k in kids]
            positions[bid] = (0.5 * (min(xs) + max(xs)), -float(depth))

        for root in sorted(set(roots)):
            layout(root, 0)
            x_cursor[0] += 1.0

        joint_by_child: dict[int, Joint] = {}
        for jnt in self.joint_list:
            if jnt.id_chld is not None:
                joint_by_child[int(jnt.id_chld)] = jnt

        for bid, (x, y) in positions.items():
            body = by_id.get(bid)
            label = f"{bid}" if body is None else f"{bid}:{body.name}"
            ax.scatter([x], [y], s=400, c="#4C78A8", zorder=3)
            ax.text(x, y + 0.18, label, ha="center", va="bottom", fontsize=9)

        for pid, kids in children.items():
            if pid not in positions:
                continue
            x0, y0 = positions[pid]
            for kid in kids:
                if kid not in positions:
                    continue
                x1, y1 = positions[kid]
                ax.plot([x0, x1], [y0, y1], c="#333333", linewidth=1.5, zorder=1)
                jnt = joint_by_child.get(kid)
                if jnt is not None:
                    xm = 0.5 * (x0 + x1)
                    ym = 0.5 * (y0 + y1)
                    jlabel = f"{type(jnt).__name__}"
                    if jnt.name:
                        jlabel = f"{jnt.name}\n{type(jnt).__name__}"
                    ax.text(xm, ym, jlabel, ha="center", va="center", fontsize=7, color="#B45F06")

        if positions:
            xs = [p[0] for p in positions.values()]
            ys = [p[1] for p in positions.values()]
            ax.set_xlim(min(xs) - 1.0, max(xs) + 1.0)
            ax.set_ylim(min(ys) - 0.8, max(ys) + 0.8)
        ax.set_aspect("equal")
        return fig, ax


class MultibodyModel(MechanicalModel):
    env: MechanicalEnvironment
    mech_list: list[MultiBodyMechanism]
    cntc_list: list[object]

    def __init__(self) -> None:
        self.env = MechanicalEnvironment()
        self.mech_list = []
        self.cntc_list = []

    def __repr__(self) -> str:
        lines: list[str] = [
            f"PhysicalModel(g={self.env.g}, n_mech={len(self.mech_list)}, n_cntc={len(self.cntc_list)})",
            "  mechanisms:",
        ]
        for mech in self.mech_list:
            lines.append(
                f"    [{mech.id}] {mech.name}  n_bodies={len(mech.body_list)}  "
                f"n_joints={len(mech.joint_list)}"
            )
        lines.append("  contacts:")
        if len(self.cntc_list) == 0:
            lines.append("    (none)")
        for i, cntc in enumerate(self.cntc_list):
            b1 = getattr(cntc, "body1", None)
            b2 = getattr(cntc, "body2", None)
            n1 = None if b1 is None else b1.name
            n2 = None if b2 is None else b2.name
            ctype = getattr(cntc, "contactType", None)
            ctype_s = "?" if ctype is None else ctype.name
            lines.append(
                f"    [{i}] {type(cntc).__name__}  {n1} <-> {n2}  type={ctype_s}"
            )
        lines.append("  contact assembly:")
        if len(self.cntc_list) == 0:
            lines.append("    (none)")
        for i, cntc in enumerate(self.cntc_list):
            b1 = getattr(cntc, "body1", None)
            b2 = getattr(cntc, "body2", None)
            n1 = "?" if b1 is None else b1.name
            n2 = "?" if b2 is None else b2.name
            lines.append(f"    {n1}")
            lines.append(f"      │ cntc[{i}]")
            lines.append(f"    {n2}")
        return "\n".join(lines)


PhysicalModel = MultibodyModel
