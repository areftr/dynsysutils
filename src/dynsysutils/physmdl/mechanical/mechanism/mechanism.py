from dynsysutils.physmdl.mechanical.mechanism.body import RigidBody
from dynsysutils.physmdl.mechanical.mechanism.component import MechanismComponent
from dynsysutils.physmdl.mechanical.mechanism.joint import Joint
from dynsysutils.physmdl.mechanical.element.frame import WORLD_FRAME, Frame
from dynsysutils.physmdl.mechanical.mechanism.utility.springdamper import SpringDamper
from dynsysutils.physmdl.mechanical.mechanism.utility.transformsensor import TransformSensor
from dynsysutils.physmdl.mechanical.mechanism.utility.transformation import Transformation
from dynsysutils.physmdl.mechanical.mechanism.utility.spatialcontact.spatialcontact import SpatialContact
from dynsysutils.physmdl.mechanical.mechanism.utility.spatialwrench import SpatialWrench
from dynsysutils.physmdl.mechanical.mechanism.utility.constraint.constraint import ConstraintComp
from dynsysutils.physmdl.mechanical.element.contact import Contact
from dynsysutils.physmdl.mechanical.mechanical import MechanicalEntity
from dynsysutils.physmdl.mechanical.mechanism.group import MechanismGroup
from beartype import beartype


@beartype
class Mechanism(MechanicalEntity):
    """Single mechanism: flat component list + frames; optional category map."""

    name: str | None
    component_list: list[MechanismComponent]
    frame_dict: dict[str, Frame]
    structure: MechanismGroup | None
    body_dict: dict[str, RigidBody]
    joint_dict: dict[str, Joint]
    transformation_dict: dict[str, Transformation]
    springdamper_dict: dict[str, SpringDamper]
    transformsensor_dict: dict[str, TransformSensor]
    spatialcontact_dict: dict[str, SpatialContact]
    spatialwrench_dict: dict[str, SpatialWrench]
    cntc_list: list
    _root_body_list: list[RigidBody]

    def __init__(
        self,
        name: str | None = None,
        component_list: list[MechanismComponent] | None = None,
        frame_dict: dict[str, Frame] | None = None,
        structure: MechanismGroup | None = None,
        body_dict: dict[str, RigidBody] | None = None,
        joint_dict: dict[str, Joint] | None = None,
        transformation_dict: dict[str, Transformation] | None = None,
        spring_damper_dict: dict[str, SpringDamper] | None = None,
        transform_sensor_dict: dict[str, TransformSensor] | None = None,
    ) -> None:
        self.name = name
        self.structure = structure
        self.body_dict = {} if body_dict is None else dict(body_dict)
        self.joint_dict = {} if joint_dict is None else dict(joint_dict)
        self.transformation_dict = {} if transformation_dict is None else dict(transformation_dict)
        self.springdamper_dict = {} if spring_damper_dict is None else dict(spring_damper_dict)
        self.transformsensor_dict = (
            {} if transform_sensor_dict is None else dict(transform_sensor_dict)
        )
        self.spatialcontact_dict = {}
        self.spatialwrench_dict = {}
        self.cntc_list = []
        self._root_body_list = []
        if component_list is None:
            self.component_list = []
            self.component_list.extend(self.body_dict.values())
            self.component_list.extend(self.joint_dict.values())
            self.component_list.extend(self.transformation_dict.values())
            self.component_list.extend(self.springdamper_dict.values())
            self.component_list.extend(self.transformsensor_dict.values())
        else:
            self.component_list = list(component_list)
            self._sync_typed_dicts_from_components()
        if frame_dict is None:
            self.frame_dict = self._collect_frames()
        else:
            self.frame_dict = dict(frame_dict)
            if WORLD_FRAME.uname not in self.frame_dict:
                self.frame_dict = {WORLD_FRAME.uname: WORLD_FRAME, **self.frame_dict}

    def root_body_list(self) -> list[RigidBody]:
        return self._root_body_list

    def _sync_typed_dicts_from_components(self) -> None:
        self.body_dict = {c.uname: c for c in self.component_list if isinstance(c, RigidBody)}
        self.joint_dict = {c.uname: c for c in self.component_list if isinstance(c, Joint)}
        self.transformation_dict = {
            c.uname: c for c in self.component_list if isinstance(c, Transformation)
        }
        self.springdamper_dict = {
            c.uname: c for c in self.component_list if isinstance(c, SpringDamper)
        }
        self.transformsensor_dict = {
            c.uname: c for c in self.component_list if isinstance(c, TransformSensor)
        }

    def _collect_frames(self) -> dict[str, Frame]:
        frames: dict[str, Frame] = {WORLD_FRAME.uname: WORLD_FRAME}
        seen: set[int] = {id(WORLD_FRAME)}

        def add(fr: Frame | None) -> None:
            if fr is None or id(fr) in seen:
                return
            seen.add(id(fr))
            frames[fr.uname] = fr

        for body in self.body_dict.values():
            add(body.runtime.frame)
            add(body.runtime.frame_com)
        for jnt in self.joint_dict.values():
            add(jnt.runtime.frame_B)
            add(jnt.runtime.frame_F)
        for xf in self.transformation_dict.values():
            add(xf.runtime.frame_B)
            add(xf.runtime.frame_F)
        for sd in self.springdamper_dict.values():
            add(sd.runtime.frame_B)
            add(sd.runtime.frame_F)
        for ts in self.transformsensor_dict.values():
            add(ts.runtime.frame_B)
            add(ts.runtime.frame_F)
        return frames

    def group(self, name: str) -> MechanismGroup | None:
        if self.structure is None:
            return None

        def walk(g: MechanismGroup) -> MechanismGroup | None:
            if g.uname == name:
                return g
            for sub in g.subgroups:
                hit = walk(sub)
                if hit is not None:
                    return hit
            return None

        result = walk(self.structure)
        return result

    def show_groups(self) -> None:
        if self.structure is None:
            print("(no groups)")
            return

        def walk(g: MechanismGroup, depth: int) -> None:
            pad = "  " * depth
            if len(g.components) == 0:
                print(f"{pad}- {g.uname}")
            else:
                comp_names = [c.uname for c in g.components]
                print(f"{pad}- {g.uname}: {comp_names}")
            for sub in g.subgroups:
                walk(sub, depth + 1)

        walk(self.structure, 0)

    @property
    def world(self) -> Frame:
        if "world" in self.frame_dict:
            return self.frame_dict["world"]
        return WORLD_FRAME

    def ordered_joints(self) -> list[Joint]:
        result = list(self.joint_dict.values())
        return result

    @property
    def constraint_list(self) -> list[ConstraintComp]:
        result = [
            c
            for c in self.component_list
            if isinstance(c, ConstraintComp) and int(c.conf.n_cnst) > 0
        ]
        return result

    def register_contact(self, cntc: Contact) -> None:
        self.cntc_list.append(cntc)
        if isinstance(cntc, SpatialContact):
            self.spatialcontact_dict[cntc.uname] = cntc

    def register_body(self, body: RigidBody) -> None:
        self.body_dict[body.uname] = body
        self.component_list.append(body)
        self.frame_dict = self._collect_frames()

    def register_joint(self, joint: Joint) -> None:
        self.joint_dict[joint.uname] = joint
        self.component_list.append(joint)
        self.frame_dict = self._collect_frames()

    def register_transformation(self, xf: Transformation) -> None:
        self.transformation_dict[xf.uname] = xf
        self.component_list.append(xf)
        self.frame_dict = self._collect_frames()

    def register_spring_damper(self, sd: SpringDamper) -> None:
        self.springdamper_dict[sd.uname] = sd
        self.component_list.append(sd)
        self.frame_dict = self._collect_frames()

    def register_transform_sensor(self, ts: TransformSensor) -> None:
        self.transformsensor_dict[ts.uname] = ts
        self.component_list.append(ts)
        self.frame_dict = self._collect_frames()

    def transform_of_child(self, chld_uname: str) -> Transformation:
        for xf in self.transformation_dict.values():
            if xf.runtime.frame_F is not None:
                for body in self.body_dict.values():
                    if body.uname == chld_uname and body.runtime.frame is xf.runtime.frame_F:
                        return xf
                if xf.runtime.frame_F.uname in (chld_uname, f"{chld_uname}_o"):
                    return xf
            if chld_uname in xf.chld_uname_list:
                return xf
        raise KeyError(f"no Transformation with child uname={chld_uname!r}")

    def _frame_uname(self, fr: Frame | None) -> str | None:
        if fr is None:
            return None
        return fr.uname

    def _require_frame(self, owner: str, role: str, fr: Frame | None) -> Frame:
        if not isinstance(fr, Frame):
            raise TypeError(f"{owner}: {role} must be a Frame, got {type(fr)!r}")
        return fr

    def check_assembly(self) -> bool:
        """Require B/F Frames set; parent–child ports that meet must be the same object."""
        for jnt in self.joint_dict.values():
            self._require_frame(f"Joint {jnt.uname!r}", "frame_B", jnt.runtime.frame_B)
            self._require_frame(f"Joint {jnt.uname!r}", "frame_F", jnt.runtime.frame_F)
        for xf in self.transformation_dict.values():
            self._require_frame(f"Transformation {xf.uname!r}", "frame_B", xf.runtime.frame_B)
            self._require_frame(f"Transformation {xf.uname!r}", "frame_F", xf.runtime.frame_F)
        for sd in self.springdamper_dict.values():
            self._require_frame(f"SpringDamper {sd.uname!r}", "frame_B", sd.runtime.frame_B)
            self._require_frame(f"SpringDamper {sd.uname!r}", "frame_F", sd.runtime.frame_F)
        for ts in self.transformsensor_dict.values():
            self._require_frame(f"TransformSensor {ts.uname!r}", "frame_B", ts.runtime.frame_B)
            self._require_frame(f"TransformSensor {ts.uname!r}", "frame_F", ts.runtime.frame_F)
        for body in self.body_dict.values():
            self._require_frame(f"Body {body.uname!r}", "frame", body.runtime.frame)

        ports_f: list[tuple[str, Frame]] = []
        ports_b: list[tuple[str, Frame]] = []
        for jnt in self.joint_dict.values():
            ports_f.append((f"Joint {jnt.uname}.F", jnt.runtime.frame_F))
            ports_b.append((f"Joint {jnt.uname}.B", jnt.runtime.frame_B))
        for xf in self.transformation_dict.values():
            ports_f.append((f"Transformation {xf.uname}.F", xf.runtime.frame_F))
            ports_b.append((f"Transformation {xf.uname}.B", xf.runtime.frame_B))
        for sd in self.springdamper_dict.values():
            ports_f.append((f"SpringDamper {sd.uname}.F", sd.runtime.frame_F))
            ports_b.append((f"SpringDamper {sd.uname}.B", sd.runtime.frame_B))
        for ts in self.transformsensor_dict.values():
            ports_f.append((f"TransformSensor {ts.uname}.F", ts.runtime.frame_F))
            ports_b.append((f"TransformSensor {ts.uname}.B", ts.runtime.frame_B))
        for body in self.body_dict.values():
            ports_f.append((f"Body {body.uname}.runtime.frame", body.runtime.frame))

        for name_b, fr_b in ports_b:
            if fr_b is WORLD_FRAME:
                continue
            matched = False
            for name_f, fr_f in ports_f:
                if fr_f is fr_b:
                    matched = True
                    break
            if not matched:
                for body in self.body_dict.values():
                    if body.runtime.frame is fr_b:
                        matched = True
                        break
            if not matched:
                raise ValueError(
                    f"Mechanism.check_assembly: {name_b} is not the same object as any "
                    f"parent follower / body frame (parent–child identity required)"
                )

        for jnt in self.joint_dict.values():
            for body in self.body_dict.values():
                if jnt.runtime.frame_F.uname == body.runtime.frame.uname and jnt.runtime.frame_F is not body.runtime.frame:
                    raise ValueError(
                        f"Mechanism.check_assembly: Joint {jnt.uname!r}.runtime.frame_F and "
                        f"Body {body.uname!r}.runtime.frame share uname {body.runtime.frame.uname!r} "
                        f"but are not the same object"
                    )
                if jnt.runtime.frame_B.uname == body.runtime.frame.uname and jnt.runtime.frame_B is not body.runtime.frame:
                    raise ValueError(
                        f"Mechanism.check_assembly: Joint {jnt.uname!r}.runtime.frame_B and "
                        f"Body {body.uname!r}.runtime.frame share uname {body.runtime.frame.uname!r} "
                        f"but are not the same object"
                    )

        visited: set[int] = {id(WORLD_FRAME)}
        stack: list[Frame] = [WORLD_FRAME]
        while len(stack) > 0:
            fr = stack.pop()
            for jnt in self.joint_dict.values():
                if jnt.runtime.frame_B is fr and id(jnt.runtime.frame_F) not in visited:
                    visited.add(id(jnt.runtime.frame_F))
                    stack.append(jnt.runtime.frame_F)
                if jnt.runtime.frame_F is fr and id(jnt.runtime.frame_B) not in visited:
                    visited.add(id(jnt.runtime.frame_B))
                    stack.append(jnt.runtime.frame_B)
            for xf in self.transformation_dict.values():
                if xf.runtime.frame_B is fr and id(xf.runtime.frame_F) not in visited:
                    visited.add(id(xf.runtime.frame_F))
                    stack.append(xf.runtime.frame_F)
            for ts in self.transformsensor_dict.values():
                if ts.runtime.frame_B is fr and ts.runtime.frame_F is not None and id(ts.runtime.frame_F) not in visited:
                    visited.add(id(ts.runtime.frame_F))
                    stack.append(ts.runtime.frame_F)

        missing: list[str] = []
        for body in self.body_dict.values():
            if id(body.runtime.frame) not in visited:
                missing.append(f"Body(uname={body.uname!r})")
        if len(missing) > 0:
            raise ValueError(
                "Mechanism.check_assembly: unassembled components: " + ", ".join(missing)
            )

        body_frame_ids: set[int] = {id(body.runtime.frame) for body in self.body_dict.values()}
        for jnt in self.joint_dict.values():
            frs: list[Frame] = [jnt.runtime.frame_F]
            seen_fr: set[int] = set()
            nxt: list[Joint] = []
            start_is_body = jnt.runtime.frame_F is not None and id(jnt.runtime.frame_F) in body_frame_ids
            while len(frs) > 0:
                fr = frs.pop()
                if fr is None or id(fr) in seen_fr:
                    continue
                seen_fr.add(id(fr))
                for j2 in self.joint_dict.values():
                    if j2 is jnt:
                        continue
                    if j2.runtime.frame_B is fr:
                        nxt.append(j2)
                if start_is_body and fr is jnt.runtime.frame_F:
                    continue
                if id(fr) in body_frame_ids and fr is not jnt.runtime.frame_F:
                    continue
                for xf in self.transformation_dict.values():
                    if xf.runtime.frame_B is fr and xf.runtime.frame_F is not None:
                        frs.append(xf.runtime.frame_F)
            for j2 in nxt:
                share = False
                for i_dof in range(6):
                    if bool(jnt.structural_dof[i_dof]) and bool(j2.structural_dof[i_dof]):
                        share = True
                        break
                if share:
                    raise ValueError(
                        f"Mechanism.check_assembly: successive joints {jnt.uname!r} and "
                        f"{j2.uname!r} share the same free dof"
                    )
        return True

    def _nearest_ancestor_body(self, body: RigidBody) -> str | None:
        for jnt in self.joint_dict.values():
            if jnt.runtime.frame_F is body.runtime.frame:
                if jnt.runtime.frame_B is None:
                    return None
                for other in self.body_dict.values():
                    if other.runtime.frame is jnt.runtime.frame_B:
                        return other.uname
                if jnt.runtime.frame_B is WORLD_FRAME:
                    return None
        return None

    def _frame_label(self, fr: Frame, body: RigidBody | None = None) -> str:
        if fr is WORLD_FRAME or fr.uname in ("world", "Mechanical World"):
            base = "[Mechanical World]"
        else:
            base = f"[{fr.uname}]"
        if body is None:
            return base
        result = f"{base} ({body.uname}: {type(body).__name__})"
        return result

    def _bf_label(self, comp: MechanismComponent) -> str:
        flags: list[str] = []
        conf = getattr(comp, "conf", None)
        if bool(getattr(conf, "actuated", False)) or comp.actuated:
            flags.append("Actuated")
        if bool(getattr(conf, "sensed", False)):
            flags.append("Sensed")
        type_name = type(comp).__name__
        if len(flags) == 0:
            result = f"<{comp.uname}: {type_name}>"
            return result
        result = f"<{comp.uname}: {type_name} ({') ('.join(flags)})>"
        return result

    def _body_on_frame(self, fr: Frame) -> RigidBody | None:
        for body in self.body_dict.values():
            if body.runtime.frame is fr:
                return body
        return None

    def _bf_edges_from(self, fr: Frame) -> list[tuple[MechanismComponent, Frame]]:
        edges: list[tuple[MechanismComponent, Frame]] = []
        for jnt in self.joint_dict.values():
            if jnt.runtime.frame_B is fr and jnt.runtime.frame_F is not None:
                edges.append((jnt, jnt.runtime.frame_F))
        for xf in self.transformation_dict.values():
            if xf.runtime.frame_B is fr and xf.runtime.frame_F is not None:
                edges.append((xf, xf.runtime.frame_F))
        for ts in self.transformsensor_dict.values():
            if ts.runtime.frame_B is fr and ts.runtime.frame_F is not None:
                edges.append((ts, ts.runtime.frame_F))
        return edges

    def assembly_ascii(self) -> str:
        """Directory-style tree. Bodies are inline with their frame labels."""
        lines: list[str] = []
        visited_fr: set[int] = set()

        def emit(prefix: str, is_last: bool, label: str) -> str:
            branch = "└── " if is_last else "├── "
            lines.append(f"{prefix}{branch}{label}")
            return prefix + ("    " if is_last else "│   ")

        def walk_frame(fr: Frame, prefix: str, is_last: bool) -> None:
            if id(fr) in visited_fr:
                return
            visited_fr.add(id(fr))
            body = self._body_on_frame(fr)
            next_prefix = emit(prefix, is_last, self._frame_label(fr, body))
            edges = self._bf_edges_from(fr)
            for i, (comp, fr_f) in enumerate(edges):
                last = i == len(edges) - 1
                child_prefix = emit(next_prefix, last, self._bf_label(comp))
                walk_frame(fr_f, child_prefix, True)

        lines.append(self._frame_label(WORLD_FRAME))
        root_edges = self._bf_edges_from(WORLD_FRAME)
        if len(root_edges) == 0:
            return "\n".join(lines)
        visited_fr.add(id(WORLD_FRAME))
        for i, (comp, fr_f) in enumerate(root_edges):
            last = i == len(root_edges) - 1
            child_prefix = emit("", last, self._bf_label(comp))
            walk_frame(fr_f, child_prefix, True)
        return "\n".join(lines)

    def __repr__(self) -> str:
        lines: list[str] = [
            f"{type(self).__name__}(name={self.name!r}, "
            f"n_bodies={len(self.body_dict)}, n_joints={len(self.joint_dict)}, "
            f"n_frames={len(self.frame_dict)})",
            "  bodies:",
        ]
        for body in self.body_dict.values():
            geo = body.geo.type.name if body.geo is not None else "?"
            mass_s = "None" if body.param.mass is None else f"{float(body.param.mass):.4g}"
            prnt = self._nearest_ancestor_body(body)
            lines.append(
                f"    [{body.uname}] geo={geo}  mass={mass_s}  frame={body.runtime.frame.uname}  prnt={prnt}"
            )
        lines.append("  joints:")
        for jnt in self.joint_dict.values():
            lines.append(
                f"    [{jnt.uname}] type={type(jnt).__name__}  "
                f"B={self._frame_uname(jnt.runtime.frame_B)}  F={self._frame_uname(jnt.runtime.frame_F)}  "
                f"actuated={jnt.actuated}"
            )
        lines.append("  transforms:")
        for xf in self.transformation_dict.values():
            lines.append(
                f"    [{xf.uname}] B={self._frame_uname(xf.runtime.frame_B)}  F={self._frame_uname(xf.runtime.frame_F)}"
            )
        if len(self.transformsensor_dict) > 0:
            lines.append("  transform_sensors:")
            for ts in self.transformsensor_dict.values():
                lines.append(
                    f"    [{ts.uname}] B={self._frame_uname(ts.runtime.frame_B)}  "
                    f"F={self._frame_uname(ts.runtime.frame_F)}"
                )
        return "\n".join(lines)
