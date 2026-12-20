import numpy as np
from beartype import beartype
from sciutils.linalg import cross
from sciutils.rotation.elementary import Rx, Ry, Rz

from dynsysutils.physmdl.mechanical.element.geometrical import Geometrical
from dynsysutils.physmdl.mechanical.mechanical import MechanicalEntity
from dynsysutils.physmdl.mechanical.mechanism.body import RigidBody
from dynsysutils.physmdl.mechanical.mechanism.component import MechanismComponent
from dynsysutils.physmdl.mechanical.mechanism.joint import Joint
from dynsysutils.physmdl.mechanical.mechanism.joint.prismatic import PrismaticJoint
from dynsysutils.physmdl.mechanical.mechanism.joint.revolute import RevoluteJoint
from dynsysutils.physmdl.mechanical.mechanism.utility.transformation import Transformation


@beartype
class Field(MechanicalEntity):
    """Library-level environment container attached to a ``Mechanism``."""

    name: str
    ground: list[Geometrical]
    ground_joints: list[Joint]
    ground_transforms: list[Transformation]
    ground_joint_motions: dict[str, tuple[float, float, float, float]]
    obstacle: list[MechanismComponent]
    obstacle_geometricals: list[Geometrical]
    obstacle_joints: list[Joint]
    obstacle_transforms: list[Transformation]

    def __init__(self, name: str = "field") -> None:
        self.name = str(name)
        self.ground = []
        self.ground_joints = []
        self.ground_transforms = []
        self.ground_joint_motions = {}
        self.obstacle = []
        self.obstacle_geometricals = []
        self.obstacle_joints = []
        self.obstacle_transforms = []

    def add_ground(
        self,
        item: Geometrical | None = None,
        *,
        transform: Transformation | None = None,
        joint: Joint | None = None,
        joint_motion: tuple[float, float, float, float] | None = None,
    ) -> None:
        """Register a ground geometrical item (zeroing mass/inertia if RigidBody)."""
        if item is not None:
            if isinstance(item, RigidBody):
                item.param.mass = np.float64(0.0)
                item.param.I_c_prnc_fBody = np.zeros(3, dtype=np.float64)
                item.param.I_c_prdc_fBody = np.zeros(3, dtype=np.float64)
            if not any(g is item for g in self.ground):
                self.ground.append(item)
        if transform is not None and not any(t is transform for t in self.ground_transforms):
            self.ground_transforms.append(transform)
        if joint is not None:
            if not any(j is joint for j in self.ground_joints):
                self.ground_joints.append(joint)
            if joint_motion is not None:
                self.ground_joint_motions[str(joint.uname)] = (
                    float(joint_motion[0]),
                    float(joint_motion[1]),
                    float(joint_motion[2]),
                    float(joint_motion[3]),
                )

    def update_kinematics(self, t: float) -> None:
        """Propagate world pose/velocity through ground transforms and motion-actuated joints."""
        if not self.ground_joint_motions:
            return
        states: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
        r0 = np.zeros(3, dtype=np.float64)
        R0 = np.eye(3, dtype=np.float64)
        v0 = np.zeros(3, dtype=np.float64)
        w0 = np.zeros(3, dtype=np.float64)
        # Seed WORLD_FRAME and any frame named 'world'
        for comp in [*self.ground_transforms, *self.ground_joints]:
            fb = getattr(comp, "frame_B", None)
            if fb is not None and getattr(fb, "uname", None) == "world":
                states[id(fb)] = (r0, R0, v0, w0)

        def _apply_frame(fr, r_out, R_out, v_out, w_out) -> None:
            if fr is None:
                return
            fr.r_o = r_out
            fr.R = R_out
            fr.v_o = v_out
            fr.omega = w_out
            states[id(fr)] = (r_out, R_out, v_out, w_out)

        pending: list[Transformation | Joint] = [*self.ground_transforms, *self.ground_joints]
        for _ in range(len(pending) + 1):
            if not pending:
                break
            next_pending: list[Transformation | Joint] = []
            progressed = False
            for comp in pending:
                fb = getattr(comp, "frame_B", None)
                if fb is None or id(fb) not in states:
                    next_pending.append(comp)
                    continue
                r, R, v, w = states[id(fb)]
                if isinstance(comp, Transformation):
                    r_rel = np.asarray(comp.param.r_rel_prnt_fPrnt, dtype=np.float64).reshape(3)
                    R_rel = np.asarray(comp.param.R_rel_prnt_fPrnt, dtype=np.float64).reshape(3, 3)
                    r_out = r + R @ r_rel
                    R_out = R @ R_rel
                    v_out = v + cross(w, R @ r_rel)
                    w_out = w.copy()
                elif isinstance(comp, RevoluteJoint):
                    axis_idx = int(comp.param.free_axis_index) - 3
                    axis = np.zeros(3, dtype=np.float64)
                    axis[axis_idx] = 1.0
                    offset, amp, omega_m, phase = self.ground_joint_motions.get(
                        comp.uname, (0.0, 0.0, 0.0, 0.0)
                    )
                    q = offset + amp * float(np.sin(omega_m * t + phase))
                    qd = amp * omega_m * float(np.cos(omega_m * t + phase))
                    R_rel = (Rx, Ry, Rz)[axis_idx](np.float64(q))
                    r_out = r.copy()
                    R_out = R @ R_rel
                    v_out = v.copy()
                    w_out = w + R @ (axis * qd)
                elif isinstance(comp, PrismaticJoint):
                    axis = np.zeros(3, dtype=np.float64)
                    axis[int(comp.param.free_axis_index)] = 1.0
                    offset, amp, omega_m, phase = self.ground_joint_motions.get(
                        comp.uname, (0.0, 0.0, 0.0, 0.0)
                    )
                    q = offset + amp * float(np.sin(omega_m * t + phase))
                    qd = amp * omega_m * float(np.cos(omega_m * t + phase))
                    r_rel = axis * q
                    v_rel = axis * qd
                    r_out = r + R @ r_rel
                    R_out = R.copy()
                    v_out = v + cross(w, R @ r_rel) + R @ v_rel
                    w_out = w.copy()
                else:
                    r_out, R_out, v_out, w_out = r.copy(), R.copy(), v.copy(), w.copy()
                _apply_frame(comp.runtime.frame_F, r_out, R_out, v_out, w_out)
                progressed = True
            pending = next_pending
            if not progressed:
                break

        for g in self.ground:
            if isinstance(g, RigidBody) and g.runtime.frame_com is not None:
                r_c = g.param.r_c_rel_o_fBody
                if r_c is None:
                    g.runtime.frame_com.runtime.r_o = g.runtime.frame.runtime.r_o.copy()
                else:
                    g.runtime.frame_com.runtime.r_o = g.runtime.frame.runtime.r_o + g.runtime.frame.runtime.R @ r_c
                g.runtime.frame_com.runtime.R = g.runtime.frame.runtime.R.copy()
                g.runtime.frame_com.runtime.v_o = g.runtime.frame.runtime.v_o.copy()
                g.runtime.frame_com.runtime.omega = g.runtime.frame.runtime.omega.copy()

    def add_obstacle(
        self,
        item: MechanismComponent,
        *,
        transform: Transformation | None = None,
        joint: Joint | None = None,
    ) -> None:
        """Register an obstacle component (geometrical, body, joint, etc.)."""
        if not any(o is item for o in self.obstacle):
            self.obstacle.append(item)
        if isinstance(item, Geometrical) and not any(
            g is item for g in self.obstacle_geometricals
        ):
            self.obstacle_geometricals.append(item)
        if transform is not None and not any(t is transform for t in self.obstacle_transforms):
            self.obstacle_transforms.append(transform)
        if joint is not None and not any(j is joint for j in self.obstacle_joints):
            self.obstacle_joints.append(joint)

    @property
    def has_ground(self) -> bool:
        return len(self.ground) > 0

    @property
    def has_obstacle(self) -> bool:
        return len(self.obstacle) > 0

    @property
    def all_geometricals(self) -> list[Geometrical]:
        return [*self.ground, *self.obstacle_geometricals]

    def connected_geometricals(self, cntc_list: list) -> list[Geometrical]:
        """Return ordered field geometricals referenced by contacts/constraints."""
        connected_ids: set[int] = set()
        for cntc in cntc_list:
            b1 = getattr(cntc, "body1", None)
            b2 = getattr(cntc, "body2", None)
            if b1 is not None:
                connected_ids.add(id(b1))
            if b2 is not None:
                connected_ids.add(id(b2))
        return [g for g in self.all_geometricals if id(g) in connected_ids]
