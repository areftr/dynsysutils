from __future__ import annotations

from pathlib import Path

import numpy as np

from dynsysutils.dynplnt.mathematical.math_dyn_plnt import MathDynPlnt
from dynsysutils.enums import PhysicalEngineStatus, PhysicalEngineType
from dynsysutils.physeng.core import PhysicalEngine
from dynsysutils.physeng.issacsim.isaac_scene_adapter import IsaacSceneAdapter
from dynsysutils.physmdl.mechanical.multibody import MultiBodyMechanism
from dynsysutils.simulator.simulator import SimulatorOpt
from dynsysutils.utils.subfields_repr import SubfieldsReprMixin


class IsaacSimEngineOpt(SubfieldsReprMixin):
    headless: bool
    physics_dt: float
    usd_path: Path | None
    root_prim: str

    def __init__(
        self,
        headless: bool = True,
        gui: bool | None = None,
        physics_dt: float = 1e-2,
        usd_path: Path | None = None,
        root_prim: str = "/World/Robot",
    ) -> None:
        if gui is not None:
            headless = not bool(gui)
            print(f"[IsaacSimEngineOpt] gui={bool(gui)} -> headless={headless}")
        self.headless = bool(headless)
        self.physics_dt = float(physics_dt)
        self.usd_path = usd_path
        self.root_prim = root_prim

    @property
    def gui(self) -> bool:
        return not self.headless

    @gui.setter
    def gui(self, value: bool) -> None:
        headless = not bool(value)
        print(f"[IsaacSimEngineOpt] gui={bool(value)} -> headless={headless}")
        self.headless = headless


class IsaacSimEngine(PhysicalEngine):
    plnt: MathDynPlnt | None
    mech: MultiBodyMechanism | None
    opt: SimulatorOpt
    engopt: IsaacSimEngineOpt
    adapter: IsaacSceneAdapter
    timespan_rec: np.ndarray | None
    _simulation_app: object | None
    _world: object | None
    _body_rigids: dict[str, object]
    _articulation: object | None

    def __init__(
        self,
        adapter: IsaacSceneAdapter,
        plnt: MathDynPlnt | None = None,
        mech: MultiBodyMechanism | None = None,
        opt: SimulatorOpt | None = None,
        engopt: IsaacSimEngineOpt | None = None,
    ) -> None:
        super().__init__(eng_type=PhysicalEngineType.IsaacSim)
        self.adapter = adapter
        self.plnt = plnt
        self.mech = mech
        if opt is None:
            opt = SimulatorOpt()
        self.opt = opt
        if engopt is None:
            engopt = IsaacSimEngineOpt()
        self.engopt = engopt
        self.timespan_rec = None
        self._simulation_app = None
        self._world = None
        self._body_rigids = {}
        self._articulation = None

    def _ensure_app(self) -> None:
        if self._simulation_app is not None:
            return
        from isaacsim import SimulationApp

        config = {
            "headless": self.engopt.headless,
            "anti_aliasing": 0,
            "multi_gpu": False,
        }
        app = SimulationApp(config)
        self._simulation_app = app
        print("[IsaacSimEngine] SimulationApp started")

    def _record_timespan(self, Tf: float, record_ts: float) -> np.ndarray:
        n = int(np.round(Tf / record_ts))
        timespan = np.arange(0, n + 1) * record_ts
        return timespan

    def body_prim_path(self, body) -> str:
        name = body.name if body.name else f"body_{body.id}"
        return f"{self.engopt.root_prim}/{name}"

    def read_body_state(
        self, prim_path: str
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        prim = self._body_rigids.get(prim_path)
        if prim is None:
            from isaacsim.core.prims import RigidPrim

            prim = RigidPrim(prim_paths_expr=prim_path)
            self._body_rigids[prim_path] = prim
        positions, orientations = prim.get_world_poses()
        lin_vel = prim.get_linear_velocities()
        ang_vel = prim.get_angular_velocities()
        pos = np.asarray(positions[0], dtype=float).reshape(3)
        quat = np.asarray(orientations[0], dtype=float).reshape(4)
        vel = np.asarray(lin_vel[0], dtype=float).reshape(3)
        omega = np.asarray(ang_vel[0], dtype=float).reshape(3)
        return pos, quat, vel, omega

    def prepare(self, opt: SimulatorOpt | None = None) -> None:
        if opt is None:
            opt = self.opt
        else:
            self.opt = opt
        if opt.record_ts is None or opt.record_ts <= 0.0:
            opt.record_ts = self.engopt.physics_dt
            print(f"record_ts set to {opt.record_ts}")
        self._ensure_app()
        from isaacsim.core.api import World
        from isaacsim.core.api.objects.ground_plane import GroundPlane
        from isaacsim.core.api.materials.physics_material import PhysicsMaterial
        from pxr import Sdf, UsdLux
        import omni.usd

        world = World(
            stage_units_in_meters=1.0,
            physics_dt=self.engopt.physics_dt,
        )
        ground_mat = PhysicsMaterial(
            prim_path="/World/PhysicsMaterials/GroundMat",
            static_friction=1.2,
            dynamic_friction=1.0,
            restitution=0.0,
        )
        GroundPlane(
            prim_path="/World/GroundPlane",
            z_position=0.0,
            physics_material=ground_mat,
        )
        stage = omni.usd.get_context().get_stage()
        distant_light = UsdLux.DistantLight.Define(stage, Sdf.Path("/World/DistantLight"))
        distant_light.CreateIntensityAttr(300.0)

        if self.mech is None and self.plnt is not None:
            if hasattr(self.plnt, "mech"):
                self.mech = self.plnt.mech
            elif hasattr(self.plnt, "mdl") and hasattr(self.plnt.mdl, "robot"):
                self.mech = self.plnt.mdl.robot
        if self.mech is None:
            raise RuntimeError("IsaacSimEngine.prepare requires mech or plnt.mech/mdl.robot")

        if self.plnt is not None and self.plnt.initcond is not None:
            self.plnt.reset(opt.t0)

        usd_path = self.adapter.build_model(self)
        self.engopt.usd_path = usd_path
        print(f"[IsaacSimEngine] model usd={usd_path}")

        timespan_rec = self._record_timespan(opt.Tf, opt.record_ts)
        self.timespan_rec = timespan_rec
        N_rec = int(timespan_rec.size)
        if self.plnt is not None:
            if self.plnt.controller is not None:
                self.plnt.controller.initialize()
            recorder = self.plnt.allocate_recorder(N_rec)
            self.plnt.recorder = recorder
        else:
            from dynsysutils.signals.recdata import RunRecord
            from dynsysutils.signals.signal import Signal
            from dynsysutils.signals.timeseries import TimeSeriesBus

            recorder = RunRecord()
            pos_bus = TimeSeriesBus(name="state")
            pos_bus.add_sig(Signal(name="x", shape=(4,)))
            recorder.add_plnt_recorder(pos_bus)
            recorder.allocate(N_rec)
        recorder.timespan = timespan_rec
        recorder.N = N_rec
        self.recorder = recorder
        self._world = world
        world.reset()
        self.adapter.init_views(self)
        self.adapter.apply_initcond(self)
        self.status = PhysicalEngineStatus.Stopped
        print("[IsaacSimEngine] prepared")

    def reset(self, t0: float) -> None:
        if self.plnt is not None and self.plnt.initcond is not None:
            self.plnt.reset(t0)
        if self._world is not None:
            self._world.reset()
            self.adapter.init_views(self)
            self.adapter.apply_initcond(self)
        self.status = PhysicalEngineStatus.Stopped

    def run(self) -> None:
        if self._world is None or self.timespan_rec is None:
            raise RuntimeError("call prepare before run")
        world = self._world
        timespan_rec = self.timespan_rec
        physics_dt = self.engopt.physics_dt
        render = bool(self.engopt.gui)
        self.status = PhysicalEngineStatus.Running
        print(f"[IsaacSimEngine] run Tf={float(timespan_rec[-1])} gui={render}")
        for i_rec, t_rec in enumerate(timespan_rec):
            while self.status == PhysicalEngineStatus.Paused:
                pass
            if self.status == PhysicalEngineStatus.Stopped:
                break
            if i_rec == 0:
                self.adapter.apply_control(self, float(t_rec))
                self.adapter.write_record(self, 0, float(t_rec))
                continue
            t_prev = float(timespan_rec[i_rec - 1])
            n_phys = max(1, int(np.round((float(t_rec) - t_prev) / physics_dt)))
            for i_phys in range(n_phys):
                t_phys = t_prev + (i_phys + 1) * physics_dt
                self.adapter.apply_control(self, t_phys)
                world.step(render=render)
            self.adapter.write_record(self, i_rec, float(t_rec))
        if self.plnt is not None and self.plnt.controller is not None:
            self.plnt.controller.on_finished(self.recorder)
        self.status = PhysicalEngineStatus.Finished
        print("[IsaacSimEngine] run finished")

    def shutdown(self) -> None:
        super().shutdown()
        if self._simulation_app is not None:
            self._simulation_app.close()
            self._simulation_app = None
            self._world = None
            self._body_rigids = {}
            self._articulation = None
            print("[IsaacSimEngine] SimulationApp closed")
