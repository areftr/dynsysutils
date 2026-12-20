import pickle
from pathlib import Path

import numpy as np

from dynsysutils.controller.controller import Controller
from dynsysutils.controller.iotimespec import IoTimeSpec
from dynsysutils.enums import TimeDomain
from dynsysutils.physeng.runopt import RunOpt
from dynsysutils.physeng.simscape.model.cl_assembly import ensure_cl_assembly
from dynsysutils.physeng.simscape.model.cl_controller import ensure_cl_controller
from dynsysutils.physeng.simscape.model.cl_shells import (
    TIME_SCHEDULED,
    ensure_cl_shells,
    use_discrete_ctrl_update,
)
from dynsysutils.physeng.simscape.model.cl_timescheduledplant import (
    ensure_cl_timescheduledplant,
)
from dynsysutils.physeng.simscape.model.controller_bridge import (
    bind_controller,
    ensure_dir_on_matlab_path,
)
from dynsysutils.physeng.simscape.model.slx_plant import SlxPlant
from dynsysutils.physeng.simscape.opt import SimscapeOpt
from dynsysutils.physeng.simscape.record import configure_simout
from dynsysutils.physmdl.iomap import SensorOutputMapEntry
from dynsysutils.physmdl.model import PhysicalModel
from pymatlabutils.simulink.slx import Slx
from beartype import beartype


@beartype
class SlxCl(Slx):
    """Closed-loop BD: `{plant.name}_cl.slx` (controller + time-scheduled plant)."""

    plant_bd_name: str
    physical_plant: PhysicalModel | None
    controller: Controller | None
    input_td: TimeDomain
    output_td: TimeDomain
    input_ts: np.float64 | None
    output_ts: np.float64 | None
    ctrl_update_td: TimeDomain
    ts_ctrl_update: np.float64 | None
    nu: int
    ny: int
    force_rebuild: bool
    map_y_to_sensor: list[SensorOutputMapEntry]
    _x0_ctrl_str: str

    def saved_ctrl_path(self) -> Path:
        return (self.dir / f"{self.name}_ctrl.pkl").resolve()

    def load_saved_ctrl(self) -> Controller | None:
        p = self.saved_ctrl_path()
        if not p.is_file():
            return None
        try:
            with p.open("rb") as f:
                obj = pickle.load(f)
            if isinstance(obj, Controller):
                return obj
        except Exception:
            return None
        return None

    def save_ctrl(self, controller: Controller) -> Path:
        p = self.saved_ctrl_path()
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("wb") as f:
            pickle.dump(controller, f, protocol=pickle.HIGHEST_PROTOCOL)
        return p

    def is_ctrl_identical(self, controller: Controller) -> bool:
        if not self.filepath.is_file():
            return False
        saved = self.load_saved_ctrl()
        if saved is None:
            return False
        return saved.is_equal(controller)

    def _format_ctrl_ic(self, controller: Controller) -> str:
        x0 = controller.internal.initcond.copy()
        if x0.size == 0:
            return "zeros(0,1)"
        return "[" + ";".join(f"{float(v)}" for v in x0.tolist()) + "]"

    def set_initial_cond(self, controller: Controller) -> None:
        """Apply controller initial condition to MATLAB workspaces and integrator."""
        x0_str = self._format_ctrl_ic(controller)
        self._x0_ctrl_str = x0_str
        bd = self.name
        cmds = [
            f"if bdIsLoaded('{bd}')",
            f"  mdlWks = get_param('{bd}', 'ModelWorkspace');",
            f"  assignin(mdlWks, 'simscape_x0_ctrl', {x0_str});",
            f"end",
            f"assignin('base', 'simscape_x0_ctrl', {x0_str});",
        ]
        if controller.conf.n > 0 and controller.opt.td_update == TimeDomain.Continuous:
            cmds.append(
                f"if bdIsLoaded('{bd}') && ~isempty(find_system('{bd}/Controller', "
                f"'SearchDepth', 1, 'MatchFilter', @Simulink.match.allVariants, "
                f"'Name', 'x_integrator'))\n"
                f"  set_param('{bd}/Controller/x_integrator', 'InitialCondition', '{x0_str}');\n"
                f"end"
            )
        self.matlab.eval("\n".join(cmds))

    def _assemble(
        self,
        plant_bd_name: str,
        physical_plant: PhysicalModel,
        controller: Controller,
        nu: int,
        ny: int,
        input_td: TimeDomain,
        output_td: TimeDomain,
        input_ts: np.float64 | None,
        output_ts: np.float64 | None,
        ctrl_update_td: TimeDomain = TimeDomain.Continuous,
        ts_ctrl_update: np.float64 | None = None,
        force_rebuild: bool = False,
        map_y_to_sensor: list[SensorOutputMapEntry] | None = None,
        skip_ctrl_ensure: bool = False,
    ) -> None:
        self.plant_bd_name = str(plant_bd_name)
        self.physical_plant = physical_plant
        self.controller = controller
        self.nu = int(nu)
        self.ny = int(ny)
        self.input_td = input_td
        self.output_td = output_td
        self.input_ts = input_ts
        self.output_ts = output_ts
        self.ctrl_update_td = ctrl_update_td
        self.ts_ctrl_update = ts_ctrl_update
        self.force_rebuild = force_rebuild
        self.map_y_to_sensor = [] if map_y_to_sensor is None else list(map_y_to_sensor)
        self._x0_ctrl_str = self._format_ctrl_ic(controller)
        ensure_cl_shells(self)
        ensure_cl_timescheduledplant(self)
        if skip_ctrl_ensure:
            self.set_initial_cond(controller)
        else:
            ensure_cl_controller(self)
        ensure_cl_assembly(self)

    def build(
        self,
        plant_bd_name: str,
        physical_plant: PhysicalModel,
        controller: Controller,
        nu: int,
        ny: int,
        input_td: TimeDomain,
        output_td: TimeDomain,
        input_ts: np.float64 | None,
        output_ts: np.float64 | None,
        ctrl_update_td: TimeDomain = TimeDomain.Continuous,
        ts_ctrl_update: np.float64 | None = None,
        force_rebuild: bool = False,
        map_y_to_sensor: list[SensorOutputMapEntry] | None = None,
        force_full: bool = False,
        skip_ctrl_ensure: bool = False,
    ) -> None:
        n_ctrl = controller.conf.n
        has_ctrl = self._has_controller()
        expect_integrator = n_ctrl > 0 and ctrl_update_td == TimeDomain.Continuous
        api_mismatch = has_ctrl and (
            self._controller_is_dynamic() != expect_integrator
            or not self._controller_has_t_meas()
        )
        need_full = bool(force_full) or force_rebuild or (not has_ctrl) or api_mismatch
        if need_full and (force_rebuild or api_mismatch):
            self.clear_contents()
            skip_ctrl_ensure = False
        self._assemble(
            plant_bd_name=plant_bd_name,
            physical_plant=physical_plant,
            controller=controller,
            nu=nu,
            ny=ny,
            input_td=input_td,
            output_td=output_td,
            input_ts=input_ts,
            output_ts=output_ts,
            ctrl_update_td=ctrl_update_td,
            ts_ctrl_update=ts_ctrl_update,
            force_rebuild=force_rebuild or api_mismatch,
            map_y_to_sensor=map_y_to_sensor,
            skip_ctrl_ensure=skip_ctrl_ensure,
        )

    # ------------------------------------------------------------------
    # Section 1: Equality check & structural ensure (with controller push)
    # ------------------------------------------------------------------

    def ensure(
        self,
        plant_bd_name: str,
        physical_plant: PhysicalModel,
        controller: Controller,
        nu: int,
        ny: int,
        input_td: TimeDomain,
        output_td: TimeDomain,
        input_ts: np.float64 | None,
        output_ts: np.float64 | None,
        ctrl_update_td: TimeDomain = TimeDomain.Continuous,
        ts_ctrl_update: np.float64 | None = None,
        force_rebuild: bool = False,
        plant_rebuilt: bool = False,
        map_y_to_sensor: list[SensorOutputMapEntry] | None = None,
        open_bd: bool = True,
        check_format: bool = True,
    ) -> Path:
        """Check closed-loop BD. Skips structural rebuild when plant & controller match."""
        _ = check_format
        if not self.matlab.connected:
            self.matlab.connect_session()
        self.matlab.ensure_paths()
        self.ensure_dir()
        ensure_dir_on_matlab_path(self.matlab, self.dir)

        self.plant_bd_name = str(plant_bd_name)
        self.physical_plant = physical_plant
        self.controller = controller
        self.nu = int(nu)
        self.ny = int(ny)
        self.input_td = input_td
        self.output_td = output_td
        self.input_ts = input_ts
        self.output_ts = output_ts
        self.ctrl_update_td = ctrl_update_td
        self.ts_ctrl_update = ts_ctrl_update
        self.force_rebuild = force_rebuild
        self.map_y_to_sensor = [] if map_y_to_sensor is None else list(map_y_to_sensor)

        ctrl_same = (not force_rebuild) and self.is_ctrl_identical(controller)

        if not force_rebuild and not plant_rebuilt and ctrl_same and self.filepath.is_file():
            self.ensure_file(open_bd=open_bd)
            self.path = self.name
            self.matlab.eval("clear controller;\nclear simscape_shared_controller;")
            bind_controller(
                self.matlab,
                self.dir,
                controller,
                module_name="bridge",
                matlab_name="controller",
                purge_modules=False,
            )
            self.set_initial_cond(controller)
            return self.filepath

        if force_rebuild:
            mdl_path = self.abs_model_path_str()
            self.matlab.eval(
                f"if bdIsLoaded('{self.name}'), close_system('{self.name}', 0); end\n"
                f"if exist('{mdl_path}', 'file'), delete('{mdl_path}'); end"
            )

        self.ensure_file(open_bd=open_bd)
        self.path = self.name
        skip_ctrl = ctrl_same and self._has_controller()
        self.build(
            plant_bd_name=plant_bd_name,
            physical_plant=physical_plant,
            controller=controller,
            nu=nu,
            ny=ny,
            input_td=input_td,
            output_td=output_td,
            input_ts=input_ts,
            output_ts=output_ts,
            ctrl_update_td=ctrl_update_td,
            ts_ctrl_update=ts_ctrl_update,
            force_rebuild=force_rebuild,
            map_y_to_sensor=map_y_to_sensor,
            force_full=False,
            skip_ctrl_ensure=skip_ctrl,
        )
        self.matlab.eval("clear controller;\nclear simscape_shared_controller;")
        bind_controller(
            self.matlab,
            self.dir,
            controller,
            module_name="bridge",
            matlab_name="controller",
            purge_modules=not skip_ctrl,
        )
        if not skip_ctrl:
            self.save_ctrl(controller)
        result = self.save()
        return result

    # ------------------------------------------------------------------
    # Section 2: IO time-specification (variant subsystems & sample times)
    # ------------------------------------------------------------------

    def apply_io_timespec(self, iotimespec: IoTimeSpec, controller: Controller) -> None:
        """Update variant subsystem control flags and ZOH / discrete sample times."""
        self.input_td = iotimespec.td_actuation
        self.output_td = iotimespec.td_meas
        self.input_ts = iotimespec.ts_actuation
        self.output_ts = iotimespec.ts_meas
        self.ctrl_update_td = controller.opt.td_update
        self.ts_ctrl_update = controller.opt.ts_update

        zoh_in = 1 if iotimespec.td_actuation != TimeDomain.Continuous else 0
        zoh_out = 1 if iotimespec.td_meas != TimeDomain.Continuous else 0
        zoh_ctrl = 1 if controller.opt.td_update != TimeDomain.Continuous else 0
        t_in = 0.01 if iotimespec.ts_actuation is None else float(iotimespec.ts_actuation)
        t_out = 0.01 if iotimespec.ts_meas is None else float(iotimespec.ts_meas)
        t_ctrl = 0.01 if controller.opt.ts_update is None else float(controller.opt.ts_update)

        bd = self.name
        ts_path = f"{bd}/{TIME_SCHEDULED}"
        cmds = [
            f"mdlWks = get_param('{bd}', 'ModelWorkspace');",
            f"assignin(mdlWks, 'simscape_use_zoh_in', {zoh_in});",
            f"assignin(mdlWks, 'simscape_use_zoh_out', {zoh_out});",
            f"assignin(mdlWks, 'simscape_zoh_ts_in', {t_in});",
            f"assignin(mdlWks, 'simscape_zoh_ts_out', {t_out});",
            f"assignin(mdlWks, 'simscape_ctrl_update_discrete', {zoh_ctrl});",
            f"assignin(mdlWks, 'simscape_ts_ctrl_update', {t_ctrl});",
            f"assignin('base', 'simscape_use_zoh_in', {zoh_in});",
            f"assignin('base', 'simscape_use_zoh_out', {zoh_out});",
            f"assignin('base', 'simscape_zoh_ts_in', {t_in});",
            f"assignin('base', 'simscape_zoh_ts_out', {t_out});",
            f"assignin('base', 'simscape_ctrl_update_discrete', {zoh_ctrl});",
            f"assignin('base', 'simscape_ts_ctrl_update', {t_ctrl});",
            f"try, set_param('{ts_path}/Input Sampling/Discrete/zoh', 'SampleTime', '{t_in}'); catch, end;",
            f"try, set_param('{ts_path}/Output Sampling/Discrete/zoh', 'SampleTime', '{t_out}'); catch, end;",
            f"try, set_param('{ts_path}/Time Sampling/Discrete/zoh', 'SampleTime', '{t_out}'); catch, end;",
        ]
        st_ctrl = f"{t_ctrl}" if use_discrete_ctrl_update(self) else "-1"
        cmds.extend([
            f"try, cfg = get_param('{bd}/Controller/Controller Function Wrapper', 'MATLABFunctionConfiguration'); cfg.SampleTime = '{st_ctrl}'; catch, end;",
            f"try, set_param('{bd}/Controller/Controller Function Wrapper', 'SystemSampleTime', '{st_ctrl}'); catch, end;",
        ])
        self.matlab.eval("\n".join(cmds))

    # ------------------------------------------------------------------
    # Section 3: Engine options & Run options
    # ------------------------------------------------------------------

    def apply_engopt(self, opt: SimscapeOpt, bd_plant: SlxPlant) -> None:
        """Apply Simscape engine options (open_bd, gui, solver)."""
        if opt.show_bd:
            self.matlab.eval(f"open_system('{self.name}');")
        bd_plant.set_mechanics_explorer(opt.gui)

    def apply_runopt(self, runopt: RunOpt, opt: SimscapeOpt) -> np.ndarray | None:
        """Apply RunOpt (t0, tf, solver, OutputTimes, ToWorkspace, simout)."""
        ts_rec = runopt.iotimespec.ts_rec
        tspan_rec = runopt.iotimespec.tspan_rec
        if tspan_rec is not None and tspan_rec.size == 0:
            raise ValueError("tspan_rec is empty; must be populated before run")
        if tspan_rec is not None and ts_rec is not None:
            print("Both tspan_rec and iotimespec.ts_rec were provided; provided ts_rec was used.")
            tspan_rec = None
        t0 = float(runopt.t0)
        tf = float(runopt.tf)
        t_grid_out: np.ndarray | None = None
        if tspan_rec is not None:
            t_grid_out = np.asarray(tspan_rec, dtype=np.float64).reshape(-1).copy()
        elif ts_rec is not None:
            ts = float(ts_rec)
            t_grid_out = np.arange(t0, tf + 0.5 * ts, ts, dtype=np.float64)
            if t_grid_out.size == 0 or t_grid_out[-1] < tf:
                t_grid_out = np.append(t_grid_out, tf)
        ot_cmd = ""
        if t_grid_out is not None:
            ot = "[" + " ".join(f"{float(v):.16g}" for v in t_grid_out) + "]"
            ot_cmd = (
                f"if bdIsLoaded('{self.name}')\n"
                f"  set_param('{self.name}', "
                f"'OutputOption', 'SpecifiedOutputTimes');\n"
                f"  set_param('{self.name}', 'OutputTimes', '{ot}');\n"
                f"  set_param('{self.name}', 'SaveTime', 'on');\n"
                f"  set_param('{self.name}', 'LimitDataPoints', 'off');\n"
                f"end\n"
            )
        self.matlab.eval(
            ot_cmd
            + f"blks = find_system('{self.name}', 'LookUnderMasks', 'all', "
            f"'FollowLinks', 'on', 'MatchFilter', @Simulink.match.allVariants, "
            f"'BlockType', 'ToWorkspace');\n"
            f"for i = 1:numel(blks)\n"
            f"  set_param(blks{{i}}, 'SaveFormat', 'Timeseries');\n"
            f"  set_param(blks{{i}}, 'SampleTime', '-1');\n"
            f"  set_param(blks{{i}}, 'MaxDataPoints', 'inf');\n"
            f"  set_param(blks{{i}}, 'Decimation', '1');\n"
            f"end\n"
            f"vars = who;\n"
            f"for i = 1:numel(vars)\n"
            f"  v = vars{{i}};\n"
            f"  if startsWith(v, 'ss_') || startsWith(v, 'ssE_')\n"
            f"    evalin('base', ['clear ' v]);\n"
            f"  end\n"
            f"end"
        )
        self.set_stop_time(tf)
        configure_simout(self.matlab, self.name)
        solver = opt.solver
        self.ensure_solver(
            t0=t0,
            tf=tf,
            method=str(solver.method),
            ts_max=float(solver.ts_max),
            rtol=float(solver.rtol),
            atol=float(solver.atol),
        )
        return tspan_rec

    def _has_controller(self) -> bool:
        code = (
            f"py_has_ctrl = ~isempty(find_system('{self.name}', 'SearchDepth', 1, "
            f"'MatchFilter', @Simulink.match.allVariants, 'Name', 'Controller'));\n"
            f"py_has_ctrl_d = double(py_has_ctrl);"
        )
        self.matlab.eval(code)
        result = float(self.matlab.workspace["py_has_ctrl_d"]) > 0.5
        return result

    def _controller_is_dynamic(self) -> bool:
        """True if existing Controller has an x_integrator (n>0 layout)."""
        code = (
            f"py_dyn = ~isempty(find_system('{self.name}/Controller', 'SearchDepth', 1, "
            f"'MatchFilter', @Simulink.match.allVariants, 'Name', 'x_integrator'));\n"
            f"py_dyn_d = double(py_dyn);"
        )
        self.matlab.eval(code)
        result = float(self.matlab.workspace["py_dyn_d"]) > 0.5
        return result

    def _controller_has_t_meas(self) -> bool:
        code = (
            f"py_tm = ~isempty(find_system('{self.name}/Controller', 'SearchDepth', 1, "
            f"'MatchFilter', @Simulink.match.allVariants, 'Name', 't_meas'));\n"
            f"py_tm_d = double(py_tm);"
        )
        self.matlab.eval(code)
        result = float(self.matlab.workspace["py_tm_d"]) > 0.5
        return result
