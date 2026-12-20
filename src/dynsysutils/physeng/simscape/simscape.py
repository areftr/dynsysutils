from pathlib import Path

import numpy as np

import dynsysutils
import sciutils

from dynsysutils.controller.controller import Controller
from dynsysutils.datalib.runrec import RunRec
from dynsysutils.enums import TimeDomain
from dynsysutils.physeng.physeng import PhysicalEngine
from dynsysutils.physeng.runopt import RunOpt
from dynsysutils.plnt.plant import PhysicalPlant
from dynsysutils.physeng.simscape.record import (
    fill_plant_sensors_from_simout,
)
from dynsysutils.physeng.simscape.model.slx_cl import SlxCl
from dynsysutils.physeng.simscape.model.slx_plant import SlxPlant
from dynsysutils.physeng.simscape.opt import SimscapeOpt
from dynsysutils.physeng.simscape.model.controller_bridge import bind_controller
from dynsysutils.physeng.simscape.model.plant_output_bridge import bind_plant
from pymatlabutils.matlab.matlabengine import MatlabEngine
from pymatlabutils.matlab.timeseries import data_at_times, timeseries_from_simout
from beartype import beartype


@beartype
class SimscapeEngine(PhysicalEngine):
    eng_root: Path
    matlab: MatlabEngine
    bd_plant: SlxPlant
    bd_cl: SlxCl
    opt: SimscapeOpt
    recorder: RunRec | None
    _runopt: RunOpt | None
    _prepared: bool
    _tspan_rec: np.ndarray | None
    _sim_handle_name: str

    def __init__(
        self,
        plant: PhysicalPlant,
        controller: Controller,
        eng_root: str | Path | None = None,
        opt: SimscapeOpt | None = None,
        name: str = "simscape",
    ) -> None:
        resolved_opt = SimscapeOpt() if opt is None else opt
        resolved_root = resolved_opt.eng_root if eng_root is None else eng_root
        if resolved_root is None:
            raise ValueError("SimscapeEngine: eng_root must be provided or set in SimscapeOpt")
        super().__init__(
            plant=plant,
            controller=controller,
            opt=resolved_opt,
            name=name,
        )
        self.opt = resolved_opt
        self.eng_root = Path(resolved_root).resolve()
        extra_python_paths = [
            str(Path(dynsysutils.__file__).resolve().parents[1]),
            str(Path(sciutils.__file__).resolve().parents[1]),
        ]
        self.matlab = MatlabEngine(
            connect=True,
            create_if_missing=False,
            extra_python_paths=extra_python_paths,
        )
        plant_name = str(plant.name)
        self.bd_plant = SlxPlant(
            dir=self.eng_root,
            name=plant_name,
            matlab=self.matlab,
        )
        self.bd_cl = SlxCl(
            dir=self.eng_root,
            name=f"{plant_name}_cl",
            matlab=self.matlab,
        )
        self.recorder = None
        self._runopt = None
        self._prepared = False
        self._tspan_rec = None
        self._sim_handle_name = f"ss_sim_{self.bd_cl.name}"

    def bind_controller(self, controller: Controller, purge_modules: bool = True) -> None:
        self.controller = controller
        if not self.matlab.connected:
            return None
        self.matlab.eval("clear controller;\nclear simscape_shared_controller;")
        bind_controller(
            self.matlab,
            self.eng_root,
            self.controller,
            module_name="bridge",
            matlab_name="controller",
            purge_modules=purge_modules,
        )

    def bind_plant(self) -> None:
        if not self.matlab.connected:
            return None
        self.matlab.eval("clear plant_output;")
        bind_plant(
            self.matlab,
            self.eng_root,
            self.plant,
            module_name="plant_output",
            matlab_name="plant_output",
        )

    def _compute_ic_derivs(
        self,
        t0: np.float64,
        x0: np.ndarray,
    ) -> tuple[np.ndarray | None, np.ndarray | None]:
        from dynsysutils.physmdl.mechanical.mechanism.utility.constraint.idealrotation import (
            IdealRotationConstraint,
        )
        from dynsysutils.physmdl.mechanical.model import MechanicalModel

        mdl = self.mdl
        if not isinstance(mdl, MechanicalModel) or mdl.mechanism is None:
            return None, None
        has_ir = any(
            isinstance(c, IdealRotationConstraint) and c.conf.enabled
            for c in mdl.mechanism.component_list
        )
        if not has_ir:
            return None, None
        ctrl = self.controller
        sch = ctrl.conf.iotimespec
        y0 = self.plant.output_fcn(t0, x0)
        ym0 = self.plant.meas_fcn(t0, y0)
        xc0 = ctrl.internal.initcond.copy()
        uc0, xdc0, _ = ctrl.calculate(t0, ym0, t0, xc0)
        u0 = self.plant.actuate_fcn(t0, uc0)
        xdot0 = np.asarray(mdl.xdot_fcn(t0, x0, u0), dtype=np.float64)
        dt = np.float64(1e-7)
        t1 = np.float64(t0 + dt)
        x1 = x0 + dt * xdot0
        if (
            ctrl.opt.td_update == TimeDomain.Continuous
            and sch.td_actuation == TimeDomain.Continuous
            and sch.td_meas == TimeDomain.Continuous
        ):
            y1 = self.plant.output_fcn(t1, x1)
            ym1 = self.plant.meas_fcn(t1, y1)
            n_ctrl = ctrl.conf.n
            xc1 = xc0 + dt * xdc0[:n_ctrl] if n_ctrl > 0 else xc0
            uc1, _, _ = ctrl.calculate(t1, ym1, t1, xc1)
            u1 = self.plant.actuate_fcn(t1, uc1)
        else:
            u1 = u0
        xdot1 = np.asarray(mdl.xdot_fcn(t1, x1, u1), dtype=np.float64)
        xddot0 = (xdot1 - xdot0) / dt
        ctrl.reset()
        return xdot0, xddot0

    def prepare(self, runopt: RunOpt) -> None:
        super().prepare(runopt)
        if self.mdl is None:
            raise RuntimeError("SimscapeEngine.prepare: mdl missing")
        self.mdl.reset()
        x0 = self.plant.get_x0()
        if self.controller is not None:
            self.controller.reset()
        xdot0, xddot0 = self._compute_ic_derivs(np.float64(runopt.t0), x0)
        sch = runopt.iotimespec

        # Plant BD: Section 1 (equality + structural ensure), Section 2 (runrec ts + initcond)
        plant_rebuilt = self.bd_plant.ensure(
            physical_plant=self.mdl,
            x0=x0,
            plant=self.plant,
            force_rebuild=self.opt.force_rebuild,
            open_bd=False,
            check_format=self.opt.check_format,
            apply_format=self.opt.apply_format,
            map_y_to_sensor=self.plant.map_y_to_sensor,
        )
        self.bd_plant.apply_runrec_ts()
        self.bd_plant.apply_initcond(x0=x0, xdot0=xdot0, xddot0=xddot0, open_bd=False)

        # Closed-loop BD: Section 1 (equality + ensure + controller push),
        # Section 2 (apply_io_timespec), Section 3 (apply_engopt + apply_runopt)
        nu = int(self.plant.nu)
        ny = int(self.plant.ny)
        if ny <= 0:
            ny = int(self.controller.conf.ny_plnt)
        if ny <= 0:
            ny = 1
        self.bd_cl.ensure(
            plant_bd_name=self.bd_plant.ssref_name(),
            physical_plant=self.mdl,
            controller=self.controller,
            nu=nu,
            ny=ny,
            input_td=sch.td_actuation,
            output_td=sch.td_meas,
            input_ts=sch.ts_actuation,
            output_ts=sch.ts_meas,
            ctrl_update_td=self.controller.opt.td_update,
            ts_ctrl_update=self.controller.opt.ts_update,
            force_rebuild=self.opt.force_rebuild,
            plant_rebuilt=plant_rebuilt,
            map_y_to_sensor=self.plant.map_y_to_sensor,
            open_bd=self.opt.show_bd,
            check_format=self.opt.check_format,
        )
        self.bd_cl.apply_io_timespec(sch, self.controller)
        self.bd_cl.apply_engopt(self.opt, self.bd_plant)
        self._tspan_rec = self.bd_cl.apply_runopt(runopt, self.opt)
        self._runopt = runopt
        self._prepared = True

    def create_runrec(self, N: int, tag: str = "") -> RunRec:
        from dynsysutils.physeng.physeng import PhysicalEngine

        result = PhysicalEngine.create_runrec(self, N, tag=tag)
        return result

    def record(
        self,
        i_step: int,
        t: np.float64,
        x_sys: np.ndarray,
        xdot: np.ndarray,
        u_plnt: np.ndarray,
        recorder: RunRec,
        y_plnt_meas: np.ndarray | None = None,
    ) -> None:
        plant = self.plant
        ctrl = self.controller
        mdl = self.mdl
        if mdl is None:
            raise RuntimeError("SimscapeEngine: mdl missing")
        n_plnt = int(mdl.n)
        x_plnt = np.asarray(x_sys[:n_plnt], dtype=np.float64).reshape(n_plnt)
        xdot_plnt = np.asarray(xdot[:n_plnt], dtype=np.float64).reshape(n_plnt)
        u_arr = np.asarray(u_plnt, dtype=np.float64).reshape(-1)[: int(plant.nu)]
        n_ctrl = ctrl.conf.n
        if n_ctrl > 0:
            x_ctrl = np.asarray(x_sys[n_plnt : n_plnt + n_ctrl], dtype=np.float64).reshape(n_ctrl)
            xdot_ctrl = np.asarray(xdot[n_plnt : n_plnt + n_ctrl], dtype=np.float64).reshape(n_ctrl)
        else:
            x_ctrl = np.zeros(0, dtype=np.float64)
            xdot_ctrl = np.zeros(0, dtype=np.float64)
        y_plnt = self.plant.output_fcn(t, x_plnt)
        yhat_plnt = self.plant.meas_fcn(t, y_plnt)
        if y_plnt_meas is None:
            y_plnt_meas_arr = yhat_plnt
        else:
            y_plnt_meas_arr = np.asarray(y_plnt_meas, dtype=np.float64).reshape(-1)
        u_ctrl = u_arr
        uhat_ctrl = self.plant.actuate_fcn(t, u_ctrl)
        self.write_ss(
            i_step,
            t,
            x_plnt,
            xdot_plnt,
            u_arr,
            y_plnt,
            yhat_plnt,
            y_plnt_meas_arr,
            x_ctrl,
            xdot_ctrl,
            u_ctrl,
            uhat_ctrl,
            recorder,
        )
        mdl.record(
            i_step,
            t,
            x=x_plnt,
            xdot=xdot_plnt,
            u=u_arr,
            plnt_recdata=recorder.plnt,
        )

    def step(self, dt: np.float64) -> np.float64:
        if not self._prepared:
            if self._runopt is None:
                raise RuntimeError("SimscapeEngine.step requires prepare(runopt) first")
            self.prepare(self._runopt)
        dt_f = float(dt)
        if dt_f <= 0.0:
            raise ValueError(f"step(dt) requires dt > 0, got {dt_f}")
        h = self._sim_handle_name
        bd = self.bd_cl.name
        self.matlab.eval(
            f"if ~(exist('{h}', 'var') && isa({h}, 'simulink.Simulation'))\n"
            f"  {h} = simulation('{bd}');\n"
            f"  {h} = setModelParameter({h}, 'StopTime', '1e6');\n"
            f"  initialize({h});\n"
            f"end\n"
            f"t_now = {h}.Time;\n"
            f"if isempty(t_now), t_now = 0; end\n"
            f"step({h}, 'PauseTime', t_now + {dt_f});\n"
            f"ss_step_t = {h}.Time;"
        )
        t_new = np.float64(float(self.matlab.workspace["ss_step_t"]))
        return t_new

    def run(
        self,
        runopt: RunOpt,
        tag: str = "",
    ) -> RunRec:
        self.prepare(runopt)
        self.sim()
        result = self.fill_sensors(tag=tag)
        return result

    def sim(self) -> None:
        path = self.bd_cl.abs_model_path_str()
        self.matlab.eval(
            f"if ~bdIsLoaded('{self.bd_cl.name}')\n"
            f"  load_system('{path}');\n"
            f"end\n"
            f"simout = sim('{self.bd_cl.name}');\n"
            f"assignin('base', 'simout', simout);"
        )

    def fill_sensors(self, tag: str = "") -> RunRec:
        x_pair = timeseries_from_simout(self.matlab, "x_plnt")
        if x_pair is None:
            self.matlab.eval("ss_t = simout.tout(:);")
            times = np.asarray(self.matlab.workspace["ss_t"], dtype=np.float64).reshape(-1)
        else:
            times = x_pair[0]
        N = int(times.size)
        plant = self.plant
        ctrl = self.controller
        n_plnt = int(self.mdl.n)
        n_ctrl = ctrl.conf.n
        nu = max(int(plant.nu), 1)
        ny = max(int(plant.ny), 1)
        if x_pair is None:
            x = _sys_timeseries(self.matlab, "x_plnt", times, n_plnt)
        else:
            x = _data_to_rows(x_pair[0], x_pair[1], times, n_plnt, "x_plnt")
        xd = _sys_timeseries(self.matlab, "xdot_plnt", times, n_plnt)
        u = _sys_timeseries(self.matlab, "u_plnt", times, nu)
        uc = _sys_timeseries(self.matlab, "u_ctrl", times, nu)
        uhc = _sys_timeseries(self.matlab, "uhat_ctrl", times, nu)
        y = _sys_timeseries(self.matlab, "y_plnt", times, ny)
        yh = _sys_timeseries(self.matlab, "yhat_plnt", times, ny)
        ym = _sys_timeseries(self.matlab, "y_plnt_meas", times, ny)
        if n_ctrl > 0:
            xc = _sys_timeseries(self.matlab, "x_ctrl", times, n_ctrl)
            xdc = _sys_timeseries(self.matlab, "xdot_ctrl", times, n_ctrl)
        else:
            xc = np.zeros((N, 0), dtype=np.float64)
            xdc = np.zeros((N, 0), dtype=np.float64)
        recorder = self.create_runrec(N, tag=tag)
        self._assign_runrec_vectors(
            recorder=recorder,
            times=times,
            x_plnt=x[:, :n_plnt],
            xdot_plnt=xd[:, :n_plnt],
            u_plnt=u[:, :nu],
            y_plnt=y,
            yhat_plnt=yh,
            y_plnt_meas=ym,
            x_ctrl=xc[:, :n_ctrl] if n_ctrl > 0 else np.zeros((N, 0), dtype=np.float64),
            xdot_ctrl=xdc[:, :n_ctrl] if n_ctrl > 0 else np.zeros((N, 0), dtype=np.float64),
            u_ctrl=uc[:, :nu],
            uhat_ctrl=uhc[:, :nu],
        )
        fill_plant_sensors_from_simout(
            matlab=self.matlab,
            recorder=recorder,
            times=times,
            simout_var="simout",
        )
        from dynsysutils.physeng.simscape.record import (
            fill_mech_group_com_from_simscape_recdata,
            postprocess_spatial_contact_sensors,
        )

        postprocess_spatial_contact_sensors(self.mdl, recorder, self.matlab)
        fill_mech_group_com_from_simscape_recdata(self.mdl, recorder)
        from dynsysutils.physmdl.mechanical.utils.cmd import fill_runrec_joint_cmd

        fill_runrec_joint_cmd(self.plant.mdlbase, recorder)
        for i in range(N):
            ydict = self.plant.sys_output_dictdata(y[i, :])
            if len(ydict) > 0:
                recorder.record_by_dictdata("sys", ydict, i)
        self._fill_ctrl_desc(recorder)
        self.matlab.eval(
            "vars = who;\n"
            "for i = 1:numel(vars)\n"
            "  v = vars{i};\n"
            "  if startsWith(v, 'ssE_') || startsWith(v, 'ss_')\n"
            "    evalin('base', ['clear ' v]);\n"
            "  end\n"
            "end"
        )
        result = recorder
        self.recorder = result
        return result

    def _fill_ctrl_desc(self, recorder: RunRec) -> None:
        ctrl = self.controller
        if ctrl is None or not ctrl.conf.n_desc:
            return
        if "desc" not in recorder.ctrl:
            return
        if "y_plnt_meas" not in recorder.sys:
            return
        ctrl.reset()
        n = int(recorder.N)
        last: dict[str, np.ndarray | np.float64] = {}
        ts = ctrl.opt.ts_update
        t_last = None
        for i in range(n):
            t = np.float64(recorder.timespan[i])
            y = np.asarray(
                recorder.sys["y_plnt_meas"].get_sig("y_plnt_meas").data[i, :],
                dtype=np.float64,
            ).reshape(-1)
            step = t_last is None
            if t_last is not None and ts is not None:
                step = float(t - t_last) >= float(ts) - 1e-12
            elif t_last is not None and ts is None:
                step = True
            if step:
                _u, _xd, last = ctrl.calculate(t, y, t, ctrl.runtime.x_desc)
                t_last = t
            if len(last) > 0:
                recorder.record_by_dictdata("ctrl", last, i)

    def _assign_runrec_vectors(
        self,
        recorder: RunRec,
        times: np.ndarray,
        x_plnt: np.ndarray,
        xdot_plnt: np.ndarray,
        u_plnt: np.ndarray,
        y_plnt: np.ndarray,
        yhat_plnt: np.ndarray,
        y_plnt_meas: np.ndarray,
        x_ctrl: np.ndarray,
        xdot_ctrl: np.ndarray,
        u_ctrl: np.ndarray,
        uhat_ctrl: np.ndarray,
    ) -> None:
        t = np.asarray(times, dtype=np.float64).reshape(-1)
        recorder.timespan[:] = t
        _put_sys_vector(recorder, "x_plnt", x_plnt)
        _put_sys_vector(recorder, "xdot_plnt", xdot_plnt)
        _put_sys_vector(recorder, "u_plnt", u_plnt)
        _put_sys_vector(recorder, "y_plnt", y_plnt)
        _put_sys_vector(recorder, "yhat_plnt", yhat_plnt)
        _put_sys_vector(recorder, "y_plnt_meas", y_plnt_meas)
        _put_sys_vector(recorder, "x_ctrl", x_ctrl)
        _put_sys_vector(recorder, "xdot_ctrl", xdot_ctrl)
        _put_sys_vector(recorder, "u_ctrl", u_ctrl)
        _put_sys_vector(recorder, "uhat_ctrl", uhat_ctrl)

    def shutdown(self) -> None:
        h = self._sim_handle_name
        if not self.matlab.connected:
            return
        self.matlab.eval(
            f"if exist('{h}', 'var') && isa({h}, 'simulink.Simulation')\n"
            f"  try, stop({h}); catch, end\n"
            f"  clear {h};\n"
            f"end"
        )


@beartype
def _data_to_rows(
    t: np.ndarray,
    d: np.ndarray,
    t_grid: np.ndarray,
    n_col: int,
    name: str,
) -> np.ndarray:
    n_row = int(np.asarray(t_grid, dtype=np.float64).reshape(-1).size)
    if n_col <= 0:
        result = np.zeros((n_row, 0), dtype=np.float64)
        return result
    a = data_at_times(t, d, t_grid)
    if int(a.shape[1]) < int(n_col):
        raise RuntimeError(
            f"simscape timeseries {name!r} width {a.shape[1]} < {n_col}"
        )
    result = a[:, :n_col]
    return result


@beartype
def _sys_timeseries(
    matlab: MatlabEngine,
    name: str,
    t_grid: np.ndarray,
    n_col: int,
) -> np.ndarray:
    n_row = int(np.asarray(t_grid, dtype=np.float64).reshape(-1).size)
    pair = timeseries_from_simout(matlab, name)
    if pair is None:
        result = np.zeros((n_row, max(n_col, 0)), dtype=np.float64)
        return result
    result = _data_to_rows(pair[0], pair[1], t_grid, n_col, name)
    return result


@beartype
def _put_sys_vector(recorder: RunRec, name: str, values: np.ndarray) -> None:
    if name not in recorder.sys:
        return
    bus = recorder.sys[name]
    sig = bus.get_sig(name)
    data = sig.data
    if data is None:
        raise RuntimeError(f"sys signal {name!r} not allocated")
    arr = np.asarray(values, dtype=np.float64)
    n = int(np.prod(sig.shape))
    if n == 0:
        return
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    if arr.shape[1] < n:
        pad = np.zeros((arr.shape[0], n - arr.shape[1]), dtype=np.float64)
        arr = np.concatenate([arr, pad], axis=1)
    data[:, ...] = arr[:, :n].reshape((-1,) + tuple(sig.shape))
