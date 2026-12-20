import numpy as np
from scipy.integrate import solve_ivp

from dynsysutils.controller.controller import Controller
from dynsysutils.datalib.runrec import RunRec
from dynsysutils.enums import TimeDomain
from dynsysutils.physeng.engopt import PhysEngOpt
from dynsysutils.physeng.physeng import PhysicalEngine
from dynsysutils.physeng.runtime import EngRunTime
from dynsysutils.physeng.runopt import RunOpt
from dynsysutils.plnt.plant import PhysicalPlant
from beartype import beartype


def _snap_times_to_grid(
    times: np.ndarray,
    grid: np.ndarray,
    tol: float,
) -> np.ndarray:
    """Snap sample instants onto the recording grid (avoids k*ts float drift)."""
    t = np.asarray(times, dtype=np.float64).reshape(-1)
    g = np.asarray(grid, dtype=np.float64).reshape(-1)
    if t.size == 0 or g.size == 0:
        return t
    out = np.empty_like(t)
    for i, ti in enumerate(t):
        j = int(np.argmin(np.abs(g - ti)))
        out[i] = g[j] if abs(float(g[j]) - float(ti)) <= tol else ti
    result = out
    return result


@beartype
class OdeEngine(PhysicalEngine):
    runtime: EngRunTime
    tspan_rec: np.ndarray | None
    t_trig_arr: np.ndarray | None
    input_trig_mask: np.ndarray | None
    output_trig_mask: np.ndarray | None
    ctrl_trig_mask: np.ndarray | None
    tspan_rec_bag: list[np.ndarray] | None
    isecstep_rec_bag: list[np.ndarray] | None

    def __init__(
        self,
        plant: PhysicalPlant,
        controller: Controller,
        opt: PhysEngOpt | None = None,
        name: str = "ode",
    ) -> None:
        super().__init__(
            plant=plant,
            controller=controller,
            opt=opt,
            name=name,
        )
        self.runtime = EngRunTime(controller.conf.iotimespec, controller.opt.td_update)
        self.tspan_rec = None
        self.t_trig_arr = None
        self.input_trig_mask = None
        self.output_trig_mask = None
        self.ctrl_trig_mask = None
        self.tspan_rec_bag = None
        self.isecstep_rec_bag = None

    def prepare(self, runopt: RunOpt) -> None:
        super().prepare(runopt)
        if self.mdl is not None:
            self.mdl.reset()
        self.controller.reset()
        self.runtime = EngRunTime(runopt.iotimespec, self.controller.opt.td_update)
        tspan_rec = runopt.iotimespec.tspan_rec
        if tspan_rec is not None and tspan_rec.size == 0:
            raise ValueError("tspan_rec is empty; must be populated before run")
        ts_rec_opt = runopt.iotimespec.ts_rec
        if tspan_rec is not None and ts_rec_opt is not None:
            print("Both tspan_rec and iotimespec.ts_rec were provided; provided ts_rec was used.")
            tspan_rec = None
        if tspan_rec is not None:
            self.tspan_rec = tspan_rec
        else:
            ts_rec = 0.01 if ts_rec_opt is None else float(ts_rec_opt)
            t0 = float(runopt.t0)
            tf = float(runopt.tf)
            n = int(np.round((tf - t0) / ts_rec)) + 1
            self.tspan_rec = np.linspace(t0, tf, n, dtype=np.float64)
        self.runrec = self.create_runrec(self.tspan_rec.size)
        self._build_trig_masks(self.tspan_rec)

    def record_step(
        self,
        i_step: int,
        t_run_rec: np.float64,
        x_plnt_rec: np.ndarray,
        xdot_plnt_rec: np.ndarray,
        u_plnt_rec: np.ndarray,
        u_ctrl_rec: np.ndarray,
        uhat_ctrl_rec: np.ndarray,
        y_plnt_rec: np.ndarray,
        yhat_plnt_rec: np.ndarray,
        y_plnt_meas_rec: np.ndarray,
        x_ctrl_rec: np.ndarray,
        xdot_ctrl_rec: np.ndarray,
        dictdata_ctrl_rec: dict[str, np.ndarray | np.float64],
    ) -> None:
        mdl = self.mdl
        runrec = self.runrec
        self.write_ss(
            i_step,
            t_run_rec,
            x_plnt_rec,
            xdot_plnt_rec,
            u_plnt_rec,
            y_plnt_rec,
            yhat_plnt_rec,
            y_plnt_meas_rec,
            x_ctrl_rec,
            xdot_ctrl_rec,
            u_ctrl_rec,
            uhat_ctrl_rec,
            runrec,
        )
        self.mdl.record(
            i_step,
            t_run_rec,
            x=x_plnt_rec,
            xdot=xdot_plnt_rec,
            u=u_plnt_rec,
            plnt_recdata=runrec.plnt,
        )
        runrec.record_by_dictdata("ctrl", dictdata_ctrl_rec, i_step)

    def _build_trig_masks(self, timespan_rec: np.ndarray) -> None:
        sch = self.controller.conf.iotimespec
        t0 = timespan_rec[0]
        Tf = timespan_rec[-1]
        tol = 1e-9
        timespan_input = None
        timespan_output = None
        timespan_ctrl = None
        if sch.td_actuation == TimeDomain.Discrete:
            n_in = int(np.floor(float(Tf - t0) / float(sch.ts_actuation) + 1e-12))
            timespan_input = t0 + np.arange(0, n_in + 1, dtype=np.float64) * float(sch.ts_actuation)
            timespan_input = _snap_times_to_grid(timespan_input, timespan_rec, tol)
            timespan_input = timespan_input[timespan_input <= float(Tf) + tol]
        if sch.td_meas == TimeDomain.Discrete:
            n_out = int(np.floor(float(Tf - t0) / float(sch.ts_meas) + 1e-12))
            timespan_output = t0 + np.arange(0, n_out + 1, dtype=np.float64) * float(sch.ts_meas)
            timespan_output = _snap_times_to_grid(timespan_output, timespan_rec, tol)
            timespan_output = timespan_output[timespan_output <= float(Tf) + tol]
        if self.controller.opt.td_update == TimeDomain.Discrete:
            ts_ctrl = self.controller.opt.ts_update
            if ts_ctrl is None:
                ts_ctrl = np.float64(0.01)
            n_ctrl_trig = int(np.floor(float(Tf - t0) / float(ts_ctrl) + 1e-12))
            timespan_ctrl = t0 + np.arange(0, n_ctrl_trig + 1, dtype=np.float64) * float(ts_ctrl)
            timespan_ctrl = _snap_times_to_grid(timespan_ctrl, timespan_rec, tol)
            timespan_ctrl = timespan_ctrl[timespan_ctrl <= float(Tf) + tol]
        trig_parts: list[np.ndarray] = [np.array([float(t0), float(Tf)])]
        if timespan_input is not None:
            trig_parts.append(timespan_input)
        if timespan_output is not None:
            trig_parts.append(timespan_output)
        if timespan_ctrl is not None:
            trig_parts.append(timespan_ctrl)
        t_trig_all = np.sort(np.concatenate(trig_parts))
        tspan_trig_list = [t_trig_all[0]]
        for ti in t_trig_all[1:]:
            if ti - tspan_trig_list[-1] > tol:
                tspan_trig_list.append(ti)
        t_trig_arr = np.asarray(tspan_trig_list)
        N_trig = t_trig_arr.size
        input_trig_mask = np.zeros(N_trig, dtype=bool)
        output_trig_mask = np.zeros(N_trig, dtype=bool)
        ctrl_trig_mask = np.zeros(N_trig, dtype=bool)
        for i_step in range(N_trig):
            t_i = t_trig_arr[i_step]
            if timespan_input is not None:
                input_trig_mask[i_step] = bool(np.any(np.abs(timespan_input - t_i) <= tol))
            if timespan_output is not None:
                output_trig_mask[i_step] = bool(np.any(np.abs(timespan_output - t_i) <= tol))
            if timespan_ctrl is not None:
                ctrl_trig_mask[i_step] = bool(np.any(np.abs(timespan_ctrl - t_i) <= tol))
        tspan_rec_bag: list[np.ndarray] = []
        isecstep_rec_bag: list[np.ndarray] = []
        for i_step in range(N_trig - 1):
            t_a = t_trig_arr[i_step]
            t_b = t_trig_arr[i_step + 1]
            pts = timespan_rec[(timespan_rec >= t_a - tol) & (timespan_rec <= t_b + tol)]
            if pts.size == 0 or abs(float(pts[-1]) - float(t_b)) > tol:
                tspan_sec = np.concatenate(
                    [pts, np.asarray([float(t_b)], dtype=np.float64)]
                )
            else:
                tspan_sec = pts
            # Last entry is always t_b (ode end / shared endpoint); record the rest here.
            isecstep_sec = np.arange(tspan_sec.size - 1, dtype=np.int64)
            tspan_rec_bag.append(tspan_sec)
            isecstep_rec_bag.append(isecstep_sec)
        self.t_trig_arr = t_trig_arr
        self.input_trig_mask = input_trig_mask
        self.output_trig_mask = output_trig_mask
        self.ctrl_trig_mask = ctrl_trig_mask
        self.tspan_rec_bag = tspan_rec_bag
        self.isecstep_rec_bag = isecstep_rec_bag

    def ode_step(
        self,
        t_span: tuple[np.float64, np.float64],
        rhs,
        x0: np.ndarray,
        t_eval: np.ndarray | None,
    ) -> tuple[np.ndarray, np.ndarray]:
        solveropt = self.opt.solver
        method = solveropt.method
        if method == "ode45":
            method = "RK45"
        sol_kwargs: dict[str, str | float] = {
            "method": method,
            "rtol": float(solveropt.rtol),
            "atol": float(solveropt.atol),
        }
        if solveropt.ts_max is not None:
            sol_kwargs["max_step"] = float(solveropt.ts_max)

        def rhs_ode(t: float, x: list[float]) -> list[float]:
            xdot_plnt, _u_plnt, _u_ctrl, _uhat_ctrl, _y_plnt, _yhat_plnt, _y_plnt_meas, _dictdata_ctrl = rhs(
                np.float64(t), np.asarray(x, dtype=np.float64)
            )
            return list(xdot_plnt)

        if t_eval is None or t_eval.size == 0:
            sol = solve_ivp(
                rhs_ode,
                (float(t_span[0]), float(t_span[1])),
                list(x0),
                **sol_kwargs,
            )
        else:
            t0s = float(t_span[0])
            t1s = float(t_span[1])
            te = np.asarray(t_eval, dtype=np.float64).reshape(-1)
            te = te[(te >= t0s - 1e-12) & (te <= t1s + 1e-12)]
            if te.size == 0:
                sol = solve_ivp(
                    rhs_ode,
                    (t0s, t1s),
                    list(x0),
                    **sol_kwargs,
                )
            else:
                te = np.clip(te, t0s, t1s)
                sol = solve_ivp(
                    rhs_ode,
                    (t0s, t1s),
                    list(x0),
                    t_eval=list(te),
                    **sol_kwargs,
                )
        if not sol.success:
            raise RuntimeError(sol.message)
        t_sol = np.asarray(sol.t, dtype=np.float64)
        x_sol = np.asarray(sol.y, dtype=np.float64).T
        return t_sol, x_sol

    def run(
        self,
        runopt: RunOpt,
        tag: str = "",
    ) -> RunRec:
        self.prepare(runopt)
        if self.runrec is not None and tag != "":
            self.runrec.tag = tag

        td_input = self.controller.conf.iotimespec.td_actuation
        td_output = self.controller.conf.iotimespec.td_meas
        td_ctrl = self.controller.opt.td_update
        ctrl = self.controller
        n_plnt = self.plant.n
        n_ctrl = ctrl.conf.n

        iStep_rec = 0
        t_trig_arr = self.t_trig_arr

        t_run = runopt.t0
        x_plnt = self.plant.get_x0().copy()
        x_ctrl = ctrl.internal.initcond.copy()

        y_plnt = self.plant.output_fcn(t_run, x_plnt)
        yhat_plnt = self.plant.meas_fcn(t_run, y_plnt)
        y_plnt_meas = yhat_plnt
        t_meas = t_run
        u_ctrl, _, dictdata_ctrl0 = ctrl.calculate(t_run, y_plnt_meas, t_meas, x_ctrl)
        uhat_ctrl = self.plant.actuate_fcn(t_run, u_ctrl)

        self.runtime.yhat_plnt = yhat_plnt
        self.runtime.y_plnt_meas = y_plnt_meas
        self.runtime.t_meas = t_run
        self.runtime.u_ctrl = u_ctrl
        self.runtime.uhat_ctrl = uhat_ctrl
        self.runtime.t_ctrl = t_run
        self.runtime.u_plnt = uhat_ctrl
        self.runtime.dictdata_ctrl = dictdata_ctrl0

        x_sys = np.concatenate([x_plnt, x_ctrl[:n_ctrl]])

        def rhs_internals(t_run: np.float64, x_state: np.ndarray):
            x_plnt = x_state[:n_plnt]
            x_ctrl = x_state[n_plnt:]

            y_plnt = self.plant.output_fcn(t_run, x_plnt)
            yhat_plnt = self.plant.meas_fcn(t_run, y_plnt)
            if td_output == TimeDomain.Continuous:
                y_plnt_meas = yhat_plnt
                t_meas = t_run
            else:
                y_plnt_meas = self.runtime.y_plnt_meas
                t_meas = self.runtime.t_meas

            if td_ctrl == TimeDomain.Continuous:
                u_ctrl, xdot_ctrl, dictdata_ctrl = ctrl.calculate(
                    t_run, y_plnt_meas, t_meas, x_ctrl
                )
            else:
                u_ctrl = self.runtime.u_ctrl
                xdot_ctrl = np.zeros(0, dtype=np.float64)
                held = self.runtime.dictdata_ctrl
                dictdata_ctrl = {} if held is None else held

            uhat_ctrl = self.plant.actuate_fcn(t_run, u_ctrl)
            if td_input == TimeDomain.Continuous:
                u_plnt = uhat_ctrl
            else:
                u_plnt = self.runtime.u_plnt
            return u_plnt, u_ctrl, uhat_ctrl, y_plnt, yhat_plnt, y_plnt_meas, dictdata_ctrl, xdot_ctrl

        def rhs(t_run: np.float64, x_state: np.ndarray):
            u_plnt, u_ctrl, uhat_ctrl, y_plnt, yhat_plnt, y_plnt_meas, dictdata_ctrl, xdot_ctrl = rhs_internals(
                t_run, x_state
            )
            xdot_plnt = self.mdl.xdot_fcn(t_run, x_state[:n_plnt], u_plnt)
            xdot_state = np.concatenate([xdot_plnt, xdot_ctrl[:n_ctrl]])
            return (
                xdot_state,
                u_plnt,
                u_ctrl,
                uhat_ctrl,
                y_plnt,
                yhat_plnt,
                y_plnt_meas,
                dictdata_ctrl,
            )
        tspan_run_sec = np.zeros(0, dtype=np.float64)
        for i_trig in range(t_trig_arr.size - 1):

            if self.output_trig_mask[i_trig] or td_output == TimeDomain.Continuous:
                y_plnt = self.plant.output_fcn(t_run, x_plnt)
                yhat_plnt = self.plant.meas_fcn(t_run, y_plnt)
                self.runtime.yhat_plnt = yhat_plnt
                self.runtime.y_plnt_meas = yhat_plnt
                self.runtime.t_meas = t_run

            if self.ctrl_trig_mask[i_trig] or td_ctrl == TimeDomain.Continuous:
                y_plnt_meas = self.runtime.y_plnt_meas
                t_meas = self.runtime.t_meas

                u_ctrl, _, dictdata_ctrl = ctrl.calculate(t_run, y_plnt_meas, t_meas, x_ctrl)

                self.runtime.u_ctrl = u_ctrl
                self.runtime.uhat_ctrl = self.plant.actuate_fcn(t_run, u_ctrl)
                self.runtime.t_ctrl = t_run
                self.runtime.dictdata_ctrl = dictdata_ctrl

            if self.input_trig_mask[i_trig] or td_input == TimeDomain.Continuous:
                self.runtime.uhat_ctrl = self.plant.actuate_fcn(t_run, self.runtime.u_ctrl)
                self.runtime.u_plnt = self.runtime.uhat_ctrl

            tspan_rec_sec = self.tspan_rec_bag[i_trig]
            isecstep_rec_sec = self.isecstep_rec_bag[i_trig]
            t_a = t_trig_arr[i_trig]
            t_b = t_trig_arr[i_trig + 1]
            tspan_run_sec, xspan_sys_sec = self.ode_step(
                (t_a, t_b), rhs, x_sys, tspan_rec_sec
            )

            t_run = tspan_run_sec[-1]
            x_sys = xspan_sys_sec[-1]

            x_plnt = x_sys[:n_plnt]
            x_ctrl = x_sys[n_plnt:]

            self.mdl.set_time(t_run)
            self.mdl._update_primitive(x_plnt, self.runtime.u_plnt)
            self.mdl._update_external()
            self.mdl._create_equations()

            for j in isecstep_rec_sec:
                t_run_rec = tspan_run_sec[j]
                x_sys_rec = xspan_sys_sec[j]

                x_plnt_rec = x_sys_rec[:n_plnt]
                if n_ctrl > 0:
                    x_ctrl_rec = x_sys_rec[n_plnt:]
                elif ctrl.runtime.x_desc is not None:
                    x_ctrl_rec = ctrl.runtime.x_desc
                else:
                    x_ctrl_rec = np.zeros(0, dtype=np.float64)
                if self.mdl.conf.sense_deriv_dependent:
                    (
                        xdot_sys_rec,
                        u_plnt_rec,
                        u_ctrl_rec,
                        uhat_ctrl_rec,
                        y_plnt_rec,
                        yhat_plnt_rec,
                        y_plnt_meas_rec,
                        dictdata_ctrl_rec,
                    ) = rhs(t_run_rec, x_sys_rec)
                    xdot_plnt_rec = xdot_sys_rec[:n_plnt]
                    xdot_ctrl_rec = xdot_sys_rec[n_plnt:]
                    self.mdl._sense_deriv(u_plnt_rec, xdot_plnt_rec)
                else:
                    (
                        u_plnt_rec,
                        u_ctrl_rec,
                        uhat_ctrl_rec,
                        y_plnt_rec,
                        yhat_plnt_rec,
                        y_plnt_meas_rec,
                        dictdata_ctrl_rec,
                        xdot_ctrl,
                    ) = rhs_internals(t_run_rec, x_sys_rec)
                    xdot_plnt_rec = np.full(n_plnt, np.nan, dtype=np.float64)
                    xdot_ctrl_rec = xdot_ctrl[:n_ctrl]

                self.record_step(
                    iStep_rec,
                    t_run_rec,
                    x_plnt_rec,
                    xdot_plnt_rec,
                    u_plnt_rec,
                    u_ctrl_rec,
                    uhat_ctrl_rec,
                    y_plnt_rec,
                    yhat_plnt_rec,
                    y_plnt_meas_rec,
                    x_ctrl_rec,
                    xdot_ctrl_rec,
                    dictdata_ctrl_rec,
                )
                iStep_rec += 1



        if tspan_run_sec.size > 0:
            i_end = i_trig + 1
            if self.output_trig_mask[i_end] or td_output == TimeDomain.Continuous:
                y_plnt = self.plant.output_fcn(t_run, x_plnt)
                yhat_plnt = self.plant.meas_fcn(t_run, y_plnt)
                self.runtime.yhat_plnt = yhat_plnt
                self.runtime.y_plnt_meas = yhat_plnt
                self.runtime.t_meas = t_run

            if self.ctrl_trig_mask[i_end] or td_ctrl == TimeDomain.Continuous:
                y_plnt_meas = self.runtime.y_plnt_meas
                t_meas = self.runtime.t_meas

                u_ctrl, _, dictdata_ctrl = ctrl.calculate(t_run, y_plnt_meas, t_meas, x_ctrl)

                self.runtime.u_ctrl = u_ctrl
                self.runtime.uhat_ctrl = self.plant.actuate_fcn(t_run, u_ctrl)
                self.runtime.t_ctrl = t_run
                self.runtime.dictdata_ctrl = dictdata_ctrl

            if self.input_trig_mask[i_end] or td_input == TimeDomain.Continuous:
                self.runtime.uhat_ctrl = self.plant.actuate_fcn(t_run, self.runtime.u_ctrl)
                self.runtime.u_plnt = self.runtime.uhat_ctrl

            tspan_run_sec = self.tspan_rec_bag[i_trig]            
            t_run_rec = tspan_run_sec[-1]
            x_sys_rec = xspan_sys_sec[-1]
            x_plnt_rec = x_sys_rec[:n_plnt]
            if n_ctrl > 0:
                x_ctrl_rec = x_sys_rec[n_plnt:]
            elif ctrl.runtime.x_desc is not None:
                x_ctrl_rec = ctrl.runtime.x_desc
            else:
                x_ctrl_rec = np.zeros(0, dtype=np.float64)
            if self.mdl.conf.sense_deriv_dependent:
                (
                    xdot_sys_rec,
                    u_plnt_rec,
                    u_ctrl_rec,
                    uhat_ctrl_rec,
                    y_plnt_rec,
                    yhat_plnt_rec,
                    y_plnt_meas_rec,
                    dictdata_ctrl_rec,
                ) = rhs(t_run_rec, x_sys_rec)
                xdot_plnt_rec = xdot_sys_rec[:n_plnt]
                xdot_ctrl_rec = xdot_sys_rec[n_plnt:]
                self.mdl._sense_deriv(u_plnt_rec, xdot_plnt_rec)
            else:
                (
                    u_plnt_rec,
                    u_ctrl_rec,
                    uhat_ctrl_rec,
                    y_plnt_rec,
                    yhat_plnt_rec,
                    y_plnt_meas_rec,
                    dictdata_ctrl_rec,
                    xdot_ctrl,
                ) = rhs_internals(t_run_rec, x_sys_rec)
                xdot_plnt_rec = np.full(n_plnt, np.nan, dtype=np.float64)
                xdot_ctrl_rec = xdot_ctrl[:n_ctrl]
            self.record_step(
                iStep_rec,
                t_run_rec,
                x_plnt_rec,
                xdot_plnt_rec,
                u_plnt_rec,
                u_ctrl_rec,
                uhat_ctrl_rec,
                y_plnt_rec,
                yhat_plnt_rec,
                y_plnt_meas_rec,
                x_ctrl_rec,
                xdot_ctrl_rec,
                dictdata_ctrl_rec,
            )

        return self.runrec
