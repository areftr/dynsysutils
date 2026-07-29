from collections.abc import Callable

import numpy as np
from scipy.integrate import solve_ivp

from dynsysutils.dynplnt.mathematical.math_dyn_plnt import DynFcnResult, MathDynPlnt
from dynsysutils.enums import PhysicalEngineStatus, PhysicalEngineType, TimeDomain
from dynsysutils.physeng.core import PhysicalEngine
from dynsysutils.simulator.simulator import SimulatorOpt
from dynsysutils.utils.subfields_repr import SubfieldsReprMixin


class OdeSolverOpt(SubfieldsReprMixin):
    method: str
    max_step: float | None
    rtol: float | None
    atol: float | None
    first_step: float | None

    def __init__(
        self,
        method: str = "RK45",
        max_step: float | None = None,
        rtol: float | None = None,
        atol: float | None = None,
        first_step: float | None = None,
    ) -> None:
        self.method = method
        self.max_step = max_step
        self.rtol = rtol
        self.atol = atol
        self.first_step = first_step


class OdeSolver:
    _n: int
    opt: OdeSolverOpt

    def __init__(self, n: int) -> None:
        self._n = int(n)
        self.opt = OdeSolverOpt()

    def integrate(
        self,
        rhs: Callable[[float, np.ndarray], np.ndarray],
        t_span: tuple[float, float],
        y0: np.ndarray,
        t_eval: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        t_span_run = (float(t_span[0]), float(t_span[1]))
        y0_run = list(np.asarray(y0, dtype=float).reshape(-1))
        t_eval_run = None if t_eval is None else list(np.asarray(t_eval, dtype=float).reshape(-1))
        odeopt = self.opt
        ivp_kwargs: dict[str, float | str] = {"method": str(odeopt.method)}
        if odeopt.max_step is not None:
            ivp_kwargs["max_step"] = float(odeopt.max_step)
        if odeopt.rtol is not None:
            ivp_kwargs["rtol"] = float(odeopt.rtol)
        if odeopt.atol is not None:
            ivp_kwargs["atol"] = float(odeopt.atol)
        if odeopt.first_step is not None:
            ivp_kwargs["first_step"] = float(odeopt.first_step)
        if t_eval_run is None:
            sol = solve_ivp(rhs, t_span_run, y0_run, **ivp_kwargs)
        else:
            sol = solve_ivp(rhs, t_span_run, y0_run, t_eval=t_eval_run, **ivp_kwargs)
        if not sol.success:
            raise RuntimeError(sol.message)
        timespan_rec = np.asarray(sol.t, dtype=float).reshape(-1)
        x_sys_rec = np.asarray(sol.y, dtype=float).T
        if t_eval_run is not None:
            t_eval_arr = np.asarray(t_eval_run, dtype=float).reshape(-1)
            if timespan_rec[0] < t_eval_arr[0]:
                timespan_rec = timespan_rec[1:]
                x_sys_rec = x_sys_rec[1:]
            if timespan_rec[-1] > t_eval_arr[-1]:
                timespan_rec = timespan_rec[:-1]
                x_sys_rec = x_sys_rec[:-1]
        x_sys = x_sys_rec[-1].copy()
        return timespan_rec, x_sys_rec, x_sys


class OdeEngine(PhysicalEngine):
    plnt: MathDynPlnt
    solver: OdeSolver
    opt: SimulatorOpt
    timespan_rec: np.ndarray | None
    timespan_trig: np.ndarray | None
    input_trig_mask: np.ndarray | None
    output_trig_mask: np.ndarray | None
    timespan_rec_seq_arr: list[np.ndarray] | None

    def __init__(
        self,
        plnt: MathDynPlnt,
        solver: OdeSolver,
        opt: SimulatorOpt | None = None,
    ) -> None:
        super().__init__(eng_type=PhysicalEngineType.Ode)
        self.plnt = plnt
        self.solver = solver
        if opt is None:
            opt = SimulatorOpt()
        self.opt = opt
        self.timespan_rec = None
        self.timespan_trig = None
        self.input_trig_mask = None
        self.output_trig_mask = None
        self.timespan_rec_seq_arr = None

    def reset(self, t0: float) -> None:
        self.plnt.reset(t0)
        self.status = PhysicalEngineStatus.Stopped

    def record(
        self,
        i_step: int,
        t: float,
        x_sys: np.ndarray,
        dyn_out: DynFcnResult,
    ) -> None:
        self.plnt.record(i_step, t, x_sys, dyn_out)

    def step(
        self,
        t_span: tuple[float, float],
        x_sys: np.ndarray,
        t_eval: np.ndarray | None,
        i_rec: int,
    ) -> tuple[np.ndarray, int]:
        plnt = self.plnt
        if t_eval is None or t_eval.size == 0:
            timespan_rec, x_sys_rec, x_sys = self.solver.integrate(
                plnt._rhs, t_span, x_sys,
            )
        else:
            timespan_rec, x_sys_rec, x_sys = self.solver.integrate(
                plnt._rhs, t_span, x_sys, t_eval=t_eval,
            )
            for j in range(x_sys_rec.shape[0]):
                t_rec = float(timespan_rec[j])
                dyn_out = plnt.dyn_fcn(t_rec, x_sys_rec[j])
                self.record(i_rec, t_rec, x_sys_rec[j], dyn_out)
                i_rec += 1
        plnt.runtime.x_sys = x_sys
        plnt.runtime.t = float(t_span[1])
        return x_sys, i_rec

    def _record_timespan(self, Tf: float, record_ts: float) -> np.ndarray:
        n = int(np.round(Tf / record_ts))
        timespan = np.arange(0, n + 1) * record_ts
        return timespan

    def _check_timedomain(self, opt: SimulatorOpt) -> None:
        spec = self.plnt.spec
        input_td = spec.plnt.input_timedomain
        output_td = spec.plnt.output_timedomain
        if input_td == TimeDomain.Continuous:
            opt.input_ts = None
        else:
            if opt.input_ts is None or opt.input_ts <= 0.0:
                opt.input_ts = 1e-2
                print(f"input_ts set to {opt.input_ts}")
        if output_td == TimeDomain.Continuous:
            opt.output_ts = None
        else:
            if opt.output_ts is None or opt.output_ts <= 0.0:
                opt.output_ts = 1e-2
                print(f"output_ts set to {opt.output_ts}")
        if opt.record_ts is None or opt.record_ts <= 0.0:
            opt.record_ts = 1e-2
            print(f"record_ts set to {opt.record_ts}")

    def prepare(self, opt: SimulatorOpt | None = None, timespan_rec: np.ndarray | None = None) -> None:
        if opt is None:
            opt = self.opt
        else:
            self.opt = opt
        self._check_timedomain(opt)
        plnt = self.plnt
        if plnt.controller is None:
            raise RuntimeError("plnt.controller must be set before OdeEngine.prepare")
        if plnt.initcond is None:
            raise RuntimeError("plnt.initcond must be set before OdeEngine.prepare")
        if plnt.controller.initcond is None:
            raise RuntimeError("plnt.controller.initcond must be set before OdeEngine.prepare")
        plnt.controller.initialize()
        Tf = opt.Tf
        tol = 1e-9
        t0 = opt.t0
        if timespan_rec is None:
            timespan_rec = self._record_timespan(Tf, opt.record_ts)
        N_rec = timespan_rec.size
        sysspec = plnt.spec
        if sysspec.plnt.input_timedomain == TimeDomain.Discrete:
            timespan_input = self._record_timespan(Tf, opt.input_ts)
        else:
            timespan_input = None
        if sysspec.plnt.output_timedomain == TimeDomain.Discrete:
            timespan_output = self._record_timespan(Tf, opt.output_ts)
        else:
            timespan_output = None
        self.timespan_rec = timespan_rec
        recorder = plnt.allocate_recorder(N_rec)
        recorder.timespan = timespan_rec
        recorder.N = N_rec
        self.recorder = recorder
        plnt.recorder = recorder
        if (
            sysspec.plnt.input_timedomain == TimeDomain.Discrete
            or sysspec.plnt.output_timedomain == TimeDomain.Discrete
        ):
            trig_parts: list[np.ndarray] = [np.array([t0, Tf])]
            if timespan_input is not None:
                trig_parts.append(timespan_input)
            if timespan_output is not None:
                trig_parts.append(timespan_output)
            t_trig_all = np.sort(np.concatenate(trig_parts))
            timespan_trig_list = [t_trig_all[0]]
            for ti in t_trig_all[1:]:
                if ti - timespan_trig_list[-1] > tol:
                    timespan_trig_list.append(ti)
            timespan_trig = np.asarray(timespan_trig_list)
            N_trig = timespan_trig.size
            input_trig_mask = np.zeros(N_trig, dtype=bool)
            output_trig_mask = np.zeros(N_trig, dtype=bool)
            for iStep in range(N_trig):
                t_i = timespan_trig[iStep]
                if timespan_input is not None:
                    input_trig_mask[iStep] = bool(
                        np.any(np.abs(timespan_input - t_i) <= tol)
                    )
                if timespan_output is not None:
                    output_trig_mask[iStep] = bool(
                        np.any(np.abs(timespan_output - t_i) <= tol)
                    )
            timespan_rec_seq_arr: list[np.ndarray] = []
            for iStep in range(N_trig - 1):
                t_a = timespan_trig[iStep]
                t_b = timespan_trig[iStep + 1]
                if iStep == 0:
                    pts = timespan_rec[
                        (timespan_rec >= t_a - tol) & (timespan_rec <= t_b + tol)
                    ]
                else:
                    pts = timespan_rec[
                        (timespan_rec > t_a + tol) & (timespan_rec <= t_b + tol)
                    ]
                timespan_rec_seq_arr.append(pts)
            self.timespan_trig = timespan_trig
            self.input_trig_mask = input_trig_mask
            self.output_trig_mask = output_trig_mask
            self.timespan_rec_seq_arr = timespan_rec_seq_arr
        else:
            self.timespan_trig = None
            self.input_trig_mask = None
            self.output_trig_mask = None
            self.timespan_rec_seq_arr = None
        self.reset(opt.t0)
        print("[OdeEngine] prepared")

    def run(self) -> None:
        opt = self.opt
        plnt = self.plnt
        timespan_rec = self.timespan_rec
        x_sys = plnt.runtime.x_sys
        self.status = PhysicalEngineStatus.Running
        if self.timespan_trig is not None:
            timespan_trig = self.timespan_trig
            i_rec = 0
            for i_trig in range(timespan_trig.size - 1):
                while self.status == PhysicalEngineStatus.Paused:
                    pass
                if self.status == PhysicalEngineStatus.Stopped:
                    break
                if self.output_trig_mask[i_trig] is True:
                    plnt.trig_plnt_output()
                if self.input_trig_mask[i_trig] is True:
                    plnt.trig_plnt_input()
                t_eval = self.timespan_rec_seq_arr[i_trig]
                t_a = timespan_trig[i_trig]
                t_b = timespan_trig[i_trig + 1]
                x_sys, i_rec = self.step(
                    t_span=(t_a, t_b),
                    x_sys=x_sys,
                    t_eval=t_eval,
                    i_rec=i_rec,
                )
        else:
            x_sys, _ = self.step(
                t_span=(timespan_rec[0], timespan_rec[-1]),
                x_sys=x_sys,
                t_eval=timespan_rec,
                i_rec=0,
            )
        plnt.controller.on_finished(self.recorder)
        self.status = PhysicalEngineStatus.Finished
        print("[OdeEngine] run finished")
