import copy

from beartype import beartype
import numpy as np

from dynsysutils.controller.controller import Controller
from dynsysutils.controller.iotimespec import IoTimeSpec
from dynsysutils.datalib.comp import CompStepRes, status_cell
from dynsysutils.datalib.runrec import RunRec
from dynsysutils.datalib.utils.runrec_utils import format_ascii_table
from dynsysutils.enums import PrintMode, ResultStatus
from dynsysutils.physeng.engopt import PhysEngOpt
from dynsysutils.physeng.physeng import PhysicalEngine
from dynsysutils.physeng.runopt import RunOpt
from dynsysutils.physmdl.mechanical.mechanism.utility.spatialcontact.spatialcontact import (
    SpatialContact,
)
from dynsysutils.physmdl.mechanical.utils.evaluate import (
    MdlEvlEqSingleStepRes,
    MdlEvlRes,
    MdlEvlSingleStepRes,
)
from dynsysutils.physmdl.utils.opt.evlopt import EvlOpt
from dynsysutils.plnt.opt import PlantOpt
from dynsysutils.plnt.plant import Plant
from dynsysutils.scenario.core import ScenarioCases
from dynsysutils.scenario.predefined.timeanalysis.timeanalysis import (
    TimeAnalysisCase,
    TimeAnalysisScenario,
)


@beartype
class OdeEvlScenario(TimeAnalysisScenario):
    case_ode: ScenarioCases | None
    case_ref: ScenarioCases | None
    res_evlmdl: MdlEvlRes | None
    res_evlmdl_singlestep: MdlEvlSingleStepRes | None
    res_evlmdleq_singlestep: MdlEvlEqSingleStepRes | None
    status: ResultStatus
    status_items: dict[str, ResultStatus]
    eval_timewindow_raw: float | None
    eval_timewindow: float | None
    eval_tf: float | None
    eval_stepwindow_raw: int | None
    eval_stepwindow: int | None
    eval_nstep: int | None
    eval_window_formula: str
    TIMEWINDOW_TS_MULT: float = 2.0

    def __init__(
        self,
        *,
        name: str | None = None,
        tag: str | None = None,
        plant: Plant | None = None,
        plant_opt: PlantOpt | None = None,
        iotimespec: IoTimeSpec | None = None,
        controller: Controller | None = None,
        engine_cls: type[PhysicalEngine] | None = None,
        engine_opt: PhysEngOpt | None = None,
        runopt: RunOpt | None = None,
    ) -> None:
        super().__init__(
            name=name,
            tag=tag,
            plant=plant,
            plant_opt=plant_opt,
            iotimespec=iotimespec,
            controller=controller,
            engine_cls=engine_cls,
            engine_opt=engine_opt,
            runopt=runopt,
        )
        self.case_ode = None
        self.case_ref = None
        self.res_evlmdl = None
        self.res_evlmdl_singlestep = None
        self.res_evlmdleq_singlestep = None
        self.status = ResultStatus.Unknown
        self.status_items = dict[str, ResultStatus]()
        self.eval_timewindow_raw = None
        self.eval_timewindow = None
        self.eval_tf = None
        self.eval_stepwindow_raw = None
        self.eval_stepwindow = None
        self.eval_nstep = None
        self.eval_window_formula = ""

    @property
    def cases(self) -> dict[str, ScenarioCases]:
        result = dict[str, ScenarioCases]()
        if self.case_ode is not None:
            result["ode"] = self.case_ode
        if self.case_ref is not None:
            result["ref"] = self.case_ref
        return result

    def add_ode_case(
        self,
        *,
        plant: Plant | None = None,
        plant_opt: PlantOpt | None = None,
        iotimespec: IoTimeSpec | None = None,
        controller: Controller | None = None,
        engine_cls: type[PhysicalEngine] | None = None,
        engine_opt: PhysEngOpt | None = None,
        driver: PhysicalEngine | None = None,
        runopt: RunOpt | None = None,
        runrec: RunRec | None = None,
        tag: str | None = None,
    ) -> TimeAnalysisCase:
        case_ode = TimeAnalysisCase(
            name="ode",
            tag=tag,
            plant=plant,
            plant_opt=plant_opt,
            iotimespec=iotimespec,
            controller=controller,
            engine_cls=engine_cls,
            engine_opt=engine_opt,
            driver=driver,
            runopt=runopt,
            runrec=runrec,
        )
        case_ode._apply_parent_shared(self._get_shared_values())
        self.case_ode = case_ode
        return case_ode

    def add_ref_case(
        self,
        *,
        plant: Plant | None = None,
        plant_opt: PlantOpt | None = None,
        iotimespec: IoTimeSpec | None = None,
        controller: Controller | None = None,
        engine_cls: type[PhysicalEngine] | None = None,
        engine_opt: PhysEngOpt | None = None,
        driver: PhysicalEngine | None = None,
        runopt: RunOpt | None = None,
        runrec: RunRec | None = None,
        tag: str | None = None,
    ) -> TimeAnalysisCase:
        case_ref = TimeAnalysisCase(
            name="ref",
            tag=tag,
            plant=plant,
            plant_opt=plant_opt,
            iotimespec=iotimespec,
            controller=controller,
            engine_cls=engine_cls,
            engine_opt=engine_opt,
            driver=driver,
            runopt=runopt,
            runrec=runrec,
        )
        case_ref._apply_parent_shared(self._get_shared_values())
        self.case_ref = case_ref
        return case_ref

    def _propagate_to_children(self, values: dict) -> None:
        super()._propagate_to_children(values)
        if self.case_ode is not None:
            self.case_ode._apply_parent_shared(values)
        if self.case_ref is not None:
            self.case_ref._apply_parent_shared(values)

    def run(self) -> None:
        self.start_time_analysis()
        try:
            if self.case_ref is not None and self.case_ode is not None:
                runrec_ref = self.case_ref.run()
                opt_ode = (
                    RunOpt()
                    if self.case_ode.runopt is None
                    else copy.copy(self.case_ode.runopt)
                )
                io_source = (
                    self.case_ode.iotimespec
                    if self.case_ode.iotimespec is not None
                    else opt_ode.iotimespec
                )
                io_ode = copy.copy(io_source)
                io_ode.tspan_rec = runrec_ref.timespan.copy()
                io_ode.ts_rec = None
                opt_ode.iotimespec = io_ode
                self.case_ode._runopt = opt_ode
                self.case_ode._iotimespec = io_ode
                self.case_ode.run()
            elif self.case_ref is not None:
                self.case_ref.run()
            elif self.case_ode is not None:
                self.case_ode.run()
        finally:
            self.stop_time_analysis()

    def _active_case(self) -> ScenarioCases:
        if self.case_ode is not None:
            return self.case_ode
        if self.case_ref is not None:
            return self.case_ref
        raise ValueError("OdeEvlScenario: neither case_ode nor case_ref is set")

    def evaluate_mdl(
        self,
        *,
        evlopt: EvlOpt | None = None,
        print_mode: PrintMode | None = None,
        i_last: int | None = None,
    ) -> MdlEvlRes:
        if evlopt is None:
            evlopt = EvlOpt()
        if print_mode is None:
            print_mode = PrintMode.Basic
        mdl = self._active_case().plant.mdlbase
        recdata_ref = (self.case_ref if self.case_ref is not None else self.case_ode).runrec
        self.res_evlmdl = mdl.evaluate(
            runrec_ref=recdata_ref,
            tag=recdata_ref.tag,
            evlopt=evlopt,
            print_mode=print_mode,
            i_last=i_last,
        )
        return self.res_evlmdl

    def evaluate_mdl_singlestep(
        self,
        *,
        i_step: int,
        evlopt: EvlOpt | None = None,
        print_mode: PrintMode | None = None,
    ) -> MdlEvlSingleStepRes:
        if evlopt is None:
            evlopt = EvlOpt()
        if print_mode is None:
            print_mode = PrintMode.Basic
        mdl = self._active_case().plant.mdlbase
        recdata_ref = (self.case_ref if self.case_ref is not None else self.case_ode).runrec
        self.res_evlmdl_singlestep = mdl.evaluate_singlestep(
            recdata=recdata_ref,
            tag=recdata_ref.tag,
            evlopt=evlopt,
            i_step=i_step,
            print_mode=print_mode,
        )
        return self.res_evlmdl_singlestep

    def evaluate_equation(
        self,
        *,
        i_step: int = 0,
        print_mode: PrintMode | None = None,
        invalid_only: bool = False,
    ) -> MdlEvlEqSingleStepRes:
        if print_mode is None:
            print_mode = PrintMode.Basic
        mdl = self._active_case().plant.mdlbase
        recdata_ref = (self.case_ref if self.case_ref is not None else self.case_ode).runrec
        recdata_ode = (self.case_ode if self.case_ode is not None else self.case_ref).runrec
        self.res_evlmdleq_singlestep = mdl.evaluate_eq_singlestep(
            recdata_ref,
            recdata_ode,
            i_step,
            print_mode=print_mode,
            invalid_only=invalid_only,
        )
        return self.res_evlmdleq_singlestep

    def print_analysis(self, print_mode: PrintMode | None = None) -> None:
        mode = PrintMode.Basic if print_mode is None else print_mode
        if self.case_ref is not None and self.case_ode is not None:
            super().print_analysis(print_mode=mode)
        else:
            self.print_scenario_header()
        if self.res_evlmdl is not None:
            self.res_evlmdl.print(print_mode=mode)
        if self.res_evlmdl_singlestep is not None:
            self.res_evlmdl_singlestep.print(print_mode=mode)
        if self.res_evlmdleq_singlestep is not None:
            self.res_evlmdleq_singlestep.print(print_mode=mode)

    def print_invalids(self, print_mode: PrintMode | None = None) -> None:
        import contextlib
        import io

        mode = PrintMode.Basic if print_mode is None else print_mode
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            if self.case_ref is not None and self.case_ode is not None:
                for case in self.test_cases:
                    if case.name in self.res_comp_dict:
                        self.res_comp_dict[case.name].print(
                            print_mode=mode, invalid_only=True
                        )
                    if case.name in self.res_comp_singlestep_dict:
                        self.res_comp_singlestep_dict[case.name].print(
                            print_mode=mode, invalid_only=True
                        )
            if self.res_evlmdl is not None:
                self.res_evlmdl.print(print_mode=mode, invalid_only=True)
            if self.res_evlmdl_singlestep is not None:
                self.res_evlmdl_singlestep.print(print_mode=mode, invalid_only=True)
            if self.res_evlmdleq_singlestep is not None:
                self.res_evlmdleq_singlestep.print(print_mode=mode, invalid_only=True)
        out = buf.getvalue()
        if out.strip() == "":
            return
        self.print_scenario_header()
        print(out, end="")

    def _compare_first_step(self) -> CompStepRes:
        existing = self.res_comp_singlestep_dict.get("ode")
        if existing is not None and existing.i_step == 0:
            result = existing
            return result
        rec_ref = self.case_ref.runrec
        rec_ode = self.case_ode.runrec
        result = rec_ref.compare_step(
            other=rec_ode,
            i_step=0,
            print_mode=PrintMode.none,
        )
        return result

    def _eval_sections_status(self) -> ResultStatus:
        evl = self.res_evlmdl
        n_fail = 0
        n_unknown = 0
        n_ok = 0
        if evl is not None:
            for tbl in evl.data.tables:
                title = str(tbl["title"])
                low = title.lower()
                if "kinematic" in low or "contact" in low:
                    continue
                if ": Failed" in title:
                    n_fail = n_fail + 1
                elif ": Unknown" in title:
                    n_unknown = n_unknown + 1
                else:
                    n_ok = n_ok + 1
        if n_fail > 0:
            result = ResultStatus.Failed
            return result
        if n_ok == 0:
            result = ResultStatus.Unknown
            return result
        result = ResultStatus.Passed
        return result

    def _spatial_contact_switch_times(
        self,
        rec: RunRec,
    ) -> tuple[float | None, float | None]:
        mdl = self._active_case().plant.mdlbase
        t = np.asarray(rec.timespan, dtype=np.float64).reshape(-1)
        f2t_times: list[float] = []
        t2f_times: list[float] = []
        n_spatial = 0
        mdl_bag = rec.bag_dict["mdl"]
        for cntc in mdl.mechanism.cntc_list:
            if not isinstance(cntc, SpatialContact):
                continue
            n_spatial = n_spatial + 1
            sen_list = cntc.gen_recdata_list()
            if len(sen_list) == 0:
                continue
            sen = sen_list[0]
            if sen.name not in mdl_bag:
                continue
            bus = mdl_bag[sen.name]
            if not bus.has_sig("cntc_sig"):
                continue
            sig = np.asarray(bus.get_sig("cntc_sig").data, dtype=np.float64).reshape(-1)
            n = min(int(sig.size), int(t.size))
            t_f2t_i: float | None = None
            t_t2f_i: float | None = None
            for i in range(1, n):
                a = float(sig[i - 1])
                b = float(sig[i])
                if t_f2t_i is None and a < 0.5 and b >= 0.5:
                    t_f2t_i = float(t[i])
                if t_t2f_i is None and a >= 0.5 and b < 0.5:
                    t_t2f_i = float(t[i])
            if t_f2t_i is not None:
                f2t_times.append(t_f2t_i)
            if t_t2f_i is not None:
                t2f_times.append(t_t2f_i)
        t_f2t: float | None = None
        t_t2f: float | None = None
        if n_spatial > 0 and len(f2t_times) > 0:
            t_f2t = max(f2t_times)
        if n_spatial > 0 and len(t2f_times) > 0:
            t_t2f = max(t2f_times)
        result = (t_f2t, t_t2f)
        return result

    def _compute_eval_window(self) -> int:
        rec = self._active_case().runrec
        t = np.asarray(rec.timespan, dtype=np.float64).reshape(-1)
        n = int(t.size)
        n_step = n - 1 if n > 0 else 0
        if n == 0:
            self.eval_timewindow_raw = None
            self.eval_timewindow = None
            self.eval_tf = None
            self.eval_stepwindow_raw = None
            self.eval_stepwindow = None
            self.eval_nstep = 0
            self.eval_window_formula = "timewindow_raw = (empty timespan)"
            result = 0
            return result
        tf = float(t[-1])
        ctrl = self._active_case().controller
        io = ctrl.conf.iotimespec
        named: list[tuple[str, float]] = []
        if io.ts_actuation is not None:
            named.append(("ts_actuation", float(io.ts_actuation)))
        if io.ts_meas is not None:
            named.append(("ts_meas", float(io.ts_meas)))
        if n >= 2:
            named.append(("ts_rec", float(t[1] - t[0])))
        if ctrl.opt.ts_update is not None:
            named.append(("ts_update", float(ctrl.opt.ts_update)))
        t_f2t, t_t2f = self._spatial_contact_switch_times(rec)
        if t_f2t is not None:
            named.append(("tw_cntc_f2t", t_f2t))
        if t_t2f is not None:
            named.append(("tw_cntc_t2f", t_t2f))
        mult = float(self.TIMEWINDOW_TS_MULT)
        if len(named) == 0:
            raw = 0.0
            formula = f"timewindow_raw = {raw:g}"
        else:
            vmax = max(v for _k, v in named)
            raw = mult * vmax
            inner = ", ".join(f"{k}={v:g}" for k, v in named)
            formula = f"timewindow_raw = {raw:g} = {mult:g}*max({inner})"
        i_after = n_step
        for i in range(n):
            if float(t[i]) > raw:
                i_after = i
                break
        i_win = i_after + 5
        if i_win > n_step:
            i_win = n_step
        self.eval_timewindow_raw = raw
        self.eval_timewindow = float(t[i_win])
        self.eval_tf = tf
        self.eval_stepwindow_raw = i_after
        self.eval_stepwindow = i_win
        self.eval_nstep = n_step
        self.eval_window_formula = formula
        result = i_win
        return result

    def _states_rms_status(self, i_last: int | None = None) -> ResultStatus:
        rec_ref = self.case_ref.runrec
        rec_ode = self.case_ode.runrec
        if "x_plnt" not in rec_ref.sys or "x_plnt" not in rec_ode.sys:
            result = ResultStatus.Unknown
            return result
        a = np.asarray(rec_ref.sys["x_plnt"].get_sig("x_plnt").data, dtype=np.float64)
        b = np.asarray(rec_ode.sys["x_plnt"].get_sig("x_plnt").data, dtype=np.float64)
        n = min(int(a.shape[0]), int(b.shape[0]))
        if i_last is not None:
            n_use = int(i_last) + 1
            if n_use < n:
                n = n_use
        if n <= 0:
            result = ResultStatus.Unknown
            return result
        diff = a[:n] - b[:n]
        rms = float(np.sqrt(np.mean(diff * diff)))
        tol = np.float64(1e-3)
        if "ode" in self.res_comp_dict:
            tol = self.res_comp_dict["ode"].data.check_rms_tol
        if rms < float(tol):
            result = ResultStatus.Passed
            return result
        result = ResultStatus.Failed
        return result

    def compute_status(self) -> ResultStatus:
        if self.case_ref is None or self.case_ode is None:
            st = self._eval_sections_status()
            self.status_items = {"evaluate": st}
            self.status = st
            return st
        i_win = self._compute_eval_window()
        items = dict[str, ResultStatus]()
        items["evaluate"] = self._eval_sections_status()
        items["states RMS"] = self._states_rms_status(i_last=i_win)
        items["compare step 0"] = self._compare_first_step().status
        self.status_items = items
        n_fail = 0
        n_unknown = 0
        for name, st in items.items():
            if name == "evaluate" and st == ResultStatus.Unknown:
                continue
            if st == ResultStatus.Failed:
                n_fail = n_fail + 1
            elif st == ResultStatus.Unknown:
                n_unknown = n_unknown + 1
        if n_fail > 0:
            self.status = ResultStatus.Failed
        elif n_unknown > 0:
            self.status = ResultStatus.Unknown
        else:
            self.status = ResultStatus.MerelyPassed
        result = self.status
        return result

    def get_status(self) -> ResultStatus:
        result = self.compute_status()
        return result

    def print_status(self) -> None:
        self.get_status()
        self.print_scenario_header()
        if self.eval_window_formula != "":
            print(self.eval_window_formula)
        if self.eval_stepwindow_raw is not None:
            print(f"stepwindow_raw={self.eval_stepwindow_raw}")
        if self.eval_stepwindow is not None and self.eval_nstep is not None:
            print(
                f"stepwindow = min(stepwindow_raw + 5, N_step)={self.eval_stepwindow}"
            )
        if self.eval_timewindow is not None:
            print(f"timewindow = {self.eval_timewindow:g}")
        print(f"Overall: {status_cell(self.status)}  ({self.status.name})")
        for name, st in self.status_items.items():
            print(f"  {name}: {status_cell(st)}  ({st.name})")
        print()

        def _n(v: int) -> str:
            if v == 0:
                result = "0"
                return result
            result = f"*{v}"
            return result

        rows: list[tuple[str, ...]] = []
        if self.case_ref is not None and self.case_ode is not None:
            ode_key = (
                self.case_ode.tag
                if self.case_ode.tag in self.res_comp_dict
                else ("ode" if "ode" in self.res_comp_dict else next(iter(self.res_comp_dict)))
            )
            res_comp = self.res_comp_dict[ode_key]
            res_step = self.res_comp_singlestep_dict[ode_key]
            rows.append((
                "Compare Run Record",
                _n(res_comp.data.n_failed),
                _n(res_comp.data.n_merely_passed),
                _n(res_comp.data.n_unknown),
                _n(res_comp.data.n_only_ref),
                _n(res_comp.data.n_only_test),
                status_cell(res_comp.status),
            ))
            rows.append((
                f"Compare Run Record in step {res_step.i_step}",
                _n(res_step.data.n_failed),
                "-",
                _n(res_step.data.n_unknown),
                _n(res_step.data.n_only_ref),
                _n(res_step.data.n_only_test),
                status_cell(res_step.status),
            ))
        evl = self.res_evlmdl
        if evl is not None:
            rows.append((
                "Evaluate Run Record",
                _n(evl.data.n_fail),
                "-",
                _n(len(evl.data.na_items)),
                "-",
                "-",
                status_cell(evl.status),
            ))
        evl_s = self.res_evlmdl_singlestep
        if evl_s is not None:
            rows.append((
                f"Evaluate Run Record in step {evl_s.i_step}",
                _n(evl_s.data.n_fail),
                "-",
                _n(len(evl_s.data.na_items)),
                "-",
                "-",
                status_cell(evl_s.status),
            ))
        evl_eq = self.res_evlmdleq_singlestep
        if evl_eq is not None:
            n_eq_unknown = 0
            if evl_eq.status == ResultStatus.Unknown:
                n_eq_unknown = 1
            rows.append((
                f"Evaluate Equations in step {evl_eq.i_step}",
                _n(evl_eq.n_fail),
                "-",
                _n(n_eq_unknown),
                "-",
                "-",
                status_cell(evl_eq.status),
            ))
        table = format_ascii_table(
            title="",
            headers=(
                "analysis",
                "n_failed",
                "n_merely_passed",
                "n_unknown",
                "only_first",
                "only_second",
                "status",
            ),
            rows=rows,
        )
        print(table)

    def analyse(
        self,
        *,
        evlopt: EvlOpt | None = None,
        i_step: int = 0,
        print_mode: PrintMode | None = None,
    ) -> None:
        if print_mode is None:
            print_mode = PrintMode.Basic
        if print_mode != PrintMode.none:
            self._active_case().plant.print_maps()
        if self.case_ref is not None and self.case_ode is not None:
            self.compare(print_mode=print_mode)
            self.compare_singlestep(i_step=i_step, print_mode=print_mode)
        self.evaluate_mdl(evlopt=evlopt, print_mode=print_mode)
        self.evaluate_mdl_singlestep(i_step=i_step, evlopt=evlopt, print_mode=print_mode)
        self.evaluate_equation(i_step=i_step, print_mode=print_mode)
        self.compute_status()
