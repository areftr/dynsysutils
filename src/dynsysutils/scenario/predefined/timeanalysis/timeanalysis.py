import cProfile
import inspect
import pstats
import sys
import time

import numpy as np
from beartype import beartype
from line_profiler import LineProfiler
from line_profiler.line_profiler import LineStats, show_text

from dynsysutils.controller.controller import Controller
from dynsysutils.controller.iotimespec import IoTimeSpec
from dynsysutils.datalib.runrec import RunRec
from dynsysutils.physeng.engopt import PhysEngOpt
from dynsysutils.physeng.ode.ode import OdeEngine
from dynsysutils.physeng.physeng import PhysicalEngine
from dynsysutils.physeng.runopt import RunOpt
from dynsysutils.physeng.simscape.simscape import SimscapeEngine
from dynsysutils.plnt.opt import PlantOpt
from dynsysutils.plnt.plant import Plant
from dynsysutils.scenario.core import Scenario, ScenarioCases, ScenarioSuite


_profiler: cProfile.Profile | None = None
_line_profiler: LineProfiler | None = None
_t_wall0: np.float64 | None = None
_t_cpu0: np.float64 | None = None


def _impl(fn):
    result = fn.__wrapped__
    return result


def _prof_is_wrapper(filename: str) -> bool:
    if "@beartype" in filename:
        result = True
        return result
    result = False
    return result


def _prof_is_builtin(filename: str) -> bool:
    if filename in ("~", "", "<built-in>"):
        result = True
        return result
    if filename.startswith("{built-in"):
        result = True
        return result
    result = False
    return result


def _prof_label(filename: str, lineno: int, funcname: str) -> str:
    if _prof_is_builtin(filename):
        result = f"{funcname} (builtin)"
        return result
    base = filename
    if "/" in base:
        base = base.rsplit("/", 1)[-1]
    result = f"{funcname} ({base}:{lineno})"
    return result


def _print_fn_banner(title: str) -> None:
    width = 76
    bar = "+" * width
    print()
    print(bar)
    print(f"+  {title}")
    print(bar)


_RUN_IMPLS = (
    _impl(OdeEngine.run),
    _impl(SimscapeEngine.run),
)
_SOLVER_IMPLS = (
    _impl(OdeEngine.ode_step),
    _impl(OdeEngine.record_step),
    _impl(OdeEngine.prepare),
    _impl(SimscapeEngine.prepare),
)


def _indent(text: str) -> int:
    n = len(text) - len(text.lstrip(" "))
    return n


def _run_stage_line_bounds(fn) -> tuple[int, int]:
    lines, start = inspect.getsourcelines(fn)
    engrun_i: int | None = None
    for i, text in enumerate(lines):
        if text.lstrip().startswith("for i_trig "):
            engrun_i = i
            break
    if engrun_i is None:
        for i, text in enumerate(lines):
            if "self.sim(" in text:
                engrun_i = i
                break
            if "simout = sim(" not in text:
                continue
            j = i
            while j > 0:
                if "self.matlab.eval(" in lines[j]:
                    engrun_i = j
                    break
                j -= 1
            if engrun_i is not None:
                break
    if engrun_i is None:
        engrun_start = start + len(lines)
        post_start = start + len(lines)
        return engrun_start, post_start
    engrun_start = start + engrun_i
    loop_indent = _indent(lines[engrun_i])
    post_start = start + len(lines)
    for k in range(engrun_i + 1, len(lines)):
        text = lines[k]
        if text.strip() == "":
            continue
        if text.lstrip().startswith("#"):
            continue
        if _indent(text) <= loop_indent:
            post_start = start + k
            break
    return engrun_start, post_start


def _line_time_s(entries: list, unit: float, lo: int, hi: int) -> np.float64:
    acc = 0.0
    for lineno, _hits, ticks in entries:
        if lineno >= lo and lineno < hi:
            acc += float(ticks) * unit
    result = np.float64(acc)
    return result


def _run_stage_times(line_stats: LineStats) -> tuple[np.float64, np.float64, np.float64, np.float64]:
    unit = float(line_stats.unit)
    preeng_s = np.float64(0.0)
    engrun_s = np.float64(0.0)
    posteng_s = np.float64(0.0)
    run_s = np.float64(0.0)
    for (filename, _start, name), entries in line_stats.timings.items():
        if name != "run":
            continue
        fn_match = None
        for fn in _RUN_IMPLS:
            if fn.__code__.co_filename == filename:
                fn_match = fn
                break
        if fn_match is None:
            continue
        engrun_start, post_start = _run_stage_line_bounds(fn_match)
        body_start = int(fn_match.__code__.co_firstlineno)
        preeng_s = preeng_s + _line_time_s(entries, unit, body_start, engrun_start)
        engrun_s = engrun_s + _line_time_s(entries, unit, engrun_start, post_start)
        last = 0
        for lineno, _hits, ticks in entries:
            last = max(last, int(lineno) + 1)
            run_s = run_s + np.float64(float(ticks) * unit)
        posteng_s = posteng_s + _line_time_s(entries, unit, post_start, last + 1)
    return preeng_s, engrun_s, posteng_s, run_s


@beartype
class TimeAnalysisRes:
    wall_s: np.float64
    cpu_s: np.float64
    prerun_s: np.float64
    run_s: np.float64
    preeng_s: np.float64
    engrun_s: np.float64
    posteng_s: np.float64
    stats: pstats.Stats
    line_stats: LineStats

    def __init__(
        self,
        wall_s: np.float64,
        cpu_s: np.float64,
        prerun_s: np.float64,
        run_s: np.float64,
        preeng_s: np.float64,
        engrun_s: np.float64,
        posteng_s: np.float64,
        stats: pstats.Stats,
        line_stats: LineStats,
    ) -> None:
        self.wall_s = wall_s
        self.cpu_s = cpu_s
        self.prerun_s = prerun_s
        self.run_s = run_s
        self.preeng_s = preeng_s
        self.engrun_s = engrun_s
        self.posteng_s = posteng_s
        self.stats = stats
        self.line_stats = line_stats


@beartype
class TimeAnalysisCase(ScenarioCases):
    res_time: TimeAnalysisRes | None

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
        driver: PhysicalEngine | None = None,
        runrec: RunRec | None = None,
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
            driver=driver,
            runrec=runrec,
        )
        self.res_time = None

    def run(
        self,
        *,
        runopt: RunOpt | None = None,
        tag: str | None = None,
    ) -> RunRec:
        start_time_analysis()
        try:
            runrec = super().run(runopt=runopt, tag=tag)
        finally:
            stop_time_analysis(self)
        return runrec

    def time_s(self) -> np.float64:
        result = self.res_time.wall_s
        return result

    def print_time_analysis(self) -> None:
        res = self.res_time
        prerun_run = res.prerun_s + res.run_s
        eng_sum = res.preeng_s + res.engrun_s + res.posteng_s
        print("============================================================")
        print(f"case  name={self.name}  tag={self.tag}")
        print(
            f"  wall_s={res.wall_s:.6f}  cpu_s={res.cpu_s:.6f}  "
            "(cpu=this process; wall includes backend wait)"
        )
        print("  -- case substages (prerun + run = wall) --")
        print(
            f"  prerun={res.prerun_s:.6f}  run={res.run_s:.6f}  "
            f"sum={prerun_run:.6f}"
        )
        print("  -- run substages (preeng + engrun + posteng = run) --")
        print(
            f"  preeng={res.preeng_s:.6f}  engrun={res.engrun_s:.6f}  "
            f"posteng={res.posteng_s:.6f}  sum={eng_sum:.6f}"
        )
        print("  -- solver lines (line_profiler) --")
        show_text(
            res.line_stats.timings,
            res.line_stats.unit,
            output_unit=1e-3,
            stream=sys.stdout,
            stripzeros=True,
        )
        print("  -- functions (cProfile exclusive / cumulative) --")
        stats = res.stats
        stats.stream = sys.stdout
        print("  exclusive tottime  ncalls")
        stats.sort_stats(pstats.SortKey.TIME)
        stats.print_stats(20)
        print("  cumulative cumtime  ncalls")
        stats.sort_stats(pstats.SortKey.CUMULATIVE)
        stats.print_stats(20)
        self.print_function_consumption()
        stats.stream = None

    def print_function_consumption(self) -> None:
        res = self.res_time
        stats = res.stats
        _print_fn_banner(f"function consumption   case={self.name}  tag={self.tag}")
        total_tt = stats.total_tt
        pct_rows: list[tuple[np.float64, np.float64, np.float64, int, str, int, str]] = []
        for (filename, lineno, funcname), (_cc, ncalls, tottime, cumtime, _callers) in stats.stats.items():
            if _prof_is_wrapper(filename):
                continue
            pct = np.float64(0.0)
            if total_tt > 0.0:
                pct = np.float64(100.0 * tottime / total_tt)
            pct_rows.append((
                pct,
                np.float64(tottime),
                np.float64(cumtime),
                ncalls,
                filename,
                int(lineno),
                funcname,
            ))
        pct_rows.sort(key=lambda row: row[0], reverse=True)
        _print_fn_banner("exclusive time  (to 90% of profile total)")
        print(
            f"  {'No.':>4s}  {'%':>8s}  {'tottime':>12s}  {'ncalls':>10s}  function"
        )
        acc = np.float64(0.0)
        sum_t = np.float64(0.0)
        n_shown = 0
        for pct, tottime, _cumtime, ncalls, filename, lineno, funcname in pct_rows:
            if acc >= np.float64(90.0) and n_shown > 0:
                break
            n_shown = n_shown + 1
            acc = acc + pct
            sum_t = sum_t + tottime
            print(
                f"  {n_shown:4d}  {float(pct):8.3f}  {float(tottime):12.6f}  {ncalls:10d}  "
                f"{_prof_label(filename, lineno, funcname)}"
            )
        wall = float(res.wall_s)
        sum_pct_case = 0.0
        if wall > 0.0:
            sum_pct_case = 100.0 * float(sum_t) / wall
        print(
            f"  {'----':>4s}  {'--------':>8s}  {'------------':>12s}  {'----------':>10s}"
        )
        print(
            f"  {'sum':>4s}  {float(acc):8.3f}  {float(sum_t):12.6f}  {'':>10s}  "
            f"summed {sum_pct_case:.3f}% of case wall_s={wall:.6f}"
        )
        _print_fn_banner("cumulative time  (top 20)")
        print(
            f"  {'No.':>4s}  {'%':>8s}  {'tottime':>12s}  {'ncalls':>10s}  function"
        )
        by_cum = sorted(pct_rows, key=lambda row: row[2], reverse=True)
        n_top = min(20, len(by_cum))
        for i in range(n_top):
            _pct_ex, _tottime, cumtime, ncalls, filename, lineno, funcname = by_cum[i]
            pct_c = np.float64(0.0)
            if total_tt > 0.0:
                pct_c = np.float64(100.0 * float(cumtime) / total_tt)
            print(
                f"  {i + 1:4d}  {float(pct_c):8.3f}  {float(cumtime):12.6f}  {ncalls:10d}  "
                f"{_prof_label(filename, lineno, funcname)}"
            )


def start_time_analysis() -> None:
    global _profiler
    global _line_profiler
    global _t_wall0
    global _t_cpu0
    _profiler = cProfile.Profile()
    _line_profiler = LineProfiler()
    for fn in _RUN_IMPLS + _SOLVER_IMPLS:
        _line_profiler.add_function(fn)
    _t_wall0 = np.float64(time.perf_counter())
    _t_cpu0 = np.float64(time.process_time())
    _profiler.enable()
    _line_profiler.enable()


def stop_time_analysis(case: TimeAnalysisCase) -> None:
    global _profiler
    global _line_profiler
    global _t_wall0
    global _t_cpu0
    _line_profiler.disable()
    _profiler.disable()
    wall_s = np.float64(time.perf_counter()) - _t_wall0
    cpu_s = np.float64(time.process_time()) - _t_cpu0
    stats = pstats.Stats(_profiler)
    stats.strip_dirs()
    stats.stream = None
    line_stats = _line_profiler.get_stats()
    preeng_s, engrun_s, posteng_s, run_s = _run_stage_times(line_stats)
    prerun_s = wall_s - run_s
    case.res_time = TimeAnalysisRes(
        wall_s=wall_s,
        cpu_s=cpu_s,
        prerun_s=prerun_s,
        run_s=run_s,
        preeng_s=preeng_s,
        engrun_s=engrun_s,
        posteng_s=posteng_s,
        stats=stats,
        line_stats=line_stats,
    )
    _profiler = None
    _line_profiler = None
    _t_wall0 = None
    _t_cpu0 = None


@beartype
class TimeAnalysisScenario(Scenario):
    wall_span_s: np.float64 | None
    _t_wall0: np.float64 | None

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
        self.wall_span_s = None
        self._t_wall0 = None

    def run(self) -> None:
        self.start_time_analysis()
        try:
            super().run()
        finally:
            self.stop_time_analysis()

    def start_time_analysis(self) -> None:
        self._t_wall0 = np.float64(time.perf_counter())

    def stop_time_analysis(self) -> None:
        self.wall_span_s = np.float64(time.perf_counter()) - self._t_wall0
        self._t_wall0 = None

    def time_s(self) -> np.float64:
        acc = np.float64(0.0)
        for case in self.cases.values():
            acc = acc + case.time_s()
        return acc

    def print_time_analysis(self) -> None:
        total = self.time_s()
        print("------------------------------------------------------------")
        print(f"scenario  name={self.name}  time_s={total:.6f}  (sum of cases)")
        for case in self.cases.values():
            print(f"  case {case.name}: {case.time_s():.6f}")
        print(f"  sum cases={total:.6f}")


@beartype
class TimeAnalysisSuite(ScenarioSuite):
    scenarios: dict[str, TimeAnalysisScenario]
    wall_span_s: np.float64 | None
    _t_wall0: np.float64 | None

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
        self.scenarios = dict[str, TimeAnalysisScenario]()
        self.wall_span_s = None
        self._t_wall0 = None

    def add_scenario(self, scenario: TimeAnalysisScenario) -> None:
        super().add_scenario(scenario)

    def run(self) -> None:
        self.start_time_analysis()
        try:
            super().run()
        finally:
            self.stop_time_analysis()

    def start_time_analysis(self) -> None:
        self._t_wall0 = np.float64(time.perf_counter())

    def stop_time_analysis(self) -> None:
        self.wall_span_s = np.float64(time.perf_counter()) - self._t_wall0
        self._t_wall0 = None

    def time_s(self) -> np.float64:
        acc = np.float64(0.0)
        for scenario in self.scenarios.values():
            acc = acc + scenario.time_s()
        return acc

    def print_time_analysis(self) -> None:
        total = self.time_s()
        print("############################################################")
        print(f"suite  name={self.name}  time_s={total:.6f}  (sum of scenarios)")
        for scenario in self.scenarios.values():
            print(f"  scenario {scenario.name}: {scenario.time_s():.6f}")
        print(f"  sum scenarios={total:.6f}")
