import copy
import pickle
from pathlib import Path
from typing import Any

from beartype import beartype

from dynsysutils.controller.controller import Controller
from dynsysutils.controller.iotimespec import IoTimeSpec
from dynsysutils.datalib.comp import CompRes, CompStepRes
from dynsysutils.datalib.runrec import RunRec
from dynsysutils.physeng.engopt import PhysEngOpt
from dynsysutils.physeng.physeng import PhysicalEngine
from dynsysutils.physeng.runopt import RunOpt
from dynsysutils.enums import PrintMode
from dynsysutils.physmdl.utils.opt.visopt import ModelVisOpt
from dynsysutils.plnt.opt import PlantOpt
from dynsysutils.plnt.plant import PhysicalPlant, Plant
from dynsysutils.scenario.visualization.anmopt import AnmOpt
from dynsysutils.scenario.visualization.visopt import SysVisOpt, VisOpt


class _SharedConfigMixin:
    _plant: Plant | None
    _plant_opt: PlantOpt | None
    _iotimespec: IoTimeSpec | None
    _controller: Controller | None
    _engine_cls: type[PhysicalEngine] | None
    _engine_opt: PhysEngOpt | None
    _runopt: RunOpt | None
    _shared_locked: set[str]

    def _init_shared(
        self,
        *,
        plant: Plant | None = None,
        plant_opt: PlantOpt | None = None,
        iotimespec: IoTimeSpec | None = None,
        controller: Controller | None = None,
        engine_cls: type[PhysicalEngine] | None = None,
        engine_opt: PhysEngOpt | None = None,
        runopt: RunOpt | None = None,
    ) -> None:
        self._shared_locked = set()
        self._plant = plant
        self._plant_opt = plant_opt
        self._iotimespec = iotimespec
        self._controller = controller
        self._engine_cls = engine_cls
        self._engine_opt = engine_opt
        self._runopt = runopt

    def _propagate_to_children(self, values: dict[str, Any]) -> None:
        if not values:
            return
        if isinstance(self, Scenario):
            for child in self.cases.values():
                child._apply_parent_shared(values)
        elif isinstance(self, ScenarioSuite):
            for child in self.scenarios.values():
                child._apply_parent_shared(values)

    def _get_shared_values(self) -> dict[str, Any]:
        values: dict[str, Any] = {}
        if self._plant is not None:
            values["plant"] = self._plant
        if self._plant_opt is not None:
            values["plant_opt"] = self._plant_opt
        if self._iotimespec is not None:
            values["iotimespec"] = self._iotimespec
        if self._controller is not None:
            values["controller"] = self._controller
        if self._engine_cls is not None:
            values["engine_cls"] = self._engine_cls
        if self._engine_opt is not None:
            values["engine_opt"] = self._engine_opt
        if self._runopt is not None:
            values["runopt"] = self._runopt
        return values

    def _apply_parent_shared(self, values: dict[str, Any]) -> None:
        propagated: dict[str, Any] = {}
        if "plant" in values and values["plant"] is not None:
            self._plant = values["plant"]
            self._shared_locked.add("plant")
            propagated["plant"] = values["plant"]
        if "plant_opt" in values and values["plant_opt"] is not None:
            self._plant_opt = values["plant_opt"]
            self._shared_locked.add("plant_opt")
            propagated["plant_opt"] = values["plant_opt"]
        if "iotimespec" in values and values["iotimespec"] is not None:
            self._iotimespec = values["iotimespec"]
            self._shared_locked.add("iotimespec")
            propagated["iotimespec"] = values["iotimespec"]
        if "controller" in values and values["controller"] is not None:
            self._controller = values["controller"]
            self._shared_locked.add("controller")
            propagated["controller"] = values["controller"]
        if "engine_cls" in values and values["engine_cls"] is not None:
            self._engine_cls = values["engine_cls"]
            self._shared_locked.add("engine_cls")
            propagated["engine_cls"] = values["engine_cls"]
        if "engine_opt" in values and values["engine_opt"] is not None:
            self._engine_opt = values["engine_opt"]
            self._shared_locked.add("engine_opt")
            propagated["engine_opt"] = values["engine_opt"]
        if "runopt" in values and values["runopt"] is not None:
            self._runopt = values["runopt"]
            self._shared_locked.add("runopt")
            propagated["runopt"] = values["runopt"]
        if propagated:
            self._propagate_to_children(propagated)

    @property
    def plant(self) -> Plant | None:
        return self._plant

    @plant.setter
    def plant(self, value: Plant | None) -> None:
        if "plant" in self._shared_locked:
            raise AttributeError(f"{type(self).__name__}.plant is locked by parent")
        self._plant = value
        if value is not None:
            self._propagate_to_children({"plant": value})

    @property
    def plant_opt(self) -> PlantOpt | None:
        return self._plant_opt

    @plant_opt.setter
    def plant_opt(self, value: PlantOpt | None) -> None:
        if "plant_opt" in self._shared_locked:
            raise AttributeError(f"{type(self).__name__}.plant_opt is locked by parent")
        self._plant_opt = value
        if value is not None:
            self._propagate_to_children({"plant_opt": value})

    @property
    def iotimespec(self) -> IoTimeSpec | None:
        return self._iotimespec

    @iotimespec.setter
    def iotimespec(self, value: IoTimeSpec | None) -> None:
        if "iotimespec" in self._shared_locked:
            raise AttributeError(f"{type(self).__name__}.iotimespec is locked by parent")
        self._iotimespec = value
        if value is not None:
            self._propagate_to_children({"iotimespec": value})

    @property
    def controller(self) -> Controller | None:
        return self._controller

    @controller.setter
    def controller(self, value: Controller | None) -> None:
        if "controller" in self._shared_locked:
            raise AttributeError(f"{type(self).__name__}.controller is locked by parent")
        self._controller = value
        if value is not None:
            self._propagate_to_children({"controller": value})

    @property
    def engine_cls(self) -> type[PhysicalEngine] | None:
        return self._engine_cls

    @engine_cls.setter
    def engine_cls(self, value: type[PhysicalEngine] | None) -> None:
        if "engine_cls" in self._shared_locked:
            raise AttributeError(f"{type(self).__name__}.engine_cls is locked by parent")
        self._engine_cls = value
        if value is not None:
            self._propagate_to_children({"engine_cls": value})

    @property
    def engine_opt(self) -> PhysEngOpt | None:
        return self._engine_opt

    @engine_opt.setter
    def engine_opt(self, value: PhysEngOpt | None) -> None:
        if "engine_opt" in self._shared_locked:
            raise AttributeError(f"{type(self).__name__}.engine_opt is locked by parent")
        self._engine_opt = value
        if value is not None:
            self._propagate_to_children({"engine_opt": value})

    @property
    def runopt(self) -> RunOpt | None:
        return self._runopt

    @runopt.setter
    def runopt(self, value: RunOpt | None) -> None:
        if "runopt" in self._shared_locked:
            raise AttributeError(f"{type(self).__name__}.runopt is locked by parent")
        self._runopt = value
        if value is not None:
            self._propagate_to_children({"runopt": value})


@beartype
class ScenarioCases(_SharedConfigMixin):
    name: str | None
    tag: str | None
    driver: PhysicalEngine | None
    runrec: RunRec | None
    path_dict: dict[str, Path]
    res_comp: CompRes | None
    res_comp_singlestep: CompStepRes | None
    case_ref: "ScenarioCases | None"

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
        self.name = name
        self.tag = tag
        self._init_shared(
            plant=plant,
            plant_opt=plant_opt,
            iotimespec=iotimespec,
            controller=controller,
            engine_cls=engine_cls,
            engine_opt=engine_opt,
            runopt=runopt,
        )
        self.driver = driver
        self.runrec = runrec
        self.path_dict = dict[str, Path]()
        self.res_comp = None
        self.res_comp_singlestep = None
        self.case_ref = None

    def run(
        self,
        *,
        runopt: RunOpt | None = None,
        tag: str | None = None,
    ) -> RunRec:
        opt = self.runopt if runopt is None else runopt
        if opt is None:
            raise ValueError("ScenarioCases.run: runopt is None")
        if runopt is not None and "runopt" not in self._shared_locked:
            self.runopt = opt
        if self.iotimespec is not None:
            opt = copy.copy(opt)
            opt.iotimespec = self.iotimespec
        if self.plant is not None and self.plant_opt is not None:
            self.plant.opt = self.plant_opt
            if isinstance(self.plant, PhysicalPlant) and self.plant_opt.x0 is not None:
                self.plant.assign_x0(self.plant_opt.x0)
        if self.controller is not None and self.iotimespec is not None:
            self.controller.conf.iotimespec = self.iotimespec
        if self.driver is None:
            if self.engine_cls is None or self.plant is None or self.controller is None:
                raise ValueError("ScenarioCases.run: driver is None and engine_cls/plant/controller missing")
            self.driver = self.engine_cls(
                plant=self.plant,
                controller=self.controller,
                opt=self.engine_opt,
            )
        elif self.engine_opt is not None:
            self.driver.opt = self.engine_opt
        run_tag = self.tag if tag is None else tag
        if run_tag is None:
            run_tag = "" if self.name is None else self.name
        self.runrec = self.driver.run(runopt=opt, tag=run_tag)
        return self.runrec

    def save(self, *, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @classmethod
    def load(cls, *, path: Path) -> "ScenarioCases":
        with open(path, "rb") as f:
            loaded = pickle.load(f)
        return loaded


@beartype
class Scenario(_SharedConfigMixin):
    name: str | None
    tag: str | None
    path_dict: dict[str, Path]
    res_comp_dict: dict[str, CompRes]
    res_comp_singlestep_dict: dict[str, CompStepRes]
    _cases: dict[str, ScenarioCases]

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
        self.name = name
        self.tag = tag
        self._init_shared(
            plant=plant,
            plant_opt=plant_opt,
            iotimespec=iotimespec,
            controller=controller,
            engine_cls=engine_cls,
            engine_opt=engine_opt,
            runopt=runopt,
        )
        self.path_dict = dict[str, Path]()
        self.res_comp_dict = dict[str, CompRes]()
        self.res_comp_singlestep_dict = dict[str, CompStepRes]()
        self._cases = dict[str, ScenarioCases]()

    @property
    def cases(self) -> dict[str, ScenarioCases]:
        result = self._cases
        return result

    @property
    def test_cases(self) -> list[ScenarioCases]:
        result: list[ScenarioCases] = []
        for name, case in self.cases.items():
            if name == "ref":
                continue
            result.append(case)
        return result

    def add_case(self, case: ScenarioCases) -> None:
        if case.name is None:
            raise ValueError("Scenario.add_case: case.name is None")
        case._apply_parent_shared(self._get_shared_values())
        self._cases[case.name] = case

    def run(self) -> None:
        for case in self.cases.values():
            case.run()

    def num_cases(self) -> int:
        n = len(self.cases)
        return n

    def compare(
        self,
        *,
        ref_case_name: str = "ref",
        print_mode: PrintMode | None = None,
    ) -> dict[str, CompRes]:
        ref_case = self.cases[ref_case_name]
        ref_runrec = ref_case.runrec
        mode = PrintMode.Basic if print_mode is None else print_mode
        res_comp_dict = dict[str, CompRes]()
        for case in self.test_cases:
            runrec_test = case.runrec
            res_comp = ref_runrec.compare(other=runrec_test, print_mode=mode)
            res_comp_dict[case.name] = res_comp
            case.res_comp = res_comp
            case.case_ref = ref_case
        self.res_comp_dict = res_comp_dict
        return res_comp_dict

    def compare_singlestep(
        self,
        *,
        i_step: int,
        ref_case_name: str = "ref",
        print_mode: PrintMode | None = None,
    ) -> dict[str, CompStepRes]:
        ref_case = self.cases[ref_case_name]
        ref_runrec = ref_case.runrec
        mode = PrintMode.Basic if print_mode is None else print_mode
        res_comp_singlestep_dict = dict[str, CompStepRes]()
        for case in self.test_cases:
            runrec_test = case.runrec
            res_comp_step = ref_runrec.compare_step(
                other=runrec_test,
                i_step=i_step,
                print_mode=mode,
            )
            res_comp_singlestep_dict[case.name] = res_comp_step
            case.res_comp_singlestep = res_comp_step
            case.case_ref = ref_case
        self.res_comp_singlestep_dict = res_comp_singlestep_dict
        return res_comp_singlestep_dict

    def print_scenario_header(self) -> None:
        name = "" if self.name is None else self.name
        label = f"SCENARIO: {name}"
        inner = 104
        bar = "*" * (inner + 4)
        pad = "*" + " " * (inner + 2) + "*"
        mid = "*  " + label.ljust(inner) + "  *"
        print()
        print()
        print(bar)
        print(bar)
        print(bar)
        print(pad)
        print(mid)
        print(pad)
        print(bar)
        print(bar)
        print(bar)
        print()

    def print_signals(self) -> None:
        from dynsysutils.datalib.utils.runrec_utils import (
            format_ascii_table,
            get_sig_at_path,
            leaf_signal_paths,
            print_major_banner,
            signal_unfilled,
        )

        if len(self.cases) == 0:
            print("Scenario.print_signals: no cases")
            return
        case_names = list(self.cases.keys())
        print_major_banner(f"Signal Inventory ({self.name or self.tag or 'scenario'})")
        bag_names = ("sys", "plnt", "ctrl")
        for bag_i, bag_name in enumerate(bag_names, start=1):
            all_paths: list[str] = []
            seen: set[str] = set()
            for cname in case_names:
                rec = self.cases[cname].runrec
                if rec is None:
                    continue
                store = rec.sys if bag_name == "sys" else (rec.plnt if bag_name == "plnt" else rec.ctrl)
                for bname, bus in store.items():
                    for p in leaf_signal_paths(bus, prefix=bname):
                        if p not in seen:
                            seen.add(p)
                            all_paths.append(p)
            print(f"bag {bag_name}  [{bag_i}/{len(bag_names)}]  ({len(all_paths)} signals)")
            if len(all_paths) == 0:
                print()
                continue
            rows: list[tuple[str, ...]] = []
            for idx, p in enumerate(all_paths, start=1):
                shape_str = ""
                cells: list[str] = []
                bname, _, sig_sub = p.partition(".")
                for cname in case_names:
                    rec = self.cases[cname].runrec
                    if rec is None:
                        cells.append("-")
                        continue
                    store = rec.sys if bag_name == "sys" else (rec.plnt if bag_name == "plnt" else rec.ctrl)
                    if bname not in store:
                        cells.append("-")
                        continue
                    sig = get_sig_at_path(store[bname], sig_sub)
                    if sig is None:
                        cells.append("-")
                        continue
                    if shape_str == "":
                        shape_str = str(sig.shape)
                    cells.append("unfilled" if signal_unfilled(sig) else "filled")
                rows.append((str(idx), p, shape_str, *cells))
            headers = ("No.", "Signal", "Shape", *case_names)
            print(format_ascii_table(title="", headers=headers, rows=rows))
            print()

    def print_analysis(self, print_mode: PrintMode | None = None) -> None:
        mode = PrintMode.Basic if print_mode is None else print_mode
        self.print_scenario_header()
        for case in self.test_cases:
            self.res_comp_dict[case.name].print(print_mode=mode)
            self.res_comp_singlestep_dict[case.name].print(print_mode=mode)

    def print_invalids(self, print_mode: PrintMode | None = None) -> None:
        import contextlib
        import io

        mode = PrintMode.Basic if print_mode is None else print_mode
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            for case in self.test_cases:
                if case.name in self.res_comp_dict:
                    self.res_comp_dict[case.name].print(
                        print_mode=mode, invalid_only=True
                    )
                if case.name in self.res_comp_singlestep_dict:
                    self.res_comp_singlestep_dict[case.name].print(
                        print_mode=mode, invalid_only=True
                    )
        out = buf.getvalue()
        if out.strip() == "":
            return
        self.print_scenario_header()
        print(out, end="")

    def plot_system_results(
        self,
        *,
        visopt: SysVisOpt | None = None,
        save_plots: bool = False,
        save_dir: Path | None = None,
    ) -> None:
        from dynsysutils.scenario.visualization.plot import plot_system_results

        runrec_dict = dict[str, RunRec]()
        for case_name in self.cases:
            runrec_dict[case_name] = self.cases[case_name].runrec
        plot_system_results(
            runrec_dict=runrec_dict,
            visopt=visopt,
            save_plots=save_plots,
            save_dir=save_dir,
            runtag=self.tag,
        )

    def plot_model_results(
        self,
        *,
        visopt: ModelVisOpt | None = None,
        save_plots: bool = False,
        save_dir: Path | None = None,
    ) -> None:
        from dynsysutils.scenario.visualization.plot import plot_model_results

        runrec_dict = dict[str, RunRec]()
        for case_name in self.cases:
            runrec_dict[case_name] = self.cases[case_name].runrec
        plant = self.cases[next(iter(self.cases))].plant
        plot_model_results(
            plant=plant,
            runrec_dict=runrec_dict,
            visopt=visopt,
            save_plots=save_plots,
            save_dir=save_dir,
            runtag=self.tag,
        )

    def plot_controller_results(self, *, save_dir: Path | None = None) -> None:
        from dynsysutils.scenario.visualization.plot import plot_controller_results

        plot_controller_results(
            cases=self.cases,
            save_dir=save_dir,
            runtag=self.tag,
        )

    def plot_results(self, *, visopt: VisOpt | None = None) -> None:
        if visopt is None:
            visopt = VisOpt()
        if not visopt.plot_results:
            return
        self.plot_system_results(
            visopt=visopt.sys,
            save_plots=visopt.save_plots,
            save_dir=visopt.save_dir,
        )
        self.plot_model_results(
            visopt=visopt.mdl,
            save_plots=visopt.save_plots,
            save_dir=visopt.save_dir,
        )

    def animate(self, *, anmopt: AnmOpt | None = None) -> None:
        from dynsysutils.scenario.visualization.animate import animate
        animate(scenario=self, anmopt=anmopt)

    def save(self, *, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @classmethod
    def load(cls, *, path: Path) -> "Scenario":
        with open(path, "rb") as f:
            loaded = pickle.load(f)
        return loaded


def _is_simscape_case(case: ScenarioCases) -> bool:
    from dynsysutils.physeng.simscape.simscape import SimscapeEngine

    return (
        case.engine_cls is SimscapeEngine
        or isinstance(case.driver, SimscapeEngine)
    )


def _mdlbase_key(plant: Plant | None) -> tuple[Any, ...]:
    if plant is None:
        return ("none",)
    if isinstance(plant, PhysicalPlant):
        mdl = plant.mdlbase
        mech = getattr(mdl, "mechanism", None)
        fld = getattr(mech, "field", None) if mech is not None else None
        return (
            plant.name,
            type(mdl),
            int(mdl.n),
            int(mdl.nu),
            tuple(mdl.map_x_to_sensor),
            tuple(mdl.map_u_to_sensor),
            tuple(c.uname for c in getattr(mech, "cntc_list", [])) if mech is not None else (),
            tuple(b.uname for b in getattr(fld, "ground", [])) if fld is not None else (),
            tuple(b.uname for b in getattr(fld, "obstacle", [])) if fld is not None else (),
            repr(plant.conf),
        )
    return (plant.name, id(plant))


@beartype
class ScenarioSuite(_SharedConfigMixin):
    name: str | None
    tag: str | None
    path_dict: dict[str, Path]
    scenarios: dict[str, Scenario]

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
        self.name = name
        self.tag = tag
        self._init_shared(
            plant=plant,
            plant_opt=plant_opt,
            iotimespec=iotimespec,
            controller=controller,
            engine_cls=engine_cls,
            engine_opt=engine_opt,
            runopt=runopt,
        )
        self.path_dict = dict[str, Path]()
        self.scenarios = dict[str, Scenario]()

    def add_scenario(self, scenario: Scenario) -> None:
        if scenario.name is None:
            raise ValueError("ScenarioSuite.add_scenario: scenario.name is None")
        scenario._apply_parent_shared(self._get_shared_values())
        self.scenarios[scenario.name] = scenario

    def run(self) -> None:
        from dynsysutils.utils.progress import SuiteProgressReporter

        # 1. Gather all Simscape cases first, grouped by plant.mdlbase
        ss_groups: dict[tuple[Any, ...], list[tuple[Scenario, ScenarioCases]]] = {}
        other_pairs: list[tuple[Scenario, ScenarioCases]] = []
        scen_counts: list[tuple[str, int]] = []
        for s_name, scenario in self.scenarios.items():
            scen_counts.append((s_name, len(scenario.cases)))
            for case in scenario.cases.values():
                if _is_simscape_case(case):
                    key = _mdlbase_key(case.plant)
                    ss_groups.setdefault(key, []).append((scenario, case))
                else:
                    other_pairs.append((scenario, case))

        progress = SuiteProgressReporter(scen_counts)
        progress.start()
        try:
            for group_pairs in ss_groups.values():
                for idx, (scenario, case) in enumerate(group_pairs):
                    need_rebuild = (idx == 0) or bool(getattr(case.engine_opt, "rebuild", False))
                    if case.engine_opt is not None:
                        sim_opt = copy.copy(case.engine_opt)
                        sim_opt.rebuild = need_rebuild
                        case._engine_opt = sim_opt
                        if case.driver is not None:
                            case.driver.opt = sim_opt
                    s_name = scenario.name or ""
                    c_name = case.name or case.tag or "case"
                    progress.start_case(s_name, c_name)
                    try:
                        case.run()
                    finally:
                        progress.finish_case(s_name)

            # 2. Run remaining (e.g. ODE) cases; pass ref.timespan if ref case exists
            for scenario, case in other_pairs:
                ref_case = scenario.cases.get("ref")
                if ref_case is not None and ref_case.runrec is not None:
                    opt_ode = (
                        RunOpt()
                        if case.runopt is None
                        else copy.copy(case.runopt)
                    )
                    io_source = (
                        case.iotimespec
                        if case.iotimespec is not None
                        else opt_ode.iotimespec
                    )
                    io_ode = copy.copy(io_source)
                    io_ode.tspan_rec = ref_case.runrec.timespan.copy()
                    io_ode.ts_rec = None
                    opt_ode.iotimespec = io_ode
                    case._runopt = opt_ode
                    case._iotimespec = io_ode
                s_name = scenario.name or ""
                c_name = case.name or case.tag or "case"
                progress.start_case(s_name, c_name)
                try:
                    case.run()
                finally:
                    progress.finish_case(s_name)
        finally:
            progress.close()

    def num_scenarios(self) -> int:
        n = len(self.scenarios)
        return n

    def save(self, *, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @classmethod
    def load(cls, *, path: Path) -> "ScenarioSuite":
        with open(path, "rb") as f:
            loaded = pickle.load(f)
        return loaded
