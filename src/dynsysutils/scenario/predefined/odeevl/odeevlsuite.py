from beartype import beartype

from dynsysutils.controller.controller import Controller
from dynsysutils.controller.iotimespec import IoTimeSpec
from dynsysutils.datalib.comp import status_cell
from dynsysutils.datalib.utils.runrec_utils import format_ascii_table
from dynsysutils.enums import ResultStatus
from dynsysutils.physeng.engopt import PhysEngOpt
from dynsysutils.physeng.physeng import PhysicalEngine
from dynsysutils.physeng.runopt import RunOpt
from dynsysutils.plnt.opt import PlantOpt
from dynsysutils.plnt.plant import Plant
from dynsysutils.scenario.core import ScenarioSuite
from dynsysutils.scenario.predefined.odeevl.odeevlscenario import OdeEvlScenario


@beartype
class OdeEvlSuite(ScenarioSuite):
    scenarios: dict[str, OdeEvlScenario]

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
        self.scenarios = dict[str, OdeEvlScenario]()

    def add_scenario(self, scenario: OdeEvlScenario) -> None:
        super().add_scenario(scenario)

    def get_status(self) -> dict[str, ResultStatus]:
        result = dict[str, ResultStatus]()
        for name, scenario in self.scenarios.items():
            result[name] = scenario.get_status()
        return result

    @staticmethod
    def _scenario_notes(scenario: OdeEvlScenario) -> str:
        failed: list[str] = []
        unknown: list[str] = []
        for k, v in scenario.status_items.items():
            if v == ResultStatus.Failed:
                if k == "evaluate":
                    sub: list[str] = []
                    if scenario.res_evlmdl is not None and scenario.res_evlmdl.status == ResultStatus.Failed:
                        tbls = [
                            str(t["title"]).split(":")[0]
                            for t in scenario.res_evlmdl.data.tables
                            if ": Failed" in str(t["title"])
                            and "kinematic" not in str(t["title"]).lower()
                            and "contact" not in str(t["title"]).lower()
                        ]
                        sub.append("evlmdl[" + ", ".join(tbls) + "]" if tbls else "evlmdl")
                    if scenario.res_evlmdl_singlestep is not None and scenario.res_evlmdl_singlestep.status == ResultStatus.Failed:
                        sub.append("evlmdl_step")
                    if scenario.res_evlmdleq_singlestep is not None and scenario.res_evlmdleq_singlestep.status == ResultStatus.Failed:
                        sub.append("evlmdleq_step")
                    failed.append(f"evaluate ({', '.join(sub)})" if sub else "evaluate")
                else:
                    failed.append(k)
            elif v == ResultStatus.Unknown:
                unknown.append(k)
        parts: list[str] = []
        if failed:
            parts.append(f"failed: {', '.join(failed)}")
        if unknown:
            parts.append(f"unknown: {', '.join(unknown)}")
        return "; ".join(parts) if parts else "-"

    def print_status(self) -> None:
        rows: list[tuple[str, ...]] = []
        for name, scenario in self.scenarios.items():
            st = scenario.get_status()
            rows.append((name, status_cell(st), self._scenario_notes(scenario)))
        table = format_ascii_table(
            title="",
            headers=("scenario", "status", "Notes"),
            rows=rows,
        )
        print(table)
        return None
