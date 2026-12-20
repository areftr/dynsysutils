from dynsysutils.datalib.comp import CompRes, CompStepRes
from dynsysutils.physmdl.mechanical.utils.evaluate.res import MdlEvlRes, MdlEvlSingleStepRes
from dynsysutils.enums import PrintMode, ResultStatus
from beartype import beartype


@beartype
class AnalysisRes:
    res_comp: CompRes
    res_compstep: CompStepRes
    res_eval: MdlEvlRes
    res_evalstep: MdlEvlSingleStepRes
    check_rms_tol: float
    res_print_mode: PrintMode

    def __init__(
        self,
        res_comp: CompRes,
        res_compstep: CompStepRes,
        res_eval: MdlEvlRes,
        res_evalstep: MdlEvlSingleStepRes,
        check_rms_tol: float = 1e-3,
        res_print_mode: PrintMode = PrintMode.Basic,
    ) -> None:
        self.res_comp = res_comp
        self.res_compstep = res_compstep
        self.res_eval = res_eval
        self.res_evalstep = res_evalstep
        self.check_rms_tol = check_rms_tol
        self.res_print_mode = res_print_mode

    @property
    def status(self) -> ResultStatus:
        step_st = self.res_evalstep.status
        compstep_st = self.res_compstep.status
        if ResultStatus.Failed in (step_st, compstep_st):
            result = ResultStatus.Failed
            return result
        if step_st == ResultStatus.Passed and compstep_st == ResultStatus.Passed:
            result = ResultStatus.Passed
            return result
        result = ResultStatus.Unknown
        return result

    def print(self, res_print_mode: PrintMode | None = None) -> None:
        mode = self.res_print_mode if res_print_mode is None else res_print_mode
        self.res_comp.print(mode)
        self.res_compstep.print(mode)
        self.res_eval.print(mode)
        self.res_evalstep.print(mode)
