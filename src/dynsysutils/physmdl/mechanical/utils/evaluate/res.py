from dynsysutils.enums import PrintMode, ResultStatus
from dynsysutils.datalib.utils.runrec_utils import format_ascii_table, print_major_banner
from beartype import beartype


class EvalData:
    raw: dict
    tag: str
    tol: float
    n_fail: int
    na_items: list[str]
    tables: list[dict]
    step_tables: list[dict]
    i_step: int | None

    def __init__(self, raw: dict) -> None:
        self.raw = raw
        self.tag = ""
        self.tol = 0.0
        self.n_fail = 0
        self.na_items = []
        self.tables = []
        self.step_tables = []
        self.i_step = None

    def __getitem__(self, key: str):
        result = self.raw[key]
        return result

    def get(self, key: str, default=None):
        result = self.raw.get(key, default)
        return result


def _eval_status(
    n_fail: int,
    raw: dict,
    tol: float,
    check_rms_tol: float,
    n_unknown: int = 0,
) -> ResultStatus:
    if n_fail > 0:
        rms_vals: list[float] = []
        for name, sq in raw.get("body_kin_sq", {}).items():
            if len(sq) > 0:
                rms_vals.append(float((sum(sq) / len(sq)) ** 0.5))
            _ = name
        dyn_slot = raw.get("dyn_slot", {})
        for bucket in dyn_slot.values():
            for sq in bucket.get("sq", {}).values():
                if len(sq) > 0:
                    rms_vals.append(float((sum(sq) / len(sq)) ** 0.5))
        for name, maxima in raw.get("body_kin_max", {}).items():
            _ = name
            _ = maxima
        if len(rms_vals) > 0 and any(v >= check_rms_tol for v in rms_vals):
            result = ResultStatus.Failed
            return result
        result = ResultStatus.Failed
        return result
    if n_unknown > 0:
        result = ResultStatus.Unknown
        return result
    result = ResultStatus.Passed
    return result


def _banner_extra(tag: str, tol: float, n_fail: int, na_items: list[str]) -> tuple[str, ...]:
    rule = "-" * 82
    n_unknown = len(na_items)
    if n_fail > 0:
        st_name = "Failed"
    elif n_unknown > 0 and n_fail == 0:
        st_name = "Unknown"
    else:
        st_name = "Passed"
    extra = (
        f"Reference Run Record Tag: {tag}",
        rule,
        f"Tolerance: {tol}",
        rule,
        f"Verdict: {st_name}  (n_failed={n_fail}, n_unknown={n_unknown})",
    )
    return extra


def _eval_verdict_text(n_fail: int, n_unknown: int = 0) -> str:
    if n_fail > 0:
        st_name = "Failed"
    elif n_unknown > 0:
        st_name = "Unknown"
    else:
        st_name = "Passed"
    result = f"{st_name}  (n_failed={n_fail}, n_unknown={n_unknown})"
    return result


def _invalid_tables(tables: list[dict]) -> list[dict]:
    kept: list[dict] = []
    for tbl in tables:
        headers = tbl["headers"]
        rows = tbl["rows"]
        if "status" in headers:
            i_st = headers.index("status")
            rows = [row for row in rows if row[i_st] in ("FAILED", "unknown")]
        else:
            rows = []
        title = str(tbl["title"])
        if ": Passed" in title and len(rows) == 0:
            continue
        if len(headers) == 0 and (": Passed" in title or ": Unknown" in title):
            continue
        if len(headers) == 0:
            continue
        if len(rows) == 0:
            continue
        kept.append({"title": tbl["title"], "headers": headers, "rows": rows})
    result = kept
    return result


def _tables_for_mode(
    tables: list[dict],
    mode: PrintMode,
    *,
    step: bool = False,
) -> list[dict]:
    if mode == PrintMode.Full:
        result = tables
        return result
    sliced: list[dict] = []
    for tbl in tables:
        headers = tbl["headers"]
        rows = tbl["rows"]
        if step:
            if "err" in headers and "status" in headers:
                i_err = headers.index("err")
                i_st = headers.index("status")
                new_rows: list[tuple[str, ...]] = []
                for row in rows:
                    if row[i_st] == "p":
                        row = tuple(
                            "-" if i == i_err else c for i, c in enumerate(row)
                        )
                    new_rows.append(row)
                rows = new_rows
        elif "ref / test / err" in headers:
            drop = headers.index("ref / test / err")
            headers = tuple(h for i, h in enumerate(headers) if i != drop)
            rows = [tuple(c for i, c in enumerate(row) if i != drop) for row in rows]
        sliced.append({"title": tbl["title"], "headers": headers, "rows": rows})
    result = sliced
    return result


@beartype
class MdlEvlRes:
    data: EvalData
    status: ResultStatus
    res_print_mode: PrintMode
    check_rms_tol: float

    def __init__(
        self,
        data: EvalData,
        res_print_mode: PrintMode = PrintMode.Basic,
        check_rms_tol: float = 1e-3,
    ) -> None:
        self.data = data
        self.res_print_mode = res_print_mode
        self.check_rms_tol = check_rms_tol
        self.status = _eval_status(
            data.n_fail,
            data.raw,
            data.tol,
            check_rms_tol,
            n_unknown=len(data.na_items),
        )

    def __getitem__(self, key: str):
        result = self.data[key]
        return result

    def print(self, print_mode: PrintMode | None = None, *, invalid_only: bool = False) -> None:
        mode = self.res_print_mode if print_mode is None else print_mode
        if mode == PrintMode.none:
            return
        if mode == PrintMode.Verdict:
            print(
                f"Evaluate Run Record: "
                f"{_eval_verdict_text(self.data.n_fail, len(self.data.na_items))}"
            )
            return
        tables = _tables_for_mode(self.data.tables, mode)
        if invalid_only:
            tables = _invalid_tables(tables)
            if len(tables) == 0:
                return
        print_major_banner(
            "Evaluate Run Record",
            _banner_extra(self.data.tag, self.data.tol, self.data.n_fail, self.data.na_items),
        )
        for tbl in tables:
            title = str(tbl["title"])
            headers = tbl["headers"]
            rows = tbl["rows"]
            line = "-" * max(len(title), 80)
            print(line)
            print(title)
            if len(headers) == 0:
                continue
            table = format_ascii_table("", headers, rows)
            print(table)


class EvalStep:
    data: EvalData

    def __init__(self, data: EvalData) -> None:
        self.data = data

    def __getitem__(self, key: str):
        result = self.data[key]
        return result


@beartype
class MdlEvlSingleStepRes:
    data: EvalData
    status: ResultStatus
    res_print_mode: PrintMode
    check_rms_tol: float
    i_step: int

    def __init__(
        self,
        data: EvalData,
        res_print_mode: PrintMode = PrintMode.Basic,
        check_rms_tol: float = 1e-3,
    ) -> None:
        self.data = data
        self.res_print_mode = res_print_mode
        self.check_rms_tol = check_rms_tol
        self.i_step = 0 if data.i_step is None else int(data.i_step)
        if data.n_fail > 0:
            self.status = ResultStatus.Failed
        elif len(data.na_items) > 0:
            self.status = ResultStatus.Unknown
        else:
            self.status = ResultStatus.Passed

    def __getitem__(self, key: str):
        result = self.data[key]
        return result

    def print(self, print_mode: PrintMode | None = None, *, invalid_only: bool = False) -> None:
        mode = self.res_print_mode if print_mode is None else print_mode
        if mode == PrintMode.none:
            return
        if mode == PrintMode.Verdict:
            print(
                f"Evaluate Run Record in step {self.i_step}: "
                f"{_eval_verdict_text(self.data.n_fail, len(self.data.na_items))}"
            )
            return
        i_step = self.i_step
        tables = _tables_for_mode(self.data.step_tables, mode, step=True)
        if invalid_only:
            tables = _invalid_tables(tables)
            if len(tables) == 0:
                return
        print_major_banner(
            f"Evaluate Run Record in step {i_step}",
            _banner_extra(self.data.tag, self.data.tol, self.data.n_fail, self.data.na_items),
        )
        for tbl in tables:
            title = str(tbl["title"])
            headers = tbl["headers"]
            rows = tbl["rows"]
            line = "-" * max(len(title), 80)
            print(line)
            print(title)
            if len(headers) == 0:
                continue
            table = format_ascii_table("", headers, rows)
            print(table)


class MdlEvlEqSection:
    text: str
    text_full: str
    invalid: bool
    group: str

    def __init__(
        self,
        text: str,
        invalid: bool,
        group: str = "",
        text_full: str = "",
    ) -> None:
        self.text = text
        self.text_full = text if text_full == "" else text_full
        self.invalid = invalid
        self.group = group


@beartype
class MdlEvlEqSingleStepRes:
    i_step: int
    tag_ref: str
    tag_test: str
    note: str
    sections: list[MdlEvlEqSection]
    n_fail: int
    res_print_mode: PrintMode
    status: ResultStatus

    def __init__(
        self,
        i_step: int,
        tag_ref: str,
        tag_test: str,
        note: str,
        sections: list[MdlEvlEqSection],
        n_fail: int,
        res_print_mode: PrintMode = PrintMode.Basic,
    ) -> None:
        self.i_step = i_step
        self.tag_ref = tag_ref
        self.tag_test = tag_test
        self.note = note
        self.sections = sections
        self.n_fail = n_fail
        self.res_print_mode = res_print_mode
        if n_fail > 0:
            self.status = ResultStatus.Failed
        elif len(sections) == 0:
            self.status = ResultStatus.Unknown
        else:
            self.status = ResultStatus.Passed

    def print(self, print_mode: PrintMode | None = None, *, invalid_only: bool = False) -> None:
        mode = self.res_print_mode if print_mode is None else print_mode
        if mode == PrintMode.none:
            return
        if mode == PrintMode.Verdict:
            print(
                f"Evaluate Equations in step {self.i_step}: "
                f"{_eval_verdict_text(self.n_fail)}"
            )
            return
        if invalid_only and self.n_fail == 0:
            return
        shown = False
        prev_group = ""
        for section in self.sections:
            if invalid_only and not section.invalid:
                continue
            text = section.text_full if mode == PrintMode.Full else section.text
            if text.strip() == "":
                continue
            if not shown:
                print_major_banner(
                    f"Evaluate Equations in step {self.i_step}",
                    (
                        "-" * 82,
                        f"Reference Run Record Tag: {self.tag_ref}",
                        f"Test Run Record Tag: {self.tag_test}",
                        "-" * 82,
                        "Tolerance: 1e-06",
                        "-" * 82,
                        f"Verdict: {_eval_verdict_text(self.n_fail)}",
                    ),
                )
                if self.note != "":
                    print(self.note)
                shown = True
            if section.group != "" and section.group != prev_group:
                line = "-" * 88
                print(line)
                print(section.group)
                print(line)
                prev_group = section.group
            print(text, end="")
