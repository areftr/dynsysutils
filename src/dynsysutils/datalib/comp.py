import numpy as np

from dynsysutils.datalib.signal import SignalBus
from dynsysutils.datalib.utils.runrec_utils import (
    bag_path_sets,
    collect_shared_rows,
    compare_banner_extra,
    compare_store,
    format_ascii_table,
    get_sig_at_path,
    leaf_signal_paths,
    layout_only_counts,
    print_major_banner,
    signal_diff_stats,
    signal_unfilled,
    fmt_cmp_block,
    fmt_tol_num,
    _series_row,
)
from dynsysutils.enums import PrintMode, ResultStatus
from beartype import beartype


class CompPathRow:
    path: str
    rms: np.float64 | None
    max_err: np.float64 | None
    max_idx: int | None
    first_err: np.float64 | None
    first_idx: int | None
    ok: bool
    unfilled: bool
    status: ResultStatus

    def __init__(
        self,
        path: str,
        rms: np.float64 | None,
        max_err: np.float64 | None,
        max_idx: int | None,
        first_err: np.float64 | None,
        first_idx: int | None,
        ok: bool,
        unfilled: bool,
        status: ResultStatus = ResultStatus.Unknown,
    ) -> None:
        self.path = path
        self.rms = rms
        self.max_err = max_err
        self.max_idx = max_idx
        self.first_err = first_err
        self.first_idx = first_idx
        self.ok = ok
        self.unfilled = unfilled
        self.status = status


class CompBagData:
    name: str
    bag_i: int
    bag_n: int
    n_bad: int
    n_failed: int
    n_merely_passed: int
    n_unknown: int
    status: ResultStatus
    rows: list[tuple[str, ...]]
    headers: tuple[str, ...]
    only_first: list[str]
    only_second: list[str]
    paths: dict[str, CompPathRow]
    is_plnt_section: bool

    def __init__(self) -> None:
        self.name = ""
        self.bag_i = 0
        self.bag_n = 0
        self.n_bad = 0
        self.n_failed = 0
        self.n_merely_passed = 0
        self.n_unknown = 0
        self.status = ResultStatus.Unknown
        self.rows = []
        self.headers = ()
        self.only_first = []
        self.only_second = []
        self.paths = {}
        self.is_plnt_section = False


class CompData:
    diffs: list[str]
    bags: dict[str, CompBagData]
    case: str
    other_case: str
    atol: np.float64
    rtol: np.float64
    n_only_ref: int
    n_only_test: int
    n_failed: int
    n_merely_passed: int
    n_unknown: int
    check_rms_tol: np.float64

    def __init__(self) -> None:
        self.diffs = []
        self.bags = {}
        self.case = "self"
        self.other_case = "other"
        self.atol = np.float64(1e-6)
        self.rtol = np.float64(1e-6)
        self.n_only_ref = 0
        self.n_only_test = 0
        self.n_failed = 0
        self.n_merely_passed = 0
        self.n_unknown = 0
        self.check_rms_tol = np.float64(1e-3)

    def path(self, spec: str) -> CompPathRow:
        for bag in self.bags.values():
            if spec in bag.paths:
                result = bag.paths[spec]
                return result
        raise KeyError(spec)


class CompStepPathRow:
    path: str
    err_n: np.float64 | None
    ok: bool
    unfilled: bool
    status: ResultStatus

    def __init__(
        self,
        path: str,
        err_n: np.float64 | None,
        ok: bool,
        unfilled: bool,
        status: ResultStatus = ResultStatus.Unknown,
    ) -> None:
        self.path = path
        self.err_n = err_n
        self.ok = ok
        self.unfilled = unfilled
        self.status = status


class CompStepBagData:
    name: str
    bag_i: int
    bag_n: int
    n_bad: int
    n_failed: int
    n_unknown: int
    status: ResultStatus
    rows: list[tuple[str, ...]]
    headers: tuple[str, ...]
    only_first: list[str]
    only_second: list[str]
    paths: dict[str, CompStepPathRow]
    shared: bool
    is_plnt_section: bool

    def __init__(self) -> None:
        self.name = ""
        self.bag_i = 0
        self.bag_n = 0
        self.n_bad = 0
        self.n_failed = 0
        self.n_unknown = 0
        self.status = ResultStatus.Unknown
        self.rows = []
        self.headers = ()
        self.only_first = []
        self.only_second = []
        self.paths = {}
        self.shared = False
        self.is_plnt_section = False


class CompStepData:
    diffs: list[str]
    bags: dict[str, CompStepBagData]
    i_step: int
    case: str
    other_case: str
    atol: np.float64
    rtol: np.float64
    n_only_ref: int
    n_only_test: int
    n_failed: int
    n_unknown: int
    check_rms_tol: np.float64

    def __init__(self) -> None:
        self.diffs = []
        self.bags = {}
        self.i_step = 0
        self.case = "self"
        self.other_case = "other"
        self.atol = np.float64(1e-6)
        self.rtol = np.float64(1e-6)
        self.n_only_ref = 0
        self.n_only_test = 0
        self.n_failed = 0
        self.n_unknown = 0
        self.check_rms_tol = np.float64(1e-3)

    def path(self, spec: str) -> CompStepPathRow:
        for bag in self.bags.values():
            if spec in bag.paths:
                result = bag.paths[spec]
                return result
        raise KeyError(spec)


def _status_from_counts(
    n_failed: int,
    n_passed: int,
    n_merely_passed: int,
    n_unknown: int,
    allow_merely: bool,
) -> ResultStatus:
    if n_failed > 0:
        result = ResultStatus.Failed
        return result
    if allow_merely and n_merely_passed > 0:
        result = ResultStatus.MerelyPassed
        return result
    if n_passed > 0:
        result = ResultStatus.Passed
        return result
    if n_unknown > 0:
        result = ResultStatus.Unknown
        return result
    result = ResultStatus.Passed
    return result


def status_cell(status: ResultStatus) -> str:
    if status == ResultStatus.Passed:
        result = "p"
        return result
    if status == ResultStatus.Failed:
        result = "FAILED"
        return result
    if status == ResultStatus.MerelyPassed:
        result = "merely p"
        return result
    result = "unknown"
    return result


def _drop_col(
    headers: tuple[str, ...],
    rows: list[tuple[str, ...]],
    name: str,
) -> tuple[tuple[str, ...], list[tuple[str, ...]]]:
    if name not in headers:
        result = (headers, rows)
        return result
    drop = headers.index(name)
    headers = tuple(h for i, h in enumerate(headers) if i != drop)
    rows = [tuple(c for i, c in enumerate(row) if i != drop) for row in rows]
    result = (headers, rows)
    return result


def _with_status_and_no(
    headers: tuple[str, ...],
    rows: list[tuple[str, ...]],
    paths: dict,
) -> tuple[tuple[str, ...], list[tuple[str, ...]]]:
    new_rows: list[tuple[str, ...]] = []
    for i, row in enumerate(rows, start=1):
        path = row[0]
        if path in paths:
            st = status_cell(paths[path].status)
        else:
            st = "unknown"
        new_rows.append((str(i),) + row + (st,))
    result = (("No.",) + headers + ("status",), new_rows)
    return result


def _bag_empty(n_failed: int, n_unknown: int, n_rows: int) -> bool:
    result = n_failed == 0 and n_unknown == 0 and n_rows == 0
    return result


def _step_err_for_mode(
    mode: PrintMode,
    rows: list[tuple[str, ...]],
    paths: dict,
) -> list[tuple[str, ...]]:
    if mode == PrintMode.Full:
        result = rows
        return result
    new_rows: list[tuple[str, ...]] = []
    for row in rows:
        path = row[0]
        if path in paths:
            st = paths[path].status
        else:
            st = ResultStatus.Unknown
        if st == ResultStatus.Passed and len(row) > 2:
            new_rows.append((row[0], row[1], "-"))
        else:
            new_rows.append(row)
    result = new_rows
    return result


def _verdict_line(
    status: ResultStatus,
    n_failed: int,
    n_unknown: int,
    n_only_first: int,
    n_only_second: int,
    n_merely_passed: int | None = None,
) -> str:
    if n_merely_passed is None:
        result = (
            f"{status.name}  (n_failed={n_failed}, n_unknown={n_unknown}, "
            f"only_first={n_only_first}, only_second={n_only_second})"
        )
        return result
    result = (
        f"{status.name}  (n_failed={n_failed}, n_merely_passed={n_merely_passed},"
        f"n_unknown={n_unknown}, only_first={n_only_first}, only_second={n_only_second})"
    )
    return result


def _compare_path_status(
    ok_max: bool,
    rms: np.float64 | None,
    check_rms_tol: np.float64,
    unfilled: bool,
) -> ResultStatus:
    if unfilled:
        result = ResultStatus.Unknown
        return result
    if ok_max:
        result = ResultStatus.Passed
        return result
    if rms is not None and float(rms) < float(check_rms_tol):
        result = ResultStatus.MerelyPassed
        return result
    result = ResultStatus.Failed
    return result


def _print_layout(only_first: list[str], only_second: list[str]) -> None:
    if len(only_first) == 0 and len(only_second) == 0:
        print("sensor layout is equal.")
    else:
        print(f"only in first ({len(only_first)}):")
        if len(only_first) == 0:
            print("  (none)")
        else:
            for p in only_first:
                print(f"  {p}")
        print(f"only in second ({len(only_second)}):")
        if len(only_second) == 0:
            print("  (none)")
        else:
            for p in only_second:
                print(f"  {p}")


@beartype
class CompRes:
    data: CompData
    status: ResultStatus
    res_print_mode: PrintMode

    def __init__(
        self,
        data: CompData,
        res_print_mode: PrintMode = PrintMode.Basic,
    ) -> None:
        self.data = data
        self.res_print_mode = res_print_mode
        n_failed = 0
        n_merely = 0
        n_passed = 0
        n_unknown = 0
        for bag in data.bags.values():
            n_failed = n_failed + bag.n_failed
            n_merely = n_merely + bag.n_merely_passed
            n_unknown = n_unknown + bag.n_unknown
            for row in bag.paths.values():
                if row.status == ResultStatus.Passed:
                    n_passed = n_passed + 1
        data.n_failed = n_failed
        data.n_merely_passed = n_merely
        data.n_unknown = n_unknown
        self.status = _status_from_counts(n_failed, n_passed, n_merely, n_unknown, True)

    def print(self, print_mode: PrintMode | None = None, *, invalid_only: bool = False) -> None:
        mode = self.res_print_mode if print_mode is None else print_mode
        if mode == PrintMode.none:
            return
        vline = _verdict_line(
            self.status,
            self.data.n_failed,
            self.data.n_unknown,
            self.data.n_only_ref,
            self.data.n_only_test,
            n_merely_passed=self.data.n_merely_passed,
        )
        if mode == PrintMode.Verdict:
            print(f"Compare Run Record: {vline}")
            return
        if invalid_only:
            if (
                self.data.n_failed == 0
                and self.data.n_unknown == 0
                and self.data.n_only_ref == 0
                and self.data.n_only_test == 0
            ):
                return
        print_major_banner(
            "Compare Run Record",
            compare_banner_extra(
                self.data.case,
                self.data.other_case,
                self.data.atol,
                self.data.rtol,
                vline,
            ),
        )
        show = (ResultStatus.Failed, ResultStatus.Unknown)
        first_bag = True
        for bag in self.data.bags.values():
            rows = bag.rows
            if invalid_only:
                bad_paths = {p.path for p in bag.paths.values() if p.status in show}
                rows = [row for row in bag.rows if row[0] in bad_paths]
                if len(rows) == 0 and len(bag.only_first) == 0 and len(bag.only_second) == 0:
                    continue
            if not first_bag:
                print()
                print()
            first_bag = False
            empty = _bag_empty(bag.n_failed, bag.n_unknown, len(bag.rows))
            if empty:
                title = f"bag {bag.name}  [{bag.bag_i}/{bag.bag_n}]: Passed  (nothing)"
            else:
                bag_line = _verdict_line(
                    bag.status,
                    bag.n_failed,
                    bag.n_unknown,
                    len(bag.only_first),
                    len(bag.only_second),
                    n_merely_passed=bag.n_merely_passed,
                )
                title = f"bag {bag.name}  [{bag.bag_i}/{bag.bag_n}]: {bag_line}"
            print(title)
            _print_layout(bag.only_first, bag.only_second)
            if empty or len(rows) == 0:
                continue
            headers = bag.headers
            if mode != PrintMode.Full:
                headers, rows = _drop_col(headers, rows, "ref / test / err")
            headers, rows = _with_status_and_no(headers, rows, bag.paths)
            table = format_ascii_table(
                title="",
                headers=headers,
                rows=rows,
            )
            print(table)


@beartype
class CompStepRes:
    data: CompStepData
    status: ResultStatus
    res_print_mode: PrintMode
    i_step: int

    def __init__(
        self,
        data: CompStepData,
        res_print_mode: PrintMode = PrintMode.Basic,
    ) -> None:
        self.data = data
        self.res_print_mode = res_print_mode
        self.i_step = data.i_step
        n_failed = 0
        n_passed = 0
        n_unknown = 0
        for bag in data.bags.values():
            n_failed = n_failed + bag.n_failed
            n_unknown = n_unknown + bag.n_unknown
            for row in bag.paths.values():
                if row.status == ResultStatus.Passed:
                    n_passed = n_passed + 1
        data.n_failed = n_failed
        data.n_unknown = n_unknown
        self.status = _status_from_counts(n_failed, n_passed, 0, n_unknown, False)

    def print(self, print_mode: PrintMode | None = None, *, invalid_only: bool = False) -> None:
        mode = self.res_print_mode if print_mode is None else print_mode
        if mode == PrintMode.none:
            return
        vline = _verdict_line(
            self.status,
            self.data.n_failed,
            self.data.n_unknown,
            self.data.n_only_ref,
            self.data.n_only_test,
        )
        if mode == PrintMode.Verdict:
            print(f"Compare Run Record in step {self.data.i_step}: {vline}")
            return
        if invalid_only:
            if (
                self.data.n_failed == 0
                and self.data.n_unknown == 0
                and self.data.n_only_ref == 0
                and self.data.n_only_test == 0
            ):
                return
        print_major_banner(
            f"Compare Run Record in step {self.data.i_step}",
            compare_banner_extra(
                self.data.case,
                self.data.other_case,
                self.data.atol,
                self.data.rtol,
                vline,
            ),
        )
        i_step = self.data.i_step
        show = (ResultStatus.Failed, ResultStatus.Unknown)
        first_bag = True
        for bag in self.data.bags.values():
            rows = bag.rows
            if invalid_only:
                bad_paths = {p.path for p in bag.paths.values() if p.status in show}
                rows = [row for row in bag.rows if row[0] in bad_paths]
                if len(rows) == 0 and len(bag.only_first) == 0 and len(bag.only_second) == 0:
                    continue
            if not first_bag:
                print()
                print()
            first_bag = False
            empty = _bag_empty(bag.n_failed, bag.n_unknown, len(bag.rows))
            if empty:
                title = (
                    f"bag {bag.name}  [{bag.bag_i}/{bag.bag_n}]  "
                    f"step={i_step}: Passed  (nothing)"
                )
            else:
                bag_line = _verdict_line(
                    bag.status,
                    bag.n_failed,
                    bag.n_unknown,
                    len(bag.only_first),
                    len(bag.only_second),
                )
                title = f"bag {bag.name}  [{bag.bag_i}/{bag.bag_n}]  step={i_step}: {bag_line}"
            print(title)
            _print_layout(bag.only_first, bag.only_second)
            if empty or len(rows) == 0:
                continue
            rows = _step_err_for_mode(mode, rows, bag.paths)
            headers, rows = _with_status_and_no(bag.headers, rows, bag.paths)
            table = format_ascii_table(
                title="",
                headers=headers,
                rows=rows,
            )
            print(table)


def fill_comp_data(
    self_rec,
    other_rec,
    rtol: float | np.float64,
    atol: float | np.float64,
    case: str,
    other_case: str,
    full: bool,
) -> CompData:
    data = CompData()
    data.atol = np.float64(atol)
    data.rtol = np.float64(rtol)
    data.case = case
    data.other_case = other_case
    diffs: list[str] = []
    if self_rec.N != other_rec.N:
        diffs.append("N")
    if self_rec.timespan is None and other_rec.timespan is None:
        pass
    elif self_rec.timespan is None or other_rec.timespan is None:
        diffs.append("timespan")
    elif self_rec.timespan.shape != other_rec.timespan.shape:
        diffs.append("timespan.shape")
    elif not np.allclose(
        self_rec.timespan, other_rec.timespan, rtol=rtol, atol=atol, equal_nan=True
    ):
        diffs.append("timespan")
    for bag in sorted(set(self_rec.bag_dict) | set(other_rec.bag_dict)):
        a = self_rec.bag_dict.get(bag, {})
        b = other_rec.bag_dict.get(bag, {})
        compare_store(bag, a, b, rtol, atol, diffs)
    data.diffs = diffs
    data.n_only_ref, data.n_only_test = layout_only_counts(
        self_rec.bag_dict, other_rec.bag_dict
    )
    bags_shared = sorted(set(self_rec.bag_dict) & set(other_rec.bag_dict))
    bag_n = len(bags_shared)
    headers = (
        "path",
        "||err|| rms",
        "max ||err|| [idx]",
        "first ||err|| [idx]",
    )
    if full:
        headers = headers + ("ref / test / err",)
    for bag_i, bag in enumerate(bags_shared, start=1):
        a_dict = self_rec.bag_dict.get(bag, {})
        b_dict = other_rec.bag_dict.get(bag, {})
        bag_data = CompBagData()
        bag_data.name = bag
        bag_data.bag_i = bag_i
        bag_data.bag_n = bag_n
        bag_data.headers = headers
        bag_data.is_plnt_section = (
            bag == "plnt" or bag.endswith("_plant") or bag.endswith("_plnt")
        )
        dummy_diffs: list[str] = []
        rows: list[tuple[str, ...]] = []
        a_names: set[str] = set(a_dict.keys())
        b_names: set[str] = set(b_dict.keys())
        for name in sorted(a_names & b_names):
            collect_shared_rows(
                name, a_dict[name], b_dict[name], rtol, atol, rows, dummy_diffs, full=full
            )
            _fill_comp_paths(
                bag_data.paths,
                name,
                a_dict[name],
                b_dict[name],
                rtol,
                atol,
                data.check_rms_tol,
            )
        bag_data.rows = rows
        bag_data.n_bad = len(dummy_diffs)
        n_failed = 0
        n_merely = 0
        n_passed = 0
        n_unknown = 0
        for prow in bag_data.paths.values():
            if prow.status == ResultStatus.Failed:
                n_failed = n_failed + 1
            elif prow.status == ResultStatus.MerelyPassed:
                n_merely = n_merely + 1
            elif prow.status == ResultStatus.Passed:
                n_passed = n_passed + 1
            else:
                n_unknown = n_unknown + 1
        pa, pb = bag_path_sets(a_dict, b_dict)
        bag_data.only_first = sorted(pa - pb)
        bag_data.only_second = sorted(pb - pa)
        n_unknown = n_unknown + len(bag_data.only_first) + len(bag_data.only_second)
        bag_data.n_failed = n_failed
        bag_data.n_merely_passed = n_merely
        bag_data.n_unknown = n_unknown
        bag_data.status = _status_from_counts(n_failed, n_passed, n_merely, n_unknown, True)
        data.bags[bag] = bag_data
    return data


def _fill_comp_paths(
    store: dict[str, CompPathRow],
    root_name: str,
    a: SignalBus,
    b: SignalBus,
    rtol: float | np.float64,
    atol: float | np.float64,
    check_rms_tol: np.float64,
) -> None:
    for leaf in sorted(leaf_signal_paths(a) & leaf_signal_paths(b)):
        if root_name and leaf == root_name:
            path = leaf
        else:
            path = f"{root_name}.{leaf}" if root_name else leaf
        sig_a = get_sig_at_path(a, leaf)
        sig_b = get_sig_at_path(b, leaf)
        if sig_a is None or sig_b is None:
            continue
        ua = signal_unfilled(sig_a)
        ub = signal_unfilled(sig_b)
        if ua or ub:
            store[path] = CompPathRow(
                path,
                None,
                None,
                None,
                None,
                None,
                False,
                True,
                ResultStatus.Unknown,
            )
            continue
        rms, first_diff, first_idx, ok, max_diff, max_idx = signal_diff_stats(
            sig_a, sig_b, rtol, atol
        )
        rms_v = None if rms is None else np.float64(rms)
        st = _compare_path_status(bool(ok), rms_v, check_rms_tol, False)
        store[path] = CompPathRow(
            path,
            rms_v,
            None if max_diff is None else np.float64(max_diff),
            max_idx,
            None if first_diff is None else np.float64(first_diff),
            first_idx,
            bool(ok),
            False,
            st,
        )


def fill_comp_step_data(
    self_rec,
    other_rec,
    i_step: int,
    rtol: float | np.float64,
    atol: float | np.float64,
    case: str,
    other_case: str,
    full: bool,
) -> CompStepData:
    from dynsysutils.datalib.utils.runrec_utils import step_store_diffs

    _ = full
    data = CompStepData()
    data.i_step = i_step
    data.atol = np.float64(atol)
    data.rtol = np.float64(rtol)
    data.case = case
    data.other_case = other_case
    diffs: list[str] = []
    for bag in sorted(set(self_rec.bag_dict) | set(other_rec.bag_dict)):
        a = self_rec.bag_dict.get(bag, {})
        b = other_rec.bag_dict.get(bag, {})
        step_store_diffs(a, b, i_step, rtol, atol, diffs, bag)
    data.diffs = diffs
    data.n_only_ref, data.n_only_test = layout_only_counts(
        self_rec.bag_dict, other_rec.bag_dict
    )
    bags_shared = sorted(set(self_rec.bag_dict) & set(other_rec.bag_dict))
    bag_n = len(bags_shared)
    headers = (
        "path",
        f"||err|| [step={i_step}]",
        "err",
    )
    for bag_i, bag in enumerate(bags_shared, start=1):
        a_dict = self_rec.bag_dict.get(bag, {})
        b_dict = other_rec.bag_dict.get(bag, {})
        bag_data = CompStepBagData()
        bag_data.name = bag
        bag_data.bag_i = bag_i
        bag_data.bag_n = bag_n
        bag_data.headers = headers
        bag_data.is_plnt_section = (
            bag == "plnt" or bag.endswith("_plant") or bag.endswith("_plnt")
        )
        rows, n_bad, paths, shared = _collect_step_rows(
            a_dict, b_dict, i_step, rtol, atol, True
        )
        bag_data.rows = rows
        bag_data.n_bad = n_bad
        bag_data.paths = paths
        bag_data.shared = shared
        n_failed = 0
        n_passed = 0
        n_unknown = 0
        for prow in paths.values():
            if prow.status == ResultStatus.Failed:
                n_failed = n_failed + 1
            elif prow.status == ResultStatus.Passed:
                n_passed = n_passed + 1
            else:
                n_unknown = n_unknown + 1
        pa, pb = bag_path_sets(a_dict, b_dict)
        bag_data.only_first = sorted(pa - pb)
        bag_data.only_second = sorted(pb - pa)
        n_unknown = n_unknown + len(bag_data.only_first) + len(bag_data.only_second)
        bag_data.n_failed = n_failed
        bag_data.n_unknown = n_unknown
        bag_data.status = _status_from_counts(n_failed, n_passed, 0, n_unknown, False)
        data.bags[bag] = bag_data
    return data


def _collect_step_rows(
    a_dict: dict[str, SignalBus],
    b_dict: dict[str, SignalBus],
    i_step: int,
    rtol: float | np.float64,
    atol: float | np.float64,
    full: bool,
) -> tuple[list[tuple[str, ...]], int, dict[str, CompStepPathRow], bool]:
    _ = full
    rows: list[tuple[str, ...]] = []
    n_bad = 0
    paths: dict[str, CompStepPathRow] = {}
    a_names: set[str] = set(a_dict.keys())
    b_names: set[str] = set(b_dict.keys())
    shared = False
    for name in sorted(a_names & b_names):
        bus_a = a_dict[name]
        bus_b = b_dict[name]
        leaves = leaf_signal_paths(bus_a) & leaf_signal_paths(bus_b)
        if len(leaves) > 0:
            shared = True
        for leaf in sorted(leaves):
            path = f"{name}.{leaf}" if name else leaf
            sig_a = get_sig_at_path(bus_a, leaf)
            sig_b = get_sig_at_path(bus_b, leaf)
            if sig_a is None or sig_b is None:
                continue
            if signal_unfilled(sig_a) or signal_unfilled(sig_b):
                side = "first" if signal_unfilled(sig_a) else "second"
                both = signal_unfilled(sig_a) and signal_unfilled(sig_b)
                paths[path] = CompStepPathRow(
                    path, None, False, True, ResultStatus.Unknown
                )
                if both:
                    rows.append((path, "unfilled", "NA"))
                else:
                    rows.append((path, f"unfilled ({side})", "NA"))
                continue
            if sig_a.data is None or sig_b.data is None:
                rows.append((path, "n/a", "-"))
                n_bad += 1
                paths[path] = CompStepPathRow(
                    path, None, False, False, ResultStatus.Unknown
                )
                continue
            ref = _series_row(sig_a.data, i_step)
            test = _series_row(sig_b.data, i_step)
            err = ref - test
            both_nan = np.isnan(ref) & np.isnan(test)
            err = np.where(both_nan, 0.0, err)
            err_n = float(np.sqrt(np.nansum(np.square(err))))
            orig_all_zero = bool(np.all(ref == 0.0) and np.all(test == 0.0))
            if orig_all_zero:
                paths[path] = CompStepPathRow(
                    path, np.float64(0.0), True, False, ResultStatus.Passed
                )
                rows.append((path, "0. (originally)", "-"))
                continue
            ref_n = float(np.sqrt(np.nansum(np.square(np.where(np.isnan(ref), 0.0, ref)))))
            tst_n = float(np.sqrt(np.nansum(np.square(np.where(np.isnan(test), 0.0, test)))))
            row_tol = max(float(atol), 1e-14) + float(rtol) * max(ref_n, tst_n)
            norm_s = fmt_tol_num(err_n, float(atol))
            err_s = fmt_cmp_block(ref, test, err, float(atol), names=("self", "other", "err"))
            ok = err_n <= row_tol
            st = ResultStatus.Passed if ok else ResultStatus.Failed
            paths[path] = CompStepPathRow(path, np.float64(err_n), ok, False, st)
            if ok:
                rows.append((path, norm_s, err_s if ref.size > 1 else "-"))
                continue
            rows.append((path, norm_s, err_s))
            n_bad += 1
    result = (rows, n_bad, paths, shared)
    return result
