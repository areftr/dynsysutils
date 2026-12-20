import numpy as np

from dynsysutils.datalib.signal import Signal, SignalBase, SignalBus
from beartype import beartype


_NUM_W = 10


def fmt_tol_num(v: float, tol: float, width: int = 0) -> str:
    x = float(v)
    if not np.isfinite(x):
        s = "nan"
    elif x == 0.0:
        s = "0."
    elif abs(x) <= float(tol):
        s = "~0."
    else:
        s = f"{x:.3e}"
    if width > 0:
        result = f"{s:>{width}}"
        return result
    return s


def fmt_rms_cell(rms: float, tol: float, orig_all_zero: bool) -> str:
    if orig_all_zero:
        result = "0. (originally)"
        return result
    result = fmt_tol_num(rms, tol)
    return result


def fmt_max_cell(maxerr: float, idx: int, tol: float, orig_all_zero: bool) -> str:
    if orig_all_zero:
        result = "-"
        return result
    s = fmt_tol_num(maxerr, tol)
    if abs(float(maxerr)) <= float(tol):
        result = s
        return result
    result = f"{s} [{idx}]"
    return result


def fmt_cmp_block(
    ref: np.ndarray,
    test: np.ndarray,
    err: np.ndarray,
    tol: float,
    names: tuple[str, str, str] = ("ref", "test", "err"),
) -> str:
    a = np.asarray(ref, dtype=np.float64).reshape(-1)
    b = np.asarray(test, dtype=np.float64).reshape(-1)
    e = np.asarray(err, dtype=np.float64).reshape(-1)
    n = int(max(a.size, b.size, e.size, 1))
    lines = [
        f"{'No.':>4} {names[0]:>{_NUM_W}} {names[1]:>{_NUM_W}} {names[2]:>{_NUM_W}}"
    ]
    for i in range(n):
        va = float(a[i]) if i < a.size else float("nan")
        vb = float(b[i]) if i < b.size else float("nan")
        ve = float(e[i]) if i < e.size else float("nan")
        lines.append(
            f"{i + 1:>4} {fmt_tol_num(va, tol, _NUM_W)} {fmt_tol_num(vb, tol, _NUM_W)} {fmt_tol_num(ve, tol, _NUM_W)}"
        )
    result = "\n".join(lines)
    return result


@beartype
def layout_flat_entries(layout: dict, prefix: str = "") -> list[tuple[str, tuple[int, ...]]]:
    """Depth-first (path, shape) list from a hierarchical layout dict."""
    entries: list[tuple[str, tuple[int, ...]]] = []
    for key, val in layout.items():
        path = f"{prefix}.{key}" if prefix else str(key)
        if isinstance(val, dict) and "shape" in val and "dtype" in val and len(val) <= 3:
            shape = tuple(int(s) for s in val["shape"])
            entries.append((path, shape))
        elif isinstance(val, dict):
            entries.extend(layout_flat_entries(val, prefix=path))
        else:
            raise TypeError(f"layout entry {path!r} has unsupported value type {type(val)}")
    return entries


@beartype
def layout_flat_size(layout: dict) -> int:
    total = 0
    for _path, shape in layout_flat_entries(layout):
        n = 1
        for s in shape:
            n *= int(s)
        total += n
    return total


@beartype
def pack_layout_values(layout: dict, values: dict[str, np.ndarray]) -> np.ndarray:
    """Pack path→ndarray values into one flat vector following layout order."""
    parts: list[np.ndarray] = []
    for path, shape in layout_flat_entries(layout):
        if path not in values:
            raise KeyError(f"pack_layout_values missing path {path!r}")
        arr = np.asarray(values[path], dtype=np.float64).reshape(shape)
        parts.append(arr.reshape(-1))
    if len(parts) == 0:
        result = np.zeros(0, dtype=np.float64)
        return result
    result = np.concatenate(parts)
    return result


@beartype
def unpack_layout_vector(layout: dict, flat: np.ndarray) -> dict[str, np.ndarray]:
    """Split a flat vector into path→ndarray using layout shapes."""
    flat_a = np.asarray(flat, dtype=np.float64).reshape(-1)
    out: dict[str, np.ndarray] = {}
    i = 0
    for path, shape in layout_flat_entries(layout):
        n = 1
        for s in shape:
            n *= int(s)
        chunk = flat_a[i : i + n]
        if chunk.size != n:
            raise ValueError(f"unpack_layout_vector short at {path!r}")
        out[path] = chunk.reshape(shape)
        i += n
    if i != flat_a.size:
        raise ValueError(f"unpack_layout_vector leftover {flat_a.size - i} elements")
    return out


@beartype
def assign_layout_to_bus(bus: SignalBus, values: dict[str, np.ndarray], i_step: int) -> None:
    """Write unpacked path values into a TimeSeriesBus / SignalBus at i_step."""
    for path, arr in values.items():
        sig = bus.get_sig(path)
        data = sig.data
        if data.ndim == 1 and len(sig.shape) == 0:
            data[i_step] = float(np.asarray(arr).reshape(()))
        else:
            data[i_step, ...] = np.asarray(arr, dtype=np.float64).reshape(sig.shape)


@beartype
def get_dictdata_from_bus(recdata: SignalBus, i_step: int) -> dict[str, np.ndarray | np.float64]:
    result: dict[str, np.ndarray | np.float64] = {}
    for leaf in sorted(leaf_signal_paths(recdata)):
        sig = get_sig_at_path(recdata, leaf)
        data = sig.data
        if len(sig.shape) == 0:
            result[leaf] = data[i_step]
        else:
            result[leaf] = data[i_step, ...]
    return result


@beartype
def signal_diff_stats(
    a: SignalBase,
    b: SignalBase,
    rtol: float | np.float64,
    atol: float | np.float64,
) -> tuple[float | None, float | None, int | None, bool, float | None, int | None]:
    if a.data is None and b.data is None:
        return None, None, None, True, None, None
    if a.data is None or b.data is None:
        return None, None, None, False, None, None
    if a.shape != b.shape or a.data.shape != b.data.shape:
        return None, None, None, False, None, None
    da = np.asarray(a.data, dtype=np.float64)
    db = np.asarray(b.data, dtype=np.float64)
    both_nan = np.isnan(da) & np.isnan(db)
    dlt = da - db
    dlt = np.where(both_nan, 0.0, dlt)
    abs_diff = np.abs(dlt)
    if abs_diff.size == 0:
        return 0.0, None, None, True, 0.0, 0
    sq = np.square(abs_diff)
    if not np.any(np.isfinite(sq)):
        rms = float("nan")
    else:
        with np.errstate(all="ignore"):
            rms = float(np.sqrt(np.nanmean(sq)))
        if not np.isfinite(rms):
            rms = float("nan")
    n_rows = int(da.shape[0]) if da.ndim >= 1 else 1
    if da.ndim <= 1:
        row_err = abs_diff.reshape(-1)
        row_ref = np.maximum(np.abs(da.reshape(-1)), np.abs(db.reshape(-1)))
        row_ref = np.where(np.isfinite(row_ref), row_ref, 0.0)
    else:
        flat = abs_diff.reshape(n_rows, -1)
        row_err = np.sqrt(np.nansum(np.square(flat), axis=1))
        fa = da.reshape(n_rows, -1)
        fb = db.reshape(n_rows, -1)
        na = np.sqrt(np.nansum(np.square(np.where(np.isnan(fa), 0.0, fa)), axis=1))
        nb = np.sqrt(np.nansum(np.square(np.where(np.isnan(fb), 0.0, fb)), axis=1))
        row_ref = np.maximum(na, nb)
    row_err = np.where(np.isfinite(row_err), row_err, np.inf)
    row_tol = np.maximum(float(atol), 1e-14) + float(rtol) * row_ref
    row_ok = row_err <= row_tol
    ok = bool(np.all(row_ok))
    if np.any(np.isfinite(row_err) & (row_err < np.inf)):
        finite_err = np.where(row_err < np.inf, row_err, -1.0)
        max_idx = int(np.argmax(finite_err))
        max_diff = float(row_err[max_idx])
        if not np.isfinite(max_diff) or max_diff == np.inf:
            max_diff = float("nan")
    else:
        max_idx = 0
        max_diff = float("nan")
    if ok:
        return rms, None, None, True, max_diff, max_idx
    bad_idxs = np.where(~row_ok)[0]
    first_idx = int(bad_idxs[0]) if bad_idxs.size > 0 else 0
    first_diff = float(row_err[first_idx])
    if not np.isfinite(first_diff) or first_diff == np.inf:
        first_diff = float("nan")
    return rms, first_diff, first_idx, False, max_diff, max_idx


@beartype
def leaf_signal_paths(bus: SignalBus, prefix: str = "") -> set[str]:
    paths: set[str] = set()
    for name in bus._sig_dict.keys():
        paths.add(f"{prefix}.{name}" if prefix else name)
    for name, sub in bus._bus_dict.items():
        sub_prefix = f"{prefix}.{name}" if prefix else name
        paths |= leaf_signal_paths(sub, sub_prefix)
    return paths


@beartype
def get_sig_at_path(bus: SignalBus, path: str) -> SignalBase | None:
    parts = path.split(".")
    cur: SignalBus = bus
    for i, part in enumerate(parts):
        if i == len(parts) - 1:
            if part in cur._sig_dict:
                return cur._sig_dict[part]
            return None
        if part not in cur._bus_dict:
            return None
        cur = cur._bus_dict[part]
    return None


@beartype
def signal_data_norm(sig: SignalBase) -> float:
    if sig.data is None:
        return 0.0
    arr = np.asarray(sig.data, dtype=np.float64)
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return 0.0
    result = float(np.linalg.norm(finite))
    return result


@beartype
def signal_unfilled(sig: SignalBase) -> bool:
    if sig.data is None:
        return True
    arr = np.asarray(sig.data, dtype=np.float64)
    if arr.size == 0:
        return True
    result = not bool(np.any(np.isfinite(arr)))
    return result


@beartype
def _series_row(data: np.ndarray, idx: int) -> np.ndarray:
    a = np.asarray(data, dtype=np.float64)
    if a.ndim <= 1:
        result = a.reshape(-1)[idx : idx + 1]
        return result
    result = a[idx].reshape(-1)
    return result


def collect_shared_rows(
    root_name: str,
    a: SignalBus,
    b: SignalBus,
    rtol: float | np.float64,
    atol: float | np.float64,
    rows: list[tuple[str, ...]],
    diffs: list[str],
    full: bool = False,
) -> None:
    a_paths = leaf_signal_paths(a)
    b_paths = leaf_signal_paths(b)
    for leaf in sorted(a_paths & b_paths):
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
        if ua and ub:
            row = (path, "unfilled", "NA", "NA")
            rows.append(row + ("NA",) if full else row)
            continue
        if ua or ub:
            side = "first" if ua else "second"
            row = (path, f"unfilled ({side})", "NA", "NA")
            rows.append(row + ("NA",) if full else row)
            diffs.append(path)
            continue
        rms, first_diff, first_idx, ok, max_diff, max_idx = signal_diff_stats(
            sig_a, sig_b, rtol, atol
        )
        if not ok:
            diffs.append(f"{path}.data" if rms is not None else path)
        if rms is None:
            if (
                sig_a.data is not None
                and sig_b.data is not None
                and (
                    sig_a.shape != sig_b.shape
                    or np.asarray(sig_a.data).shape != np.asarray(sig_b.data).shape
                )
            ):
                mark = "shape"
            else:
                mark = "n/a"
            row = (path, mark, "-", "-")
            rows.append(row + ("-",) if full else row)
            continue
        da = np.asarray(sig_a.data, dtype=np.float64)
        db = np.asarray(sig_b.data, dtype=np.float64)
        orig_all_zero = bool(np.all(da == 0.0) and np.all(db == 0.0))
        rms_s = fmt_rms_cell(float(rms), float(atol), orig_all_zero)
        vec_s = "-"
        if orig_all_zero:
            max_s = "-"
            first_s = "-"
        else:
            max_s = (
                fmt_max_cell(float(max_diff), int(max_idx), float(atol), False)
                if max_diff is not None and max_idx is not None and np.isfinite(max_diff)
                else "-"
            )
            first_s = "-"
            if not ok:
                if first_diff is not None and first_idx is not None and np.isfinite(first_diff):
                    first_s = f"{fmt_tol_num(first_diff, float(atol))} [{first_idx}]"
                    if full:
                        ref = _series_row(da, int(first_idx))
                        test = _series_row(db, int(first_idx))
                        vec_s = fmt_cmp_block(ref, test, ref - test, float(atol))
        row = (path, rms_s, max_s, first_s)
        rows.append(row + (vec_s,) if full else row)


@beartype
def bag_path_sets(
    a_dict: dict[str, SignalBus],
    b_dict: dict[str, SignalBus],
) -> tuple[set[str], set[str]]:
    a_paths: set[str] = set()
    b_paths: set[str] = set()
    for name, bus in a_dict.items():
        leaves = leaf_signal_paths(bus)
        if len(leaves) == 0 or leaves == {name}:
            a_paths.add(name)
        else:
            a_paths |= {f"{name}.{leaf}" for leaf in leaves}
    for name, bus in b_dict.items():
        leaves = leaf_signal_paths(bus)
        if len(leaves) == 0 or leaves == {name}:
            b_paths.add(name)
        else:
            b_paths |= {f"{name}.{leaf}" for leaf in leaves}
    return a_paths, b_paths


@beartype
def compare_signal(
    path: str,
    a: SignalBase,
    b: SignalBase,
    rtol: float | np.float64,
    atol: float | np.float64,
    diffs: list[str],
) -> None:
    if a.shape != b.shape:
        diffs.append(f"{path}.shape")
        return
    if a.data is None and b.data is None:
        return
    if a.data is None or b.data is None:
        diffs.append(f"{path}.data")
        return
    if a.data.shape != b.data.shape:
        diffs.append(f"{path}.data.shape")
        return
    _, _, _, ok, _, _ = signal_diff_stats(a, b, rtol, atol)
    if not ok:
        diffs.append(f"{path}.data")


@beartype
def compare_bus(
    path: str,
    a: SignalBus,
    b: SignalBus,
    rtol: float | np.float64,
    atol: float | np.float64,
    diffs: list[str],
) -> None:
    a_sig_names: set[str] = set(a._sig_dict.keys())
    b_sig_names: set[str] = set(b._sig_dict.keys())
    for name in sorted(a_sig_names | b_sig_names):
        sub = f"{path}.{name}" if path else name
        if name not in a_sig_names or name not in b_sig_names:
            diffs.append(sub)
            continue
        compare_signal(sub, a._sig_dict[name], b._sig_dict[name], rtol, atol, diffs)
    a_bus_names: set[str] = set(a._bus_dict.keys())
    b_bus_names: set[str] = set(b._bus_dict.keys())
    for name in sorted(a_bus_names | b_bus_names):
        sub = f"{path}.{name}" if path else name
        if name not in a_bus_names or name not in b_bus_names:
            diffs.append(sub)
            continue
        compare_bus(sub, a._bus_dict[name], b._bus_dict[name], rtol, atol, diffs)


@beartype
def compare_store(
    store_name: str,
    a_dict: dict[str, SignalBus],
    b_dict: dict[str, SignalBus],
    rtol: float | np.float64,
    atol: float | np.float64,
    diffs: list[str],
) -> None:
    a_names: set[str] = set(a_dict.keys())
    b_names: set[str] = set(b_dict.keys())
    for name in sorted(a_names | b_names):
        path = f"{store_name}.{name}"
        if name not in a_names or name not in b_names:
            diffs.append(path)
            continue
        compare_bus(path, a_dict[name], b_dict[name], rtol, atol, diffs)


@beartype
def format_ascii_table(
    title: str,
    headers: tuple[str, ...],
    rows: list[tuple[str, ...]],
) -> str:
    n_col = len(headers)
    display_rows = list(rows) if len(rows) > 0 else [tuple(["(empty)"] + ["-"] * (n_col - 1))]
    head_split = [str(headers[j]).split("\n") for j in range(n_col)]
    split_rows: list[list[list[str]]] = []
    for row in display_rows:
        cells = [str(row[j]) if j < len(row) else "" for j in range(n_col)]
        split_rows.append([c.split("\n") for c in cells])
    widths = [max(len(line) for line in head_split[j]) for j in range(n_col)]
    for cells in split_rows:
        for j in range(n_col):
            widths[j] = max(widths[j], max((len(line) for line in cells[j]), default=0))
    outer = "+" + "+".join("=" * (w + 2) for w in widths) + "+"
    inner = "+" + "+".join("-" * (w + 2) for w in widths) + "+"
    lines: list[str] = []
    if title != "":
        lines.append(title)
    lines.append(outer)
    n_head = max(len(c) for c in head_split)
    for k in range(n_head):
        parts: list[str] = []
        for j in range(n_col):
            line = head_split[j][k] if k < len(head_split[j]) else ""
            parts.append(line.ljust(widths[j]))
        lines.append("| " + " | ".join(parts) + " |")
    lines.append(inner)
    for i_row, cells in enumerate(split_rows):
        n_lines = max(len(c) for c in cells)
        for k in range(n_lines):
            parts: list[str] = []
            for j in range(n_col):
                line = cells[j][k] if k < len(cells[j]) else ""
                parts.append(line.ljust(widths[j]))
            lines.append("| " + " | ".join(parts) + " |")
        if i_row < len(split_rows) - 1:
            lines.append(inner)
    lines.append(outer)
    result = "\n".join(lines)
    return result


@beartype
def print_major_banner(title: str, extra: tuple[str, ...] | None = None) -> None:
    lines = (title,) if extra is None else (title,) + extra
    width = max(36, max(len(s) for s in lines) + 4)
    bar = "#" * (width + 2)
    blank = "#" + " " * width + "#"
    print()
    print(bar)
    print(bar)
    print(blank)
    for s in lines:
        print("# " + s.ljust(width - 1) + "#")
    print(blank)
    print(bar)
    print(bar)
    print()


@beartype
def layout_only_counts(
    a_bags: dict[str, dict[str, SignalBus]],
    b_bags: dict[str, dict[str, SignalBus]],
) -> tuple[int, int]:
    n_ref = 0
    n_test = 0
    for bag in sorted(set(a_bags) | set(b_bags)):
        pa, pb = bag_path_sets(a_bags.get(bag, {}), b_bags.get(bag, {}))
        n_ref += len(pa - pb)
        n_test += len(pb - pa)
    return n_ref, n_test


@beartype
def compare_banner_extra(
    ref_tag: str,
    test_tag: str,
    atol: float | np.float64,
    rtol: float | np.float64,
    verdict_line: str,
) -> tuple[str, ...]:
    rule = "-" * 92
    if float(atol) == float(rtol):
        tol_s = str(atol)
    else:
        tol_s = f"atol={atol}, rtol={rtol}"
    extra = (
        rule,
        f"- Reference Run Record Tag  -->  {ref_tag}",
        f"- Test Run Record Tag       -->  {test_tag}",
        rule,
        f"Tolerance: {tol_s}",
        rule,
        f"Verdict: {verdict_line}",
    )
    return extra


@beartype
def print_section_rule() -> None:
    print()
    print("---------")


@beartype
def print_bag_table(
    bag: str,
    bag_i: int,
    bag_n: int,
    a_dict: dict[str, SignalBus],
    b_dict: dict[str, SignalBus],
    rtol: float | np.float64,
    atol: float | np.float64,
    full: bool = False,
) -> None:
    if bag == "plnt" or bag.endswith("_plant") or bag.endswith("_plnt"):
        print_section_rule()
    rows: list[tuple[str, ...]] = []
    dummy_diffs: list[str] = []
    a_names: set[str] = set(a_dict.keys())
    b_names: set[str] = set(b_dict.keys())
    for name in sorted(a_names & b_names):
        collect_shared_rows(
            name, a_dict[name], b_dict[name], rtol, atol, rows, dummy_diffs, full=full,
        )
    title = f"bag {bag}  [{bag_i}/{bag_n}]"
    n_bad = len(dummy_diffs)
    if len(rows) == 0:
        print(f"{title}: nothing to compare.")
    else:
        status = "valid" if n_bad == 0 else f"invalid  (n_diffs={n_bad})"
        headers = (
            "path",
            "||err|| rms",
            "max ||err|| [idx]",
            "first ||err|| [idx]",
        )
        if full:
            headers = headers + ("ref / test / err",)
        table = format_ascii_table(
            title=f"{title}: {status}",
            headers=headers,
            rows=rows,
        )
        print(table)
    _print_sensor_layout(a_dict, b_dict)


@beartype
def step_store_diffs(
    a_dict: dict[str, SignalBus],
    b_dict: dict[str, SignalBus],
    i_step: int,
    rtol: float | np.float64,
    atol: float | np.float64,
    diffs: list[str],
    store_name: str,
) -> None:
    a_names: set[str] = set(a_dict.keys())
    b_names: set[str] = set(b_dict.keys())
    for name in sorted(a_names | b_names):
        path = f"{store_name}.{name}"
        if name not in a_names or name not in b_names:
            diffs.append(path)
            continue
        bus_a = a_dict[name]
        bus_b = b_dict[name]
        leaves = leaf_signal_paths(bus_a) | leaf_signal_paths(bus_b)
        for leaf in sorted(leaves):
            sub = f"{path}.{leaf}" if leaf else path
            sig_a = get_sig_at_path(bus_a, leaf)
            sig_b = get_sig_at_path(bus_b, leaf)
            if sig_a is None or sig_b is None:
                diffs.append(sub)
                continue
            if signal_unfilled(sig_a) or signal_unfilled(sig_b):
                if signal_unfilled(sig_a) and signal_unfilled(sig_b):
                    continue
                diffs.append(sub)
                continue
            if sig_a.data is None or sig_b.data is None or sig_a.shape != sig_b.shape:
                diffs.append(sub)
                continue
            ref = _series_row(sig_a.data, i_step)
            test = _series_row(sig_b.data, i_step)
            if ref.shape != test.shape:
                diffs.append(sub)
                continue
            err = ref - test
            both_nan = np.isnan(ref) & np.isnan(test)
            err = np.where(both_nan, 0.0, err)
            err_n = float(np.sqrt(np.nansum(np.square(err))))
            ref_n = float(np.sqrt(np.nansum(np.square(np.where(np.isnan(ref), 0.0, ref)))))
            tst_n = float(np.sqrt(np.nansum(np.square(np.where(np.isnan(test), 0.0, test)))))
            row_tol = max(float(atol), 1e-14) + float(rtol) * max(ref_n, tst_n)
            if err_n > row_tol:
                diffs.append(sub)


@beartype
def print_bag_step_table(
    bag: str,
    bag_i: int,
    bag_n: int,
    a_dict: dict[str, SignalBus],
    b_dict: dict[str, SignalBus],
    i_step: int,
    rtol: float | np.float64,
    atol: float | np.float64,
    full: bool = False,
) -> None:
    if bag == "plnt" or bag.endswith("_plant") or bag.endswith("_plnt"):
        print_section_rule()
    rows: list[tuple[str, ...]] = []
    n_bad = 0
    a_names: set[str] = set(a_dict.keys())
    b_names: set[str] = set(b_dict.keys())
    for name in sorted(a_names & b_names):
        bus_a = a_dict[name]
        bus_b = b_dict[name]
        for leaf in sorted(leaf_signal_paths(bus_a) & leaf_signal_paths(bus_b)):
            path = f"{name}.{leaf}" if name else leaf
            sig_a = get_sig_at_path(bus_a, leaf)
            sig_b = get_sig_at_path(bus_b, leaf)
            if sig_a is None or sig_b is None:
                continue
            if signal_unfilled(sig_a) or signal_unfilled(sig_b):
                side = "first" if signal_unfilled(sig_a) else "second"
                if signal_unfilled(sig_a) and signal_unfilled(sig_b):
                    if full:
                        rows.append((path, "unfilled", "NA"))
                else:
                    rows.append((path, f"unfilled ({side})", "NA"))
                    n_bad += 1
                continue
            if sig_a.data is None or sig_b.data is None:
                rows.append((path, "n/a", "-"))
                n_bad += 1
                continue
            ref = _series_row(sig_a.data, i_step)
            test = _series_row(sig_b.data, i_step)
            err = ref - test
            both_nan = np.isnan(ref) & np.isnan(test)
            err = np.where(both_nan, 0.0, err)
            err_n = float(np.sqrt(np.nansum(np.square(err))))
            orig_all_zero = bool(np.all(ref == 0.0) and np.all(test == 0.0))
            if orig_all_zero:
                if full:
                    rows.append((path, "0. (originally)", "-"))
                continue
            ref_n = float(np.sqrt(np.nansum(np.square(np.where(np.isnan(ref), 0.0, ref)))))
            tst_n = float(np.sqrt(np.nansum(np.square(np.where(np.isnan(test), 0.0, test)))))
            row_tol = max(float(atol), 1e-14) + float(rtol) * max(ref_n, tst_n)
            norm_s = fmt_tol_num(err_n, float(atol))
            err_s = fmt_cmp_block(ref, test, err, float(atol), names=("self", "other", "err"))
            if err_n <= row_tol:
                if full:
                    rows.append((path, norm_s, err_s if ref.size > 1 else "-"))
                continue
            rows.append((path, norm_s, err_s))
            n_bad += 1
    title = f"bag {bag}  [{bag_i}/{bag_n}]  step={i_step}"
    shared = False
    for name in sorted(a_names & b_names):
        leaves = leaf_signal_paths(a_dict[name]) & leaf_signal_paths(b_dict[name])
        if len(leaves) > 0:
            shared = True
            break
    if not shared:
        print(f"{title}: nothing to compare.")
    elif n_bad == 0 and (not full or len(rows) == 0):
        print(f"{title}: valid")
    elif n_bad == 0:
        headers = (
            "path",
            f"||err|| [step={i_step}]",
            "err",
        )
        table = format_ascii_table(
            title=f"{title}: valid",
            headers=headers,
            rows=rows,
        )
        print(table)
    else:
        headers = (
            "path",
            f"||err|| [step={i_step}]",
            "err",
        )
        table = format_ascii_table(
            title=f"{title}: invalid  (n_diffs={n_bad})",
            headers=headers,
            rows=rows,
        )
        print(table)
    _print_sensor_layout(a_dict, b_dict)


@beartype
def _print_sensor_layout(
    a_dict: dict[str, SignalBus],
    b_dict: dict[str, SignalBus],
) -> None:
    a_paths, b_paths = bag_path_sets(a_dict, b_dict)
    only_first = sorted(a_paths - b_paths)
    only_second = sorted(b_paths - a_paths)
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
    print()


@beartype
def print_sensor_table(bag: str, paths: list[str]) -> None:
    rows: list[tuple[str, str, str]] = [(p, "-", "-") for p in paths]
    table = format_ascii_table(
        title=f"sensors bag={bag}  (n={len(paths)})",
        headers=("path", "", ""),
        rows=rows if len(rows) > 0 else [("(none)", "-", "-")],
    )
    print(table)
