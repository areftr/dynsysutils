from __future__ import annotations

import numpy as np

from dynsysutils.signals.signal import Signal, SignalBus
from dynsysutils.signals.timeseries import TimeSeriesBus


class RunRecord:
    _plnt_bag_list: list[TimeSeriesBus]
    _plnt_bag_dict: dict[str, TimeSeriesBus]
    _sys_bag_list: list[TimeSeriesBus]
    _sys_bag_dict: dict[str, TimeSeriesBus]
    _ctrl_bag_list: list[TimeSeriesBus]
    _ctrl_bag_dict: dict[str, TimeSeriesBus]
    _req_bag_list: list[TimeSeriesBus]
    _req_bag_dict: dict[str, TimeSeriesBus]
    timespan: np.ndarray | None
    N: int

    def __init__(self) -> None:
        self._plnt_bag_list = []
        self._plnt_bag_dict = {}
        self._sys_bag_list = []
        self._sys_bag_dict = {}
        self._ctrl_bag_list = []
        self._ctrl_bag_dict = {}
        self._req_bag_list = []
        self._req_bag_dict = {}
        self.timespan = None
        self.N = 0

    @property
    def plnt(self) -> dict[str, TimeSeriesBus]:
        return self._plnt_bag_dict

    @property
    def sys(self) -> dict[str, TimeSeriesBus]:
        return self._sys_bag_dict

    @property
    def ctrl(self) -> dict[str, TimeSeriesBus]:
        return self._ctrl_bag_dict

    @property
    def req(self) -> dict[str, TimeSeriesBus]:
        return self._req_bag_dict

    def add_plnt_recorder(self, rec: TimeSeriesBus) -> None:
        self._plnt_bag_list.append(rec)
        self._plnt_bag_dict[rec.name] = rec

    def add_sys_recorder(self, rec: TimeSeriesBus) -> None:
        self._sys_bag_list.append(rec)
        self._sys_bag_dict[rec.name] = rec

    def add_ctrl_recorder(self, rec: TimeSeriesBus) -> None:
        self._ctrl_bag_list.append(rec)
        self._ctrl_bag_dict[rec.name] = rec

    def add_req_recorder(self, rec: TimeSeriesBus) -> None:
        self._req_bag_list.append(rec)
        self._req_bag_dict[rec.name] = rec

    def allocate(self, N: int) -> None:
        self.N = N
        self.timespan = np.full((N,), np.nan, dtype=np.float64)
        for rec in self._plnt_bag_list:
            rec.allocate(N)
        for rec in self._sys_bag_list:
            rec.allocate(N)
        for rec in self._ctrl_bag_list:
            rec.allocate(N)
        for rec in self._req_bag_list:
            rec.allocate(N)

    def _compare_signal(
        self,
        path: str,
        a: Signal,
        b: Signal,
        rtol: float,
        atol: float,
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
        if not np.allclose(a.data, b.data, rtol=rtol, atol=atol, equal_nan=True):
            diffs.append(f"{path}.data")

    def _compare_bus(
        self,
        path: str,
        a: SignalBus,
        b: SignalBus,
        rtol: float,
        atol: float,
        diffs: list[str],
    ) -> None:
        a_sig_names: set[str] = set(a._sig_dict.keys())
        b_sig_names: set[str] = set(b._sig_dict.keys())
        for name in sorted(a_sig_names | b_sig_names):
            sub = f"{path}.{name}" if path else name
            if name not in a_sig_names or name not in b_sig_names:
                diffs.append(sub)
                continue
            self._compare_signal(sub, a._sig_dict[name], b._sig_dict[name], rtol, atol, diffs)
        a_bus_names: set[str] = set(a._bus_dict.keys())
        b_bus_names: set[str] = set(b._bus_dict.keys())
        for name in sorted(a_bus_names | b_bus_names):
            sub = f"{path}.{name}" if path else name
            if name not in a_bus_names or name not in b_bus_names:
                diffs.append(sub)
                continue
            self._compare_bus(sub, a._bus_dict[name], b._bus_dict[name], rtol, atol, diffs)

    def _compare_bag(
        self,
        bag_name: str,
        a_dict: dict[str, TimeSeriesBus],
        b_dict: dict[str, TimeSeriesBus],
        rtol: float,
        atol: float,
        diffs: list[str],
    ) -> None:
        a_names: set[str] = set(a_dict.keys())
        b_names: set[str] = set(b_dict.keys())
        for name in sorted(a_names | b_names):
            path = f"{bag_name}.{name}"
            if name not in a_names or name not in b_names:
                diffs.append(path)
                continue
            self._compare_bus(path, a_dict[name], b_dict[name], rtol, atol, diffs)

    def compare(
        self,
        other: RunRecord,
        rtol: float = 1e-7,
        atol: float = 0.0,
    ) -> tuple[bool, list[str]]:
        diffs: list[str] = []
        if self.N != other.N:
            diffs.append("N")
        if self.timespan is None and other.timespan is None:
            pass
        elif self.timespan is None or other.timespan is None:
            diffs.append("timespan")
        elif self.timespan.shape != other.timespan.shape:
            diffs.append("timespan.shape")
        elif not np.allclose(self.timespan, other.timespan, rtol=rtol, atol=atol, equal_nan=True):
            diffs.append("timespan")
        self._compare_bag("plnt", self._plnt_bag_dict, other._plnt_bag_dict, rtol, atol, diffs)
        self._compare_bag("sys", self._sys_bag_dict, other._sys_bag_dict, rtol, atol, diffs)
        self._compare_bag("ctrl", self._ctrl_bag_dict, other._ctrl_bag_dict, rtol, atol, diffs)
        self._compare_bag("req", self._req_bag_dict, other._req_bag_dict, rtol, atol, diffs)
        ok = len(diffs) == 0
        return ok, diffs
