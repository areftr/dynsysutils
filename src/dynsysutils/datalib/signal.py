from typing import Final

import numpy as np
from beartype import beartype

_UNIT_MATH: dict[str, str] = {
    "m": r"m",
    "m/s": r"m/s",
    "m/s^2": r"m/s^{2}",
    "mm": r"mm",
    "mm/s": r"mm/s",
    "rad": r"rad",
    "rad/s": r"rad/s",
    "rad/s^2": r"rad/s^{2}",
    "deg": r"deg",
    "deg/s": r"deg/s",
    "deg/s^2": r"deg/s^{2}",
    "N": r"N",
    "N.m": r"N{\cdot}m",
    "1": "",
}

_PLOT_UNIT_SCALE: dict[tuple[str, str], float] = {
    ("rad", "deg"): 180.0 / np.pi,
    ("deg", "rad"): np.pi / 180.0,
    ("rad/s", "deg/s"): 180.0 / np.pi,
    ("deg/s", "rad/s"): np.pi / 180.0,
    ("rad/s^2", "deg/s^2"): 180.0 / np.pi,
    ("deg/s^2", "rad/s^2"): np.pi / 180.0,
    ("m", "mm"): 1000.0,
    ("mm", "m"): 0.001,
    ("m/s", "mm/s"): 1000.0,
    ("mm/s", "m/s"): 0.001,
    ("m/s^2", "mm/s^2"): 1000.0,
    ("mm/s^2", "m/s^2"): 0.001,
}


@beartype
class SignalBase:
    name: str
    label: str
    symbol: str
    shape: tuple[int, ...]
    dtype: np.dtype
    data: np.ndarray | None

    def __init__(
        self,
        name: str = "",
        label: str = "",
        shape: tuple[int, ...] = (),
        dtype: np.dtype = np.dtype(np.float64),
        symbol: str = "",
    ) -> None:
        self.name = name
        self.label = label if label != "" else name
        self.symbol = symbol if symbol != "" else name
        self.shape = shape
        self.dtype = np.dtype(dtype)
        self.data = None

    def allocate(self, N: int) -> None:
        if np.issubdtype(self.dtype, np.floating):
            self.data = np.full((N, *self.shape), np.nan, dtype=self.dtype)
        else:
            self.data = np.zeros((N, *self.shape), dtype=self.dtype)

    def clear_run_data(self) -> None:
        self.data = None


@beartype
class Signal(SignalBase):
    unit: str
    plotunit: str

    def __init__(
        self,
        name: str = "",
        label: str = "",
        shape: tuple[int, ...] = (),
        dtype: np.dtype = np.dtype(np.float64),
        unit: str = "",
        plotunit: str | None = None,
        symbol: str = "",
    ) -> None:
        super().__init__(
            name=name,
            label=label,
            shape=shape,
            dtype=dtype,
            symbol=symbol,
        )
        self.unit = unit
        self.plotunit = unit if plotunit is None else plotunit

    def to_plot_data(self, data: np.ndarray) -> np.ndarray:
        if self.plotunit == self.unit:
            result = data
            return result
        key = (self.unit, self.plotunit)
        if key not in _PLOT_UNIT_SCALE:
            raise ValueError(
                f"no plot conversion from unit {self.unit!r} to plotunit {self.plotunit!r}"
            )
        result = data * _PLOT_UNIT_SCALE[key]
        return result

    def plot_unit_tex(self) -> str:
        key = self.plotunit
        if key in _UNIT_MATH:
            result = _UNIT_MATH[key]
            return result
        result = key
        return result

    def plot_ylabel(self, cmd: bool = False, index: str = "") -> str:
        sym = self.symbol
        if sym == "":
            sym = self.name
        if cmd:
            index = "cmd"
        if index != "":
            sym = rf"{sym}_{{{index}}}"
        u = self.plot_unit_tex()
        if u == "":
            result = rf"${sym}$"
            return result
        result = rf"${sym}\ ({u})$"
        return result


@beartype
class MixedSignal(SignalBase):
    """1D vector signal whose elements each carry their own SignalBase spec."""

    unit: Final[None] = None
    plotunit: Final[None] = None
    signals: list[SignalBase]

    def __init__(
        self,
        name: str = "",
        signals: list[SignalBase] | None = None,
        label: str = "",
        dtype: np.dtype = np.dtype(np.float64),
        symbol: str = "",
    ) -> None:
        elems = [] if signals is None else list(signals)
        total_len = sum(int(np.prod(s.shape)) if len(s.shape) > 0 else 1 for s in elems)
        super().__init__(
            name=name,
            label=label,
            shape=(total_len,),
            dtype=dtype,
            symbol=symbol,
        )
        self.signals = elems

    def element(self, idx: int) -> SignalBase:
        result = self.signals[int(idx)]
        return result

    def __getitem__(self, idx: int) -> SignalBase:
        result = self.signals[int(idx)]
        return result

    def __len__(self) -> int:
        return len(self.signals)

    def to_signal_map(self) -> dict[int, SignalBase]:
        return {i: sig for i, sig in enumerate(self.signals)}

    @classmethod
    def from_signal_map(
        cls,
        name: str,
        sig_map: dict[int, SignalBase],
        label: str = "",
    ) -> "MixedSignal":
        if len(sig_map) == 0:
            return cls(name=name, signals=[], label=label)
        keys = sorted(int(k) for k in sig_map.keys())
        n = keys[-1] + 1
        elems: list[SignalBase] = []
        for i in range(n):
            if i in sig_map:
                elems.append(sig_map[i])
            else:
                elems.append(Signal(name=f"{name}[{i}]"))
        return cls(name=name, signals=elems, label=label)


@beartype
class SignalBus:
    name: str
    label: str
    _bus_list: list["SignalBus"]
    _bus_dict: dict[str, "SignalBus"]
    _sig_list: list[SignalBase]
    _sig_dict: dict[str, SignalBase]

    def __init__(self, name: str = "", label: str = "") -> None:
        self.name = name
        self.label = label if label != "" else name
        self._bus_list = []
        self._bus_dict = {}
        self._sig_list = []
        self._sig_dict = {}

    def _create_sig_dict(self) -> None:
        self._sig_dict = {}
        for sig in self._sig_list:
            if sig.name in self._sig_dict:
                raise ValueError(f"duplicate signal name: {sig.name}")
            self._sig_dict[sig.name] = sig

    def _create_bus_dict(self) -> None:
        self._bus_dict = {}
        for bus in self._bus_list:
            if bus.name in self._bus_dict:
                raise ValueError(f"duplicate bus name: {bus.name}")
            self._bus_dict[bus.name] = bus
    
    ## Add methods
    def add_sig(self, sig: SignalBase) -> None:
        self._sig_list.append(sig)
        self._create_sig_dict()

    def add_bus(self, bus: "SignalBus") -> None:
        self._bus_list.append(bus)
        self._create_bus_dict()

    @property
    def members(self) -> list[str]:
        """First-layer child names: sub-buses then leaf signals (add order)."""
        names = [bus.name for bus in self._bus_list]
        names.extend(sig.name for sig in self._sig_list)
        return names

    @property
    def buses(self) -> list["SignalBus"]:
        """First-layer nested buses only."""
        result = list(self._bus_list)
        return result

    ## Get methods
    def get_sig(self, name: str) -> SignalBase:
        parts = name.split(".", 1)
        if len(parts) == 1:
            return self._sig_dict[name]
        bus = self._bus_dict[parts[0]]
        return bus.get_sig(parts[1])

    def get_bus(self, name: str) -> "SignalBus":
        parts = name.split(".", 1)
        if len(parts) == 1:
            return self._bus_dict[name]
        bus = self._bus_dict[parts[0]]
        return bus.get_bus(parts[1])

    def has_sig(self, name: str) -> bool:
        parts = name.split(".", 1)
        if len(parts) == 1:
            return name in self._sig_dict
        if parts[0] not in self._bus_dict:
            return False
        return self._bus_dict[parts[0]].has_sig(parts[1])

    def allocate(self, N: int) -> None:
        for sig in self._sig_list:
            sig.allocate(N)
        for bus in self._bus_list:
            bus.allocate(N)

    def clear_run_data(self) -> None:
        for sig in self._sig_list:
            sig.clear_run_data()
        for bus in self._bus_list:
            bus.clear_run_data()

    def layout(self) -> dict:
        """Hierarchical dict mirroring nested buses / leaf signal metadata."""
        result: dict = {}
        for sig in self._sig_list:
            result[sig.name] = {
                "shape": tuple(int(s) for s in sig.shape),
                "dtype": str(np.dtype(sig.dtype)),
            }
        for bus in self._bus_list:
            result[bus.name] = bus.layout()
        return result

    def layout_paths(self, prefix: str | None = None) -> list[str]:
        root = self.name if prefix is None else prefix
        paths: list[str] = []
        for sig in self._sig_list:
            paths.append(f"{root}.{sig.name}" if root else sig.name)
        for bus in self._bus_list:
            sub = f"{root}.{bus.name}" if root else bus.name
            paths.extend(bus.layout_paths(sub))
        return paths

    def show_layout(self) -> list[str]:
        paths = self.layout_paths()
        for path in paths:
            print(path)
        return paths
