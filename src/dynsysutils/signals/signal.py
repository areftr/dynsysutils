from __future__ import annotations

import numpy as np


class Signal:
    name: str
    label: str
    shape: tuple[int, ...]
    dtype: np.dtype
    data: np.ndarray | None

    def __init__(
        self,
        name: str = "",
        label: str = "",
        shape: tuple[int, ...] = (),
        dtype: np.dtype = np.float64,
    ) -> None:
        self.name = name
        self.label = label if label != "" else name
        self.shape = shape
        self.dtype = dtype
        self.data = None

    def allocate(self, N: int) -> None:
        if np.issubdtype(self.dtype, np.floating):
            self.data = np.full((N, *self.shape), np.nan, dtype=self.dtype)
        else:
            self.data = np.zeros((N, *self.shape), dtype=self.dtype)


class SignalBus:
    name: str
    label: str
    _bus_list: list[SignalBus]
    _bus_dict: dict[str, SignalBus]
    _sig_list: list[Signal]
    _sig_dict: dict[str, Signal]

    def __init__(self, name: str = "", label: str = "", **kwargs) -> None:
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
    def add_sig(self, sig: Signal) -> None:
        self._sig_list.append(sig)
        self._create_sig_dict()

    def add_bus(self, bus: SignalBus) -> None:
        self._bus_list.append(bus)
        self._create_bus_dict()

    ## Get methods
    def get_sig(self, name: str) -> Signal:
        parts = name.split(".", 1)
        if len(parts) == 1:
            return self._sig_dict[name]
        bus = self._bus_dict[parts[0]]
        return bus.get_sig(parts[1])

    def get_bus(self, name: str) -> SignalBus:
        parts = name.split(".", 1)
        if len(parts) == 1:
            return self._bus_dict[name]
        bus = self._bus_dict[parts[0]]
        return bus.get_bus(parts[1])

    ## Check methods
    def has_sig(self, name: str) -> bool:
        parts = name.split(".", 1)
        if len(parts) == 1:
            return name in self._sig_dict
        if parts[0] not in self._bus_dict:
            return False
        return self._bus_dict[parts[0]].has_sig(parts[1])

    ## Other
    def allocate(self, N: int) -> None:
        for sig in self._sig_list:
            sig.allocate(N)
        for bus in self._bus_list:
            bus.allocate(N)
