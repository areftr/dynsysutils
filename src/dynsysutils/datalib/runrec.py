import numpy as np

from dynsysutils.datalib.signal import MixedSignal, Signal, SignalBase
from dynsysutils.datalib.timeseries import TimeSeriesBus
from dynsysutils.datalib.utils.runrec_utils import (
    bag_path_sets,
    get_dictdata_from_bus,
    get_sig_at_path,
    print_sensor_table,
)
from dynsysutils.datalib.comp import CompRes, CompStepRes, fill_comp_data, fill_comp_step_data
from dynsysutils.enums import PrintMode
from beartype import beartype


@beartype
class RunRec:
    bag_dict: dict[str, dict[str, TimeSeriesBus]]
    timespan: np.ndarray | None
    N: int
    tag: str

    def __init__(self) -> None:
        self.bag_dict = {
            "ctrl": {},
            "mdl": {},
            "sys": {},
        }
        self.timespan = None
        self.N = 0
        self.tag = ""

    @property
    def mdl(self) -> dict[str, TimeSeriesBus]:
        return self.bag_dict["mdl"]

    @property
    def plnt(self) -> dict[str, TimeSeriesBus]:
        return self.bag_dict["mdl"]

    @property
    def sys(self) -> dict[str, TimeSeriesBus]:
        return self.bag_dict["sys"]

    @property
    def ctrl(self) -> dict[str, TimeSeriesBus]:
        return self.bag_dict["ctrl"]

    def get_data(self, spec: str, bag: str = "mdl") -> np.ndarray:
        path = spec
        index = None
        if spec.endswith("]") and "[" in spec:
            path, idx_txt = spec.rsplit("[", 1)
            index = int(idx_txt[:-1])
        parts = path.split(".")
        bus = self.bag_dict[bag][parts[0]]
        sig = get_sig_at_path(bus, ".".join(parts[1:]))
        if sig is None or sig.data is None:
            raise KeyError(spec)
        data = np.asarray(sig.data, dtype=np.float64)
        if index is None:
            result = data
            return result
        if data.ndim == 1:
            result = data
            return result
        result = data[..., index]
        return result

    def add_bag_recdata(self, bag: str, recdata: TimeSeriesBus) -> None:
        if bag not in self.bag_dict:
            self.bag_dict[bag] = {}
        if recdata.name in self.bag_dict[bag]:
            raise KeyError(
                f"RunRec bag {bag!r} already has recorder {recdata.name!r}"
            )
        self.bag_dict[bag][recdata.name] = recdata

    def add_mdl_recdata(self, recdata: TimeSeriesBus) -> None:
        self.add_bag_recdata("mdl", recdata)

    def add_plnt_recdata(self, recdata: TimeSeriesBus) -> None:
        self.add_mdl_recdata(recdata)

    def add_sys_recdata(self, recdata: TimeSeriesBus) -> None:
        self.add_bag_recdata("sys", recdata)

    def add_ctrl_recdata(self, recdata: TimeSeriesBus) -> None:
        self.add_bag_recdata("ctrl", recdata)

    def add_sys_vector(
        self,
        name: str,
        n: int,
        sig: MixedSignal | None = None,
    ) -> TimeSeriesBus:
        recdata = TimeSeriesBus(name=name)
        if sig is not None and len(sig) == n:
            vec_sig: SignalBase = MixedSignal(name=name, signals=list(sig.signals), label=name)
        else:
            vec_sig = Signal(name=name, shape=(n,))
        recdata.add_sig(vec_sig)
        self.add_sys_recdata(recdata)
        return recdata

    def add_sys_io(
        self,
        n_plnt: int,
        n_ctrl: int,
        nu: int,
        ny: int,
        sig_x_plnt: MixedSignal | None = None,
        sig_xdot_plnt: MixedSignal | None = None,
        sig_y_plnt: MixedSignal | None = None,
        sig_u_plnt: MixedSignal | None = None,
    ) -> None:
        self.add_sys_vector("x_plnt", n_plnt, sig=sig_x_plnt)
        self.add_sys_vector("xdot_plnt", n_plnt, sig=sig_xdot_plnt)
        self.add_sys_vector("y_plnt", ny, sig=sig_y_plnt)
        self.add_sys_vector("yhat_plnt", ny, sig=sig_y_plnt)
        self.add_sys_vector("y_plnt_meas", ny, sig=sig_y_plnt)
        self.add_sys_vector("u_ctrl", nu, sig=sig_u_plnt)
        self.add_sys_vector("uhat_ctrl", nu, sig=sig_u_plnt)
        self.add_sys_vector("u_plnt", nu, sig=sig_u_plnt)
        if n_ctrl > 0:
            self.add_sys_vector("x_ctrl", n_ctrl)
            self.add_sys_vector("xdot_ctrl", n_ctrl)

    def allocate(self, N: int) -> None:
        self.N = N
        self.timespan = np.full((self.N,), np.nan, dtype=np.float64)
        for bag in self.bag_dict.values():
            for recdata in bag.values():
                recdata.allocate(self.N)

    def record_by_dictdata(
        self,
        bag: str,
        dictdata: dict[str, np.ndarray | np.float64],
        i_step: int,
    ) -> None:
        for path, value in dictdata.items():
            bus_name, sig_path = path.split(".", 1)
            recdata = self.bag_dict[bag][bus_name]
            sig = recdata.get_sig(sig_path)
            if len(sig.shape) == 0:
                sig.data[i_step] = value
            else:
                sig.data[i_step, ...] = value

    def get_dictdata_from_bus(
        self,
        recdata: TimeSeriesBus,
        i_step: int,
    ) -> dict[str, np.ndarray | np.float64]:
        result = get_dictdata_from_bus(recdata, i_step)
        return result

    def get_dictdata_from_bag(
        self,
        bag: str,
        i_step: int,
    ) -> dict[str, np.ndarray | np.float64]:
        result: dict[str, np.ndarray | np.float64] = {}
        for name, recdata in self.bag_dict[bag].items():
            for leaf, value in get_dictdata_from_bus(recdata, i_step).items():
                result[f"{name}.{leaf}"] = value
        return result

    def list_sensors(self, bag: str = "mdl") -> list[str]:
        store = self.bag_dict.get(bag, {})
        paths, _ = bag_path_sets(store, store)
        result = sorted(paths)
        return result

    def print_sensors(self, bag: str = "mdl") -> list[str]:
        paths = self.list_sensors(bag=bag)
        print_sensor_table(bag, paths)
        return paths

    def compare(
        self,
        other: "RunRec",
        rtol: float | np.float64 = np.float64(1e-6),
        atol: float | np.float64 = np.float64(1e-6),
        print_mode: PrintMode = PrintMode.Basic,
        case: str = "self",
        other_case: str = "other",
    ) -> CompRes:
        if self.tag != "":
            case = self.tag
        if other.tag != "":
            other_case = other.tag
        data = fill_comp_data(
            self,
            other,
            rtol,
            atol,
            case,
            other_case,
            full=True,
        )
        res_comp = CompRes(data=data, res_print_mode=print_mode)
        if print_mode != PrintMode.none:
            res_comp.print(print_mode=print_mode)
        return res_comp

    def compare_step(
        self,
        other: "RunRec",
        i_step: int,
        rtol: float | np.float64 = np.float64(1e-6),
        atol: float | np.float64 = np.float64(1e-6),
        print_mode: PrintMode = PrintMode.Basic,
        case: str = "self",
        other_case: str = "other",
    ) -> CompStepRes:
        if self.tag != "":
            case = self.tag
        if other.tag != "":
            other_case = other.tag
        if self.N != other.N:
            raise ValueError("compare_step: RunRec length mismatch")
        if i_step < 0 or i_step >= self.N:
            raise ValueError(f"compare_step i_step={i_step} out of range [0, {self.N})")
        data = fill_comp_step_data(
            self,
            other,
            i_step,
            rtol,
            atol,
            case,
            other_case,
            full=True,
        )
        res_compstep = CompStepRes(data=data, res_print_mode=print_mode)
        if print_mode != PrintMode.none:
            res_compstep.print(print_mode=print_mode)
        return res_compstep
