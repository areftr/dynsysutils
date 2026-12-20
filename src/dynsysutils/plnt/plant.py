import numpy as np
from dynsysutils.datalib.signal import MixedSignal, Signal
from dynsysutils.datalib.timeseries import TimeSeriesBus
from dynsysutils.enums import TimeDomain
from dynsysutils.physmdl.iomap import ActuatorInputMapEntry, SensorOutputMapEntry
from dynsysutils.physmdl.model import PhysicalModel
from dynsysutils.physmdl.sensor import Sensor
from dynsysutils.plnt.opt import PlantConf, PlantOpt
from dynsysutils.utils.subfields_repr import SubfieldsReprMixin


class Plant(SubfieldsReprMixin):
    name: str
    conf: PlantConf | None
    opt: PlantOpt | None

    def __init__(
        self,
        name: str = "plant",
        conf: PlantConf | None = None,
        opt: PlantOpt | None = None,
    ) -> None:
        self.name = name
        self.conf = conf
        self.opt = opt



def _lookup_signal_meta(sen_dict: dict[str, Sensor], label: str) -> tuple[str, str, str]:
    comp, _, rest = label.partition(".")
    if rest == "":
        return "", "", ""
    path = rest
    if rest.endswith("]") and "[" in rest:
        path, _, _idx_s = rest.rpartition("[")
    sen = sen_dict.get(comp)
    if sen is None:
        sen = sen_dict.get(f"{comp}_sen")
    if sen is None or not sen.has_sig(path):
        return "", "", ""
    sig = sen.get_sig(path)
    return sig.unit, sig.plotunit, sig.symbol


def _build_signal_map_from_rows(
    mdl: PhysicalModel,
    rows: list[tuple[int, str]],
) -> dict[int, Signal]:
    sen_dict = {s.name: s for s in mdl.gen_recdata_list()}
    sig_map: dict[int, Signal] = {}
    for idx, label in rows:
        unit, plotunit, symbol = _lookup_signal_meta(sen_dict, label)
        sig_map[int(idx)] = Signal(
            name=label,
            label=label,
            shape=(),
            unit=unit,
            plotunit=plotunit,
            symbol=symbol,
        )
    return sig_map


def _build_output_signal_map(
    mdl: PhysicalModel,
    map_y_to_sensor: list[SensorOutputMapEntry],
    map_x_to_signal: dict[int, Signal],
) -> dict[int, Signal]:
    if len(map_y_to_sensor) == 0:
        return dict(map_x_to_signal)
    sen_dict = {s.name: s for s in mdl.gen_recdata_list()}
    sig_map: dict[int, Signal] = {}
    smap = mdl.map_sensor_to_path
    for entry in map_y_to_sensor:
        mapped = smap.get(entry.component, {}).get(entry.signal)
        path = str(entry.signal) if (mapped is None or mapped == "") else str(mapped)
        if entry.axis is None:
            label = f"{entry.component}.{path}"
        else:
            label = f"{entry.component}.{path}[{int(entry.axis)}]"
        unit, plotunit, symbol = _lookup_signal_meta(sen_dict, label)
        sig_map[int(entry.y_index)] = Signal(
            name=label,
            label=label,
            shape=(),
            unit=unit,
            plotunit=plotunit,
            symbol=symbol,
        )
    return sig_map


class PhysicalPlant(Plant):
    mdlbase: PhysicalModel
    _mdl_nom: PhysicalModel | None
    map_y_to_sensor: list[SensorOutputMapEntry]
    map_u_to_actuator: list[ActuatorInputMapEntry]
    map_u_to_signal: dict[int, Signal]
    map_x_to_signal: dict[int, Signal]
    map_y_to_signal: dict[int, Signal]
    map_xdot_to_signal: dict[int, Signal]
    sig_u_plnt: MixedSignal
    sig_x_plnt: MixedSignal
    sig_y_plnt: MixedSignal
    sig_xdot_plnt: MixedSignal
    verbose: bool

    def __init__(
        self,
        name: str,
        mdl: PhysicalModel,
        mdl_nom: PhysicalModel | None = None,
        map_y_to_sensor: list[SensorOutputMapEntry] | None = None,
        verbose: bool = False,
        conf: PlantConf | None = None,
        opt: PlantOpt | None = None,
    ) -> None:
        super().__init__(name=name, conf=conf, opt=opt)
        self.verbose = verbose
        self.mdlbase = mdl
        self._mdl_nom = mdl_nom
        self.map_y_to_sensor = [] if map_y_to_sensor is None else map_y_to_sensor
        self.map_u_to_actuator = list(mdl.map_u_to_actuator)
        self.map_u_to_signal = _build_signal_map_from_rows(mdl, mdl.map_u_to_sensor)
        self.map_x_to_signal = _build_signal_map_from_rows(mdl, mdl.map_x_to_sensor)
        self.map_y_to_signal = _build_output_signal_map(
            mdl,
            self.map_y_to_sensor,
            self.map_x_to_signal,
        )
        self.map_xdot_to_signal = _build_signal_map_from_rows(mdl, mdl.map_xdot_to_sensor)
        self.sig_u_plnt = MixedSignal.from_signal_map("u_plnt", self.map_u_to_signal)
        self.sig_x_plnt = MixedSignal.from_signal_map("x_plnt", self.map_x_to_signal)
        self.sig_y_plnt = MixedSignal.from_signal_map("y_plnt", self.map_y_to_signal)
        self.sig_xdot_plnt = MixedSignal.from_signal_map("xdot_plnt", self.map_xdot_to_signal)
        self.x0 = np.zeros(int(mdl.n), dtype=np.float64)


    def assign_x0(self, x0: np.ndarray) -> None:
        self.x0 = x0.copy()

    def get_x0(self) -> np.ndarray:
        self.mdlbase.check_state(self.x0)
        return self.x0.copy()

    def print_output_map(self) -> None:
        print("output map")
        smap = self.mdlbase.map_sensor_to_path
        for entry in self.map_y_to_sensor:
            mapped = smap.get(entry.component, {}).get(entry.signal)
            if mapped is None or mapped == "":
                path = str(entry.signal)
            else:
                path = str(mapped)
            if entry.axis is None:
                label = f"{entry.component}.{path}"
            else:
                label = f"{entry.component}.{path}[{int(entry.axis)}]"
            print(f"{'y[' + str(int(entry.y_index)) + ']':<10s} {label}")

    def print_maps(self) -> None:
        from dynsysutils.physmdl.mechanical.utils.cmd import print_model_ss_maps

        print_model_ss_maps(self.mdlbase)
        self.print_output_map()

    @property
    def mdl(self) -> PhysicalModel:
        return self.mdlbase

    @property
    def mdl_nom(self) -> PhysicalModel | None:
        return self._mdl_nom

    @property
    def nu(self) -> int:
        result = self.mdlbase.nu
        return result

    @property
    def n(self) -> int:
        result = self.mdlbase.n
        return result

    @property
    def ny(self) -> int:
        if len(self.map_y_to_signal) > 0:
            return len(self.map_y_to_signal)
        return self.mdlbase.n

    def output_fcn(self, t_plnt: np.float64, x_plnt: np.ndarray) -> np.ndarray:
        _ = t_plnt
        y_plnt = x_plnt.copy()
        return y_plnt

    def meas_fcn(self, t_plnt: np.float64, y_plnt: np.ndarray) -> np.ndarray:
        yhat_plnt = y_plnt + np.float64(0.0) * np.sin(np.float64(0.0) * t_plnt)
        return yhat_plnt

    def actuate_fcn(self, t_ctrl: np.float64, u_ctrl: np.ndarray) -> np.ndarray:
        uhat_ctrl = u_ctrl + np.float64(0.0) * np.sin(np.float64(0.0) * t_ctrl)
        return uhat_ctrl

    def gen_sys_recdata_list(self) -> list[TimeSeriesBus]:
        buses: list[TimeSeriesBus] = []
        return buses

    def sys_output_dictdata(self, y_plnt: np.ndarray) -> dict[str, np.ndarray]:
        _ = y_plnt
        data: dict[str, np.ndarray] = {}
        return data
