import numpy as np

from dynsysutils.controller.controller import Controller
from dynsysutils.datalib.runrec import RunRec
from dynsysutils.plnt.plant import PhysicalPlant
from dynsysutils.physeng.engopt import PhysEngOpt
from dynsysutils.physeng.runopt import RunOpt
from dynsysutils.physeng.utils.put_ss import put_ss
from dynsysutils.physmdl.model import PhysicalModel
from dynsysutils.utils.subfields_repr import SubfieldsReprMixin
from beartype import beartype


@beartype
class PhysicalEngine(SubfieldsReprMixin):
    name: str
    plant: PhysicalPlant
    controller: Controller | None
    mdl: PhysicalModel | None
    opt: PhysEngOpt
    runrec: RunRec | None

    def __init__(
        self,
        plant: PhysicalPlant,
        controller: Controller | None = None,
        opt: PhysEngOpt | None = None,
        name: str = "",
    ) -> None:
        self.name = str(name)
        self.plant = plant
        self.controller = controller
        self.mdl = plant.mdl
        self.opt = PhysEngOpt() if opt is None else opt
        self.runrec = None

    def create_runrec(self, N: int, tag: str = "") -> RunRec:
        runrec = RunRec()
        runrec.tag = tag if tag != "" else self.name
        if self.mdl is not None:
            for recdata in self.mdl.gen_recdata_list():
                runrec.add_plnt_recdata(recdata)

        if self.controller is not None:
            for recdata in self.controller.gen_recdata_list():
                runrec.add_ctrl_recdata(recdata)
        n_plnt = self.plant.n
        nu_plnt = self.plant.nu
        ny_plnt = self.plant.ny
        n_ctrl = 0 if self.controller is None else self.controller.conf.n

        runrec.add_sys_io(
            n_plnt,
            n_ctrl,
            nu_plnt,
            ny_plnt,
            sig_x_plnt=self.plant.sig_x_plnt,
            sig_xdot_plnt=self.plant.sig_xdot_plnt,
            sig_y_plnt=self.plant.sig_y_plnt,
            sig_u_plnt=self.plant.sig_u_plnt,
        )
        for recdata in self.plant.gen_sys_recdata_list():
            runrec.add_sys_recdata(recdata)
        runrec.allocate(N)
        return runrec

    def write_ss(
        self,
        i_step: int,
        t: np.float64,
        x_plnt: np.ndarray,
        xdot_plnt: np.ndarray,
        u_plnt: np.ndarray,
        y_plnt: np.ndarray,
        yhat_plnt: np.ndarray,
        y_plnt_meas: np.ndarray,
        x_ctrl: np.ndarray,
        xdot_ctrl: np.ndarray,
        u_ctrl: np.ndarray,
        uhat_ctrl: np.ndarray,
        recorder: RunRec,
    ) -> None:
        recorder.timespan[i_step] = t
        put_ss(recorder.sys["x_plnt"], "x_plnt", i_step, x_plnt)
        if self.mdl.conf.sense_deriv_dependent:
            put_ss(recorder.sys["xdot_plnt"], "xdot_plnt", i_step, xdot_plnt)
        put_ss(recorder.sys["u_plnt"], "u_plnt", i_step, u_plnt)
        put_ss(recorder.sys["y_plnt"], "y_plnt", i_step, y_plnt)
        put_ss(recorder.sys["yhat_plnt"], "yhat_plnt", i_step, yhat_plnt)
        put_ss(recorder.sys["y_plnt_meas"], "y_plnt_meas", i_step, y_plnt_meas)
        if "x_ctrl" in recorder.sys:
            put_ss(recorder.sys["x_ctrl"], "x_ctrl", i_step, x_ctrl)
        if "xdot_ctrl" in recorder.sys:
            put_ss(recorder.sys["xdot_ctrl"], "xdot_ctrl", i_step, xdot_ctrl)
        put_ss(recorder.sys["u_ctrl"], "u_ctrl", i_step, u_ctrl)
        put_ss(recorder.sys["uhat_ctrl"], "uhat_ctrl", i_step, uhat_ctrl)
        ydict = self.plant.sys_output_dictdata(y_plnt)
        if len(ydict) > 0:
            recorder.record_by_dictdata("sys", ydict, i_step)

    def prepare(self, runopt: RunOpt) -> None:
        if self.controller is not None:
            self.controller.set_iotimespec(runopt.iotimespec)

    def run(
        self,
        runopt: RunOpt,
        tag: str = "",
    ) -> RunRec:
        _ = (runopt, tag)
        raise NotImplementedError
