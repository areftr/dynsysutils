from collections.abc import Callable

import numpy as np
from beartype import beartype

from dynsysutils.controller.by_feature.observer.observer import ObserverController
from dynsysutils.controller.controller import (
    ControlParam,
    ControllerOpt,
    CtrlConf,
    CtrlInternal,
    ObserveStatesByObserver,
)
from dynsysutils.controller.iotimespec import IoTimeSpec
from dynsysutils.enums import TimeDomain
from dynsysutils.physmdl.model import PhysicalModel


@beartype
class ModelBasedObserverController(ObserverController):
    def __init__(
        self,
        name: str,
        nu_plnt: int,
        ny_plnt: int,
        iotimespec: IoTimeSpec | None = None,
        idx_x_o_by_y: np.ndarray | None = None,
        fcn_x_o_by_y: Callable[[np.ndarray], np.ndarray] | None = None,
        n_plnt: int | None = None,
        n: int = 0,
        td_update: TimeDomain | None = None,
        ts_update: float | np.float64 | None = None,
        use_desc_step: bool | None = None,
        conf: CtrlConf | None = None,
        param: ControlParam | None = None,
        opt: ControllerOpt | None = None,
        internal: CtrlInternal | None = None,
        observer_output_fcn: Callable[[np.float64, np.ndarray], np.ndarray] | None = None,
        observer_idx_x_by_observed: np.ndarray | None = None,
        observer_observe_states_by_observer: ObserveStatesByObserver | None = None,
        mdl_nom: PhysicalModel | None = None,
    ) -> None:
        n_obs = n
        if mdl_nom is not None and n_obs == 0:
            n_obs = mdl_nom.n
        super().__init__(
            name=name,
            nu_plnt=nu_plnt,
            ny_plnt=ny_plnt,
            iotimespec=iotimespec,
            idx_x_o_by_y=idx_x_o_by_y,
            fcn_x_o_by_y=fcn_x_o_by_y,
            n_plnt=n_plnt,
            n=n_obs,
            td_update=td_update,
            ts_update=ts_update,
            use_desc_step=use_desc_step,
            conf=conf,
            param=param,
            opt=opt,
            internal=internal,
            observer_output_fcn=observer_output_fcn,
            observer_idx_x_by_observed=observer_idx_x_by_observed,
            observer_observe_states_by_observer=observer_observe_states_by_observer,
        )
        self.internal.mdl_nom = mdl_nom

    def set_mdl_nom(self, mdl_nom: PhysicalModel) -> None:
        self.internal.mdl_nom = mdl_nom

    def xdot_nom(self, t: np.float64, xhat: np.ndarray, u: np.ndarray) -> np.ndarray:
        f = self.internal.mdl_nom.xdot_fcn(t, xhat, u)
        return f

    def inject(self, e: np.ndarray) -> np.ndarray:
        _ = e
        raise NotImplementedError
