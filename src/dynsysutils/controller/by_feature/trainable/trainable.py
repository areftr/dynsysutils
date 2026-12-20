from collections.abc import Callable
from pathlib import Path

import numpy as np
from beartype import beartype

from dynsysutils.controller.controller import (
    ControlParam,
    Controller,
    ControllerOpt,
    CtrlConf,
    CtrlInternal,
    CtrlRuntime,
)
from dynsysutils.datalib.runrec import RunRec
from dynsysutils.enums import TimeDomain
from dynsysutils.controller.iotimespec import IoTimeSpec


@beartype
class TrainableController(Controller):
    needs_offline_training: bool = False
    stores_weights: bool = False
    adapts_online: bool = False
    stores_online_params: bool = False

    def __init__(
        self,
        name: str,
        nu_plnt: int | None = None,
        ny_plnt: int | None = None,
        iotimespec: IoTimeSpec | None = None,
        n_plnt: int | None = None,
        n: int = 0,
        td_update: TimeDomain | None = None,
        ts_update: float | np.float64 | None = None,
        use_desc_step: bool | None = None,
        conf: CtrlConf | None = None,
        param: ControlParam | None = None,
        opt: ControllerOpt | None = None,
        internal: CtrlInternal | None = None,
        runtime: CtrlRuntime | None = None,
        learning: bool = True,
        **kwargs,
    ) -> None:
        super().__init__(
            name=name,
            nu_plnt=nu_plnt,
            ny_plnt=ny_plnt,
            iotimespec=iotimespec,
            n_plnt=n_plnt,
            n=n,
            td_update=td_update,
            ts_update=ts_update,
            use_desc_step=use_desc_step,
            conf=conf,
            param=param,
            opt=opt,
            internal=internal,
            runtime=runtime,
            **kwargs,
        )
        if not hasattr(self.opt, "learning"):
            self.opt.learning = learning
        self.runtime.train_loss = []
        self.runtime.train_tags = []

    def begin_session(self, fresh: bool) -> None:
        self.opt.learning = True
        if fresh:
            self.reset_parameters()
            self.runtime.train_loss = []
            self.runtime.train_tags = []
            print(f"[{self.name}] training session reset")
        else:
            print(f"[{self.name}] training session continue")

    def reset_parameters(self) -> None:
        return None

    def reset_policy(self) -> None:
        self.reset_parameters()

    def note_episode(self, tag: str, loss: np.float64) -> None:
        self.runtime.train_tags.append(tag)
        self.runtime.train_loss.append(loss)
        print(f"[{self.name}] {tag} loss={loss:.6g}")

    def plot_training(self) -> None:
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(1, 1, figsize=(7, 3))
        ax.plot(self.runtime.train_loss, marker="o")
        ax.set_xlabel("episode")
        ax.set_ylabel("loss")
        ax.set_title(f"{self.name} training")
        ax.grid(True, alpha=0.3)
        if plt.get_backend().lower() != "agg":
            plt.show(block=False)


@beartype
class OfflineTrainableController(TrainableController):
    needs_offline_training: bool = True
    stores_weights: bool = True
    adapts_online: bool = False
    stores_online_params: bool = False

    def learn_from_runrec(self, runrec: RunRec) -> None:
        _ = runrec
        raise NotImplementedError

    def save_model(self, path: Path) -> None:
        _ = path
        raise NotImplementedError

    def load_model(self, path: Path) -> None:
        _ = path
        raise NotImplementedError


@beartype
class OnlineAdaptiveController(TrainableController):
    needs_offline_training: bool = False
    adapts_online: bool = True

    def adapt_online(self, t: np.float64, y_meas: np.ndarray) -> None:
        _ = t
        _ = y_meas
        raise NotImplementedError

    def reset_online_params(self) -> None:
        return None


@beartype
class SessionAdaptiveController(OnlineAdaptiveController):
    stores_weights: bool = False
    stores_online_params: bool = False

    def reset(self) -> None:
        super().reset()
        self.reset_online_params()


@beartype
class PersistentOnlineAdaptiveController(OnlineAdaptiveController):
    stores_weights: bool = True
    stores_online_params: bool = True

    def save_online_params(self, path: Path) -> None:
        _ = path
        raise NotImplementedError

    def load_online_params(self, path: Path) -> None:
        _ = path
        raise NotImplementedError


@beartype
class HybridTrainableController(OfflineTrainableController, OnlineAdaptiveController):
    needs_offline_training: bool = True
    stores_weights: bool = True
    adapts_online: bool = True
    stores_online_params: bool = False
