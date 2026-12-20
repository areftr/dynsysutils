from __future__ import annotations

import numpy as np

from dynsysutils.datalib.runrec import RunRec
from dynsysutils.physeng.physeng import PhysicalEngine


class DirectApi:
    engine: PhysicalEngine

    def __init__(self, engine: PhysicalEngine) -> None:
        self.engine = engine

    def reset(self, t0: np.float64) -> None:
        self.engine.reset(t0)

    def prepare(self) -> None:
        self.engine.prepare()

    def apply_input(self, u: np.ndarray) -> None:
        self.engine.apply_input(u)

    def read_output(self, t: np.float64) -> np.ndarray:
        y = self.engine.read_output(t)
        return y

    def step(
        self,
        t_span: tuple[np.float64, np.float64],
        t_eval: np.ndarray | None,
        i_rec: int,
    ) -> int:
        _x, i_rec_out = self.engine.step(t_span=t_span, t_eval=t_eval, i_rec=i_rec)
        return i_rec_out

    def get_recorder(self) -> RunRec | None:
        recorder = self.engine.recorder
        return recorder

    def shutdown(self) -> None:
        self.engine.shutdown()


class RosApi:
    engine: PhysicalEngine
    node_name: str
    _direct: DirectApi
    _ros: object | None

    def __init__(self, engine: PhysicalEngine, node_name: str = "physeng") -> None:
        self.engine = engine
        self.node_name = node_name
        self._direct = DirectApi(engine=engine)
        self._ros = None
        self._attach_ros()

    def _attach_ros(self) -> None:
        from dynsysutils.physeng.utils.rosapi import PhysEngRosApi

        self._ros = PhysEngRosApi(engine=self.engine, node_name=self.node_name)

    def reset(self, t0: np.float64) -> None:
        self._direct.reset(t0)

    def prepare(self) -> None:
        self._direct.prepare()

    def apply_input(self, u: np.ndarray) -> None:
        self._direct.apply_input(u)

    def read_output(self, t: np.float64) -> np.ndarray:
        y = self._direct.read_output(t)
        return y

    def step(
        self,
        t_span: tuple[np.float64, np.float64],
        t_eval: np.ndarray | None,
        i_rec: int,
    ) -> int:
        i_rec_out = self._direct.step(t_span=t_span, t_eval=t_eval, i_rec=i_rec)
        return i_rec_out

    def get_recorder(self) -> RunRec | None:
        recorder = self._direct.get_recorder()
        return recorder

    def shutdown(self) -> None:
        if self._ros is not None:
            self._ros.shutdown()
            self._ros = None
        self.engine.shutdown()