from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np

from dynsysutils.physeng.issacsim.integrated import IntegratedIsaacEngine


class IsaacSceneAdapter(ABC):
    @abstractmethod
    def build_model(self, engine: IntegratedIsaacEngine) -> Path:
        raise NotImplementedError

    @abstractmethod
    def init_views(self, engine: IntegratedIsaacEngine) -> None:
        raise NotImplementedError

    @abstractmethod
    def apply_initcond(self, engine: IntegratedIsaacEngine) -> None:
        raise NotImplementedError

    @abstractmethod
    def apply_control(self, engine: IntegratedIsaacEngine, t: np.float64) -> None:
        raise NotImplementedError

    @abstractmethod
    def write_record(self, engine: IntegratedIsaacEngine, i_step: int, t: np.float64) -> None:
        raise NotImplementedError
