from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path


class IsaacSceneAdapter(ABC):
    @abstractmethod
    def build_model(self, engine) -> Path:
        raise NotImplementedError

    @abstractmethod
    def init_views(self, engine) -> None:
        raise NotImplementedError

    @abstractmethod
    def apply_initcond(self, engine) -> None:
        raise NotImplementedError

    @abstractmethod
    def apply_control(self, engine, t: float) -> None:
        raise NotImplementedError

    @abstractmethod
    def write_record(self, engine, i_step: int, t: float) -> None:
        raise NotImplementedError
