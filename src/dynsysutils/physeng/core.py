from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Protocol

from dynsysutils.enums import PhysicalEngineStatus, PhysicalEngineType
from dynsysutils.signals.recdata import RunRecord
from dynsysutils.simulator.simulator import SimulatorOpt
from dynsysutils.utils.subfields_repr import SubfieldsReprMixin


class PhysEngRosHandle(Protocol):
    def shutdown(self) -> None: ...


class PhysicalEngine(ABC, SubfieldsReprMixin):
    type: PhysicalEngineType
    status: PhysicalEngineStatus
    _ros_api: PhysEngRosHandle | None
    recorder: RunRecord | None

    def __init__(self, eng_type: PhysicalEngineType) -> None:
        self.type = eng_type
        self.status = PhysicalEngineStatus.Undefined
        self._ros_api = None
        self.recorder = None
        print(f"[{type(self).__name__}] type={self.type.name}")

    @abstractmethod
    def reset(self, t0: float) -> None:
        raise NotImplementedError

    @abstractmethod
    def prepare(self, opt: SimulatorOpt | None = None) -> None:
        raise NotImplementedError

    @abstractmethod
    def run(self) -> None:
        raise NotImplementedError

    def pause(self) -> None:
        self.status = PhysicalEngineStatus.Paused
        print(f"[{type(self).__name__}] pause")

    def stop(self) -> None:
        self.status = PhysicalEngineStatus.Stopped
        print(f"[{type(self).__name__}] stop")

    def shutdown(self) -> None:
        self.stop()
        if self._ros_api is not None:
            self._ros_api.shutdown()
            self._ros_api = None
        print(f"[{type(self).__name__}] shutdown")

    def create_ros_api(self, node_name: str = "physeng"):
        from dynsysutils.physeng.rosapi import PhysEngRosApi

        ros_api = PhysEngRosApi(engine=self, node_name=node_name)
        self._ros_api = ros_api
        print(f"[{type(self).__name__}] create_ros_api node={node_name}")
        return ros_api
