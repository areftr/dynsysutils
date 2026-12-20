import os

from dynsysutils.controller.controller import Controller
from dynsysutils.physeng.physeng import PhysicalEngine
from dynsysutils.physeng.engopt import PhysEngOpt
from dynsysutils.plnt.plant import PhysicalPlant


def default_isaac_gui() -> bool:
    display = os.environ.get("DISPLAY", "").strip()
    result = len(display) > 0
    return result


def ensure_isaac_runtime_env() -> None:
    os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
    os.environ.setdefault("OMNI_KIT_ALLOW_ROOT", "1")


class IntegratedIsaacEngine(PhysicalEngine):
    """Base for Kit-backed integrated Isaac engines (same-process PhysX callback).

    Product engines must launch under Soft ``python.sh`` / ``run_with_isaac.sh``.
    Pattern: World.add_physics_callback → controller.calculate → ArticulationAction.
    """

    _kit_app: object | None

    def __init__(
        self,
        plant: PhysicalPlant,
        controller: Controller,
        opt: PhysEngOpt | None = None,
        name: str = "isaacsim",
    ) -> None:
        ensure_isaac_runtime_env()
        super().__init__(
            plant=plant,
            controller=controller,
            opt=opt,
            name=name,
        )
        self._kit_app = None

    def require_isaac_kit(self) -> None:
        try:
            import importlib

            importlib.import_module("omni.isaac.kit")
        except ImportError as exc:
            raise RuntimeError(
                "Isaac Kit not available. Launch under Soft python.sh / run_with_isaac.sh."
            ) from exc
