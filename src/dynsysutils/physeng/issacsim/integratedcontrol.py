from dynsysutils.physeng.physeng import PhysicalEngine
from dynsysutils.physeng.engopt import PhysEngOpt

import numpy as np
from dynsysutils.datalib.runrec import RunRec


class IsaacDriverIntegratedEngine(PhysicalEngine):
    """Integrated Isaac path: register a Python controller on Kit physics steps.

    NVIDIA pattern (Isaac Sim 4.5 Core API):
      world.add_physics_callback("ctrl", callback_fn=on_physics_step)
      # in on_physics_step(step_size):
      #   u, xdot = controller.calculate(t, y, x)
      #   art.apply_action(ArticulationAction(joint_efforts=u))

    Kit owns the solve loop; the product engine supplies sensing + apply_action
    in the callback. Prefer physics-rate callbacks over render-rate control.
    """

    def __init__(
        self,
        opt: PhysEngOpt | None = None,
    ) -> None:
        if opt is None:
            opt = PhysEngOpt()
        super().__init__(
            plant=None,
            opt=opt,
            name="isaacsim",
        )
        self._physics_callback = None

    def reset(self, t0: np.float64) -> None:
        raise NotImplementedError(
            "IsaacDriverIntegratedEngine.reset requires Isaac Kit; "
            "use world.reset and register_kit_physics_callback for in-process control"
        )

    def prepare(self, opt: PhysEngOpt | None = None) -> None:
        _ = opt
        raise NotImplementedError(
            "IsaacDriverIntegratedEngine.prepare requires Kit. Prefer DriverIntegrated "
            "product engines under Soft python.sh."
        )

    def run(self, runopt=None) -> RunRec:
        raise NotImplementedError(
            "IsaacDriverIntegratedEngine.run requires Kit. Prefer DriverIntegrated "
            "product engines under Soft python.sh / run_with_isaac.sh"
        )

    def register_kit_physics_callback(self, world, controller, art) -> None:
        raise NotImplementedError


IsaacIntegratedEngine = IsaacDriverIntegratedEngine
IsaacIntegratedControlEngine = IsaacDriverIntegratedEngine
