from pathlib import Path

import numpy as np

from dynsysutils.physeng.engopt import PhysEngOpt, PhysEngSolverOpt
from dynsysutils.enums import TimeDomain
from beartype import beartype


@beartype
class SimscapeOpt(PhysEngOpt):
    gui: bool
    force_rebuild: bool
    apply_format: bool
    check_format: bool
    stop_time: float
    show_bd: bool
    eng_root: str | Path | None

    def __init__(
        self,
        apply_format: bool = True,
        check_format: bool = True,
        force_rebuild: bool = False,
        gui: bool = True,
        show_bd: bool = True,
        stop_time: float = 10.0,
        solver: PhysEngSolverOpt | None = None,
        ctrl_update_td: TimeDomain = TimeDomain.Continuous,
        ts_ctrl_update: float | None = None,
        eng_root: str | Path | None = None,
    ) -> None:
        super().__init__(
            solver=solver,
            ctrl_update_td=ctrl_update_td,
            ts_ctrl_update=ts_ctrl_update,
        )
        self.gui = gui
        self.force_rebuild = force_rebuild
        self.apply_format = apply_format
        self.check_format = check_format
        self.stop_time = stop_time
        self.show_bd = show_bd
        self.eng_root = eng_root
