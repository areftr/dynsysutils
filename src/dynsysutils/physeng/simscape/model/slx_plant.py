import pickle
from pathlib import Path

import numpy as np

from dynsysutils.physeng.simscape.model.controller_bridge import ensure_dir_on_matlab_path
from dynsysutils.physeng.simscape.model.plant import (
    _check_session,
    _mechanical_mechanism,
    ensure_initcond,
    ensure_per_component,
    plant_geom,
)
from dynsysutils.physeng.simscape.model.plant_assembly import ensure_assembly
from dynsysutils.physeng.simscape.model.plant_comp_spatialcontact import (
    bind_spatial_contact_bridges,
)
from dynsysutils.physeng.simscape.model.plant_iomap import (
    ensure_plnt_input,
    ensure_plant_output,
)
from dynsysutils.physeng.simscape.model.plant_output_bridge import bind_plant
from dynsysutils.physeng.simscape.model.plant_compshells import ensure as ensure_comp_shells
from dynsysutils.physeng.simscape.model.layout import LayoutGrid, PlantLayoutGeom
from dynsysutils.physmdl.iomap import SensorOutputMapEntry
from dynsysutils.physmdl.mechanical.mechanism.mechanism import Mechanism
from dynsysutils.physmdl.model import PhysicalModel
from dynsysutils.plnt.plant import PhysicalPlant
from pymatlabutils.matlab.matlabengine import MatlabEngine
from pymatlabutils.simulink.slx import Slx
from beartype import beartype


@beartype
class SlxPlant(Slx):
    """Multibody plant BD: `{plant.name}.slx` with subsystem `{plant.name}` as Subsystem Reference."""

    physical_plant: PhysicalModel | None
    map_y_to_sensor: list[SensorOutputMapEntry]
    apply_format: bool
    force_rebuild: bool
    plant_ss: str
    _layout_grid: LayoutGrid | None
    _kin_right_x: int | None
    gui: bool

    def __init__(self, dir: str | Path, name: str, matlab: MatlabEngine) -> None:
        super().__init__(dir=dir, name=name, matlab=matlab)
        self.physical_plant = None
        self.map_y_to_sensor = []
        self.apply_format = True
        self.force_rebuild = False
        self.plant_ss = str(name)
        self._layout_grid = None
        self._kin_right_x = None
        self.gui = False

    def ssref_name(self) -> str:
        result = f"{self.name}_ssref"
        return result

    def ssref_path(self) -> Path:
        result = (self.dir / f"{self.ssref_name()}.slx").resolve()
        return result

    def abs_ssref_path_str(self) -> str:
        result = self.ssref_path().as_posix().replace("'", "''")
        return result

    def saved_mdl_path(self) -> Path:
        return (self.dir / f"{self.name}_mdl.pkl").resolve()

    def load_saved_mdl(self) -> PhysicalModel | None:
        p = self.saved_mdl_path()
        if not p.is_file():
            return None
        try:
            with p.open("rb") as f:
                obj = pickle.load(f)
            if isinstance(obj, PhysicalModel):
                return obj
        except Exception:
            return None
        return None

    def save_mdl(self, mdl: PhysicalModel) -> Path:
        p = self.saved_mdl_path()
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("wb") as f:
            pickle.dump(mdl, f, protocol=pickle.HIGHEST_PROTOCOL)
        return p

    def is_plant_identical(self, mdl: PhysicalModel) -> bool:
        if not self.filepath.is_file() or not self.ssref_path().is_file():
            return False
        saved = self.load_saved_mdl()
        if saved is None:
            return False
        return saved.is_identical(mdl)

    def save_ssref(self) -> Path | None:
        """Save plant Subsystem Reference to its absolute path."""
        ref = self.ssref_name()
        q_path = self.abs_ssref_path_str()
        self.matlab.eval(
            f"if bdIsLoaded('{ref}')\n"
            f"  save_system('{ref}', '{q_path}');\n"
            f"elseif exist('{q_path}', 'file')\n"
            f"  load_system('{q_path}');\n"
            f"  save_system('{ref}', '{q_path}');\n"
            f"end"
        )
        if self.ssref_path().is_file():
            return self.ssref_path()
        return None

    def save(self) -> Path:
        """Save plant BD and ssref (same absolute eng_root)."""
        path = self.abs_model_path_str()
        self.matlab.eval(
            f"if ~bdIsLoaded('{self.name}')\n"
            f"  load_system('{path}');\n"
            f"end\n"
            f"save_system('{self.name}', '{path}', 'SaveDirtyReferencedModels', 'on');"
        )
        self.save_ssref()
        return self.filepath

    def _geom(self) -> PlantLayoutGeom:
        result = plant_geom(self)
        return result

    def _mechanical_mechanism(self) -> Mechanism:
        if self.physical_plant is None:
            raise RuntimeError("SlxPlant.physical_plant is not set")
        result = _mechanical_mechanism(self.physical_plant)
        return result

    def plant_subsystem_name(self) -> str:
        if self.physical_plant is None:
            raise RuntimeError("SlxPlant.physical_plant is not set")
        result = str(self.physical_plant.name)
        return result

    def _assemble(
        self,
        physical_plant: PhysicalModel,
        x0: np.ndarray,
        force_rebuild: bool = False,
        apply_format: bool = True,
        save: bool = True,
        open_bd: bool = False,
        map_y_to_sensor: list[SensorOutputMapEntry] | None = None,
    ) -> Path:
        _check_session(self.matlab)
        self.physical_plant = physical_plant
        self.force_rebuild = force_rebuild
        self.apply_format = apply_format
        self.map_y_to_sensor = [] if map_y_to_sensor is None else list(map_y_to_sensor)
        self._layout_grid = None
        self._kin_right_x = None
        self.path = self.name
        plant_ss_name = self.plant_subsystem_name()
        self.plant_ss = f"{self.name}/{plant_ss_name}"
        self.ensure_dir()
        self.ensure_file(open_bd=open_bd)
        self.ensure_subsystem(plant_ss_name, "[280 40 700 320]")
        if self.force_rebuild:
            self.children[plant_ss_name].clear_subsystem()
        ensure_plnt_input(self)
        ensure_comp_shells(self)
        mech = self._mechanical_mechanism()
        if hasattr(physical_plant, "runtime") and hasattr(physical_plant, "_update_primitive"):
            physical_plant.runtime.time = np.float64(0.0)
            physical_plant._update_primitive(
                np.asarray(x0, dtype=np.float64).reshape(-1),
                np.zeros(int(getattr(physical_plant, "nu", 0)), dtype=np.float64),
            )
        ensure_per_component(self, mech)
        ensure_assembly(self, mech)
        ensure_plant_output(self)
        if not save:
            result = self.filepath
            return result
        result = self.save()
        return result

    # ------------------------------------------------------------------
    # Section 1: Equality check & structural ensure
    # ------------------------------------------------------------------

    def ensure(
        self,
        physical_plant: PhysicalModel,
        x0: np.ndarray,
        *,
        plant: PhysicalPlant | None = None,
        force_rebuild: bool = False,
        apply_format: bool = True,
        check_format: bool | None = None,
        open_bd: bool = False,
        map_y_to_sensor: list[SensorOutputMapEntry] | None = None,
    ) -> bool:
        """Ensure plant BD & ssref match *physical_plant*; returns True if rebuilt."""
        if check_format is None:
            check_format = apply_format
        if not self.matlab.connected:
            self.matlab.connect_session()
        self.matlab.ensure_paths()
        self.ensure_dir()
        ensure_dir_on_matlab_path(self.matlab, self.dir)

        if not force_rebuild and self.is_plant_identical(physical_plant):
            self.physical_plant = physical_plant
            self.map_y_to_sensor = [] if map_y_to_sensor is None else list(map_y_to_sensor)
            if plant is not None:
                self.matlab.eval("clear plant_output;")
                bind_plant(
                    self.matlab,
                    self.dir,
                    plant,
                    module_name="plant_output",
                    matlab_name="plant_output",
                )
            bind_spatial_contact_bridges(self)
            return False

        # Not identical (or force_rebuild=True): wipe old BD & ssref and rebuild cleanly
        ref = self.ssref_name()
        ref_path = self.abs_ssref_path_str()
        mdl_path = self.abs_model_path_str()
        self.matlab.eval(
            f"if bdIsLoaded('{self.name}'), close_system('{self.name}', 0); end\n"
            f"if bdIsLoaded('{ref}'), close_system('{ref}', 0); end\n"
            f"if exist('{mdl_path}', 'file'), delete('{mdl_path}'); end\n"
            f"if exist('{ref_path}', 'file'), delete('{ref_path}'); end"
        )
        self.ensure_file(open_bd=open_bd)
        plant_ss_name = str(physical_plant.name)
        self._assemble(
            physical_plant=physical_plant,
            x0=x0,
            force_rebuild=True,
            apply_format=check_format,
            save=False,
            open_bd=False,
            map_y_to_sensor=map_y_to_sensor,
        )
        self._ensure_subsystem_reference(plant_ss_name)
        self.save()
        self.save_mdl(physical_plant)
        if plant is not None:
            self.matlab.eval("clear plant_output;")
            bind_plant(
                self.matlab,
                self.dir,
                plant,
                module_name="plant_output",
                matlab_name="plant_output",
            )
        if not open_bd:
            self.close_loaded()
            ref = self.ssref_name()
            self.matlab.eval(
                f"if bdIsLoaded('{ref}')\n"
                f"  close_system('{ref}', 0);\n"
                f"end"
            )
        return True

    # ------------------------------------------------------------------
    # Section 2: RunRec ToWorkspace settings & initial conditions
    # ------------------------------------------------------------------

    def apply_runrec_ts(self) -> None:
        """Configure ToWorkspace blocks inside plant ssref for timeseries recording."""
        ref = self.ssref_name()
        ref_path = self.abs_ssref_path_str()
        self.matlab.eval(
            f"was_loaded = bdIsLoaded('{ref}');\n"
            f"if ~was_loaded && exist('{ref_path}', 'file')\n"
            f"  load_system('{ref_path}');\n"
            f"end\n"
            f"if bdIsLoaded('{ref}')\n"
            f"  try, set_param('{ref}', 'Lock', 'off'); catch, end\n"
            f"  blks = find_system('{ref}', 'LookUnderMasks', 'all', "
            f"'FollowLinks', 'on', 'MatchFilter', @Simulink.match.allVariants, "
            f"'BlockType', 'ToWorkspace');\n"
            f"  for i = 1:numel(blks)\n"
            f"    set_param(blks{{i}}, 'SaveFormat', 'Timeseries');\n"
            f"    set_param(blks{{i}}, 'SampleTime', '-1');\n"
            f"    set_param(blks{{i}}, 'MaxDataPoints', 'inf');\n"
            f"    set_param(blks{{i}}, 'Decimation', '1');\n"
            f"  end\n"
            f"end"
        )

    def apply_initcond(
        self,
        x0: np.ndarray,
        xdot0: np.ndarray | None = None,
        xddot0: np.ndarray | None = None,
        open_bd: bool = False,
    ) -> None:
        """Apply initial conditions to plant ssref and save."""
        ref = self.ssref_name()
        ref_path = self.abs_ssref_path_str()
        self.matlab.eval(
            f"if ~bdIsLoaded('{ref}')\n"
            f"  load_system('{ref_path}');\n"
            f"end\n"
            f"try, set_param('{ref}', 'Lock', 'off'); catch, end;"
        )
        old_ss = self.plant_ss
        self.plant_ss = ref
        try:
            ensure_initcond(self, x0, xdot0=xdot0, xddot0=xddot0)
        finally:
            self.plant_ss = old_ss
        self.save_ssref()
        if not open_bd:
            self.close_loaded()
            self.matlab.eval(
                f"if bdIsLoaded('{ref}')\n"
                f"  close_system('{ref}', 0);\n"
                f"end"
            )

    def _ensure_subsystem_reference(self, plant_ss_name: str) -> None:
        """Convert plant subsystem to Subsystem Reference (absolute paths only, no cd)."""
        ref = self.ssref_name()
        blk = f"{self.name}/{plant_ss_name}"
        plant_path = self.abs_model_path_str()
        ref_path = self.abs_ssref_path_str()
        self.matlab.eval(
            f"if ~bdIsLoaded('{self.name}')\n"
            f"  load_system('{plant_path}');\n"
            f"end\n"
            f"if isempty(find_system('{self.name}', 'SearchDepth', 1, "
            f"'MatchFilter', @Simulink.match.allVariants, 'Name', '{plant_ss_name}'))\n"
            f"  error('SlxPlant: missing subsystem {plant_ss_name}');\n"
            f"end\n"
            f"ref_path = '{ref_path}';\n"
            f"is_ssref = false;\n"
            f"try\n"
            f"  rs = get_param('{blk}', 'ReferencedSubsystem');\n"
            f"  is_ssref = ~isempty(rs);\n"
            f"catch\n"
            f"  is_ssref = false;\n"
            f"end\n"
            f"if ~is_ssref\n"
            f"  if bdIsLoaded('{ref}'), close_system('{ref}', 0); end\n"
            f"  if exist(ref_path, 'file')\n"
            f"    delete(ref_path);\n"
            f"  end\n"
            f"  shadow = fullfile(pwd, '{ref}.slx');\n"
            f"  if exist(shadow, 'file') && ~strcmp(shadow, ref_path)\n"
            f"    delete(shadow);\n"
            f"  end\n"
            f"  Simulink.SubsystemReference.convertSubsystemToSubsystemReference("
            f"'{blk}', ref_path);\n"
            f"else\n"
            f"  try, set_param('{blk}', 'ReferencedSubsystem', '{ref}'); catch, end;\n"
            f"end\n"
            f"if ~bdIsLoaded('{ref}')\n"
            f"  load_system(ref_path);\n"
            f"end\n"
            f"if strcmp(get_param('{ref}', 'BlockDiagramType'), 'model')\n"
            f"  try, set_param('{ref}', 'SimMechanicsOpenEditorOnUpdate', 'off'); catch, end;\n"
            f"end\n"
            f"save_system('{ref}', ref_path);"
        )

    def set_mechanics_explorer(self, enabled: bool) -> None:
        """GUI flag: only toggle Mechanics Explorer (no BD open / no extra sim)."""
        on_off = "on" if enabled else "off"
        ref = self.ssref_name()
        self.matlab.eval(
            f"if bdIsLoaded('{self.name}') && "
            f"strcmp(get_param('{self.name}', 'BlockDiagramType'), 'model')\n"
            f"  try, set_param('{self.name}', "
            f"'SimMechanicsOpenEditorOnUpdate', '{on_off}'); catch, end;\n"
            f"end\n"
            f"if bdIsLoaded('{ref}') && "
            f"strcmp(get_param('{ref}', 'BlockDiagramType'), 'model')\n"
            f"  try, set_param('{ref}', "
            f"'SimMechanicsOpenEditorOnUpdate', '{on_off}'); catch, end;\n"
            f"end"
        )

    def run_gui(self, stop_time: float) -> None:
        _ = stop_time
        self.set_mechanics_explorer(True)
