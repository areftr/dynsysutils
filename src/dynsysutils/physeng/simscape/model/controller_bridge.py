import importlib.util
import pickle
import sys
import textwrap
from pathlib import Path

import numpy as np

from pymatlabutils.matlab.matlabengine import MatlabEngine

from dynsysutils.controller.controller import Controller
from beartype import beartype

_controller = None
_BIND_PATH = Path("/tmp/dynsysutils_simscape_controller_bind.pkl")
_plant_module_prefixes: list[str] = []


@beartype
def register_plant_module_prefix(prefix: str) -> None:
    p = str(prefix).strip()
    if not p:
        return
    if not p.endswith("."):
        p = p + "."
    if p not in _plant_module_prefixes:
        _plant_module_prefixes.append(p)


@beartype
def bind(controller: Controller, plant_module_prefixes: tuple[str, ...] = ()) -> None:
    global _controller
    for prefix in plant_module_prefixes:
        register_plant_module_prefix(prefix)
    _controller = controller
    _BIND_PATH.write_bytes(pickle.dumps(controller, protocol=pickle.HIGHEST_PROTOCOL))


@beartype
def ensure_bound() -> None:
    global _controller
    if _controller is not None:
        return
    if not _BIND_PATH.is_file():
        raise RuntimeError("simscape_controller_bridge: bind(controller) was not called")
    reload_modules_for_unpickle()
    _controller = pickle.loads(_BIND_PATH.read_bytes())


@beartype
def reload_modules_for_unpickle() -> None:
    """Refresh dynsysutils / registered plant modules in this interpreter (MATLAB Python caches)."""
    import importlib
    import os
    import sys

    prefixes: list[str] = ["dynsysutils.", "sciutils."]
    prefixes.extend(_plant_module_prefixes)
    env = os.environ.get("DYNSYSUTILS_PLANT_MODULE_PREFIXES", "")
    for raw in env.split(","):
        item = raw.strip()
        if not item:
            continue
        if not item.endswith("."):
            item = item + "."
        if item not in prefixes:
            prefixes.append(item)
    names = [name for name in list(sys.modules) if name.startswith(tuple(prefixes))]
    names.sort(key=lambda n: n.count("."))
    for name in names:
        mod = sys.modules.get(name)
        if mod is None:
            continue
        try:
            importlib.reload(mod)
        except Exception:
            continue


@beartype
def _pack_ctrl_data(controller: Controller, ctrl_data_dict: dict) -> np.ndarray:
    from dynsysutils.datalib.utils import pack_layout_values

    if not isinstance(ctrl_data_dict, dict) or len(ctrl_data_dict) == 0:
        result = np.zeros(0, dtype=np.float64)
        return result
    layout_fn = getattr(controller, "ctrl_data_layout", None)
    if callable(layout_fn):
        lay = layout_fn()
        # Accept either bag-prefixed paths (ctrl_req.p_trck_ref) or leaf keys
        flat_values: dict[str, np.ndarray] = {}
        for path, arr in ctrl_data_dict.items():
            flat_values[str(path)] = np.asarray(arr, dtype=np.float64)
        # Fill missing layout paths from unprefixed leaf names when unique
        from dynsysutils.datalib.utils import layout_flat_entries

        for path, _shape in layout_flat_entries(lay):
            if path in flat_values:
                continue
            leaf = path.split(".")[-1]
            if leaf in ctrl_data_dict:
                flat_values[path] = np.asarray(ctrl_data_dict[leaf], dtype=np.float64)
        # Only pack paths that exist in flat_values; zero-fill missing
        for path, shape in layout_flat_entries(lay):
            if path not in flat_values:
                flat_values[path] = np.zeros(shape, dtype=np.float64)
        result = pack_layout_values(lay, flat_values)
        return result
    parts: list[np.ndarray] = []
    for key in sorted(ctrl_data_dict.keys()):
        parts.append(np.asarray(ctrl_data_dict[key], dtype=np.float64).reshape(-1))
    if len(parts) == 0:
        result = np.zeros(0, dtype=np.float64)
        return result
    result = np.concatenate(parts)
    return result


@beartype
def step(t, y_meas, t_meas, x_ctrl, dt=0.0):
    _ = dt
    ensure_bound()
    y = np.asarray(y_meas, dtype=np.float64).reshape(-1)
    x = np.asarray(x_ctrl, dtype=np.float64).reshape(-1)
    if y.size == 0:
        nu = int(getattr(_controller, "nu", 1))
        n = int(getattr(_controller, "n", 0))
        u_out = np.zeros(nu, dtype=np.float64)
        xdot_out = np.zeros(n, dtype=np.float64)
        ctrl_flat = np.zeros(0, dtype=np.float64)
        return u_out, xdot_out, ctrl_flat
    t_run = np.float64(float(t))
    t_m = np.float64(float(t_meas))
    out = _controller.calculate(t_run, y, t_m, x)
    if len(out) == 2:
        u, xdot = out
        ctrl_data_dict = {}
    else:
        u, xdot, ctrl_data_dict = out
    u_out = np.asarray(u, dtype=np.float64).reshape(-1)
    xdot_out = np.asarray(xdot, dtype=np.float64).reshape(-1)
    ctrl_flat = _pack_ctrl_data(_controller, ctrl_data_dict if isinstance(ctrl_data_dict, dict) else {})
    return u_out, xdot_out, ctrl_flat


@beartype
def _load_bridge_module(dir_path: Path, module_name: str):
    module_py = dir_path / f"{module_name}.py"
    if not module_py.is_file():
        raise FileNotFoundError(f"bridge dir missing {module_py}")
    qual = f"matlab_bridge_{module_name}_{abs(hash(dir_path.as_posix()))}"
    spec = importlib.util.spec_from_file_location(qual, module_py)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load {module_py}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[qual] = mod
    spec.loader.exec_module(mod)
    return mod


@beartype
def ensure_dir_on_matlab_path(matlab: MatlabEngine, dir: str | Path) -> None:
    root = Path(dir).resolve()
    root_s = root.as_posix().replace("'", "''")
    matlab.eval(
        f"this_dir = '{root_s}';\n"
        f"path_cells = strsplit(path, pathsep);\n"
        f"for i = 1:numel(path_cells)\n"
        f"  path_i = char(path_cells{{i}});\n"
        f"  if isempty(path_i), continue; end\n"
        f"  if strcmp(path_i, this_dir), continue; end\n"
        f"  if contains(path_i, [filesep 'engine' filesep 'simscape'])\n"
        f"    rmpath(path_i);\n"
        f"  end\n"
        f"end\n"
        f"clear path_cells path_i this_dir i;\n"
        f"addpath('{root_s}', '-begin');\n"
        f"cd('{root_s}');"
    )


@beartype
def _controller_bridge_py_source(module_name: str, pkl_name: str) -> str:
    template = f'''\
"""MATLAB Python controller bridge ({module_name}.py).

Generated by dynsysutils.physeng.simscape.model.controller_bridge.bind_controller.
"""

from pathlib import Path
import pickle

import numpy as np

_DIR = Path(__file__).resolve().parent
CALLABLE_PKL = _DIR / "{pkl_name}"


class SharedBridge:
    def __init__(self) -> None:
        self.target = None

    def set_target(self, target) -> None:
        self.target = target

    def ensure_target(self) -> None:
        if self.target is not None:
            return None
        if not CALLABLE_PKL.is_file():
            raise RuntimeError(
                f"SharedBridge: no target bound and missing {{CALLABLE_PKL}}"
            )
        with CALLABLE_PKL.open("rb") as f:
            self.target = pickle.load(f)


SHARED = SharedBridge()


def store_target(target) -> Path:
    CALLABLE_PKL.parent.mkdir(parents=True, exist_ok=True)
    with CALLABLE_PKL.open("wb") as f:
        pickle.dump(target, f, protocol=pickle.HIGHEST_PROTOCOL)
    SHARED.set_target(target)
    result = CALLABLE_PKL
    return result


def controller_step(t, y_meas, t_meas, x_ctrl):
    SHARED.ensure_target()
    t_run = np.float64(float(t))
    y = np.asarray(y_meas, dtype=np.float64).reshape(-1)
    x = np.asarray(x_ctrl, dtype=np.float64).reshape(-1)
    t_m = np.float64(float(t_meas))
    out = SHARED.target.calculate(t_run, y, t_m, x)
    u_plnt = np.asarray(out[0], dtype=np.float64).reshape(-1)
    xdot_ctrl = np.asarray(out[1], dtype=np.float64).reshape(-1)
    result = (u_plnt, xdot_ctrl)
    return result
'''
    result = textwrap.dedent(template)
    return result


@beartype
def _controller_matlab_source(matlab_name: str, module_name: str) -> str:
    template = f'''\
function [u_plnt, xdot_ctrl] = {matlab_name}(t_run, y_meas, t_meas, x_ctrl)
%{matlab_name.upper()} Persistent bridge to {module_name}.py in this directory.
persistent controller_step
if isempty(controller_step)
    here = fileparts(mfilename("fullpath"));
    pe = pyenv;
    if pe.Status == "NotLoaded"
        pyenv(Version="{sys.executable}");
    end
    if count(py.sys.path, here) > 0
        remove(py.sys.path, here);
    end
    insert(py.sys.path, int32(0), here);
    py.importlib.invalidate_caches();
    try
        pyrun("import sys; sys.modules.pop('{module_name}', None)");
    catch
    end
    mod = py.importlib.import_module('{module_name}');
    mod = py.importlib.reload(mod);
    controller_step = mod.controller_step;
end
y = double(y_meas(:));
if nargin < 4 || isempty(x_ctrl)
    x = zeros(0, 1);
else
    x = double(x_ctrl(:));
end
if nargin < 3 || isempty(t_meas)
    tm = double(t_run);
else
    tm = double(t_meas);
end
tt = double(t_run);
result = controller_step(tt, y, tm, x);
u_plnt = double(result{{1}});
u_plnt = u_plnt(:);
xdot_ctrl = double(result{{2}});
xdot_ctrl = xdot_ctrl(:);
if isempty(xdot_ctrl)
    xdot_ctrl = zeros(0, 1);
end
end
'''
    result = textwrap.dedent(template)
    return result


@beartype
def bind_controller(
    matlab: MatlabEngine,
    dir: str | Path,
    controller: Controller,
    *,
    module_name: str = "bridge",
    matlab_name: str = "controller",
    pkl_name: str | None = None,
    purge_modules: bool = True,
) -> dict[str, Path]:
    """Write ``bridge.py`` + ``controller.m`` under *dir* and bind *controller*.

    Default files:
    - ``{module_name}.py`` (default ``bridge.py``)
    - ``{matlab_name}.m`` (default ``controller.m``)
    - ``{module_name}.pkl`` (default ``bridge.pkl``)
    """
    root = Path(dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    pkl = pkl_name if pkl_name is not None else f"{module_name}.pkl"
    shared_py = root / f"{module_name}.py"
    matlab_m = root / f"{matlab_name}.m"
    shared_py.write_text(
        _controller_bridge_py_source(module_name, pkl),
        encoding="utf-8",
    )
    matlab_m.write_text(
        _controller_matlab_source(matlab_name, module_name),
        encoding="utf-8",
    )
    mod = _load_bridge_module(root, module_name)
    pkl_path = mod.store_target(controller)
    ensure_dir_on_matlab_path(matlab, root)
    matlab.eval(f"clear {matlab_name};")

    top = type(controller).__module__.split(".")[0]
    pkg_paths: list[str] = [root.as_posix()]
    if top and top not in ("dynsysutils", "builtins", "__main__"):
        cmod = sys.modules.get(top)
        if cmod is not None and getattr(cmod, "__file__", None) is not None:
            pkg_paths.append(str(Path(cmod.__file__).resolve().parent.parent))
    for p in list(sys.path):
        if not p:
            continue
        if p.endswith("dynsysutils/src") or p.endswith("sciutils/src") or p.endswith("pymatlabutils/src"):
            pkg_paths.append(p)
    seen: set[str] = set()
    path_cmds: list[str] = []
    for p in pkg_paths:
        if p in seen:
            continue
        seen.add(p)
        pe = p.replace("'", "''")
        path_cmds.append(
            f"if count(py.sys.path, '{pe}') > 0; remove(py.sys.path, '{pe}'); end; "
            f"insert(py.sys.path, int32(0), '{pe}');"
        )
    module_s = module_name.replace("'", "''")
    pkl_s = pkl_path.as_posix().replace("'", "''")
    ctrl_module = type(controller).__module__
    ctrl_module_s = ctrl_module.replace("'", "''")
    top_s = top.replace("'", "''") if top else ""
    reload_prefixes = ["dynsysutils", "sciutils", "beartype"]
    if top_s and top_s not in reload_prefixes and top_s not in ("builtins", "__main__"):
        reload_prefixes.append(top_s)
    prefixes_py = "(" + ",".join(f"'{p}'" for p in reload_prefixes) + ")"
    # Drop cached modules (children first), then fresh-import the controller
    # module so pickle load binds to one class identity (reload breaks beartype /
    # NamedTuple isinstance across duplicate ControllerResult types).
    if purge_modules:
        refresh_py = (
            "import importlib, sys;"
            f"prefixes={prefixes_py};"
            "names=sorted("
            "[n for n in list(sys.modules) if any(n==p or n.startswith(p+'.') for p in prefixes)],"
            "key=lambda n: -n.count('.'));"
            "[sys.modules.pop(n, None) for n in names];"
            f"importlib.import_module('{ctrl_module}');"
        )
    else:
        refresh_py = f"import importlib; importlib.import_module('{ctrl_module}');"
    refresh_py_s = refresh_py.replace("'", "''")
    matlab.eval(
        f"pe = pyenv;\n"
        f"if pe.Status == 'NotLoaded'; pyenv('Version', '{sys.executable}'); end;\n"
        + "\n".join(path_cmds)
        + "\n"
        f"py.importlib.invalidate_caches();\n"
        f"try, pyrun('{refresh_py_s}'); catch, end;\n"
        f"try, pyrun(\"import sys; sys.modules.pop('{module_s}', None)\"); catch, end;\n"
        f"mod = py.importlib.import_module('{module_s}');\n"
        f"mod = py.importlib.reload(mod);\n"
        f"pk = py.importlib.import_module('pickle');\n"
        f"fid = py.open('{pkl_s}', 'rb');\n"
        f"obj = pk.load(fid);\n"
        f"fid.close();\n"
        f"mod.SHARED.set_target(obj);"
    )
    result = {
        "shared_py": shared_py.resolve(),
        "pickle": pkl_path.resolve(),
        "matlab_m": matlab_m.resolve(),
    }
    return result
