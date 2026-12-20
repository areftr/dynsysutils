"""Fill RunRecord plant sensors from Simscape ``simout`` (ReturnWorkspaceOutputs)."""

import numpy as np

from pymatlabutils.matlab.matlabengine import MatlabEngine

from dynsysutils.datalib.runrec import RunRec
from beartype import beartype


@beartype
def configure_simout(matlab: MatlabEngine, bd_name: str) -> None:
    """Model config: simulation output variable name ``simout``."""
    q = bd_name.replace("'", "''")
    matlab.eval(
        f"if bdIsLoaded('{q}')\n"
        f"  try, set_param('{q}', 'ReturnWorkspaceOutputs', 'on'); catch, end;\n"
        f"  try, set_param('{q}', 'ReturnWorkspaceOutputsName', 'simout'); catch, end;\n"
        f"end"
    )


@beartype
def fill_plant_sensors_from_simout(
    matlab: MatlabEngine,
    recorder: RunRec,
    times: np.ndarray,
    simout_var: str = "simout",
) -> None:
    """Assign all plant sensors from ``simout.sen`` (nested timeseries bus).

    Direct assignment only. Do not modify the arrays after they are copied.
    """
    plnt_names = list(recorder.plnt.keys())
    if len(plnt_names) == 0:
        return
    t = np.asarray(times, dtype=np.float64).reshape(-1)
    N = int(t.size)
    if N <= 0:
        return
    t_list = "[" + " ".join(f"{float(v):.16g}" for v in t) + "]"
    names_cell = "{" + ",".join(f"'{n}'" for n in plnt_names) + "}"
    matlab.eval(
        f"ss_fill_ok = false;\n"
        f"ss_fill_err = '';\n"
        f"try\n"
        f"  if ~exist('{simout_var}', 'var') || isempty({simout_var})\n"
        f"    error('simout missing');\n"
        f"  end\n"
        f"  sen_bus = {simout_var}.sen;\n"
        f"  if isa(sen_bus, 'timeseries')\n"
        f"    sen_bus = sen_bus.Data;\n"
        f"  end\n"
        f"  if isstruct(sen_bus) && isfield(sen_bus, 'signals')\n"
        f"    sen_bus = sen_bus.signals.values;\n"
        f"  end\n"
        f"  if isa(sen_bus, 'Simulink.SimulationData.Dataset') && sen_bus.numElements >= 1\n"
        f"    sen_bus = sen_bus.get(1).Values;\n"
        f"  end\n"
        f"  t_ref = {t_list}';\n"
        f"  t_ref = t_ref(:);\n"
        f"  Nref = numel(t_ref);\n"
        f"  names = {names_cell};\n"
        f"  for k = 1:numel(names)\n"
        f"    nm = names{{k}};\n"
        f"    fn = '';\n"
        f"    if isfield(sen_bus, nm)\n"
        f"      fn = nm;\n"
        f"    elseif isfield(sen_bus, ['sen_' nm])\n"
        f"      fn = ['sen_' nm];\n"
        f"    elseif isfield(sen_bus, [nm '_sen'])\n"
        f"      fn = [nm '_sen'];\n"
        f"    elseif strcmp(nm, 'sphr')\n"
        f"      if isfield(sen_bus, 'sphere_sen'), fn = 'sphere_sen'; end\n"
        f"      if isempty(fn) && isfield(sen_bus, 'sen_sphere'), fn = 'sen_sphere'; end\n"
        f"      if isempty(fn) && isfield(sen_bus, 'sphere'), fn = 'sphere'; end\n"
        f"    elseif endsWith(nm, '_sen')\n"
        f"      body = extractBefore(nm, '_sen');\n"
        f"      if isfield(sen_bus, ['sen_' body]), fn = ['sen_' body]; end\n"
        f"      if isempty(fn) && isfield(sen_bus, [body '_sen']), fn = [body '_sen']; end\n"
        f"    end\n"
        f"    if isempty(fn), continue; end\n"
        f"    root = sen_bus.(fn);\n"
        f"    export_sen_branch(root, nm, t_ref);\n"
        f"  end\n"
        f"  ss_fill_ok = true;\n"
        f"  ss_sse_vars = who('ssE_*');\n"
        f"catch ME\n"
        f"  ss_fill_err = ME.message;\n"
        f"  ss_fill_ok = false;\n"
        f"  ss_sse_vars = {{}};\n"
        f"end\n"
        f"ss_fill_ok_d = double(ss_fill_ok);"
    )
    ok = float(matlab.workspace["ss_fill_ok_d"]) > 0.5
    if not ok:
        err = str(matlab.workspace["ss_fill_err"]) if "ss_fill_err" in dir(matlab.workspace) else ""
        try:
            err = str(matlab.workspace["ss_fill_err"])
        except Exception:
            err = "unknown"
        raise RuntimeError(f"fill_plant_sensors_from_simout failed: {err}")

    raw_vars = matlab.workspace["ss_sse_vars"]
    if isinstance(raw_vars, str):
        existing_vars = {raw_vars}
    else:
        existing_vars = {str(v) for v in raw_vars}
    _EXISTING_VARS_CACHE[id(matlab)] = existing_vars
    try:
        for name in plnt_names:
            sen = recorder.plnt[name]
            _assign_branch(sen, matlab, name, N)
    finally:
        _EXISTING_VARS_CACHE.pop(id(matlab), None)


@beartype
def _assign_branch(sen, matlab: MatlabEngine, name: str, N: int) -> None:
    if sen.has_sig("org.lin.pos"):
        _put_vec(sen, "org.lin.pos", matlab, f"ssE_{name}_org_lin_pos", N, 3)
        _put_vec(sen, "org.lin.vel", matlab, f"ssE_{name}_org_lin_vel", N, 3)
        if sen.has_sig("org.lin.acc"):
            _put_vec(sen, "org.lin.acc", matlab, f"ssE_{name}_org_lin_acc", N, 3)
        _put_vec(sen, "org.rot.omega", matlab, f"ssE_{name}_org_rot_omega", N, 3)
        if sen.has_sig("org.rot.alpha"):
            _put_vec(sen, "org.rot.alpha", matlab, f"ssE_{name}_org_rot_alpha", N, 3)
        _put_quat_from_R(sen, matlab, f"ssE_{name}_org_R", N, "org.rot.quat")
        if sen.has_sig("com.pos"):
            _put_vec(sen, "com.pos", matlab, f"ssE_{name}_com_pos", N, 3)
            _put_vec(sen, "com.vel", matlab, f"ssE_{name}_com_vel", N, 3)
            if sen.has_sig("com.acc"):
                _put_vec(sen, "com.acc", matlab, f"ssE_{name}_com_acc", N, 3)
        return
    if sen.has_sig("cntc_sig") and sen.has_sig("r_cntc"):
        csig_raw = np.asarray(_get_arr(matlab, f"ssE_{name}_cntc_sig"), dtype=np.float64)
        dpen_raw = np.asarray(_get_arr(matlab, f"ssE_{name}_d_pen"), dtype=np.float64)
        fn_raw = np.asarray(_get_arr(matlab, f"ssE_{name}_Fn_cntc_mag"), dtype=np.float64)
        ff_raw = np.asarray(_get_arr(matlab, f"ssE_{name}_Ff_cntc_mag"), dtype=np.float64)
        vn_raw = np.asarray(_get_arr(matlab, f"ssE_{name}_vn_rel_cntc_mag"), dtype=np.float64)
        if dpen_raw.ndim == 2 and dpen_raw.shape[0] == N and dpen_raw.shape[1] > 1:
            idx_max = np.argmax(dpen_raw, axis=1)
            rows = np.arange(N)
            sen.get_sig("cntc_sig").data[:N] = np.max(csig_raw[:N], axis=1)
            sen.get_sig("d_pen").data[:N] = dpen_raw[rows, idx_max]
            sen.get_sig("Fn_cntc_mag").data[:N] = np.sum(fn_raw[:N], axis=1)
            sen.get_sig("Ff_cntc_mag").data[:N] = np.sum(ff_raw[:N], axis=1)
            sen.get_sig("vn_rel_cntc_mag").data[:N] = vn_raw[rows, idx_max]
        else:
            _put_scalar(sen, "cntc_sig", matlab, f"ssE_{name}_cntc_sig", N)
            _put_scalar(sen, "d_pen", matlab, f"ssE_{name}_d_pen", N)
            _put_scalar(sen, "Fn_cntc_mag", matlab, f"ssE_{name}_Fn_cntc_mag", N)
            _put_scalar(sen, "Ff_cntc_mag", matlab, f"ssE_{name}_Ff_cntc_mag", N)
            _put_scalar(sen, "vn_rel_cntc_mag", matlab, f"ssE_{name}_vn_rel_cntc_mag", N)
        return
    if sen.has_sig("lin.pos") and (name.endswith("_sen") or name.startswith("sen_")):
        _put_vec(sen, "lin.pos", matlab, f"ssE_{name}_lin_pos", N, 3)
        _put_vec(sen, "lin.vel", matlab, f"ssE_{name}_lin_vel", N, 3)
        if sen.has_sig("lin.acc"):
            _put_vec(sen, "lin.acc", matlab, f"ssE_{name}_lin_acc", N, 3)
        _put_vec(sen, "rot.omega", matlab, f"ssE_{name}_rot_omega", N, 3)
        if sen.has_sig("rot.alpha"):
            _put_vec(sen, "rot.alpha", matlab, f"ssE_{name}_rot_alpha", N, 3)
        _put_quat_from_R(sen, matlab, f"ssE_{name}_R", N, "rot.quat")
        return
    if sen.has_sig("kin.pos"):
        dest = sen.get_sig("kin.pos").data
        if dest.ndim > 1 and dest.shape[-1] > 1:
            _put_vec(sen, "kin.pos", matlab, f"ssE_{name}_x", N, int(dest.shape[-1]))
        else:
            _put_scalar(sen, "kin.pos", matlab, f"ssE_{name}_x", N)
    if sen.has_sig("kin.vel"):
        dest = sen.get_sig("kin.vel").data
        if dest.ndim > 1 and dest.shape[-1] > 1:
            _put_vec(sen, "kin.vel", matlab, f"ssE_{name}_vel", N, int(dest.shape[-1]))
        else:
            _put_scalar(sen, "kin.vel", matlab, f"ssE_{name}_vel", N)
    if sen.has_sig("kin.acc"):
        dest = sen.get_sig("kin.acc").data
        if dest.ndim > 1 and dest.shape[-1] > 1:
            _put_vec(sen, "kin.acc", matlab, f"ssE_{name}_acc", N, int(dest.shape[-1]))
        else:
            _put_scalar(sen, "kin.acc", matlab, f"ssE_{name}_acc", N)
    if sen.has_sig("pos"):
        _put_scalar_on_axis(sen, "pos", matlab, f"ssE_{name}_x", N, axis=0, width=3)
    if sen.has_sig("vel"):
        _put_scalar_on_axis(sen, "vel", matlab, f"ssE_{name}_vel", N, axis=0, width=3)
    if sen.has_sig("acc"):
        _put_scalar_on_axis(sen, "acc", matlab, f"ssE_{name}_acc", N, axis=0, width=3)
    if sen.has_sig("kin.theta"):
        dest = sen.get_sig("kin.theta").data
        if dest.ndim > 1 and dest.shape[-1] > 1:
            _put_vec(sen, "kin.theta", matlab, f"ssE_{name}_theta", N, int(dest.shape[-1]))
        else:
            _put_scalar(sen, "kin.theta", matlab, f"ssE_{name}_theta", N)
    if sen.has_sig("kin.omega"):
        key = f"ssE_{name}_omega"
        if not _exists(matlab, key):
            key = f"ssE_{name}_vel"
        dest = sen.get_sig("kin.omega").data
        if dest.ndim > 1 and dest.shape[-1] > 1:
            _put_vec(sen, "kin.omega", matlab, key, N, int(dest.shape[-1]))
        else:
            _put_scalar(sen, "kin.omega", matlab, key, N)
    if sen.has_sig("kin.alpha"):
        key = f"ssE_{name}_alpha"
        if not _exists(matlab, key):
            key = f"ssE_{name}_acc"
        dest = sen.get_sig("kin.alpha").data
        if dest.ndim > 1 and dest.shape[-1] > 1:
            _put_vec(sen, "kin.alpha", matlab, key, N, int(dest.shape[-1]))
        else:
            _put_scalar(sen, "kin.alpha", matlab, key, N)
    if sen.has_sig("kin.lin.pos"):
        _put_vec(sen, "kin.lin.pos", matlab, f"ssE_{name}_kin_lin_pos", N, 3)
        _put_vec(sen, "kin.lin.vel", matlab, f"ssE_{name}_kin_lin_vel", N, 3)
        if sen.has_sig("kin.lin.acc"):
            _put_vec(sen, "kin.lin.acc", matlab, f"ssE_{name}_kin_lin_acc", N, 3)
    if sen.has_sig("kin.rot.quat"):
        _put_vec(sen, "kin.rot.quat", matlab, f"ssE_{name}_kin_rot_quat", N, 4)
        _put_vec(sen, "kin.rot.omega", matlab, f"ssE_{name}_kin_rot_omega", N, 3)
        if sen.has_sig("kin.rot.alpha"):
            _put_vec(sen, "kin.rot.alpha", matlab, f"ssE_{name}_kin_rot_alpha", N, 3)
    if sen.has_sig("kin.quat") and not sen.has_sig("kin.rot.quat"):
        _put_vec(sen, "kin.quat", matlab, f"ssE_{name}_kin_rot_quat", N, 4)
    if sen.has_sig("eff.trq"):
        key = f"ssE_{name}_tau"
        if not _exists(matlab, key):
            key = f"ssE_{name}_trq"
        if not _exists(matlab, key):
            key = f"ssE_{name}_eff_trq"
        sig = sen.get_sig("eff.trq")
        shape = getattr(sig, "shape", ())
        if shape == () or shape is None or (isinstance(shape, tuple) and len(shape) == 0):
            _put_scalar(sen, "eff.trq", matlab, key, N)
        else:
            _put_vec(sen, "eff.trq", matlab, key, N, 3)
    if sen.has_sig("eff.frc"):
        key = f"ssE_{name}_eff_frc"
        if not _exists(matlab, key):
            key = f"ssE_{name}_tau"
        if not _exists(matlab, key):
            key = f"ssE_{name}_force"
        sig = sen.get_sig("eff.frc")
        shape = getattr(sig, "shape", ())
        if shape == () or shape is None or (isinstance(shape, tuple) and len(shape) == 0):
            _put_scalar(sen, "eff.frc", matlab, key, N)
        else:
            _put_vec(sen, "eff.frc", matlab, key, N, 3)
    if sen.has_sig("con.frc"):
        _put_vec(sen, "con.frc", matlab, f"ssE_{name}_frc", N, 3)
    if sen.has_sig("con.trq"):
        _put_vec(sen, "con.trq", matlab, f"ssE_{name}_trq", N, 3)
    if sen.has_sig("wrench.frc"):
        key = f"ssE_{name}_frc"
        if not _exists(matlab, key):
            key = f"ssE_{name}_wrench_frc"
        _put_spring_force(sen, matlab, key, N)
    if sen.has_sig("length"):
        _put_scalar(sen, "length", matlab, f"ssE_{name}_length", N)
    if sen.has_sig("length_dot"):
        _put_scalar(sen, "length_dot", matlab, f"ssE_{name}_length_dot", N)


@beartype
def _put_spring_force(sen, matlab: MatlabEngine, key: str, N: int) -> None:
    """Map SM Spring-Damper scalar/vector force into wrench.frc (3,)."""
    if not sen.has_sig("wrench.frc"):
        return
    arr = _get_arr(matlab, key)
    if arr is None:
        return
    a = np.asarray(arr, dtype=np.float64)
    if a.ndim == 1:
        if a.size == N:
            out = np.zeros((N, 3), dtype=np.float64)
            out[:, 0] = a
        elif a.size == 3:
            out = np.tile(a.reshape(1, 3), (N, 1))
        elif a.size == 1:
            out = np.zeros((N, 3), dtype=np.float64)
            out[:, 0] = float(a[0])
        else:
            y = _put_whole(a.reshape(-1), N)
            out = np.zeros((N, 3), dtype=np.float64)
            out[:, 0] = y
    elif a.ndim == 2:
        if a.shape[0] == N and a.shape[1] >= 3:
            out = a[:, :3]
        elif a.shape[1] == N and a.shape[0] >= 3:
            out = a[:3, :].T
        elif a.shape[0] == N and a.shape[1] == 1:
            out = np.zeros((N, 3), dtype=np.float64)
            out[:, 0] = a[:, 0]
        else:
            return
    else:
        return
    sen.get_sig("wrench.frc").data[:N, ...] = out.reshape(
        sen.get_sig("wrench.frc").data[:N, ...].shape
    )


_EXISTING_VARS_CACHE: dict[int, set[str]] = {}


@beartype
def _exists(matlab: MatlabEngine, key: str) -> bool:
    cached = _EXISTING_VARS_CACHE.get(id(matlab))
    if cached is not None:
        return key in cached
    matlab.eval(f"ss_key_ok = exist('{key}', 'var');")
    result = bool(matlab.workspace["ss_key_ok"])
    return result


@beartype
def _signal_all_nan(sen, path: str) -> bool:
    if not sen.has_sig(path):
        return True
    arr = np.asarray(sen.get_sig(path).data, dtype=np.float64)
    result = not bool(np.any(np.isfinite(arr)))
    return result


@beartype
def _get_arr(matlab: MatlabEngine, key: str) -> np.ndarray | None:
    if not _exists(matlab, key):
        return None
    result = np.asarray(matlab.workspace[key], dtype=np.float64)
    return result


@beartype
def _put_scalar(sen, path: str, matlab: MatlabEngine, key: str, N: int) -> None:
    if not sen.has_sig(path):
        return
    arr = _get_arr(matlab, key)
    if arr is None:
        return
    y = np.asarray(arr, dtype=np.float64).reshape(-1)
    if y.size == 1:
        y = np.full(N, float(y[0]), dtype=np.float64)
    elif y.size != N:
        y = _put_whole(y, N)
    sen.get_sig(path).data[:N, ...] = y.reshape(sen.get_sig(path).data[:N, ...].shape)


@beartype
def _put_scalar_on_axis(
    sen,
    path: str,
    matlab: MatlabEngine,
    key: str,
    N: int,
    axis: int,
    width: int,
) -> None:
    if not sen.has_sig(path):
        return
    arr = _get_arr(matlab, key)
    if arr is None:
        return
    y = np.asarray(arr, dtype=np.float64).reshape(-1)
    if y.size == 1:
        y = np.full(N, float(y[0]), dtype=np.float64)
    elif y.size != N:
        y = _put_whole(y, N)
    out = np.zeros((N, width), dtype=np.float64)
    out[:, int(axis)] = y
    sen.get_sig(path).data[:N, ...] = out.reshape(sen.get_sig(path).data[:N, ...].shape)


@beartype
def _put_vec(sen, path: str, matlab: MatlabEngine, key: str, N: int, width: int) -> None:
    if not sen.has_sig(path):
        return
    arr = _get_arr(matlab, key)
    if arr is None:
        return
    a = np.asarray(arr, dtype=np.float64)
    if a.ndim == 1:
        if a.size == width:
            a = np.tile(a.reshape(1, width), (N, 1))
        elif a.size == N:
            a = a.reshape(N, 1)
        else:
            a = a.reshape(-1, 1)
    if a.shape[0] == width and a.shape[1] == N:
        a = a.T
    if a.shape[0] != N:
        n_copy = min(N, a.shape[0])
        out = np.zeros((N, width), dtype=np.float64)
        ncols = min(width, a.shape[1])
        out[:n_copy, :ncols] = a[:n_copy, :ncols]
        sen.get_sig(path).data[:N, ...] = out.reshape(sen.get_sig(path).data[:N, ...].shape)
        return
    out = np.zeros((N, width), dtype=np.float64)
    ncols = min(width, a.shape[1])
    out[:, :ncols] = a[:, :ncols]
    sen.get_sig(path).data[:N, ...] = out.reshape(sen.get_sig(path).data[:N, ...].shape)


@beartype
def _put_R(sen, path: str, matlab: MatlabEngine, key: str, N: int) -> None:
    if not sen.has_sig(path):
        return
    arr = _get_arr(matlab, key)
    if arr is None:
        return
    R = np.asarray(arr, dtype=np.float64)
    out = np.zeros((N, 3, 3), dtype=np.float64)
    if R.ndim == 2 and R.shape == (3, 3):
        out[:] = R
    elif R.ndim == 3 and R.shape[0] == 3 and R.shape[1] == 3:
        n_copy = min(N, int(R.shape[2]))
        for i in range(n_copy):
            out[i, :, :] = R[:, :, i]
    elif R.ndim == 3 and R.shape[-2:] == (3, 3):
        n_copy = min(N, int(R.shape[0]))
        out[:n_copy, :, :] = R[:n_copy, :, :]
    sen.get_sig(path).data[:N, ...] = out.reshape(sen.get_sig(path).data[:N, ...].shape)


@beartype
def _put_quat_from_R(sen, matlab: MatlabEngine, key: str, N: int, quat_path: str) -> None:
    if not sen.has_sig(quat_path):
        return
    arr = _get_arr(matlab, key)
    if arr is None:
        return
    R = np.asarray(arr, dtype=np.float64)
    if R.ndim == 2 and R.shape == (3, 3):
        q = _rotm2quat(R)
        sen.get_sig(quat_path).data[:N, ...] = np.tile(q, (N, 1)).reshape(
            sen.get_sig(quat_path).data[:N, ...].shape
        )
        return
    if R.ndim == 3:
        if R.shape[0] == 3 and R.shape[1] == 3:
            seq = R
            n_r = R.shape[2]
        elif R.shape[-2:] == (3, 3):
            seq = np.transpose(R, (1, 2, 0))
            n_r = R.shape[0]
        else:
            return
        qs = np.zeros((N, 4), dtype=np.float64)
        n_copy = min(N, n_r)
        for i in range(n_copy):
            qs[i, :] = _rotm2quat(seq[:, :, i])
        sen.get_sig(quat_path).data[:N, ...] = qs.reshape(
            sen.get_sig(quat_path).data[:N, ...].shape
        )


@beartype
def _put_whole(y: np.ndarray, N: int) -> np.ndarray:
    out = np.zeros(N, dtype=np.float64)
    n_copy = min(N, int(y.size))
    out[:n_copy] = y[:n_copy]
    return out


@beartype
@beartype
def _rotm2quat(R: np.ndarray) -> np.ndarray:
    m = np.asarray(R, dtype=np.float64).reshape(3, 3)
    tr = float(m[0, 0] + m[1, 1] + m[2, 2])
    if tr > 0.0:
        s = np.sqrt(tr + 1.0) * 2.0
        qw = 0.25 * s
        qx = (m[2, 1] - m[1, 2]) / s
        qy = (m[0, 2] - m[2, 0]) / s
        qz = (m[1, 0] - m[0, 1]) / s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2.0
        qw = (m[2, 1] - m[1, 2]) / s
        qx = 0.25 * s
        qy = (m[0, 1] + m[1, 0]) / s
        qz = (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2.0
        qw = (m[0, 2] - m[2, 0]) / s
        qx = (m[0, 1] + m[1, 0]) / s
        qy = 0.25 * s
        qz = (m[1, 2] + m[2, 1]) / s
    else:
        s = np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2.0
        qw = (m[1, 0] - m[0, 1]) / s
        qx = (m[0, 2] + m[2, 0]) / s
        qy = (m[1, 2] + m[2, 1]) / s
        qz = 0.25 * s
    result = np.array([qw, qx, qy, qz], dtype=np.float64)
    return result


def _body_runrec_sen(recorder: RunRec, body, role: str):
    slist = body.gen_recdata_list()
    if len(slist) == 0:
        raise RuntimeError(f"contact {role} has no sensor")
    name = slist[0].name
    if name not in recorder.plnt:
        raise RuntimeError(f"contact {role} sensor {name} is missing from the RunRec")
    result = recorder.plnt[name]
    return result


@beartype
def postprocess_spatial_contact_sensors(mdl, recorder: RunRec, matlab: MatlabEngine) -> None:
    from sciutils.rotation.quaternions import quat2rotm

    from dynsysutils.physmdl.mechanical.mechanism.utility.spatialcontact.spatialcontact import (
        SpatialContact,
    )

    mech = mdl.mechanism
    if mech is None:
        return
    for cntc in list(mech.cntc_list):
        if not isinstance(cntc, SpatialContact):
            continue
        key = cntc.uname or "cntc"
        if key not in recorder.plnt:
            continue
        sen = recorder.plnt[key]
        sen_f = _body_runrec_sen(recorder, cntc.body2, "body2")
        n = int(sen.get_sig("cntc_sig").data.shape[0])
        r_rel_f = np.asarray(_get_arr(matlab, f"ssE_{key}_r_cntc_rel_oBodyCntcB_fBodyCntcB"), dtype=np.float64)
        R_rel_all = np.asarray(_get_arr(matlab, f"ssE_{key}_R_fCntc_rel_fBodyCntcB"), dtype=np.float64)
        vt_all = np.asarray(_get_arr(matlab, f"ssE_{key}_vt_rel_cntc_2d_fCntc"), dtype=np.float64)
        dpen_raw = np.asarray(_get_arr(matlab, f"ssE_{key}_d_pen"), dtype=np.float64)
        multi_pt = dpen_raw.ndim == 2 and dpen_raw.shape[0] == n and dpen_raw.shape[1] > 1
        idx_max = np.argmax(dpen_raw[:n], axis=1) if multi_pt else None
        if multi_pt:
            fn_all = np.sum(np.asarray(_get_arr(matlab, f"ssE_{key}_Fn_cntc_mag"), dtype=np.float64)[:n], axis=1)
            ff_all = np.sum(np.asarray(_get_arr(matlab, f"ssE_{key}_Ff_cntc_mag"), dtype=np.float64)[:n], axis=1)
            vn_raw = np.asarray(_get_arr(matlab, f"ssE_{key}_vn_rel_cntc_mag"), dtype=np.float64)
            vn_all = vn_raw[np.arange(n), idx_max]
        else:
            vn_all = np.asarray(_get_arr(matlab, f"ssE_{key}_vn_rel_cntc_mag"), dtype=np.float64).reshape(-1)
            fn_all = np.asarray(_get_arr(matlab, f"ssE_{key}_Fn_cntc_mag"), dtype=np.float64).reshape(-1)
            ff_all = np.asarray(_get_arr(matlab, f"ssE_{key}_Ff_cntc_mag"), dtype=np.float64).reshape(-1)
        for path in ("org.lin.pos", "org.lin.vel", "org.rot.quat"):
            if not sen_f.has_sig(path):
                raise RuntimeError(f"contact body2 sensor is missing {path}")
        b1_key = cntc.body1.uname if cntc.body1 is not None else ""
        if b1_key in recorder.plnt:
            sen_b = _body_runrec_sen(recorder, cntc.body1, "body1")
            for path in ("org.lin.pos", "org.lin.vel", "org.rot.quat"):
                if not sen_b.has_sig(path):
                    raise RuntimeError(f"contact body1 sensor is missing {path}")
            q_b = np.asarray(sen_b.get_sig("org.rot.quat").data, dtype=np.float64)
            r_b = np.asarray(sen_b.get_sig("org.lin.pos").data, dtype=np.float64)
            R_b_seq = np.array([quat2rotm(q_b[i].reshape(4)) for i in range(n)], dtype=np.float64)
        else:
            tspan = np.asarray(recorder.timespan, dtype=np.float64).reshape(-1)
            field = getattr(mech, "field", None)
            r_b = np.zeros((n, 3), dtype=np.float64)
            R_b_seq = np.zeros((n, 3, 3), dtype=np.float64)
            for i in range(n):
                if field is not None and i < tspan.size:
                    field.update_kinematics(float(tspan[i]))
                r_b[i, :] = np.asarray(cntc.body1.runtime.frame.runtime.r_o, dtype=np.float64).reshape(3)
                R_b_seq[i, :, :] = np.asarray(cntc.body1.runtime.frame.runtime.R, dtype=np.float64).reshape(3, 3)
        r_rel = np.zeros((n, 3), dtype=np.float64)
        r_cntc = np.zeros((n, 3), dtype=np.float64)
        v_rel = np.zeros((n, 3), dtype=np.float64)
        vn_rel = np.zeros((n, 3), dtype=np.float64)
        vt_rel = np.zeros((n, 3), dtype=np.float64)
        vt_mag = np.zeros(n, dtype=np.float64)
        vn_mag = np.zeros(n, dtype=np.float64)
        Fn = np.zeros((n, 3), dtype=np.float64)
        Ff = np.zeros((n, 3), dtype=np.float64)
        F = np.zeros((n, 3), dtype=np.float64)
        mu = np.zeros(n, dtype=np.float64)
        csig_all = np.asarray(sen.get_sig("cntc_sig").data, dtype=np.float64).reshape(-1)
        for i in range(n):
            if i < csig_all.size and float(csig_all[i]) < 0.5:
                continue
            R_B = R_b_seq[i]
            if multi_pt and idx_max is not None:
                p_idx = int(idx_max[i])
                if r_rel_f.ndim == 3 and r_rel_f.shape[-1] == n:
                    pb = np.asarray(r_rel_f[:, p_idx, i], dtype=np.float64).reshape(3)
                elif r_rel_f.ndim == 3:
                    pb = np.asarray(r_rel_f[i, :, p_idx], dtype=np.float64).reshape(3)
                elif r_rel_f.ndim == 2 and r_rel_f.shape[0] == n:
                    pb = np.asarray(r_rel_f[i].reshape(-1, 3)[p_idx], dtype=np.float64).reshape(3)
                else:
                    pb = np.zeros(3, dtype=np.float64)
                if vt_all.ndim == 3 and vt_all.shape[-1] == n:
                    vt = np.asarray(vt_all[:, p_idx, i], dtype=np.float64).reshape(2)
                elif vt_all.ndim == 3:
                    vt = np.asarray(vt_all[i, :, p_idx], dtype=np.float64).reshape(2)
                elif vt_all.ndim == 2 and vt_all.shape[0] == n:
                    vt = np.asarray(vt_all[i].reshape(-1, 2)[p_idx], dtype=np.float64).reshape(2)
                else:
                    vt = np.zeros(2, dtype=np.float64)
            else:
                pb = r_rel_f[i].reshape(3)
                vt = vt_all[i].reshape(2)
            r_rel[i, :] = R_B @ pb
            r_cntc[i, :] = r_rel[i, :] + r_b[i].reshape(3)
            vn = float(vn_all[i])
            v_f = np.array([vt[0], vt[1], vn], dtype=np.float64)
            vn_f = np.array([0.0, 0.0, vn], dtype=np.float64)
            vt_f = np.array([vt[0], vt[1], 0.0], dtype=np.float64)
            if multi_pt and idx_max is not None:
                p_idx = int(idx_max[i])
                if R_rel_all.ndim == 4 and R_rel_all.shape[-1] == n:
                    R_rel = np.asarray(R_rel_all[:, :, p_idx, i], dtype=np.float64).reshape(3, 3)
                elif R_rel_all.ndim == 4:
                    R_rel = np.asarray(R_rel_all[i, :, :, p_idx], dtype=np.float64).reshape(3, 3)
                elif R_rel_all.ndim == 2 and R_rel_all.shape[0] == n:
                    R_rel = np.asarray(R_rel_all[i].reshape(-1, 3, 3)[p_idx], dtype=np.float64).reshape(3, 3).T
                else:
                    R_rel = np.eye(3, dtype=np.float64)
            elif R_rel_all.ndim == 3 and R_rel_all.shape[0] == 3 and R_rel_all.shape[1] == 3:
                R_rel = R_rel_all[:, :, i]
            else:
                R_rel = np.asarray(R_rel_all[i], dtype=np.float64).reshape(3, 3)
            R_cntc = R_B @ R_rel
            v_rel[i, :] = R_cntc @ v_f
            vn_rel[i, :] = R_cntc @ vn_f
            vt_rel[i, :] = R_cntc @ vt_f
            n_vt = float(np.linalg.norm(vt))
            vt_mag[i] = n_vt
            vn_mag[i] = float(np.linalg.norm(vn_rel[i, :]))
            Fn_mag = float(fn_all[i])
            Ff_mag = float(ff_all[i])
            Fn_f = np.array([0.0, 0.0, Fn_mag], dtype=np.float64)
            Fn[i, :] = R_cntc @ Fn_f
            if Fn_mag != 0.0 and n_vt != 0.0:
                Ff_f = np.array(
                    [-vt[0] / n_vt * Ff_mag, -vt[1] / n_vt * Ff_mag, 0.0],
                    dtype=np.float64,
                )
                Ff[i, :] = R_cntc @ Ff_f
            F[i, :] = Ff[i, :] + Fn[i, :]
            if Fn_mag != 0.0:
                mu[i] = Ff_mag / Fn_mag
        sen.get_sig("r_cntc").data[:n, :] = r_cntc
        sen.get_sig("v_rel_cntc").data[:n, :] = v_rel
        sen.get_sig("vn_rel_cntc").data[:n, :] = vn_rel
        sen.get_sig("vt_rel_cntc").data[:n, :] = vt_rel
        sen.get_sig("vt_rel_cntc_mag").data[:n] = vt_mag
        sen.get_sig("vn_rel_cntc_mag").data[:n] = vn_mag
        sen.get_sig("Fn_cntc").data[:n, :] = Fn
        sen.get_sig("Ff_cntc").data[:n, :] = Ff
        sen.get_sig("F_cntc").data[:n, :] = F
        if sen.has_sig("mu_eff"):
            sen.get_sig("mu_eff").data[:n] = mu


@beartype
def fill_mech_group_com_from_simscape_recdata(mdl, recorder: RunRec) -> None:
    """Compute sensed MechanismGroup CoM pos/vel/acc strictly from Simscape RunRec body & free-joint sensors."""
    from dynsysutils.physmdl.mechanical.mechanism.body.body import RigidBody
    from dynsysutils.physmdl.mechanical.mechanism.group import MechanismGroup
    from dynsysutils.physmdl.mechanical.mechanism.joint.free import FreeJoint

    mech = getattr(mdl, "mechanism", None)
    if mech is None:
        return

    groups: list[MechanismGroup] = []
    seen_ids: set[int] = set()

    def _collect_groups(grp: MechanismGroup) -> None:
        if id(grp) not in seen_ids:
            seen_ids.add(id(grp))
            groups.append(grp)
        for sub in grp.subgroups:
            _collect_groups(sub)

    for c in getattr(mech, "component_list", []):
        if isinstance(c, MechanismGroup):
            _collect_groups(c)
    structure = getattr(mech, "structure", None)
    if isinstance(structure, MechanismGroup):
        _collect_groups(structure)

    free_jnt = None
    for jnt in mech.joint_dict.values():
        if isinstance(jnt, FreeJoint):
            free_jnt = jnt
            break

    n = int(recorder.N)
    if n <= 0:
        return

    for grp in groups:
        if not grp.conf.sensed:
            continue
        sen_name = grp.conf.sensor_name
        if sen_name not in recorder.plnt:
            continue
        sen = recorder.plnt[sen_name]
        mass_tot = 0.0
        pos_sum = np.zeros((n, 3), dtype=np.float64)
        vel_sum = np.zeros((n, 3), dtype=np.float64)
        want_acc = sen.has_sig("acc")
        acc_sum = np.zeros((n, 3), dtype=np.float64)
        has_acc_data = want_acc

        for comp in grp.components:
            if not isinstance(comp, RigidBody) or comp.param.mass is None:
                continue
            b_slist = comp.gen_recdata_list()
            if len(b_slist) == 0:
                continue
            b_key = b_slist[0].name
            if b_key not in recorder.plnt:
                continue
            b_sen = recorder.plnt[b_key]
            if not (b_sen.has_sig("com.pos") and b_sen.has_sig("com.vel")):
                continue
            m = float(comp.param.mass)
            mass_tot += m
            pos_sum += m * np.asarray(b_sen.get_sig("com.pos").data[:n, :], dtype=np.float64)
            vel_sum += m * np.asarray(b_sen.get_sig("com.vel").data[:n, :], dtype=np.float64)
            if want_acc:
                if b_sen.has_sig("com.acc") and np.any(np.isfinite(b_sen.get_sig("com.acc").data[:n, :])):
                    acc_sum += m * np.asarray(b_sen.get_sig("com.acc").data[:n, :], dtype=np.float64)
                else:
                    has_acc_data = False

        if mass_tot <= 0.0:
            continue
        pos = pos_sum / mass_tot
        vel = vel_sum / mass_tot
        acc = acc_sum / mass_tot if has_acc_data else None

        if free_jnt is not None:
            fj_slist = free_jnt.gen_recdata_list()
            if len(fj_slist) > 0 and fj_slist[0].name in recorder.plnt:
                fj_sen = recorder.plnt[fj_slist[0].name]
                if fj_sen.has_sig("kin.lin.pos") and np.any(np.isfinite(fj_sen.get_sig("kin.lin.pos").data[:n, :])):
                    pos = pos - np.asarray(fj_sen.get_sig("kin.lin.pos").data[:n, :], dtype=np.float64)
                if fj_sen.has_sig("kin.lin.vel") and np.any(np.isfinite(fj_sen.get_sig("kin.lin.vel").data[:n, :])):
                    vel = vel - np.asarray(fj_sen.get_sig("kin.lin.vel").data[:n, :], dtype=np.float64)
                if acc is not None and fj_sen.has_sig("kin.lin.acc") and np.any(np.isfinite(fj_sen.get_sig("kin.lin.acc").data[:n, :])):
                    acc = acc - np.asarray(fj_sen.get_sig("kin.lin.acc").data[:n, :], dtype=np.float64)

        if sen.has_sig("pos"):
            sen.get_sig("pos").data[:n, :] = pos
        if sen.has_sig("vel"):
            sen.get_sig("vel").data[:n, :] = vel
        if acc is not None and sen.has_sig("acc"):
            sen.get_sig("acc").data[:n, :] = acc
