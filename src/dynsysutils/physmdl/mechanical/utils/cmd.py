import numpy as np

from dynsysutils.physmdl.mechanical.basic.configure import u_pack_joints

_CMD_EFF_PATHS = ("cmd.frc", "cmd.trq")
_CMD_Q_PATHS = ("cmd.pos", "cmd.theta", "cmd.lin.pos", "cmd.quat", "cmd.rot.quat")
_CMD_QD_PATHS = ("cmd.vel", "cmd.omega", "cmd.lin.vel", "cmd.rot.omega")
_CMD_QDD_PATHS = ("cmd.acc", "cmd.alpha", "cmd.lin.acc", "cmd.rot.alpha")


def _ncols(sig) -> int:
    if sig.shape is None or len(sig.shape) == 0:
        result = 1
        return result
    result = int(np.prod(sig.shape))
    return result


def resolve_cmd_target(sen, channel: str, loc: int) -> tuple[str, int] | None:
    if channel == "eff":
        paths = _CMD_EFF_PATHS
    elif channel == "q":
        paths = _CMD_Q_PATHS
    elif channel == "qd":
        paths = _CMD_QD_PATHS
    elif channel == "qdd":
        paths = _CMD_QDD_PATHS
    else:
        return None
    remaining = int(loc)
    for path in paths:
        if not sen.has_sig(path):
            continue
        n = _ncols(sen.get_sig(path))
        if remaining < n:
            result = (path, remaining)
            return result
        remaining -= n
    return None


def cmd_path_label(sen_name: str, sen, channel: str, loc: int) -> str:
    target = resolve_cmd_target(sen, channel, loc)
    if target is None:
        result = f"{sen_name}.cmd.{channel}"
        return result
    path, col = target
    n = _ncols(sen.get_sig(path))
    if n <= 1:
        result = f"{sen_name}.{path}"
        return result
    result = f"{sen_name}.{path}[{int(col)}]"
    return result


def fill_runrec_joint_cmd(mdl, rec) -> None:
    if "u_plnt" not in rec.sys:
        return
    u_all = rec.sys["u_plnt"].get_sig("u_plnt").data
    n = int(u_all.shape[0])
    for jnt in mdl.mechanism.joint_dict.values():
        for sen_j in jnt.gen_recdata_list():
            sen = rec.plnt.get(sen_j.name)
            if sen is None:
                sen = rec.plnt.get(jnt.uname)
            if sen is None:
                continue
            for i_step in range(n):
                sen.record_cmd(jnt.cmd_u(u_all[i_step]), i_step)


def state_sensor_path(jnt, signal: str, loc: int) -> str:
    name = jnt.uname
    path = f"kin.{signal}"
    n = 1
    sen_list = jnt.gen_recdata_list()
    if len(sen_list) > 0:
        sen = sen_list[0]
        for cand in (f"kin.{signal}", f"kin.lin.{signal}", f"kin.rot.{signal}", signal):
            if sen.has_sig(cand):
                path = cand
                n = _ncols(sen.get_sig(cand))
                break
    if n <= 1:
        result = f"{name}.{path}"
        return result
    result = f"{name}.{path}[{int(loc)}]"
    return result


def _sen_map_label(jnt, src: str, src_i: int, prefix: str) -> str:
    slist = jnt.gen_recdata_list()
    sen_name = jnt.uname if len(slist) == 0 else (slist[0].name or jnt.uname)
    for s, i, path, col in jnt.conf.sen_map:
        if s != src or int(i) != int(src_i) or not path.startswith(prefix):
            continue
        if int(col) < 0:
            result = f"{sen_name}.{path}"
            return result
        result = f"{sen_name}.{path}[{int(col)}]"
        return result
    result = f"{sen_name}.{src}[{int(src_i)}]"
    return result


def _pos_motion_index(jnt, k: int) -> int:
    if jnt.conf.np != jnt.conf.nv and jnt.conf.q_p_state__coor.size == jnt.conf.np:
        result = int(k)
        return result
    msk = jnt._nv_motion_mask()
    ks = [i for i in range(jnt.conf.nv) if not bool(msk[i])]
    result = int(ks[k])
    return result


def _vel_motion_index(jnt, k: int) -> int:
    msk = jnt._nv_motion_mask()
    ks = [i for i in range(jnt.conf.nv) if not bool(msk[i])]
    result = int(ks[k])
    return result


def sensor_ss_maps(mdl) -> tuple[list[tuple[int, str]], list[tuple[int, str]], list[tuple[int, str]]]:
    u_rows: list[tuple[int, str]] = []
    x_rows: list[tuple[int, str]] = []
    xd_rows: list[tuple[int, str]] = []
    if mdl.mechanism is None:
        result = (u_rows, x_rows, xd_rows)
        return result
    for jnt in u_pack_joints(mdl.mechanism):
        effort_ks = [k for k, ax in enumerate(jnt.conf.dof_structural) if ax in jnt.conf.dof_effcmd]
        for i_e in range(int(jnt.conf.u_effort_indices.size)):
            u_rows.append((
                int(jnt.conf.u_effort_indices[i_e]),
                _sen_map_label(jnt, "effort", effort_ks[i_e], "cmd"),
            ))
        msk = jnt._nv_motion_mask()
        mot_ks = [i for i in range(jnt.conf.nv) if bool(msk[i])]
        for i_m in range(int(jnt.conf.q_p_input_indices.size)):
            src_i = int(mot_ks[i_m])
            u_rows.append((int(jnt.conf.q_p_input_indices[i_m]), _sen_map_label(jnt, "q", src_i, "cmd")))
            u_rows.append((int(jnt.conf.q_v_input_indices[i_m]), _sen_map_label(jnt, "qd", src_i, "cmd")))
            u_rows.append((int(jnt.conf.q_a_input_indices[i_m]), _sen_map_label(jnt, "qdd", src_i, "cmd")))
        q_p_idx = jnt.conf.q_p_state__coor
        q_v_idx = jnt.conf.q_v_state__coor
        is_quat_jnt = jnt.conf.np != jnt.conf.nv
        slist = jnt.gen_recdata_list()
        sen_name = jnt.uname if len(slist) == 0 else (slist[0].name or jnt.uname)
        for k in range(int(q_p_idx.size)):
            src_i = _pos_motion_index(jnt, k)
            x_lbl = _sen_map_label(jnt, "q", src_i, "kin")
            x_rows.append((int(q_p_idx[k]), x_lbl))
            if is_quat_jnt and ".quat[" in x_lbl:
                xd_lbl = f"{sen_name}.kin.rot.quatdot[{k}]" if ".rot.quat[" in x_lbl else f"{sen_name}.kin.quatdot[{k}]"
            else:
                xd_lbl = _sen_map_label(jnt, "qd", src_i, "kin")
            xd_rows.append((int(q_p_idx[k]), xd_lbl))
        for k in range(int(q_v_idx.size)):
            src_i = _vel_motion_index(jnt, k)
            x_rows.append((int(q_v_idx[k]), _sen_map_label(jnt, "qd", src_i, "kin")))
            xd_rows.append((int(q_v_idx[k]), _sen_map_label(jnt, "qdd", src_i, "kin")))
    u_rows.sort(key=lambda r: r[0])
    x_rows.sort(key=lambda r: r[0])
    xd_rows.sort(key=lambda r: r[0])
    result = (u_rows, x_rows, xd_rows)
    return result


def print_model_ss_maps(mdl) -> None:
    print("--- Input Map ---")
    for idx, label in mdl.map_u_to_sensor:
        print(f"  {'u[' + str(idx) + ']':<10s} {label}")
    print(f"--- State Map (n={len(mdl.map_x_to_sensor)}) ---")
    for idx, label in mdl.map_x_to_sensor:
        print(f"  {'x[' + str(idx) + ']':<10s} {label}")
    print(f"--- State Derivative (xdot) Map (n={len(mdl.map_xdot_to_sensor)}) ---")
    for idx, label in mdl.map_xdot_to_sensor:
        print(f"  {'xdot[' + str(idx) + ']':<10s} {label}")
