import numpy as np


def normalize_time_args(
    t_span: np.ndarray | list[float] | tuple[float, ...],
    t_eval: np.ndarray | list[float] | None,
) -> tuple[tuple[float, float], np.ndarray | None]:
    t_in = np.asarray(t_span, dtype=float).reshape(-1)
    if t_in.size < 2:
        raise ValueError("t_span must contain at least two time points")
    span = (float(t_in[0]), float(t_in[-1]))
    if t_eval is not None:
        eval_pts = np.asarray(t_eval, dtype=float).reshape(-1)
    elif t_in.size > 2:
        eval_pts = t_in
    else:
        eval_pts = None
    return span, eval_pts
