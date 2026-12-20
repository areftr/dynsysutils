import numpy as np

from dynsysutils.datalib.timeseries import TimeSeriesBus


def put_ss(bus: TimeSeriesBus, name: str, i_step: int, value) -> None:
    sig = bus.get_sig(name)
    data = sig.data
    if data is None:
        raise RuntimeError(f"ss signal {name!r} not allocated")
    arr = np.asarray(value, dtype=np.float64).reshape(-1)
    if len(sig.shape) == 0:
        data[i_step] = float(arr[0]) if arr.size > 0 else np.float64("nan")
        return
    n = int(np.prod(sig.shape))
    if arr.size < n:
        arr = np.concatenate([arr, np.zeros(n - arr.size, dtype=np.float64)])
    data[i_step, ...] = arr[:n].reshape(sig.shape)
