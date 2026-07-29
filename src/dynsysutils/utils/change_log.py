import numpy as np


def values_differ(old, new):
    if isinstance(old, np.ndarray) or isinstance(new, np.ndarray):
        return not np.array_equal(np.asarray(old), np.asarray(new))
    return old != new





def fix_array_elem(arr, idx, new_val, message):
    if values_differ(arr[idx], new_val):
        arr[idx] = new_val
        print(message)
