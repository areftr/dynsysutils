import numpy as np

from sciutils.rotation.dual import mat_from_dual


def T1_fun(vec):
    return mat_from_dual(vec)


def T2_fun(vec1, vec2):
    vec1_mat = mat_from_dual(vec1)
    vec2_mat = mat_from_dual(vec2)
    return -vec1_mat @ vec2_mat
