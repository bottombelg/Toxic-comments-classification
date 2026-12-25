import numpy as np


def grad_finite_diff(function, w, eps=1e-8):
    """Численный градиент скалярной функции прямыми разностями.

    result[i] = (function(w + eps * e_i) - function(w)) / eps.
    w — одномерный вектор параметров; исходный массив не изменяется.
    """
    w = np.array(w, dtype=float, copy=True)
    if w.ndim != 1:
        raise ValueError('w must be a one-dimensional array')
    if not np.isfinite(eps) or eps <= 0:
        raise ValueError('eps must be positive and finite')

    f_w = function(w)
    gradient = np.empty_like(w)
    for i in range(w.size):
        w_shifted = w.copy()
        w_shifted[i] += eps
        gradient[i] = (function(w_shifted) - f_w) / eps
    return gradient
