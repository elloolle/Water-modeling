try:
    import cupy as np
except ImportError:
    import numpy as np

from operators.differentiation.DualSBP_matrix import SBP_COEFFS_GENERATORS
from operators.differentiation.diff_matrix import create_Q_plus_minus_matrices_from_q, create_H_cells, \
    create_SAT_matrix, create_H_inv_matrix
# Используем относительный импорт
from operators.differentiation.diff_matrix import create_central_diff2_matrix, create_matrix


def calc_grad(f, domain, diff_method):
    return diff_method(f, 'x', domain), diff_method(f, 'y', domain)


def calc_div(u, v, domain, diff_method):
    return diff_method(u, 'x', domain) + diff_method(v, 'y', domain)


def calc_curl(u, v, domain, diff_method):
    return -diff_method(u, 'y', domain) + diff_method(v, 'x', domain)


def apply_diff_matrix(diff_matrix, f, direction):
    """
    Применяет разреженную матрицу дифференцирования (1D) к 2D массиву f.

    Args:
        diff_matrix (sp.spmatrix): Матрица оператора.
        f (np.ndarray): 2D массив функции (ny+1, nx+1).
        direction (str): 'x' или 'y' - направление.

    Returns:
        np.ndarray: Результат применения оператора.
    """
    ny_plus_1, nx_plus_1 = f.shape
    result = None

    if direction == 'y':
        if diff_matrix.shape[0] != ny_plus_1 or diff_matrix.shape[
            1] != ny_plus_1:
            raise ValueError(
                f"Dimension mismatch for direction 'y'. Matrix {diff_matrix.shape}, f {f.shape}")
        result = diff_matrix @ f
    elif direction == 'x':
        if diff_matrix.shape[0] != nx_plus_1 or diff_matrix.shape[
            1] != nx_plus_1:
            raise ValueError(
                f"Dimension mismatch for direction 'x'. Matrix {diff_matrix.shape}, f {f.shape}")
        # Применяем к транспонированному массиву для обработки строк
        result = (diff_matrix @ f.T).T
    else:
        raise ValueError(f"Invalid direction: {direction}. Must be 'x' or 'y'.")

    return result


def central_diff2(f, direction, domain):
    """
    Центральная разность 2-го порядка с периодическими ГУ (матричный вариант).
    """
    diff_matrix = None
    if direction == 'x':
        diff_matrix = create_central_diff2_matrix(domain.nx, domain.dx)
    elif direction == 'y':
        diff_matrix = create_central_diff2_matrix(domain.ny, domain.dy)
    return apply_diff_matrix(diff_matrix, f, direction)


def diff_sbp21(f, direction, domain):
    out = np.empty_like(f)
    if direction == 'y':
        for j in range(1, domain.ny):
            out[j, :] = (f[j + 1, :] - f[j - 1, :]) / 2.0 / domain.dy
        out[-1, :] = (f[-1, :] - f[-2, :]) / domain.dy
        out[0, :] = (f[1, :] - f[0, :]) / domain.dy

        # SAT method
        df = (f[-1, :] - f[0, :]) / (domain.dy / 2)
        out[0, :] = out[0, :] - df / 2
        out[-1, :] = out[-1, :] - df / 2
        # projection method
        # out[0, :] = 0.5 * (out[0, :] + out[-1, :])
        # out[-1, :] = out[0, :]

    elif direction == 'x':
        for i in range(1, domain.nx):
            out[:, i] = (f[:, i + 1] - f[:, i - 1]) / 2.0 / domain.dx
        out[:, -1] = (f[:, -1] - f[:, -2]) / domain.dx
        out[:, 0] = (f[:, 1] - f[:, 0]) / domain.dx

        # SAT method
        df = (f[:, -1] - f[:, 0]) / (domain.dx / 2)
        out[:, 0] = out[:, 0] - df / 2
        out[:, -1] = out[:, -1] - df / 2

        # projection method
        # out[:, 0] = 0.5 * (out[:, 0] + out[:, -1])
        # out[:, -1] = out[:, 0]
    else:
        raise Exception(
            f"Error in diff_sbp21. Wrong direction value {direction}!")
    return out

def create_Q_plus_minus(n, p):
    """
    Создает D+ и D- SBP оператора заданного порядка p.
    Использует генераторы из DualSBP_matrix.
    """
    if p not in SBP_COEFFS_GENERATORS:
        raise ValueError(f"Генератор SBP Q+ для порядка p={p} не найден.")

    d_plus_coeffs_func = SBP_COEFFS_GENERATORS[p]['Q+']
    q_coeffs = d_plus_coeffs_func()
    Q_plus, Q_minus = create_Q_plus_minus_matrices_from_q(n, q_coeffs,
                                                          p)
    return Q_plus, Q_minus

def create_H_matrix(n, p):
    N = n + 1
    if p not in SBP_COEFFS_GENERATORS:
        raise ValueError(f"Генератор SBP H для порядка p={p} не найден.")
    h_coeff_func = SBP_COEFFS_GENERATORS[p]['H']
    h_cells = create_H_cells(N, h_coeff_func(), p)
    return create_matrix(h_cells, N, N)

def B_N(n):
    return create_matrix([(0,0,-1),(n,n,1)],n+1,n+1)

def create_D_plus_minus_tilda(n, p):
    Q_plus, Q_minus = create_Q_plus_minus(n, p)
    H = create_H_matrix(n, p)
    SAT = create_SAT_matrix(n)
    # SAT = 0
    H_inv = create_H_inv_matrix(H)
    B = B_N(n)/2
    D_plus_tilda, D_minus_tilda = H_inv @ (Q_plus + SAT + B), H_inv @ (Q_minus + SAT + B)
    return D_plus_tilda, D_minus_tilda

def get_sbp_operators(n, p):
    return create_D_plus_minus_tilda(n, p)
