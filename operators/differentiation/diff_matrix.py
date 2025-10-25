try:
    import cupy as np
    import cupyx.scipy.sparse as sp
except ImportError:
    import numpy as np
    import scipy.sparse as sp
def create_matrix(cells, m, n):
    """
    Создает разреженную матрицу m x n из списка ненулевых ячеек (CSR формат).
    """
    # Преобразуем каждое значение к int/float, чтобы убедиться, что массивы будут одномерными
    rows = np.array([int(cell[0]) for cell in cells]).ravel()
    cols = np.array([int(cell[1]) for cell in cells]).ravel()
    data = np.array([float(cell[2]) for cell in cells]).ravel()
    matrix = sp.csr_matrix((data, (rows, cols)), shape=(m, n))
    return matrix


def create_central_diff2_matrix(n, dx):
    """
    Матрица для central_diff2 с периодическими ГУ.
    """
    N = n + 1
    cells = []
    inv_2dx = 1.0 / (2.0 * dx)
    for i in range(1, N - 1):
        cells.append((i, i - 1, -inv_2dx))
        cells.append((i, i + 1, +inv_2dx))
    # Периодические ГУ
    cells.append((N - 1, 1, +inv_2dx))
    cells.append((N - 1, N - 2, -inv_2dx))
    cells.append((0, 1, +inv_2dx))
    cells.append((0, N - 2, -inv_2dx))
    return create_matrix(cells, N, N)


def create_Q_plus_cells(n, q, s):
    """
    Создает 'cells' для матрицы Q+ SBP оператора.
    Словарь q: ключи (i, j) для границ, целые k для внутреннего стенсила.
    """
    N = n + 1
    cells = []
    for i in range(s):
        if i < s:
            for j in range(N):
                if (i + 1, j + 1) in q:
                    cells.append((i, j, q[(i + 1, j + 1)]))
                    cells.append((N - j - 1, N - i - 1, q[(i + 1, j + 1)]))
    for i in range(s // 2 - 1, -1, -1):
        for j in range(N):
            if s <= i + j < N - s or s <= j < N - s:
                cells.append((i + j, 0 + j, q[-i]))
    for i in range(s // 2 + 1, 0, -1):
        for j in range(N):
            if s <= i + j < N - s or s <= j < N - s:
                cells.append((0 + j, i + j, q[i]))
    return cells


def create_H_cells(n, h_coeffs, s):
    """
    Создает 'cells' для диагональной матрицы H.
    Структура: H = h_scale * diag(h_1..h_s, 1..1, h_s..h_1).
    """
    cells = []
    for i in range(n):
        value = 1.0  # Внутренние точки
        if i < s:
            value = h_coeffs[i]
        elif i >= n - s:
            value = h_coeffs[n - i - 1]
        cells.append((i, i, value))
    return cells


def create_H_inv_matrix(H):
    """
    Создает обратную матрицу H^-1 для диагональной H.
    """
    if H.format != 'csr':
        H = H.tocsr()
    if not np.all(H.data != 0):
        raise ValueError(
            "Матрица H содержит нулевые диагональные элементы и необратима.")
    H_inv_diag = 1.0 / H.data
    return sp.csr_matrix((H_inv_diag, H.indices, H.indptr), shape=H.shape)


def create_SAT_matrix(n):
    N = n + 1
    cells = [
        (0, 0, 0.5),
        (0, N - 1, -0.5),
        (N - 1, 0, 0.5),
        (N - 1, N - 1, -0.5)
    ]
    return create_matrix(cells, N, N)


def create_Q_plus_minus_matrices_from_q(n, q_coeffs, s):
    """
    Создает D+ и D- SBP оператора из словаря q.
    (Переименовано из create_D_plus_minus_matrices)
    Использует D- = -D+^T.
    """
    N = n + 1
    Q_plus_cells = create_Q_plus_cells(n, q_coeffs, s)
    Q_plus = create_matrix(Q_plus_cells, N, N).tocsr()
    Q_minus = -Q_plus.transpose().tocsr()
    return Q_plus, Q_minus
