try:
    import cupy as np
except ImportError:
    import numpy as np
from core.state import State


def calculate_c(state: State, g: float):
    """Вычисляет скорость волны c = |u| + sqrt(g*h)."""
    # Убедимся, что h неотрицательно для извлечения корня
    h_clipped = np.maximum(state.h, 0.0)
    sqrt_gh = np.sqrt(g * h_clipped)
    u_magnitude = np.sqrt(state.u**2 + state.v**2)
    return u_magnitude + sqrt_gh

def calculate_gamma_x1(state: State, g: float, epsilon: float = 1e-15) -> float:
    """
    Вычисляет gamma_x1 = 2 * max(h / c).
    Максимум берется по всей пространственной области.
    """
    h_clipped = np.maximum(state.h, 0.0)
    c = calculate_c(state, g)
    # Избегаем деления на ноль, когда c близко к нулю (например, h=0 и u=v=0)
    c_safe = np.maximum(c, epsilon)
    h_over_c = h_clipped / c_safe
    return 2.0 * np.max(h_over_c)

def calculate_gamma_x2(state: State, g: float) -> float:
    """
    Вычисляет gamma_x2 = 4 * max(h * (c - 0.5 * sqrt(g*h))).
    Максимум берется по всей пространственной области.
    Предполагается, что h >= 0.
    """
    # Убедимся, что h неотрицательно для извлечения корня
    h_clipped = np.maximum(state.h, 0.0)

    # Вычисляем c = |u| + sqrt(g*h)
    # _calculate_c уже использует h_clipped внутри
    c = calculate_c(state, g)

    # Вычисляем sqrt(g*h), используя тот же h_clipped
    sqrt_gh = np.sqrt(g * h_clipped)

    # Вычисляем выражение h * (c - 0.5 * sqrt(g*h)) поточечно.
    # Заметим: c - 0.5 * sqrt(g*h) = (|u| + sqrt(g*h)) - 0.5 * sqrt(g*h) = |u| + 0.5 * sqrt(g*h)
    # Это выражение всегда неотрицательно, поэтому использование np.abs() в предыдущей версии было избыточным.
    term = h_clipped * (c - 0.5 * sqrt_gh)

    # Находим максимум вычисленного выражения по всей пространственной области.
    # Это и есть "честный" максимум произведения, а не произведение максимумов.
    max_term = np.max(term)

    return 4.0 * max_term

def calculate_gamma_x3(state: State, g: float) -> float:
    """
    Вычисляет gamma_x3 = 4 * max(h * sqrt(|u*v|)).
    Максимум берется по всей пространственной области.
    Предполагается, что h >= 0.
    """
    h_clipped = np.maximum(state.h, 0.0)
    sqrt_abs_uv = np.sqrt(np.abs(state.u * state.v))
    term = h_clipped * sqrt_abs_uv
    return 4.0 * np.max(term)

def get_gamma_x(state: State, g: float, epsilon: float = 1e-15):
    """
    Вычисляет и возвращает массив gamma_x [gamma_x1, gamma_x2, gamma_x3].
    """
    gamma_x1 = calculate_gamma_x1(state, g, epsilon)
    gamma_x2 = calculate_gamma_x2(state, g)
    gamma_x3 = calculate_gamma_x3(state, g)
    return np.array([gamma_x1, gamma_x2, gamma_x3])

def get_gamma_y(state: State, g: float, epsilon: float = 1e-15):
    """
    Вычисляет и возвращает массив gamma_y [gamma_y1, gamma_y2, gamma_y3].
    Обратите внимание на соотношение: gamma_y1=gamma_x1, gamma_y2=gamma_x3, gamma_y3=gamma_x2.
    """
    # Избегаем избыточных вычислений, вызывая компонентные функции один раз
    gamma_x1 = calculate_gamma_x1(state, g, epsilon)
    gamma_x2 = calculate_gamma_x2(state, g)
    gamma_x3 = calculate_gamma_x3(state, g)
    # Собираем gamma_y согласно формуле
    gamma_y1 = gamma_x1
    gamma_y2 = gamma_x3
    gamma_y3 = gamma_x2
    return np.array([gamma_y1, gamma_y2, gamma_y3])
def get_g(state, g):
    return np.array([g * state.h - (state.u**2+state.v**2) ** 0.5, state.u, state.v])