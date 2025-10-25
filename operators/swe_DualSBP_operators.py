from .differentiation import diff_operators as op
from core.state import State
try:
    import cupy as np
except ImportError:
    import numpy as np
from typing import Tuple
from operators.DualSBP_operator_helpers.calc_gamma import get_g, get_gamma_x, \
    get_gamma_y
from operators.DualSBP_operator_helpers.func_diff_equations import \
    get_flux_functions


class SweFluxSplitOperator:
    """
    Оператор УМО (Уравнений Мелкой Воды), использующий метод Суммирования по Частям (SBP)
    и расщепление потока.

    Вычисляет правую часть (RHS) УМО в консервативной форме:
    ∂q/∂t = -∂f₁/∂x - ∂f₂/∂y, где q = [h, hu, hv]ᵀ.

    Пространственные производные ∂f₁/∂x и ∂f₂/∂y аппроксимируются с помощью
    операторов SBP, применяемых к расщепленным потокам (f⁺, f⁻). Расщепление
    использует параметр `gamma` и вектор консервативных переменных g = [h, hu, hv]ᵀ.
    Итоговая правая часть возвращается в терминах примитивных переменных (u, v, h).
    """

    def __init__(self, GRAV: float, PCORI: float, p: int, domain):
        """
        Инициализирует оператор SBP с расщеплением потока.

        Создает необходимые разностные матрицы SBP D⁺ и D⁻ для направлений
        x и y на основе заданного порядка точности `p` и параметров области `domain`.

        Args:
            p (int): Порядок точности операторов SBP. Должен соответствовать
                     доступным генераторам SBP.
            gamma (float): Параметр, используемый в формуле расщепления потока.
            f1_func (Callable): Функция, принимающая объект State и возвращающая
                                компоненты вектора потока f₁:
                                (f1_h, f1_hu, f1_hv), каждая как np.ndarray.
            f2_func (Callable): Функция, принимающая объект State и возвращающая
                                компоненты вектора потока f₂:
                                (f2_h, f2_hu, f2_hv), каждая как np.ndarray.
            domain: Объект, содержащий параметры сетки (`nx`, `ny`, `dx`, `dy`).

        Raises:
            ValueError: Если генераторы SBP для указанного порядка `p` не найдены.
        """
        self.GRAV = GRAV
        self.PCORI = PCORI
        self.D_plus_x, self.D_minus_x = op.get_sbp_operators(domain.nx, p)
        self.D_plus_y, self.D_minus_y = op.get_sbp_operators(domain.ny, p)
        self.dx = domain.dx
        self.dy = domain.dy

    def set_func(self):
        self.f1, self.f2 = get_flux_functions(self.GRAV)

    def update_gamma(self, state):
        # self.gamma_x = 0.1 * get_gamma_x(state, self.GRAV)
        # self.gamma_y = 0.1 * get_gamma_y(state, self.GRAV)
        self.gamma_x = get_gamma_x(state, self.GRAV)
        self.gamma_y = get_gamma_y(state, self.GRAV)
        # self.gamma_x = [0,0,0]
        # self.gamma_y = [0,0,0]

    def _split_flux(self, f_components, g_components, direction):
        """
        Расщепляет компоненты потока f на положительную (f⁺) и отрицательную (f⁻) части
        в зависимости от заданного направления.

        Использует формулу:
            f⁺ᵢ = 0.5 * (fᵢ + gammaᵢ * gᵢ)
            f⁻ᵢ = 0.5 * (fᵢ - gammaᵢ * gᵢ)
        где f = (f_h, f_hu, f_hv), g = (h, hu, hv), и gammaᵢ - соответствующий
        компонент из `self.gamma_x` или `self.gamma_y` в зависимости от `direction`.

        Args:
            f_components (Tuple[np.ndarray, ...]): Кортеж, содержащий компоненты
                                                   вектора потока f (например, f1_h, f1_hu, f1_hv).
            g_components (Tuple[np.ndarray, ...]): Кортеж, содержащий компоненты
                                                   вспомогательного вектора g (h, hu, hv).
            direction (str): Направление расщепления ('x' или 'y'). Определяет,
                             использовать `self.gamma_x` или `self.gamma_y`.

        Returns:
            Tuple[Tuple[np.ndarray, ...], Tuple[np.ndarray, ...]]: Кортеж, содержащий два кортежа:
                - f_plus: Кортеж положительных компонент потока (f⁺_h, f⁺_hu, f⁺_hv).
                - f_minus: Кортеж отрицательных компонент потока (f⁻_h, f⁻_hu, f⁻_hv).

        Raises:
            ValueError: Если указано неверное направление или длина gamma
                        не соответствует количеству компонент потока.
        """
        gamma = None
        if direction == 'x':
            gamma = self.gamma_x
        elif direction == 'y':
            gamma = self.gamma_y

        f_plus = []
        f_minus = []
        # gamma_x/gamma_y - это массив из 3 элементов (для h, hu, hv)
        for idx, (f_i, g_i) in enumerate(zip(f_components, g_components)):
            gamma_i = gamma[
                idx]  # Используем соответствующий gamma для компоненты i
            f_plus.append(0.5 * (f_i + gamma_i * g_i))
            f_minus.append(0.5 * (f_i - gamma_i * g_i))

        # Возвращаем как кортежи массивов
        return tuple(f_plus), tuple(f_minus)

    def _apply_spatial_derivative(self, f_plus: Tuple[np.ndarray, ...],
                                  f_minus: Tuple[np.ndarray, ...],
                                  D_plus, D_minus,
                                  direction: str) -> Tuple[np.ndarray, ...]:
        """
        Вычисляет пространственную производную ∂f/∂x или ∂f/∂y по формуле SBP.
        Аппроксимация: ∂f/∂dir ≈ (D⁻ f⁺ + D⁺ f⁻) / d(dir), где dir - 'x' или 'y'.

        Args:
            f_plus (Tuple[np.ndarray, ...]): Кортеж положительных компонент потока (f⁺).
            f_minus (Tuple[np.ndarray, ...]): Кортеж отрицательных компонент потока (f⁻).
            D_plus (sp.spmatrix): Матрица оператора SBP D⁺.
            D_minus (sp.spmatrix): Матрица оператора SBP D⁻.
            direction (str): Направление дифференцирования ('x' или 'y').

        Returns:
            Tuple[np.ndarray, ...]: Кортеж компонент производной потока по заданному направлению.

        Raises:
            ValueError: Если указано неверное направление.
        """
        # Импорт op больше не нужен здесь, т.к. он используется через self
        # import operators.diff_operators as op

        df_d_direction = []
        for f_p, f_m in zip(f_plus, f_minus):
            # Применяем SBP операторы, используя op.apply_diff_matrix
            # Порядок: D⁻ f⁺ + D⁺ f⁻
            term1 = op.apply_diff_matrix(D_minus, f_p, direction)
            term2 = op.apply_diff_matrix(D_plus, f_m, direction)
            df_d_direction.append(term1 + term2)

        # Деление на dx/dy
        scale = 1.0
        if direction == 'x':
            scale = 1.0 / self.dx
        elif direction == 'y':
            scale = 1.0 / self.dy
        else:
            raise ValueError(f"Invalid direction: {direction}")

        # Применяем масштабирование к каждому компоненту
        scaled_df = [comp * scale for comp in df_d_direction]

        return tuple(scaled_df)  # Возвращаем кортеж

    def update_rhs_with_coriolis_field(self, state, rhs):
        rhs.u += self.PCORI * state.v
        rhs.v -= self.PCORI * state.u
        return rhs

    def calc_rhs(self, state, domain):
        """
        Вычисляет правую часть УМО: -∂f₁/∂x - ∂f₂/∂y в примитивных переменных.

        Сначала вычисляется RHS для консервативных переменных [h, hu, hv],
        затем результат преобразуется к RHS для примитивных переменных [u, v, h].

        Args:
            state: Объект State, содержащий текущее состояние системы (h, u, v).

        Returns:
            State: Объект State, содержащий правую часть уравнений для
                   примитивных переменных (du/dt, dv/dt, dh/dt).
        """
        # Удаляем импорты внутри метода - State уже импортирован вверху файла
        # from core.state import State # Удаляем
        # import numpy as np # Удаляем - numpy уже импортирован вверху

        # Вектор g для расщепления
        g_components = get_g(state, self.GRAV)
        self.update_gamma(state)
        # Потоки f1, f2
        f1_components = self.f1(state)  # (f1_h, f1_hu, f1_hv)
        f2_components = self.f2(state)  # (f2_h, f2_hu, f2_hv)

        # Расщепление потоков
        f1_plus, f1_minus = self._split_flux(f1_components, g_components,
                                             'x')  # Указываем направление
        f2_plus, f2_minus = self._split_flux(f2_components, g_components,
                                             'y')  # Указываем направление

        # Производные
        df1_dx_components = self._apply_spatial_derivative(f1_plus, f1_minus,
                                                           self.D_plus_x,
                                                           self.D_minus_x, 'x')
        df2_dy_components = self._apply_spatial_derivative(f2_plus, f2_minus,
                                                           self.D_plus_y,
                                                           self.D_minus_y, 'y')

        # RHS для консервативных переменных q = [h, hu, hv]
        # rhs_q = - df1/dx - df2/dy
        rhs_h = -df1_dx_components[0] - df2_dy_components[0]  # rhs_q[0]
        rhs_hu = -df1_dx_components[1] - df2_dy_components[1]  # rhs_q[1]
        rhs_hv = -df1_dx_components[2] - df2_dy_components[2]  # rhs_q[2]

        epsilon = 1e-12  # Для избежания деления на ноль
        h_inv = np.where(np.abs(state.h) > epsilon, 1.0 / state.h, 0.0)

        rhs_u = h_inv * (rhs_hu - state.u * rhs_h)
        rhs_v = h_inv * (rhs_hv - state.v * rhs_h)
        # rhs_h уже вычислена (∂h/∂t)

        new_state = self.update_rhs_with_coriolis_field(state=state,
                                                        rhs=State(rhs_u, rhs_v,
                                                                  rhs_h))
        return new_state
