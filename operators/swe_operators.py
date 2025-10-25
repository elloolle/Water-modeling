from operators.differentiation import diff_operators as op
from core.state import State
import numpy as np
class SweLinearOperator:
    """Линейный оператор SWE."""
    def __init__(self, g, H, pcori, diff_method):
        self.g = g
        self.H = H
        self.pcori = pcori
        self.diff_method = diff_method

    def calc_rhs(self, state, domain):
        gx, gy = op.calc_grad(state.h, domain, self.diff_method)
        div = op.calc_div(state.u, state.v, domain, self.diff_method)
        return State(- self.g * gx + self.pcori * state.v,
                     - self.g * gy - self.pcori * state.u,
                     - self.H * div)


class SweVecInvFormOperator:
    """Оператор SWE в векторно-инвариантной форме."""
    def __init__(self, g, pcori, diff_method):
        self.g = g
        self.pcori = pcori
        self.diff_method = diff_method

    def calc_rhs(self, state, domain):
        div = op.calc_div(state.h * state.u, state.h * state.v, domain, self.diff_method)
        kin_energy = (state.u ** 2 + state.v ** 2) / 2.0
        gx, gy = op.calc_grad(self.g * state.h + kin_energy, domain, self.diff_method)
        curl = op.calc_curl(state.u, state.v, domain, self.diff_method)
        # Правая часть в примитивных переменных (du/dt, dv/dt, dh/dt)
        return State(-gx + (self.pcori + curl) * state.v,
                     -gy - (self.pcori + curl) * state.u,
                     -div)


class SweAdvectiveFormOperator:
    """Оператор SWE в адвективной форме."""
    def __init__(self, g, pcori, diff_method):
        self.g = g
        self.pcori = pcori
        self.diff_method = diff_method

    def calc_rhs(self, state, domain):
        dh_dx, dh_dy = op.calc_grad(state.h, domain, self.diff_method)
        div = op.calc_div(state.h * state.u, state.h * state.v, domain, self.diff_method)
        du_dx, du_dy = op.calc_grad(state.u, domain, self.diff_method)
        dv_dx, dv_dy = op.calc_grad(state.v, domain, self.diff_method)
        # Правая часть в примитивных переменных (du/dt, dv/dt, dh/dt)
        rhs_u = -self.g * dh_dx + self.pcori * state.v - state.u * du_dx - state.v * du_dy
        rhs_v = -self.g * dh_dy - self.pcori * state.u - state.u * dv_dx - state.v * dv_dy
        rhs_h = -div
        return State(rhs_u, rhs_v, rhs_h)
class Swe_Rotor:
    def __init__(self, u0, v0,diff_method):
        self.u0 = u0
        self.v0 = v0
        self.diff_method = diff_method
    def calc_rhs(self, state, domain):
        dh_dx, dh_dy = op.calc_grad(state.h, domain, self.diff_method)
        # print(self.u0.shape)
        # print(np.nanmax(- self.u0 * dh_dx - self.v0 * dh_dy))
        # import sys
        # sys.exit()

        return State(0,0,(- self.u0 * dh_dx - self.v0 * dh_dy))
