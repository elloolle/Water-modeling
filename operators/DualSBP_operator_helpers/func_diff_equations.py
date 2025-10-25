from core.state import State

def get_flux_f1(GRAV):
    """
    Returns the flux function f1(state).
    f1 = [hu, hu² + 0.5*GRAV*h², huv]ᵀ
    """
    def f1_func(state: State):
        """
        Calculates the f1 flux vector components from primitive variables.

        Args:
            state (State): Object containing primitive variables (u, v, h).

        Returns:
            tuple: (f1_h, f1_hu, f1_hv) components as numpy arrays.
        """
        hu = state.h * state.u
        # hv = state.h * state.v # Only needed if calculating huv differently
        huv = hu * state.v # Or state.h * state.u * state.v
        f1_h = hu
        f1_hu = hu * state.u + 0.5 * GRAV * state.h**2
        f1_hv = huv
        return (f1_h, f1_hu, f1_hv)
    return f1_func

def get_flux_f2(GRAV):
    """
    Returns the flux function f2(state).
    f2 = [hv, huv, hv² + 0.5*GRAV*h²]ᵀ
    """
    def f2_func(state: State):
        """
        Calculates the f2 flux vector components from primitive variables.

        Args:
            state (State): Object containing primitive variables (u, v, h).

        Returns:
            tuple: (f2_h, f2_hu, f2_hv) components as numpy arrays.
        """
        hu = state.h * state.u # Needed for huv
        hv = state.h * state.v
        huv = hu * state.v # Or state.h * state.u * state.v
        f2_h = hv
        f2_hu = huv
        f2_hv = hv * state.v + 0.5 * GRAV * state.h**2
        return (f2_h, f2_hu, f2_hv)
    return f2_func

def get_flux_functions(GRAV):
    """
    Returns both flux functions f1 and f2 as a tuple: (f1_func, f2_func).
    """
    return get_flux_f1(GRAV), get_flux_f2(GRAV)
