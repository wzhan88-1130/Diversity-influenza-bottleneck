"""
PGF solvers for the branching-process model.

Two implementations of G(x, t) are provided.

1. G_eq_all_steps  -- analytical method-of-steps recursion
   (Eq. eq:reconstruct_from_steps_main in the manuscript).
   This is the canonical solver used throughout the pipeline.

2. solve_G_jitcdde_pgf  -- numerical DDE integrator via jitcdde,
   kept for cross-validation against the analytical solution
   (Appendix A reports the three-solver agreement at ~3e-7).

Importing jitcdde compiles C code at load time, so the import is deferred
to inside solve_G_jitcdde_pgf to keep the main pipeline import cheap.
"""

import numpy as np
from math import comb


def Phi_k(tau, mu, k):
    """
    Eq. (19): Phi_k(tau) for tau in [0, T_L).
    mu = A + C
    """
    tau = np.asarray(tau, dtype=float)
    if k == 1:
        return tau * np.exp(-mu * tau)
    return (np.exp(-mu * tau) - np.exp(-mu * k * tau)) / (mu * (k - 1))


def G_eq15_18(x, t, A, C, T_L, B):
    """
    Exact G(x,t) using:
        - Eq. (15) for 0 <= t < T_L
        - Eq. (18) for T_L <= t < 2*T_L

    B is NOT fixed — passed explicitly.
    """

    x = float(x)
    t = np.asarray(t, dtype=float)
    mu = A + C
    delta = x - 1.0

    G = np.zeros_like(t, dtype=float)

    # Step 0: 0 <= t < T_L
    mask0 = (t >= 0) & (t < T_L)
    G[mask0] = 1.0 + delta * np.exp(-mu * t[mask0])

    # Step 1: T_L <= t < 2T_L
    mask1 = (t >= T_L) & (t < 2 * T_L)
    if np.any(mask1):

        tau = t[mask1] - T_L

        G1 = 1.0 + delta * np.exp(-mu * t[mask1])

        sum_term = np.zeros_like(tau)
        for k in range(1, int(B) + 1):
            sum_term += comb(int(B), k) * (delta ** k) * Phi_k(tau, mu, k)

        G1 += A * sum_term
        G[mask1] = G1

    if np.any(t >= 2 * T_L):
        raise NotImplementedError(
        "Analytic solution currently implemented only for t < 2*T_L. "
        "Extend step recursion for higher intervals."
        )

    return G


def p_ext_growth_exact(t, A, C, T_L, B):
    """
    Growth-only extinction probability using exact Eq. (15)+(18).
    """
    return G_eq15_18(0.0, t, A, C, T_L, B)


def solve_G_jitcdde_pgf(
    x,
    t_eval,
    A,
    C,
    B,
    TL,
    atol=1e-12,
    rtol=1e-10,
    first_step=1e-5,
    max_step=0.02,
    n_anchors=120,
):
    """
    JiTCDDE solution with the *correct* PGF history.

    We avoid the t=0 PGF jump problem by seeding JiTCDDE with the exact
    first-interval history on [0, TL], then integrating from TL onward.

    Note: this solver is for cross-validation only. The manuscript pipeline
    uses the analytical recursion G_eq_all_steps below.
    """
    from jitcdde import jitcdde, y, t  # lazy import (C compilation)
    mu = A + C
    scalar_input = np.isscalar(t_eval)
    t_eval = np.atleast_1d(np.asarray(t_eval, dtype=float))

    order = np.argsort(t_eval)
    t_sorted = t_eval[order]
    out_sorted = np.empty_like(t_sorted)

    steady = (C + A) / mu

    def G0(tt):
        tt = np.asarray(tt, dtype=float)
        return steady + (x - steady) * np.exp(-mu * tt)

    # Fill t <= TL directly from the exact first interval / PGF history
    for i, tt in enumerate(t_sorted):
        if tt < 0.0:
            out_sorted[i] = 1.0
        elif np.isclose(tt, 0.0):
            out_sorted[i] = x
        elif tt <= TL:
            out_sorted[i] = G0(tt)
        else:
            break

    first_gt_TL = np.searchsorted(t_sorted, TL, side="right")

    if first_gt_TL < len(t_sorted):
        rhs = [C + A * y(0, t - TL) ** B - mu * y(0)]
        dde = jitcdde(rhs, max_delay=TL)
        dde.set_integration_parameters(
            atol=atol,
            rtol=rtol,
            first_step=first_step,
            max_step=max_step,
        )

        # Seed exact history on [0, TL]
        anchor_times = np.linspace(0.0, TL, n_anchors)

        for s in anchor_times[:-1]:
            gs = float(G0(s))
            dgs = C + A - mu * gs
            dde.add_past_point(float(s), [gs], [dgs])

        g_TL = float(G0(TL))
        dg_TL = C + A * (x ** B) - mu * g_TL
        dde.add_past_point(float(TL), [g_TL], [dg_TL])

        for j in range(first_gt_TL, len(t_sorted)):
            out_sorted[j] = dde.integrate(float(t_sorted[j]))[0]

    out = np.empty_like(out_sorted)
    out[order] = out_sorted

    return out[0] if scalar_input else out

def p_ext_growth_numeric(
    t,
    A,
    C,
    T_L,
    B,
    atol=1e-12,
    rtol=1e-10,
):
    """
    Extinction probability computed numerically using the
    JiTCDDE PGF solver.
    """
    return solve_G_jitcdde_pgf(
        x=0.0,          # extinction probability = G(0,t)
        t_eval=t,
        A=A,
        C=C,
        B=B,
        TL=T_L,
        atol=atol,
        rtol=rtol,
    )

# import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.interpolate import PchipInterpolator


def _eval_piece(piece, t):
    """
    Evaluate one method-of-steps piece at time t.

    Piece k is built on linspace(k*TL, (k+1)*TL) and its interpolator uses
    extrapolate=False, so a time one rounding error beyond an interval
    boundary would come back as NaN. The recursion asks for grid - TL, and in
    binary floating point (k+2)*TL - TL need not equal (k+1)*TL exactly, so
    such a time does occur for eclipse periods that are not exactly
    representable. A time within `tol` of the piece is snapped to the
    boundary. Anything further outside is a genuine indexing error and raises,
    rather than silently returning NaN.
    """
    lo = float(piece["grid"][0])
    hi = float(piece["grid"][-1])
    tol = 1e-9 * max(1.0, abs(hi))
    if t < lo - tol or t > hi + tol:
        raise ValueError(
            f"t={t!r} lies outside piece [{lo!r}, {hi!r}] by more than {tol:g}."
        )
    return float(piece["interp"](min(max(t, lo), hi)))


def build_G_eq_all_steps_evaluator(
    x,
    t_max,
    A,
    C,
    TL,
    B,
    n_points_per_step=600,
):
    """
    Build a callable evaluator for the PGF recursion

        dG/dt = C + A * G(t-TL)^B - (A+C) * G(t)

    with PGF history
        G(x,t) = 1   for t < 0
        G(x,0) = x

    Notes
    -----
    This is a semi-analytical method-of-steps construction:
    on each interval [k*TL, (k+1)*TL], it uses the exact integrating-factor
    formula, while the interval integral is evaluated numerically.
    """

    mu = A + C
    t_max = float(max(0.0, t_max))
    pieces = []

    if t_max == 0.0:
        def trivial_eval(t_eval):
            arr = np.atleast_1d(np.asarray(t_eval, dtype=float))
            out = np.empty_like(arr)
            for i, tt in enumerate(arr):
                if tt < 0.0:
                    out[i] = 1.0
                elif np.isclose(tt, 0.0):
                    out[i] = x
                else:
                    raise ValueError("Requested t > 0 but evaluator was built with t_max = 0.")
            return out[0] if np.isscalar(t_eval) else out

        return trivial_eval

    def eval_known(t_eval):
        """
        Evaluate using already-built pieces.
        Only used during recursion after the needed past has already been built.
        """
        arr = np.atleast_1d(np.asarray(t_eval, dtype=float))
        out = np.empty_like(arr)

        for i, tt in enumerate(arr):
            if tt < 0.0:
                out[i] = 1.0
            elif np.isclose(tt, 0.0):
                out[i] = x
            else:
                if not pieces:
                    raise RuntimeError("No interval pieces have been built yet.")
                k = int(np.floor((tt - 1e-15) / TL))
                k = min(max(k, 0), len(pieces) - 1)
                out[i] = _eval_piece(pieces[k], tt)

        return out[0] if np.isscalar(t_eval) else out

    n_steps = int(np.ceil(t_max / TL))
    G_start = float(x)

    for k in range(n_steps):
        a = k * TL
        b = min((k + 1) * TL, t_max)

        if b <= a:
            continue

        grid = np.linspace(a, b, n_points_per_step + 1)

        if k == 0:
            # First interval: delayed term is exactly 1 because PGF history is 1 for t<0
            steady = (C + A) / mu
            G_grid = steady + (x - steady) * np.exp(-mu * grid)
        else:
            delayed = eval_known(grid - TL)
            integrand = np.exp(mu * (grid - a)) * (C + A * delayed**B)
            integral = cumulative_trapezoid(integrand, grid, initial=0.0)
            G_grid = np.exp(-mu * (grid - a)) * (G_start + integral)

        interp = PchipInterpolator(grid, G_grid, extrapolate=False)

        pieces.append(
            {
                "a": a,
                "b": b,
                "grid": grid,
                "values": G_grid,
                "interp": interp,
            }
        )

        G_start = float(G_grid[-1])

    def evaluator(t_eval):
        arr = np.atleast_1d(np.asarray(t_eval, dtype=float))
        out = np.empty_like(arr)

        for i, tt in enumerate(arr):
            if tt < 0.0:
                out[i] = 1.0
            elif np.isclose(tt, 0.0):
                out[i] = x
            else:
                if tt > pieces[-1]["b"] + 1e-12:
                    raise ValueError(
                        f"Requested t={tt} exceeds precomputed t_max={pieces[-1]['b']}."
                    )
                k = int(np.floor((min(tt, pieces[-1]["b"] - 1e-15)) / TL))
                k = min(max(k, 0), len(pieces) - 1)
                out[i] = _eval_piece(pieces[k], tt)

        return out[0] if np.isscalar(t_eval) else out

    evaluator.pieces = pieces
    return evaluator


def G_eq_all_steps(
    x,
    t,
    A,
    C,
    TL,
    B,
    n_points_per_step=600,
):
    """
    Evaluate the PGF solution for any t by recursive method-of-steps.

    Pass an array of times when possible; that is much faster than
    calling this repeatedly in a loop for scalars.
    """
    arr = np.atleast_1d(np.asarray(t, dtype=float))
    t_max = float(max(0.0, np.max(arr)))

    evaluator = build_G_eq_all_steps_evaluator(
        x=x,
        t_max=t_max,
        A=A,
        C=C,
        TL=TL,
        B=B,
        n_points_per_step=n_points_per_step,
    )

    out = evaluator(arr)
    return out[0] if np.isscalar(t) else out
