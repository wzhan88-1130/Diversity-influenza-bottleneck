"""Finite-time representation after growth and residual filtering.

Equation 17 gives P(t) = 1 - G(1-D, t). We solve for P directly to avoid
subtracting a near-one generating function when D is small. An analytical
first interval is followed by adaptive DOP853 integration using the method
of steps. The state counts free virions, so P is not ultimate survival.

D is swept over (0, 1] rather than fixed at an estimate and scaled, because
the two ends of the sweep measure different things:

    D -> 0    P(t) -> D * E[N(t)]      a mean abundance
    D  = 1    P(t)  = P(N(t) > 0)      a survival probability

The crossover sits near D = 1/E[N(t)]. At the two-day readout E[N] is about
48 free virions per founder, so that crossover is near D = 0.021 and the
swept grid is placed a decade below a one-day sweep's.

The B path retains the manuscript's continuous effective-burst convention.
For noninteger B, G**B is a formal extension of the fixed-burst equation,
not the generating function of an integer-valued offspring distribution.
Using a mixture of integer burst sizes would be a different model.

This module requires NumPy and SciPy. It has no repository dependencies.
"""

from math import comb, factorial

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq


A0 = 1.6964
C0 = 4.8
B0 = 10.0
TL0 = 0.25

# The readout of Figures 4 and 5. Donors are inoculated on day 0, recipients
# are co-housed from day 1, and most recipients first turn plaque-positive on
# day 2, so this is representation at the first observation.
T_READOUT = 2.0

# The swept filter values. These span the per-animal estimates at the median
# infection rate, whose median is 0.0099 with an interquartile range of
# 0.0018 to 0.0328; D = 1 is the growth-only reference.
D_GRID = (1.0, 0.1, 0.01, 0.001)

PATHS = ("A", "B", "C", "T_L")


def lambda_of(A, C, B, TL):
    """Return the nonnegative growth rate used for the plotted paths.

    Critical and subcritical parameter sets return zero. Infinite TL
    denotes the zero-growth limit along the eclipse-period path.
    """
    if not all(np.isfinite(v) for v in (A, C, B)):
        raise ValueError("A, C, and B must be finite.")
    if A < 0 or C < 0 or B <= 0 or TL <= 0 or np.isnan(TL):
        raise ValueError("Rates must be nonnegative, with B and TL positive.")
    if np.isinf(TL) or A * B <= A + C:
        return 0.0
    return float(brentq(
        lambda lam: lam + A + C - A * B * np.exp(-lam * TL),
        0.0, A * B, xtol=1e-13,
    ))


LAMBDA0 = lambda_of(A0, C0, B0, TL0)


def params_for(path, lambda_target):
    """Return (A, C, B, TL) with one parameter changed from baseline.

    The target must be between zero and LAMBDA0. For the A, B, and C
    paths, zero is a critical process. For the T_L path, zero is the
    limiting value as the eclipse period tends to infinity.
    """
    lam = float(lambda_target)
    if not np.isfinite(lam) or lam < 0 or lam > LAMBDA0 + 1e-12:
        raise ValueError("lambda_target must lie between zero and LAMBDA0.")
    lam = min(lam, LAMBDA0)
    if path == "A":
        a = (lam + C0) / (B0 * np.exp(-lam * TL0) - 1.0)
        return a, C0, B0, TL0
    if path == "B":
        b = (lam + A0 + C0) * np.exp(lam * TL0) / A0
        return A0, C0, b, TL0
    if path == "C":
        c = A0 * B0 * np.exp(-lam * TL0) - lam - A0
        return A0, c, B0, TL0
    if path in ("T_L", "TL"):
        tl = np.inf if lam == 0 else np.log(A0 * B0 / (lam + A0 + C0)) / lam
        return A0, C0, B0, tl
    raise ValueError("path must be A, B, C, or T_L.")


def representation_probabilities(D, A, C, B, TL, t=T_READOUT,
                                 rtol=1e-9, atol=1e-12):
    """Evaluate 1-G(1-D,t) for a scalar or array of pass probabilities.

    Array inputs share the same growth parameters and are integrated
    together. The return value has the input shape. A scalar input returns
    a Python float. TL may be positive infinity.

    If h(t) = 1-G(1-D,t), then

        h'(t) = A * (1-(1-h(t-TL))**B) - (A+C)*h(t),
        h(t) = 0 for t < 0, and h(0) = D.

    The source term is evaluated with log1p and expm1 for small h.
    """
    original = np.asarray(D, dtype=float)
    scalar = original.ndim == 0
    d_values = original.reshape(-1)
    if not d_values.size or np.any(~np.isfinite(d_values)):
        raise ValueError("D must contain finite values.")
    if np.any((d_values < 0.0) | (d_values > 1.0)):
        raise ValueError("D must lie in [0, 1].")
    if not all(np.isfinite(v) for v in (A, C, B, t)):
        raise ValueError("A, C, B, and t must be finite.")
    if A < 0 or C < 0 or B <= 0 or t < 0 or TL <= 0 or np.isnan(TL):
        raise ValueError("Rates and time must be nonnegative, with B and TL positive.")
    if not np.isfinite(rtol) or not np.isfinite(atol) or rtol <= 0 or atol <= 0:
        raise ValueError("Integration tolerances must be finite and positive.")

    mu = A + C

    def restore(values):
        result = np.asarray(values).reshape(original.shape)
        return float(result) if scalar else result

    # Before the first possible release, only the original free virion can
    # contribute. This formula also covers t=0 and infinite TL.
    if t <= TL or A == 0.0:
        return restore(d_values * np.exp(-mu * t))

    state = d_values * np.exp(-mu * TL)
    pieces = []
    ends = []

    def history(tau):
        if tau < 0.0:
            return np.zeros_like(d_values)
        if tau <= TL:
            return d_values * np.exp(-mu * tau)
        index = int(np.searchsorted(ends, tau, side="left"))
        index = min(index, len(pieces) - 1)
        return pieces[index](tau)

    def rhs(time, current):
        delayed = np.clip(history(time - TL), 0.0, 1.0)
        with np.errstate(divide="ignore", invalid="ignore"):
            birth = -np.expm1(B * np.log1p(-delayed))
        return A * birth - mu * current

    # Restart at every delay boundary. The delayed state is available from
    # an already completed interval throughout each integration step.
    for k in range(1, int(np.ceil(t / TL))):
        left = k * TL
        right = min((k + 1) * TL, t)
        if right <= left:
            continue
        solution = solve_ivp(
            rhs, (left, right), state, method="DOP853",
            dense_output=True, rtol=rtol, atol=atol,
        )
        if not solution.success:
            raise RuntimeError(solution.message)
        pieces.append(solution.sol)
        ends.append(right)
        state = solution.y[:, -1]

    tolerance = max(100.0 * atol, 1e-10)
    if np.any(state < -tolerance) or np.any(state > 1.0 + tolerance):
        raise RuntimeError("The numerical representation left [0, 1].")
    return restore(np.clip(state, 0.0, 1.0))


def mean_free_virions(A, C, B, TL, t=T_READOUT):
    """Evaluate the exact finite-time first moment for moderate parameters.

    The finite sum is used for independent validation and interpretation.
    It is intended for the parameter and time ranges in this example.
    """
    mu = A + C
    if t <= TL or A == 0.0:
        return float(np.exp(-mu * t))
    total = 0.0
    for k in range(int(np.floor(t / TL)) + 1):
        remaining = max(0.0, t - k * TL)
        total += (A * B) ** k * np.exp(-mu * remaining) * remaining ** k / factorial(k)
    return float(total)


def validate_solver():
    """Run standalone analytical and numerical checks without writing files.

    Checks include the exact first and second intervals, the exact first
    moment, tighter integration tolerances, probability bounds, monotonicity
    in D, inverse growth-rate maps, and critical finite-time endpoints.
    Everything that depends on the readout is checked at one and two days.
    """
    ds = np.array([0.0, *sorted(D_GRID)])
    baseline = (A0, C0, B0, TL0)
    mu = A0 + C0
    readouts = (1.0, T_READOUT)

    preburst_error = 0.0
    for time in (0.0, TL0 / 2.0, TL0):
        actual = representation_probabilities(ds, *baseline, t=time)
        error = float(np.max(abs(actual - ds * np.exp(-mu * time))))
        preburst_error = max(preburst_error, error)
    assert preburst_error < 1e-14

    # Independent closed form for TL < t < 2*TL, with integer B0.
    time = 1.5 * TL0
    tau = time - TL0
    exact = ds * np.exp(-mu * time)
    for k in range(1, int(B0) + 1):
        if k == 1:
            phi = tau * np.exp(-mu * tau)
        else:
            phi = (np.exp(-mu * tau) - np.exp(-mu * k * tau)) / (mu * (k - 1))
        exact -= A0 * comb(int(B0), k) * (-ds) ** k * phi
    actual = representation_probabilities(ds, *baseline, t=time)
    second_interval_error = float(np.max(abs(actual - exact)))
    assert second_interval_error < 2e-9

    maximum_difference = 0.0
    characteristic_error = 0.0
    critical_values = []
    for path in PATHS:
        for fraction in (0.0, 0.25, 0.5, 0.75, 1.0):
            target = fraction * LAMBDA0
            parameters = params_for(path, target)
            for time in readouts:
                ordinary = representation_probabilities(ds, *parameters, t=time)
                tight = representation_probabilities(
                    ds, *parameters, t=time, rtol=2e-12, atol=2e-14,
                )
                maximum_difference = max(
                    maximum_difference, float(np.max(abs(ordinary - tight))),
                )
                assert ordinary[0] == 0.0
                assert np.all((ordinary >= 0.0) & (ordinary <= 1.0))
                assert np.all(np.diff(ordinary) >= -1e-12)
                assert np.all(ordinary[:-1] <= ordinary[-1] + 1e-12)
                if fraction == 0.0 and path != "T_L":
                    critical_values.append(float(ordinary[-2]))
            a, c, b, tl = parameters
            if np.isfinite(tl):
                residual = abs(target + a + c - a * b * np.exp(-target * tl))
                characteristic_error = max(characteristic_error, float(residual))
    assert maximum_difference < 2e-8
    assert characteristic_error < 2e-11
    assert min(critical_values) > 0.0

    # P(D)/D = m1 - D*m2/2 + O(D^2) with m2 = E[N(N-1)], so a single small D
    # is biased low by a term linear in D. At two days m2 is about 1.5e4
    # against m1 of about 48, which alone costs 1.5e-5 at D = 1e-7. Richardson
    # over D and 2D cancels that term, leaving the solver as the only error.
    tiny_d = 1e-7

    def per_founder(D, parameters, time):
        value = representation_probabilities(
            D, *parameters, t=time, rtol=2e-12, atol=1e-16,
        )
        return float(value) / D

    first_moment_relative_error = 0.0
    for path in PATHS:
        for fraction in (0.4, 0.7, 1.0):
            parameters = params_for(path, fraction * LAMBDA0)
            for time in readouts:
                estimate = (2.0 * per_founder(tiny_d, parameters, time)
                            - per_founder(2.0 * tiny_d, parameters, time))
                exact_mean = mean_free_virions(*parameters, t=time)
                first_moment_relative_error = max(
                    first_moment_relative_error,
                    abs(estimate / exact_mean - 1.0),
                )
    assert first_moment_relative_error < 1e-8

    no_burst = representation_probabilities(ds, A0, C0, B0, np.inf)
    assert np.max(abs(no_burst - ds * np.exp(-mu * T_READOUT))) < 1e-14

    return {
        "checks_passed": True,
        "readouts_checked_days": list(readouts),
        "lambda_baseline": LAMBDA0,
        "max_preburst_error": preburst_error,
        "max_second_interval_error": second_interval_error,
        "max_tolerance_difference": maximum_difference,
        "max_characteristic_residual": characteristic_error,
        "first_moment_relative_error": first_moment_relative_error,
        "growth_only_representation_at_readout": float(
            representation_probabilities(1.0, *baseline, t=T_READOUT)),
        "mean_free_virions_at_readout": mean_free_virions(*baseline, t=T_READOUT),
        "minimum_critical_representation": min(critical_values),
    }


if __name__ == "__main__":
    import json
    print(json.dumps(validate_solver(), indent=2))
