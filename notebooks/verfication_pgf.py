import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from jitcdde import jitcdde, y, t

from src.models.viral_growth import G_eq_all_steps


def solve_G_method_of_steps_ivp(
    x,
    t_eval,
    A,
    C,
    B,
    TL,
    rtol=1e-11,
    atol=1e-13,
):
    """
    General method-of-steps with solve_ivp for any t.
    PGF history:
        G(x,t) = 1 for t < 0
        G(x,0) = x
    """
    mu = A + C

    scalar_input = np.isscalar(t_eval)
    t_eval = np.atleast_1d(np.asarray(t_eval, dtype=float))

    if np.any(t_eval < 0):
        raise ValueError("This solver expects nonnegative evaluation times only.")

    t_max = float(np.max(t_eval))
    if np.isclose(t_max, 0.0):
        return x if scalar_input else np.full_like(t_eval, x)

    sols = []
    n_steps = int(np.ceil(t_max / TL))
    y_start = float(x)

    def eval_known(tt):
        arr = np.atleast_1d(np.asarray(tt, dtype=float))
        out = np.empty_like(arr)
        for i, val in enumerate(arr):
            if val < 0.0:
                out[i] = 1.0
            elif np.isclose(val, 0.0):
                out[i] = x
            else:
                k = int(np.floor((val - 1e-15) / TL))
                k = min(max(k, 0), len(sols) - 1)
                out[i] = float(sols[k].sol(val)[0])
        return out[0] if np.isscalar(tt) else out

    for k in range(n_steps):
        a = k * TL
        b = min((k + 1) * TL, t_max)

        if k == 0:
            def rhs(ti, yi):
                return [C + A - mu * yi[0]]
        else:
            def rhs(ti, yi, eval_known=eval_known):
                g_delay = float(eval_known(ti - TL))
                return [C + A * (g_delay ** B) - mu * yi[0]]

        sol = solve_ivp(
            rhs,
            (a, b),
            [y_start],
            dense_output=True,
            rtol=rtol,
            atol=atol,
            max_step=min(TL / 40.0, 0.01),
        )
        sols.append(sol)
        y_start = float(sol.sol(b)[0])

    out = eval_known(t_eval)
    return out[0] if scalar_input else out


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
    """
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


# -----------------------------
# parameters
# -----------------------------
A = 1.39
C = 4.8
B = 10
TL = 0.25
x_val = 0.0

# Go beyond 2*TL to show the new recursive function really works for any t
t_max = 1.0
times = np.linspace(0.0, t_max, 1200)

# -----------------------------
# 1) recursive all-steps formula
# -----------------------------
G_rec = G_eq_all_steps(
    x_val,
    times,
    A,
    C,
    TL,
    B,
    n_points_per_step=800,
)

# -----------------------------
# 2) solve_ivp method-of-steps
# -----------------------------
G_ivp = solve_G_method_of_steps_ivp(
    x_val,
    times,
    A,
    C,
    B,
    TL,
)

# -----------------------------
# 3) JiTCDDE
# -----------------------------
G_jit = solve_G_jitcdde_pgf(
    x_val,
    times,
    A,
    C,
    B,
    TL,
    n_anchors=160,
)

# -----------------------------
# errors
# -----------------------------
err_ivp = np.max(np.abs(G_rec - G_ivp))
err_jit = np.max(np.abs(G_rec - G_jit))

print("Max error (recursive vs solve_ivp) =", err_ivp)
print("Max error (recursive vs jitcdde)   =", err_jit)

# -----------------------------
# plot
# -----------------------------
plt.figure(figsize=(8, 5))
plt.plot(times, G_rec, color="orange", linewidth=2.5, label="Recursive step formula")
plt.plot(times, G_ivp, "--", linewidth=2.0, label="Method-of-steps (solve_ivp)")
plt.plot(times, G_jit, ":", linewidth=2.2, label="JiTCDDE")

plt.xlabel("time (days)", fontsize=16)
plt.ylabel(r"$G(0,t) = p_{0,\mathrm{grow}}(t)$", fontsize=16)
plt.title("Verification of PGF solution", fontsize=16)
plt.legend(fontsize=13)
plt.tight_layout()

fig_path = Path("results/figures")
fig_path.mkdir(parents=True, exist_ok=True)
plt.savefig(fig_path / "pgf_verification_3ways.png", dpi=300)
plt.show()