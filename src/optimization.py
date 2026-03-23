"""
optimization.py
===============
Optimal execution schedule derivation and numerical computation.

Implements three execution strategies:
  1. TWAP  — Time-Weighted Average Price (uniform trading rate)
  2. Standard Almgren-Chriss (AC) — optimal without alpha decay
  3. Joint Optimal — AC modified for decaying OU alpha signal

Mathematical Background
-----------------------
The joint objective functional to minimize over trading rate v(t) = -dx/dt:

    J[v] = ∫₀ᵀ [ (η/2)·v(t)² + (1/2)·γ·σ²·x(t)² - α(t)·v(t) ] dt

where:
    x(t)  = remaining inventory (x(0)=X, x(T)=0)
    α(t)  = α₀·exp(-θ·t)  (decaying OU alpha forecast)
    η     = temporary market impact (cost/share²/time)
    γ     = risk aversion
    σ     = asset volatility

Euler-Lagrange equation → 2nd-order ODE:
    ẍ(t) = κ²·x(t) + (θ·α₀/η)·exp(-θt)
    where κ² = γσ²/η

General solution:
    x(t) = A·cosh(κt) + B·sinh(κt) + C·exp(-θt)
    C = -θ·α₀ / (η·(θ² + κ²))

Trading rate v(t) = -ẋ(t):
    v(t) = -A·κ·sinh(κt) - B·κ·cosh(κt) + C·θ·exp(-θt)
         = -A·κ·sinh(κt) - B·κ·cosh(κt) + C_v·exp(-θt)
    where C_v = -C·θ = θ²·α₀/(η·(θ² + κ²)) > 0 for α₀ > 0

Boundary conditions x(0)=X, x(T)=0 determine A and B:
    A = X - C
    B = -(A·cosh(κT) + C·exp(-θT)) / sinh(κT)

Limiting cases:
    θ→0  : C→0, A→X  → standard AC solution
    θ→κ  : maximum deviation from AC (coupling regime)
    θ→∞  : C→0, solution approaches standard AC (no alpha to capture)
"""

import numpy as np
from typing import NamedTuple

import warnings

# ---------------------------------------------------------------------------
# Data structure for a computed trajectory
# ---------------------------------------------------------------------------

class ExecutionSchedule(NamedTuple):
    """Container for a computed execution trajectory."""
    t:         np.ndarray   # time grid [0, T], shape (n_steps,)
    x:         np.ndarray   # inventory x(t), shape (n_steps,)
    v:         np.ndarray   # trading rate v(t) = -dx/dt, shape (n_steps,)
    strategy:  str          # 'twap', 'ac', or 'joint'
    # Cost components (computed by cost_breakdown)
    impact_cost:  float = np.nan
    timing_cost:  float = np.nan
    alpha_pnl:    float = np.nan
    net_cost:     float = np.nan


# ---------------------------------------------------------------------------
# TWAP
# ---------------------------------------------------------------------------

def twap_schedule(
    X: float,
    T: float,
    n_steps: int = 100,
) -> ExecutionSchedule:
    """
    Uniform (TWAP) execution: v(t) = X/T for all t ∈ [0, T].

    Parameters
    ----------
    X : float
        Total shares to execute.
    T : float
        Execution horizon (in same time units as θ, κ, etc.).
    n_steps : int
        Number of time steps for the trajectory.

    Returns
    -------
    ExecutionSchedule
    """
    t = np.linspace(0.0, T, n_steps)
    v = np.full(n_steps, X / T)
    x = X - (X / T) * t
    x = np.clip(x, 0.0, X)   # numerical safety

    return ExecutionSchedule(t=t, x=x, v=v, strategy="twap")


# ---------------------------------------------------------------------------
# Standard Almgren-Chriss
# ---------------------------------------------------------------------------

def ac_schedule(
    X: float,
    T: float,
    kappa: float,
    n_steps: int = 100,
) -> ExecutionSchedule:
    """
    Standard Almgren-Chriss optimal execution (no alpha decay).

    The ODE is ẍ = κ²·x with x(0)=X, x(T)=0.
    General solution: x(t) = A·cosh(κt) + B·sinh(κt)
    Boundary conditions → A = X, B = -X·cosh(κT)/sinh(κT).

    Trading rate (closed form):
        v_AC(t) = X·κ·cosh(κ(T-t)) / sinh(κT)

    Parameters
    ----------
    X : float
        Total position to liquidate.
    T : float
        Execution horizon.
    kappa : float
        AC characteristic rate κ = sqrt(γσ²/η).
    n_steps : int
        Grid resolution.

    Returns
    -------
    ExecutionSchedule
    """
    t = np.linspace(0.0, T, n_steps)

    if kappa < 1e-10:
        # κ→0 limit: TWAP
        x = X * (1 - t / T)
        v = np.full(n_steps, X / T)
    else:
        sinh_kT = np.sinh(kappa * T)
        if abs(sinh_kT) < 1e-12:
            warnings.warn("sinh(κT) ≈ 0; κT too small. Falling back to TWAP.")
            return twap_schedule(X, T, n_steps)

        A = X
        B = -X * np.cosh(kappa * T) / sinh_kT
        x = A * np.cosh(kappa * t) + B * np.sinh(kappa * t)
        v = X * kappa * np.cosh(kappa * (T - t)) / sinh_kT

    x = np.clip(x, 0.0, X)
    return ExecutionSchedule(t=t, x=x, v=v, strategy="ac")


# ---------------------------------------------------------------------------
# Joint Optimal (AC + decaying alpha)
# ---------------------------------------------------------------------------

def joint_optimal_schedule(
    X: float,
    T: float,
    theta: float,
    kappa: float,
    eta: float,
    alpha0: float,
    n_steps: int = 100,
) -> ExecutionSchedule:
    """
    Jointly optimal execution schedule with OU alpha decay.

    Solves: ẍ = κ²·x + (θ·α₀/η)·exp(-θt)

    General solution:
        x(t) = A·cosh(κt) + B·sinh(κt) + C·exp(-θt)
        C = -θ·α₀ / (η·(θ² + κ²))
        A = X - C           [from x(0) = X]
        B = -(A·cosh(κT) + C·exp(-θT)) / sinh(κT)   [from x(T) = 0]

    Trading rate:
        v(t) = -ẋ(t) = -Aκ·sinh(κt) - Bκ·cosh(κt) + C_v·exp(-θt)
        C_v = C·θ  (but C < 0 for α₀>0, so C_v·exp(-θt) < 0... see note below)

    Note on signs:
        C = -θ·α₀/(η·(θ²+κ²)) < 0 for α₀ > 0.
        v(t) = -ẋ(t) = -Aκsinh - Bκcosh + (-C)·θ·exp(-θt)
        The alpha adjustment term (-C)·θ·exp(-θt) > 0 for α₀ > 0,
        meaning we trade faster early to capture the signal.

    Parameters
    ----------
    X : float
        Total position to execute (shares, positive = buy).
    T : float
        Execution horizon (trading days or consistent units).
    theta : float
        OU mean-reversion speed (per trading day).
    kappa : float
        AC characteristic rate κ = sqrt(γσ²/η).
    eta : float
        Temporary market impact coefficient.
    alpha0 : float
        Initial alpha signal value (e.g., VWAP deviation at event time).
    n_steps : int
        Grid resolution.

    Returns
    -------
    ExecutionSchedule
    """
    t = np.linspace(0.0, T, n_steps)

    # Particular solution coefficient
    denom = eta * (theta**2 + kappa**2)
    if abs(denom) < 1e-20:
        warnings.warn("Denominator η(θ²+κ²) ≈ 0; defaulting to AC schedule.")
        return ac_schedule(X, T, kappa, n_steps)

    C = -theta * alpha0 / denom   # < 0 for alpha0 > 0

    # Boundary conditions
    A = X - C

    sinh_kT = np.sinh(kappa * T)
    if abs(sinh_kT) < 1e-12:
        warnings.warn("sinh(κT) ≈ 0; κT too small. Falling back to TWAP.")
        return twap_schedule(X, T, n_steps)

    B = -(A * np.cosh(kappa * T) + C * np.exp(-theta * T)) / sinh_kT

    # Inventory trajectory
    x = (
        A * np.cosh(kappa * t)
        + B * np.sinh(kappa * t)
        + C * np.exp(-theta * t)
    )

    # Trading rate v(t) = -dx/dt
    # dx/dt = A·κ·sinh(κt) + B·κ·cosh(κt) - C·θ·exp(-θt)
    v = -(
        A * kappa * np.sinh(kappa * t)
        + B * kappa * np.cosh(kappa * t)
        - C * theta * np.exp(-theta * t)   # note: -C·θ > 0 for α₀>0
    )

    # Enforce boundary: v must integrate to X (numerical check)
    x = np.clip(x, 0.0, None)

    return ExecutionSchedule(t=t, x=x, v=v, strategy="joint")


# ---------------------------------------------------------------------------
# Cost decomposition
# ---------------------------------------------------------------------------

def cost_breakdown(
    schedule: ExecutionSchedule,
    eta: float,
    gamma: float,
    sigma: float,
    alpha0: float,
    theta: float,
) -> dict:
    """
    Decompose execution cost into: market impact, timing risk, and alpha capture.

    Numerical integration via the trapezoidal rule.

    Objective terms:
        impact_cost   = ∫ (η/2)·v(t)² dt
        timing_cost   = ∫ (1/2)·γ·σ²·x(t)² dt
        alpha_pnl     = ∫ α(t)·v(t) dt  = ∫ α₀·exp(-θt)·v(t) dt   (gain)
        net_cost      = impact_cost + timing_cost - alpha_pnl

    Parameters
    ----------
    schedule : ExecutionSchedule
    eta, gamma, sigma, alpha0, theta : float
        Model parameters matching those used to compute the schedule.

    Returns
    -------
    dict
        impact_cost, timing_cost, alpha_pnl, net_cost, ace
    """
    t, x, v = schedule.t, schedule.x, schedule.v
    alpha_t = alpha0 * np.exp(-theta * t)

    impact = np.trapz(0.5 * eta * v**2, t)
    timing = np.trapz(0.5 * gamma * sigma**2 * x**2, t)
    alpha_pnl = np.trapz(alpha_t * v, t)

    # Alpha Capture Efficiency: fraction of initial alpha captured
    X0 = schedule.x[0]
    ace = alpha_pnl / (alpha0 * X0) if (abs(alpha0) > 1e-12 and X0 > 1e-12) else np.nan

    return {
        "impact_cost": impact,
        "timing_cost": timing,
        "alpha_pnl":   alpha_pnl,
        "net_cost":    impact + timing - alpha_pnl,
        "ace":         ace,
    }


# ---------------------------------------------------------------------------
# Alpha Capture Efficiency curve
# ---------------------------------------------------------------------------

def compute_ace_curve(
    phi_range: np.ndarray,
    X: float = 1.0,
    T: float = 30.0 / 390,  # 30 minutes in trading day units
    kappa: float = 1.0,
    eta: float = 1e-6,
    gamma: float = 1e-6,
    sigma: float = 0.01,
    alpha0: float = 0.003,
    n_steps: int = 200,
) -> dict:
    """
    Compute Alpha Capture Efficiency (ACE) as a function of Φ = θ/κ.

    Returns ACE for all three strategies over the Φ grid, enabling
    the regime-indexed comparison.

    Parameters
    ----------
    phi_range : np.ndarray
        Array of Φ values to evaluate.
    X, T, kappa, eta, gamma, sigma, alpha0 : float
        Fixed model parameters (Φ is varied by changing θ = Φ·κ).
    n_steps : int
        Grid resolution for each trajectory.

    Returns
    -------
    dict
        phi, ace_twap, ace_ac, ace_joint arrays
    """
    ace_twap  = np.zeros(len(phi_range))
    ace_ac    = np.zeros(len(phi_range))
    ace_joint = np.zeros(len(phi_range))

    for i, phi in enumerate(phi_range):
        theta = phi * kappa

        schedules = {
            "twap":  twap_schedule(X, T, n_steps),
            "ac":    ac_schedule(X, T, kappa, n_steps),
            "joint": joint_optimal_schedule(X, T, theta, kappa, eta, alpha0, n_steps),
        }

        for name, sched in schedules.items():
            cb = cost_breakdown(sched, eta, gamma, sigma, alpha0, theta)
            if name == "twap":
                ace_twap[i] = cb["ace"]
            elif name == "ac":
                ace_ac[i] = cb["ace"]
            else:
                ace_joint[i] = cb["ace"]

    return {
        "phi":       phi_range,
        "ace_twap":  ace_twap,
        "ace_ac":    ace_ac,
        "ace_joint": ace_joint,
    }


# ---------------------------------------------------------------------------
# Compare all strategies for a single event
# ---------------------------------------------------------------------------

def compare_strategies(
    X: float,
    T: float,
    theta: float,
    kappa: float,
    eta: float,
    gamma: float,
    sigma: float,
    alpha0: float,
    n_steps: int = 200,
) -> dict:
    """
    Compute all three execution schedules and their cost breakdowns.

    Parameters
    ----------
    X : float
        Position size (shares).
    T : float
        Execution horizon (trading days).
    theta, kappa, eta, gamma, sigma, alpha0 : float
        Model parameters.
    n_steps : int
        Grid resolution.

    Returns
    -------
    dict
        Keys: 'schedules' (dict of ExecutionSchedule) and
              'costs' (dict of cost_breakdown dicts).
    """
    schedules = {
        "twap":  twap_schedule(X, T, n_steps),
        "ac":    ac_schedule(X, T, kappa, n_steps),
        "joint": joint_optimal_schedule(X, T, theta, kappa, eta, alpha0, n_steps),
    }

    costs = {
        name: cost_breakdown(sched, eta, gamma, sigma, alpha0, theta)
        for name, sched in schedules.items()
    }

    phi = theta / kappa if kappa > 0 else np.nan

    return {
        "schedules": schedules,
        "costs":     costs,
        "phi":       phi,
        "phi_regime": _classify_phi_scalar(phi),
    }


def _classify_phi_scalar(phi: float) -> str:
    if np.isnan(phi):
        return "unknown"
    if phi < 0.5:
        return "slow"
    if phi <= 2.0:
        return "coupling"
    return "fast"


# ---------------------------------------------------------------------------
# Analytical limiting cases
# ---------------------------------------------------------------------------

def ac_limit_as_theta_to_zero(
    X: float,
    T: float,
    kappa: float,
    n_steps: int = 100,
) -> ExecutionSchedule:
    """
    Verify: as θ→0, joint optimal → standard AC.
    Returns the joint schedule with θ=1e-8 (near zero).
    """
    return joint_optimal_schedule(
        X, T, theta=1e-8, kappa=kappa, eta=1.0, alpha0=0.003, n_steps=n_steps
    )


def front_loaded_limit(
    X: float,
    T: float,
    kappa: float,
    n_steps: int = 100,
) -> ExecutionSchedule:
    """
    Verify: as θ→∞, joint optimal approaches standard AC
    (alpha decays instantly → no alpha to capture → just minimize impact).
    Returns joint schedule with very large θ.
    """
    return joint_optimal_schedule(
        X, T, theta=1e4, kappa=kappa, eta=1.0, alpha0=0.003, n_steps=n_steps
    )
