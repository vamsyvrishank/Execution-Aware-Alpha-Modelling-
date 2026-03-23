"""
backtest.py
===========
Execution simulation and backtesting framework.

For each identified alpha signal event, simulates three execution strategies
(TWAP, standard AC, joint optimal) over a T-minute window using actual
SPY price data, and computes net alpha after realistic transaction costs.

Transaction cost model:
    spread_cost  = 0.5 × spread_proxy   (half-spread per share)
    impact_cost  = η × v(t)² × Δt       (temporary impact, quadratic in rate)
    timing_cost  = (realized vol) × sqrt(time-in-position)  [continuous risk]
    net_alpha    = gross_signal_return − spread_cost − impact_cost

The gross signal return is measured as: cumulative alpha(t)·v(t) gains
weighted by the execution trajectory.
"""

import numpy as np
import pandas as pd
from typing import Optional
from scipy import stats

from .optimization import (
    twap_schedule, ac_schedule, joint_optimal_schedule, cost_breakdown
)
from .ou_estimation import compute_phi, classify_phi_regime

# ---------------------------------------------------------------------------
# Signal event identification
# ---------------------------------------------------------------------------

def identify_signal_events(
    df: pd.DataFrame,
    signal_col: str = "vwap_dev",
    threshold: float = 0.003,
    min_gap_bars: int = 60,
    require_vol: bool = True,
) -> pd.DataFrame:
    """
    Identify bars where |VWAP deviation| exceeds the threshold.

    Applies a minimum gap between events to ensure independence.
    Only considers bars at least 30 minutes into the session (to have
    meaningful VWAP estimate) and at least 30 minutes before session close
    (to have room for the full execution window).

    Parameters
    ----------
    df : pd.DataFrame
        Preprocessed DataFrame with signal_col, date_only, time_of_day.
    signal_col : str
        Column name of the alpha signal.
    threshold : float
        Minimum |deviation| to flag as a signal event (default: 0.3%).
    min_gap_bars : int
        Minimum bars between consecutive events (default: 60 = 60 minutes).
    require_vol : bool
        If True, require volume > 0 (already enforced in load, but safety check).

    Returns
    -------
    pd.DataFrame
        One row per event, columns: datetime, signal_value, date_only,
        vol_regime, time_of_day (where available).
    """
    available_cols = [c for c in ["vol_regime", "time_of_day", "realized_vol"] if c in df.columns]
    cols = [signal_col] + available_cols
    events_df = df[cols].copy()

    # Filter to mid-session bars: exclude first 30 and last 30 minutes
    time_idx = events_df.index.time
    open_buffer  = pd.Timestamp("2000-01-01 10:00").time()
    close_buffer = pd.Timestamp("2000-01-01 15:30").time()
    events_df = events_df[(time_idx >= open_buffer) & (time_idx <= close_buffer)]

    # Apply threshold
    mask = events_df[signal_col].abs() >= threshold
    candidates = events_df[mask].copy()

    if len(candidates) == 0:
        return pd.DataFrame()

    # Enforce minimum gap (greedy selection)
    selected = []
    last_idx = None
    int_idx = np.arange(len(df))
    df_positions = pd.Series(range(len(df)), index=df.index)
    df_positions = df_positions[~df_positions.index.duplicated(keep='first')]

    for ts, row in candidates.iterrows():
        if ts not in df_positions.index:
            continue
        pos = df_positions[ts]
        if last_idx is None or (pos - last_idx) >= min_gap_bars:
            selected.append(ts)
            last_idx = pos

    events_out = candidates.loc[selected].copy()
    events_out.index.name = "event_time"
    events_out.rename(columns={signal_col: "signal_value"}, inplace=True)

    return events_out


# ---------------------------------------------------------------------------
# Transaction cost model
# ---------------------------------------------------------------------------

def estimate_spread(
    df: pd.DataFrame,
    return_col: str = "log_ret",
    vol_col: str = "realized_vol",
    low_vol_pct: float = 20.0,
) -> float:
    """
    Estimate the effective bid-ask spread as 2 × avg |1-min return| in low-vol periods.

    This exploits the fact that in very liquid, low-volatility periods,
    1-minute returns are largely driven by bid-ask bounce, so the mean
    absolute return ≈ half the effective spread.

    Parameters
    ----------
    df : pd.DataFrame
        Must contain return_col and vol_col.
    low_vol_pct : float
        Percentile threshold for "low volatility" periods.

    Returns
    -------
    float
        Estimated full spread (in price units, e.g., dollars).
    """
    if vol_col in df.columns:
        vol_threshold = np.nanpercentile(df[vol_col].dropna(), low_vol_pct)
        low_vol_mask = df[vol_col] < vol_threshold
        low_vol_df = df[low_vol_mask]
    else:
        low_vol_df = df

    if return_col in low_vol_df.columns:
        mean_abs_ret = low_vol_df[return_col].abs().median()
        spread = 2.0 * mean_abs_ret
    else:
        spread = 0.0002  # fallback: 2 bps

    return float(spread)


def compute_impact_cost(
    v: np.ndarray,
    dt: float,
    eta: float,
) -> float:
    """
    Compute total temporary market impact cost.

        IC = Σ_t η · v(t)² · Δt  (discrete approximation of ∫ η·v(t)² dt)

    Parameters
    ----------
    v : np.ndarray
        Trading rate schedule (shares/time-unit).
    dt : float
        Time step in same units as v.
    eta : float
        Temporary impact coefficient.

    Returns
    -------
    float
        Total impact cost in price-impact units per share.
    """
    return float(np.sum(eta * v**2 * dt))


def compute_spread_cost(
    v: np.ndarray,
    dt: float,
    half_spread: float,
) -> float:
    """
    Compute total spread cost.

        SC = half_spread × Σ |v(t)| · Δt = half_spread × X

    Since we execute X total shares and pay half_spread on each.

    Parameters
    ----------
    v : np.ndarray
        Trading rate.
    dt : float
        Time step.
    half_spread : float
        Half the effective bid-ask spread (in price units/share).

    Returns
    -------
    float
    """
    total_volume = float(np.sum(np.abs(v) * dt))
    return half_spread * total_volume


# ---------------------------------------------------------------------------
# Single event simulation
# ---------------------------------------------------------------------------

def simulate_event(
    df: pd.DataFrame,
    event_time: pd.Timestamp,
    params: dict,
    T_mins: int = 30,
    n_steps: int = 100,
) -> dict:
    """
    Simulate execution of all three strategies for a single signal event.

    The gross return is estimated as the alpha signal captured, discounted
    by the execution schedule. We use the signal value α₀ = event's VWAP
    deviation, decayed according to the OU model.

    Parameters
    ----------
    df : pd.DataFrame
        Full preprocessed DataFrame.
    event_time : pd.Timestamp
        Index timestamp of the signal event.
    params : dict
        Model parameters: theta, kappa, eta, gamma, sigma, X (position size).
        Also: half_spread (float).
    T_mins : int
        Execution horizon in minutes (default: 30).
    n_steps : int
        Number of time steps for the trajectory.

    Returns
    -------
    dict
        Results for this event: net_alpha by strategy, phi, phi_regime, etc.
    """
    # Extract alpha signal at event time
    alpha0 = df.loc[event_time, "signal_value"] if "signal_value" in df.columns else df.loc[event_time, "vwap_dev"]

    # Model parameters
    theta  = params.get("theta",  1.0)
    kappa  = params.get("kappa",  1.0)
    eta    = params.get("eta",    1e-6)
    gamma  = params.get("gamma",  1e-6)
    sigma  = params.get("sigma",  0.01)
    X      = params.get("X",      1000.0)
    half_spread = params.get("half_spread", 0.0001)

    # Convert T to trading-day units (390 min/session)
    T_day = T_mins / 390.0

    # Compute Φ for this event
    phi = compute_phi(theta, kappa)

    # Compute schedules
    schedules = {
        "twap":  twap_schedule(X, T_day, n_steps),
        "ac":    ac_schedule(X, T_day, kappa, n_steps),
        "joint": joint_optimal_schedule(X, T_day, theta, kappa, eta, alpha0, n_steps),
    }

    dt = T_day / n_steps
    results = {
        "event_time": event_time,
        "alpha0":     alpha0,
        "phi":        phi,
        "phi_regime": str(classify_phi_regime(phi)),
    }

    for name, sched in schedules.items():
        cb     = cost_breakdown(sched, eta, gamma, sigma, alpha0, theta)
        spread = compute_spread_cost(sched.v, dt, half_spread)

        # Net alpha = alpha PnL - impact cost - spread cost
        net    = cb["alpha_pnl"] - cb["impact_cost"] - spread

        results[f"{name}_alpha_pnl"]   = cb["alpha_pnl"]
        results[f"{name}_impact_cost"] = cb["impact_cost"]
        results[f"{name}_spread_cost"] = spread
        results[f"{name}_net_alpha"]   = net
        results[f"{name}_ace"]         = cb.get("ace", np.nan)

    return results


# ---------------------------------------------------------------------------
# Full backtest
# ---------------------------------------------------------------------------

def run_backtest(
    df: pd.DataFrame,
    events: pd.DataFrame,
    params: dict,
    T_mins: int = 30,
    n_steps: int = 100,
) -> pd.DataFrame:
    """
    Run the full backtest across all signal events.

    Parameters
    ----------
    df : pd.DataFrame
        Full preprocessed DataFrame with all features.
    events : pd.DataFrame
        Output of identify_signal_events().
    params : dict
        Model parameters (theta, kappa, eta, gamma, sigma, X, half_spread).
    T_mins : int
        Execution horizon in minutes.
    n_steps : int
        Steps per trajectory.

    Returns
    -------
    pd.DataFrame
        One row per event, columns: event_time, alpha0, phi, phi_regime,
        {strategy}_net_alpha, {strategy}_ace, ...
    """
    rows = []
    for event_time, event_row in events.iterrows():
        # Merge event signal value into params lookup
        ev_params = dict(params)

        # Get rolling estimates at this event time if available
        # (rolling theta/kappa can be passed via params["rolling_params"])
        rolling = params.get("rolling_params")
        if rolling is not None and event_time in rolling.index:
            r = rolling.loc[event_time]
            ev_params["theta"] = r.get("theta", params["theta"])
            ev_params["kappa"] = r.get("kappa", params["kappa"])

        try:
            result = simulate_event(df, event_time, ev_params, T_mins, n_steps)
            # Add regime info if available in events
            for col in ["vol_regime", "time_of_day", "realized_vol"]:
                if col in event_row.index:
                    result[col] = event_row[col]
            rows.append(result)
        except Exception as e:
            # Log bad events but don't crash the backtest
            rows.append({"event_time": event_time, "error": str(e)})

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Statistical testing
# ---------------------------------------------------------------------------

def test_strategy_superiority(
    results: pd.DataFrame,
    strategy_a: str = "joint",
    strategy_b: str = "ac",
    phi_bin: Optional[str] = None,
) -> dict:
    """
    Test H₀: net alpha of strategy_a = net alpha of strategy_b.
    H₁: strategy_a > strategy_b (one-sided t-test).

    Parameters
    ----------
    results : pd.DataFrame
        Backtest output from run_backtest().
    strategy_a : str
        Primary strategy column prefix (e.g., 'joint').
    strategy_b : str
        Benchmark strategy column prefix (e.g., 'ac').
    phi_bin : str or None
        If provided (e.g., 'coupling'), filter to that Φ regime first.

    Returns
    -------
    dict
        t_stat, p_value, n_obs, mean_diff, std_diff, ci_95
    """
    df = results.copy()
    if phi_bin is not None:
        df = df[df["phi_regime"] == phi_bin]

    col_a = f"{strategy_a}_net_alpha"
    col_b = f"{strategy_b}_net_alpha"

    if col_a not in df.columns or col_b not in df.columns:
        return {"error": f"Columns {col_a} or {col_b} not found."}

    valid = df[[col_a, col_b]].dropna()
    diff  = valid[col_a] - valid[col_b]

    if len(diff) < 2:
        return {"t_stat": np.nan, "p_value": np.nan, "n_obs": len(diff),
                "mean_diff": np.nan, "std_diff": np.nan, "ci_95": (np.nan, np.nan)}

    t_stat, p_two  = stats.ttest_rel(valid[col_a], valid[col_b])
    p_one = p_two / 2.0 if t_stat > 0 else 1.0 - p_two / 2.0

    ci = stats.t.interval(
        0.95, df=len(diff) - 1,
        loc=diff.mean(), scale=stats.sem(diff)
    )

    return {
        "t_stat":    float(t_stat),
        "p_value":   float(p_one),
        "n_obs":     len(diff),
        "mean_diff": float(diff.mean()),
        "std_diff":  float(diff.std()),
        "ci_95":     (float(ci[0]), float(ci[1])),
    }


def regime_performance_table(
    results: pd.DataFrame,
    phi_bins: list[str] = ["slow", "coupling", "fast"],
    strategies: list[str] = ["twap", "ac", "joint"],
) -> pd.DataFrame:
    """
    Build a regime-indexed performance summary table.

    Reports mean net alpha, Sharpe-like ratio, and joint-vs-AC t-stat
    for each Φ regime.

    Parameters
    ----------
    results : pd.DataFrame
        Backtest results from run_backtest().
    phi_bins : list[str]
        Φ regime labels to report.
    strategies : list[str]
        Strategy names to include.

    Returns
    -------
    pd.DataFrame
        Multi-column table indexed by Φ regime.
    """
    rows = []
    for phi_bin in phi_bins:
        sub = results[results["phi_regime"] == phi_bin].copy()
        n   = len(sub)
        row = {"phi_regime": phi_bin, "n_events": n}

        for strat in strategies:
            col = f"{strat}_net_alpha"
            if col not in sub.columns or n == 0:
                row[f"{strat}_mean"] = np.nan
                row[f"{strat}_sharpe"] = np.nan
                continue
            vals = sub[col].dropna()
            mean = vals.mean()
            std  = vals.std()
            row[f"{strat}_mean"]   = mean
            row[f"{strat}_sharpe"] = mean / std * np.sqrt(n) if std > 0 else np.nan

        # joint vs AC test
        test = test_strategy_superiority(results, "joint", "ac", phi_bin)
        row["joint_vs_ac_t"]    = test.get("t_stat", np.nan)
        row["joint_vs_ac_p"]    = test.get("p_value", np.nan)
        row["joint_vs_ac_mean_diff"] = test.get("mean_diff", np.nan)

        rows.append(row)

    return pd.DataFrame(rows).set_index("phi_regime")
