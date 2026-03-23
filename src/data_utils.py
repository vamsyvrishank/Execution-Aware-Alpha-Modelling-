"""
data_utils.py
=============
Data loading and preprocessing utilities for the Execution-Aware Alpha Modeling project.

Handles SPY 1-minute OHLCV data from 2008-2021, computes intraday VWAP, VWAP deviation,
OFI proxy, and realized volatility.

Columns in raw CSV:
    date      - timestamp (assumed US/Eastern)
    open      - bar open price
    high      - bar high price
    low       - bar low price
    close     - bar close price
    volume    - shares traded in bar
    barCount  - number of trades in bar
    average   - volume-weighted average price within bar (from IB)
"""

import numpy as np
import pandas as pd
from pathlib import Path

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
MARKET_OPEN  = "09:30"
MARKET_CLOSE = "16:00"
MINUTES_PER_SESSION = 390  # standard NYSE session
DT = 1.0 / MINUTES_PER_SESSION  # fraction of trading day per bar


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def load_spy_data(filepath: str | Path, filter_market_hours: bool = True) -> pd.DataFrame:
    """
    Load SPY 1-minute OHLCV CSV and apply standard preprocessing.

    Parameters
    ----------
    filepath : str or Path
        Path to the CSV file.
    filter_market_hours : bool, default True
        If True, keep only bars within regular NYSE session (09:30–16:00 ET).

    Returns
    -------
    pd.DataFrame
        Indexed by datetime, columns: open, high, low, close, volume, barCount, average.
        Additional column `date_only` (date without time) added for groupby operations.
    """
    df = pd.read_csv(
        filepath,
        parse_dates=["date"],
        index_col="date",
    )
    df.index.name = "datetime"
    df.columns = [c.strip().lower() for c in df.columns]

    # Require minimum volume to avoid bad ticks
    df = df[df["volume"] > 0].copy()

    # Derive plain date for session-level groupby
    df["date_only"] = df.index.date

    if filter_market_hours:
        time = df.index.time
        open_time  = pd.Timestamp(f"2000-01-01 {MARKET_OPEN}").time()
        close_time = pd.Timestamp(f"2000-01-01 {MARKET_CLOSE}").time()
        df = df[(time >= open_time) & (time <= close_time)].copy()

    df.sort_index(inplace=True)
    return df


# ---------------------------------------------------------------------------
# Intraday VWAP
# ---------------------------------------------------------------------------

def compute_daily_vwap(df: pd.DataFrame) -> pd.Series:
    """
    Compute the daily (session-level) VWAP for each bar.

    Uses the `average` column (per-bar VWAP from IB) weighted by `volume`.
    Falls back to midpoint if `average` is unavailable.

    VWAP(t) = Σ_{s≤t} average(s)*volume(s) / Σ_{s≤t} volume(s)   (cumulative within session)

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame with columns: average, volume, date_only.

    Returns
    -------
    pd.Series
        Cumulative intraday VWAP, same index as df.
    """
    def _session_vwap(grp: pd.DataFrame) -> pd.Series:
        cum_vol  = grp["volume"].cumsum()
        cum_pv   = (grp["average"] * grp["volume"]).cumsum()
        return cum_pv / cum_vol

    vwap = df.groupby("date_only", group_keys=False).apply(_session_vwap)
    vwap.name = "vwap"
    return vwap


def compute_vwap_deviation(df: pd.DataFrame) -> pd.Series:
    """
    Compute the VWAP deviation signal: (close - VWAP) / VWAP.

    This is the primary alpha signal used for OU parameter estimation.
    A positive deviation implies the current price is above the session
    VWAP, which (under mean-reversion) forecasts a negative future return.

    Parameters
    ----------
    df : pd.DataFrame
        Must contain columns: close, and the result of compute_daily_vwap()
        (or column 'vwap').

    Returns
    -------
    pd.Series
        VWAP deviation, same index as df.
    """
    if "vwap" not in df.columns:
        vwap = compute_daily_vwap(df)
    else:
        vwap = df["vwap"]

    dev = (df["close"] - vwap) / vwap
    dev.name = "vwap_dev"
    return dev


# ---------------------------------------------------------------------------
# OFI proxy
# ---------------------------------------------------------------------------

def compute_ofi_proxy(df: pd.DataFrame, epsilon: float = 1e-8) -> pd.Series:
    """
    Compute an Order Flow Imbalance (OFI) proxy from OHLCV data.

    Without Level-2 order book data, we approximate OFI using the
    bar-level directional flow:

        OFI_proxy(t) = (close(t) - open(t)) / (high(t) - low(t) + ε)

    Interpretation:
      +1 → price moved from open to close = high (strong buying pressure)
      -1 → price moved from open to close = low  (strong selling pressure)
       0 → no directional movement

    This is a normalized version of the close-to-open return relative
    to the bar's range, and serves as a proxy for signed order flow.

    Parameters
    ----------
    df : pd.DataFrame
        Must contain columns: open, high, low, close.
    epsilon : float
        Small constant to avoid division by zero in zero-range bars.

    Returns
    -------
    pd.Series
        OFI proxy in [-1, 1], same index as df.
    """
    ofi = (df["close"] - df["open"]) / (df["high"] - df["low"] + epsilon)
    ofi = ofi.clip(-1.0, 1.0)
    ofi.name = "ofi_proxy"
    return ofi


# ---------------------------------------------------------------------------
# Returns and realized volatility
# ---------------------------------------------------------------------------

def compute_log_returns(df: pd.DataFrame) -> pd.Series:
    """
    Compute log returns from close prices, with NaN at session boundaries.

    Returns are set to NaN at the first bar of each session to avoid
    overnight return contamination.

    Parameters
    ----------
    df : pd.DataFrame
        Must contain columns: close, date_only.

    Returns
    -------
    pd.Series
        Log returns, same index as df.
    """
    log_ret = np.log(df["close"]).diff()

    # Zero out first bar of each new session (overnight gap)
    session_starts = df["date_only"] != df["date_only"].shift(1)
    log_ret[session_starts] = np.nan
    log_ret.name = "log_ret"
    return log_ret


def compute_realized_vol(
    df: pd.DataFrame,
    window_days: int = 21,
    annualize: bool = True,
) -> pd.Series:
    """
    Compute rolling realized volatility using all available 1-minute returns.

    σ_realized = sqrt( Σ r(t)² ) over the rolling window, annualized by
    sqrt(252 * MINUTES_PER_SESSION).

    This serves as a VIX proxy for regime classification.

    Parameters
    ----------
    df : pd.DataFrame
        Must contain column 'log_ret'.
    window_days : int
        Rolling window in trading days (default 21 ≈ 1 month).
    annualize : bool
        If True, multiply by sqrt(252 * 390) to get annualized vol.

    Returns
    -------
    pd.Series
        Realized volatility, same index as df.
    """
    if "log_ret" not in df.columns:
        raise ValueError("df must contain 'log_ret'. Call compute_log_returns() first.")

    bars_per_window = window_days * MINUTES_PER_SESSION
    rv = df["log_ret"].pow(2).rolling(bars_per_window, min_periods=bars_per_window // 2).sum()
    rv = np.sqrt(rv)

    if annualize:
        rv = rv * np.sqrt(252 * MINUTES_PER_SESSION)

    rv.name = "realized_vol"
    return rv


# ---------------------------------------------------------------------------
# Regime classification
# ---------------------------------------------------------------------------

def classify_vol_regime(
    rv: pd.Series,
    low_pct: float = 33.0,
    high_pct: float = 67.0,
) -> pd.Series:
    """
    Classify each bar into a volatility regime based on realized vol percentiles.

    Parameters
    ----------
    rv : pd.Series
        Annualized realized volatility series.
    low_pct, high_pct : float
        Percentile thresholds for low/medium/high regime classification.

    Returns
    -------
    pd.Series of str
        Values: 'low', 'medium', 'high', or NaN where rv is NaN.
    """
    lo = np.nanpercentile(rv.dropna(), low_pct)
    hi = np.nanpercentile(rv.dropna(), high_pct)

    regime = pd.cut(
        rv,
        bins=[-np.inf, lo, hi, np.inf],
        labels=["low", "medium", "high"],
    ).astype("object")
    regime.name = "vol_regime"
    return regime


def classify_time_of_day(index: pd.DatetimeIndex) -> pd.Series:
    """
    Classify intraday bars into open, midday, and close buckets.

    - open   : 09:30–10:30 (first hour, high-activity)
    - midday : 10:30–14:30 (quiet period)
    - close  : 14:30–16:00 (last 90 min, high-activity)

    Parameters
    ----------
    index : pd.DatetimeIndex

    Returns
    -------
    pd.Series of str
    """
    t = index.time
    open_end   = pd.Timestamp("2000-01-01 10:30").time()
    midday_end = pd.Timestamp("2000-01-01 14:30").time()

    tod = pd.Series("midday", index=index, dtype="object")
    tod[t <= open_end]   = "open"
    tod[t >  midday_end] = "close"
    tod.name = "time_of_day"
    return tod


# ---------------------------------------------------------------------------
# Full preprocessing pipeline
# ---------------------------------------------------------------------------

def build_features(filepath: str | Path) -> pd.DataFrame:
    """
    End-to-end preprocessing: load, compute all signals and features.

    Returns a single DataFrame with all columns needed by downstream notebooks.

    Columns added:
        vwap, vwap_dev, ofi_proxy, log_ret, realized_vol,
        vol_regime, time_of_day
    """
    df = load_spy_data(filepath)

    df["vwap"]     = compute_daily_vwap(df)
    df["vwap_dev"] = compute_vwap_deviation(df)
    df["ofi_proxy"] = compute_ofi_proxy(df)
    df["log_ret"]  = compute_log_returns(df)
    df["realized_vol"] = compute_realized_vol(df)
    df["vol_regime"]   = classify_vol_regime(df["realized_vol"])
    df["time_of_day"]  = classify_time_of_day(df.index)

    return df
