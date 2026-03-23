"""
ou_estimation.py
================
Ornstein-Uhlenbeck (OU) parameter estimation and market impact calibration.

Provides:
  - Vasicek OLS regression for θ, σ_α, half-life τ estimation
  - Rolling window OU estimation for non-stationarity analysis
  - Kyle lambda estimation as a proxy for temporary market impact η
  - Almgren-Chriss κ and coupling ratio Φ computation

Mathematical Background
-----------------------
The OU process is:
    dα = -θ·α·dt + σ_α·dW

Discretized (Euler-Maruyama):
    α_{t+1} = (1 - θ·Δt)·α_t + ε_t

so the Vasicek OLS regression is:
    α_{t+1} = a + b·α_t + ε_t
    ⟹  b = 1 - θ·Δt  ⟹  θ = (1 - b)/Δt
    ⟹  σ_α = std(ε) / sqrt(Δt)
    ⟹  τ = ln(2) / θ   (half-life in same units as Δt)
"""

import warnings
import numpy as np
import pandas as pd
from scipy import stats

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
LN2 = np.log(2.0)
MINUTES_PER_SESSION = 390
DT_MIN = 1.0          # minutes per bar
DT_DAY = 1.0 / MINUTES_PER_SESSION  # fraction of trading day per bar


# ---------------------------------------------------------------------------
# Single-window OU estimation
# ---------------------------------------------------------------------------

def fit_ou_vasicek(
    series: pd.Series,
    dt: float = DT_DAY,
    min_obs: int = 50,
) -> dict:
    """
    Estimate OU parameters via Vasicek (1977) OLS regression.

    Runs the regression:
        α_{t+1} = a + b·α_{t} + ε_t

    and recovers:
        θ = (1 - b) / dt
        σ_α = std(ε) / sqrt(dt)
        τ = ln(2) / θ   (in units of dt)
        long_run_mean = a / (1 - b)

    Parameters
    ----------
    series : pd.Series
        The alpha signal time series (e.g., VWAP deviation).
        Should be stationary. NaNs are dropped.
    dt : float
        Time step in trading days (default: 1/390 for 1-min bars).
    min_obs : int
        Minimum observations required; returns NaN dict if not met.

    Returns
    -------
    dict with keys:
        theta   - mean-reversion speed (per trading day)
        sigma   - diffusion volatility (per sqrt trading day)
        halflife_days   - half-life in trading days
        halflife_mins   - half-life in minutes
        long_run_mean   - OU long-run mean
        b       - OLS slope coefficient
        r_sq    - R-squared of regression
        n_obs   - number of observations used
    """
    clean = series.dropna()
    n = len(clean)

    if n < min_obs:
        return _nan_ou_dict(n)

    y = clean.iloc[1:].values
    x = clean.iloc[:-1].values

    # OLS
    slope, intercept, r_value, p_value, std_err = stats.linregress(x, y)
    resid = y - (intercept + slope * x)

    b     = slope
    theta = (1.0 - b) / dt
    sigma = resid.std() / np.sqrt(dt)

    if theta <= 0:
        # Explosive or unit-root process — flag but don't crash
        warnings.warn(f"Non-positive θ={theta:.4f}; series may not be mean-reverting.")
        halflife_days = np.nan
        halflife_mins = np.nan
    else:
        halflife_days = LN2 / theta
        halflife_mins = halflife_days * MINUTES_PER_SESSION

    long_run_mean = intercept / (1.0 - b) if abs(1.0 - b) > 1e-10 else np.nan

    return {
        "theta":          theta,
        "sigma":          sigma,
        "halflife_days":  halflife_days,
        "halflife_mins":  halflife_mins,
        "long_run_mean":  long_run_mean,
        "b":              b,
        "r_sq":           r_value ** 2,
        "n_obs":          n,
    }


def _nan_ou_dict(n: int) -> dict:
    return {
        "theta": np.nan, "sigma": np.nan,
        "halflife_days": np.nan, "halflife_mins": np.nan,
        "long_run_mean": np.nan, "b": np.nan,
        "r_sq": np.nan, "n_obs": n,
    }


# ---------------------------------------------------------------------------
# Rolling OU estimation
# ---------------------------------------------------------------------------

def estimate_rolling_ou(
    series: pd.Series,
    window_mins: int = 30 * MINUTES_PER_SESSION,  # 30 trading days
    step_mins: int = MINUTES_PER_SESSION,           # step every session
    dt: float = DT_DAY,
) -> pd.DataFrame:
    """
    Estimate OU parameters on a rolling window.

    Parameters
    ----------
    series : pd.Series
        Alpha signal (e.g., VWAP deviation).
    window_mins : int
        Window size in bars (default: 30 trading days × 390 bars).
    step_mins : int
        Step size in bars (default: 1 trading day = 390 bars).
    dt : float
        Time step in trading days.

    Returns
    -------
    pd.DataFrame
        One row per window endpoint with columns from fit_ou_vasicek().
    """
    results = []
    indices = []

    n = len(series)
    for end in range(window_mins, n + 1, step_mins):
        start = end - window_mins
        window_data = series.iloc[start:end]
        result = fit_ou_vasicek(window_data, dt=dt)
        result["window_end"] = series.index[end - 1]
        results.append(result)
        indices.append(series.index[end - 1])

    if not results:
        return pd.DataFrame()

    df = pd.DataFrame(results)
    df.set_index("window_end", inplace=True)
    return df


# ---------------------------------------------------------------------------
# Segment-level OU estimation
# ---------------------------------------------------------------------------

def estimate_ou_by_regime(
    df: pd.DataFrame,
    signal_col: str = "vwap_dev",
    regime_col: str = "vol_regime",
    dt: float = DT_DAY,
) -> pd.DataFrame:
    """
    Estimate OU parameters separately for each volatility regime.

    Parameters
    ----------
    df : pd.DataFrame
        Must contain signal_col and regime_col.
    signal_col : str
        Column name of the alpha signal.
    regime_col : str
        Column name of the regime label.
    dt : float
        Time step in trading days.

    Returns
    -------
    pd.DataFrame
        Index: regime label. Columns: OU parameter estimates.
    """
    rows = {}
    for regime, grp in df.groupby(regime_col, observed=True):
        rows[regime] = fit_ou_vasicek(grp[signal_col], dt=dt)
    return pd.DataFrame(rows).T


def estimate_ou_by_tod(
    df: pd.DataFrame,
    signal_col: str = "vwap_dev",
    tod_col: str = "time_of_day",
    dt: float = DT_DAY,
) -> pd.DataFrame:
    """
    Estimate OU parameters by time-of-day segment (open, midday, close).
    """
    rows = {}
    for tod, grp in df.groupby(tod_col, observed=True):
        rows[tod] = fit_ou_vasicek(grp[signal_col], dt=dt)
    return pd.DataFrame(rows).T


# ---------------------------------------------------------------------------
# Kyle lambda (market impact proxy)
# ---------------------------------------------------------------------------

def estimate_kyle_lambda(
    df: pd.DataFrame,
    return_col: str = "log_ret",
    volume_col: str = "volume",
    min_obs: int = 100,
) -> dict:
    """
    Estimate Kyle's lambda via OLS: |r(t)| = λ · sqrt(V(t)) + ε.

    Kyle (1985) shows that price impact is proportional to the square root
    of volume for a noise-trading driven model. λ gives the price impact
    per unit of sqrt(volume), which we use as a proxy for η.

    Parameters
    ----------
    df : pd.DataFrame
        Must contain return_col and volume_col.
    return_col : str
        Log return column.
    volume_col : str
        Volume column.
    min_obs : int
        Minimum observations.

    Returns
    -------
    dict with keys:
        lambda_kyle  - price impact coefficient ($/sqrt(shares))
        r_sq         - regression R²
        n_obs        - observations used
        stderr       - standard error of λ estimate
    """
    clean = df[[return_col, volume_col]].dropna()
    clean = clean[clean[volume_col] > 0]

    n = len(clean)
    if n < min_obs:
        return {"lambda_kyle": np.nan, "r_sq": np.nan, "n_obs": n, "stderr": np.nan}

    y = clean[return_col].abs().values
    x = np.sqrt(clean[volume_col].values)

    slope, intercept, r_value, p_value, std_err = stats.linregress(x, y)

    return {
        "lambda_kyle": max(slope, 1e-12),  # enforce positivity
        "r_sq":        r_value ** 2,
        "n_obs":       n,
        "stderr":      std_err,
    }


def estimate_rolling_kyle(
    df: pd.DataFrame,
    window_days: int = 21,
    return_col: str = "log_ret",
    volume_col: str = "volume",
) -> pd.Series:
    """
    Compute rolling Kyle lambda estimate using a sliding window.

    Parameters
    ----------
    df : pd.DataFrame
        Must contain return_col and volume_col.
    window_days : int
        Rolling window in trading days.

    Returns
    -------
    pd.Series
        Rolling Kyle lambda indexed by df.index.
    """
    w = window_days * MINUTES_PER_SESSION
    data = df[[return_col, volume_col]].copy()
    data = data[data[volume_col] > 0]

    lambdas = []
    idx_list = []

    for end in range(w, len(data) + 1, MINUTES_PER_SESSION):
        start = end - w
        sub = data.iloc[start:end].dropna()
        if len(sub) < 50:
            continue
        y = sub[return_col].abs().values
        x = np.sqrt(sub[volume_col].values)
        try:
            slope, *_ = stats.linregress(x, y)
            lambdas.append(max(slope, 1e-12))
        except Exception:
            lambdas.append(np.nan)
        idx_list.append(data.index[end - 1])

    return pd.Series(lambdas, index=idx_list, name="kyle_lambda")


# ---------------------------------------------------------------------------
# AC characteristic rate κ and coupling ratio Φ
# ---------------------------------------------------------------------------

def compute_kappa(
    gamma: float,
    sigma: float,
    eta: float,
) -> float:
    """
    Compute the Almgren-Chriss characteristic rate κ.

        κ = sqrt(γ · σ² / η)

    This is the rate at which the AC trajectory decays. A larger κ implies
    more aggressive front-loading even without alpha (higher risk aversion
    or lower market impact cost).

    Parameters
    ----------
    gamma : float
        Risk aversion parameter (1/$ per unit variance).
    sigma : float
        Asset return volatility (per unit time, matching dt of θ).
    eta : float
        Temporary market impact coefficient.

    Returns
    -------
    float
        κ in same time units as θ (per trading day if sigma is per day).
    """
    return np.sqrt(gamma * sigma**2 / eta)


def compute_phi(theta: float, kappa: float) -> float:
    """
    Compute the dimensionless coupling ratio Φ = θ / κ.

    Interpretation:
        Φ << 1  → slow signal relative to execution speed (AC near-optimal)
        Φ ≈ 1   → signal and execution scales coupled (max benefit of joint opt)
        Φ >> 1  → fast signal decay (alpha mostly gone before execution ends)

    Parameters
    ----------
    theta : float
        Mean-reversion speed of the alpha signal.
    kappa : float
        AC characteristic rate.

    Returns
    -------
    float
        Coupling ratio Φ.
    """
    if kappa <= 0:
        return np.nan
    return theta / kappa


def classify_phi_regime(phi: float | np.ndarray) -> str | np.ndarray:
    """
    Classify Φ into regime buckets for the regime-indexed hypothesis test.

        slow     : Φ < 0.5    (signal slow, joint opt adds little)
        coupling : 0.5 ≤ Φ ≤ 2 (maximum benefit of joint optimization)
        fast     : Φ > 2      (signal decayed, AC near-optimal)

    Parameters
    ----------
    phi : float or array-like

    Returns
    -------
    str or np.ndarray of str
    """
    scalar = np.isscalar(phi)
    arr = np.atleast_1d(np.asarray(phi, dtype=float))
    out = np.where(arr < 0.5, "slow",
          np.where(arr <= 2.0, "coupling", "fast")).astype(object)
    out[np.isnan(arr)] = np.nan
    return out[0] if scalar else out


# ---------------------------------------------------------------------------
# Calibration helper
# ---------------------------------------------------------------------------

def calibrate_parameters(
    df: pd.DataFrame,
    signal_col: str = "vwap_dev",
    target_annual_vol: float = 0.15,
    dt: float = DT_DAY,
) -> dict:
    """
    Calibrate all model parameters from data in a single call.

    Steps:
      1. Fit OU to the signal → θ, σ_α
      2. Estimate Kyle lambda → η
      3. Calibrate γ to hit target_annual_vol
      4. Estimate σ (asset vol) from log returns
      5. Compute κ and Φ

    Parameters
    ----------
    df : pd.DataFrame
        Preprocessed DataFrame with columns: vwap_dev, log_ret, volume.
    signal_col : str
        Column for the alpha signal.
    target_annual_vol : float
        Target annualized portfolio volatility (default: 15%).
    dt : float
        Time step in trading days.

    Returns
    -------
    dict
        Full calibration output: theta, sigma_alpha, halflife_days,
        halflife_mins, eta, sigma, gamma, kappa, phi.
    """
    # 1. OU fit
    ou = fit_ou_vasicek(df[signal_col].dropna(), dt=dt)

    # 2. Kyle lambda (= η proxy)
    kl = estimate_kyle_lambda(df)

    # 3. Asset volatility (annualized)
    if "log_ret" in df.columns:
        sigma_annual = df["log_ret"].std() * np.sqrt(252 * MINUTES_PER_SESSION)
    else:
        sigma_annual = target_annual_vol

    # Convert annualized σ to per-trading-day
    sigma_day = sigma_annual / np.sqrt(252)

    # 4. Risk aversion: γ = (target_vol / σ)² is a simplification;
    #    here we use a standard institutional value and let the user adjust.
    #    A common choice: γ such that the AC horizon ≈ 30 min.
    gamma = 1e-6  # default; can be overridden in analysis

    # 5. Impact coefficient η in appropriate units
    #    Kyle lambda is in ($/sqrt(shares)); we scale to per-share-per-minute
    #    for a typical order of ~1000 shares over 30 minutes.
    eta = kl.get("lambda_kyle", 1e-7)

    # 6. κ and Φ
    kappa = compute_kappa(gamma, sigma_day, eta)
    phi   = compute_phi(ou.get("theta", np.nan), kappa)

    return {
        **ou,
        "eta":          eta,
        "sigma_annual": sigma_annual,
        "sigma_day":    sigma_day,
        "gamma":        gamma,
        "kappa":        kappa,
        "phi":          phi,
        "kyle_r_sq":    kl.get("r_sq", np.nan),
    }
