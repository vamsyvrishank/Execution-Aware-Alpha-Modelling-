"""
plotting.py
===========
Publication-quality plotting utilities for the Execution-Aware Alpha project.

All plots use a consistent academic style with proper axis labels, titles,
and legends. Functions return (fig, ax) tuples for further customization.

Requires: matplotlib, seaborn, numpy, pandas.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from typing import Optional

# ---------------------------------------------------------------------------
# Global style configuration
# ---------------------------------------------------------------------------

def set_style() -> None:
    """
    Apply a consistent, publication-ready matplotlib style.
    Call once at the top of each notebook.
    """
    plt.rcParams.update({
        "figure.dpi":          150,
        "figure.facecolor":    "white",
        "axes.facecolor":      "white",
        "axes.grid":           True,
        "grid.alpha":          0.4,
        "axes.spines.top":     False,
        "axes.spines.right":   False,
        "axes.labelsize":      12,
        "axes.titlesize":      13,
        "axes.titleweight":    "bold",
        "xtick.labelsize":     10,
        "ytick.labelsize":     10,
        "legend.fontsize":     10,
        "legend.framealpha":   0.9,
        "lines.linewidth":     1.8,
        "font.family":         "sans-serif",
    })
    sns.set_palette("colorblind")


# Consistent color scheme
COLORS = {
    "twap":    "#2166ac",   # blue
    "ac":      "#d6604d",   # red-orange
    "joint":   "#1a9641",   # green
    "signal":  "#762a83",   # purple
    "vol":     "#f4a582",   # light orange
    "regime":  {"low": "#4dac26", "medium": "#f1b6da", "high": "#d01c8b"},
}


# ---------------------------------------------------------------------------
# EDA plots
# ---------------------------------------------------------------------------

def plot_vwap_deviation(
    df: pd.DataFrame,
    date_sample: Optional[str] = None,
    ax: Optional[plt.Axes] = None,
) -> tuple:
    """
    Plot VWAP deviation time series for a sample date or full dataset.

    Parameters
    ----------
    df : pd.DataFrame
        Must contain 'vwap_dev' column.
    date_sample : str or None
        If provided (e.g., '2015-01-05'), plot only that session.
    ax : plt.Axes or None

    Returns
    -------
    (fig, ax)
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(12, 3.5))
    else:
        fig = ax.figure

    plot_data = df["vwap_dev"].copy()
    if date_sample:
        plot_data = plot_data[plot_data.index.date == pd.Timestamp(date_sample).date()]

    ax.plot(plot_data.index, plot_data.values * 100, color=COLORS["signal"],
            alpha=0.8, linewidth=0.9)
    ax.axhline(0, color="black", linewidth=0.7, linestyle="--")
    ax.axhline(0.3,  color="gray", linewidth=0.7, linestyle=":", label="±0.3% threshold")
    ax.axhline(-0.3, color="gray", linewidth=0.7, linestyle=":")

    ax.set_ylabel("VWAP Deviation (%)")
    ax.set_xlabel("Time")
    title = f"Intraday VWAP Deviation — {date_sample}" if date_sample else "VWAP Deviation (Full Sample)"
    ax.set_title(title)
    ax.legend()

    return fig, ax


def plot_return_distribution(
    df: pd.DataFrame,
    return_col: str = "log_ret",
    ax: Optional[plt.Axes] = None,
) -> tuple:
    """
    Plot histogram of 1-minute log returns with normal overlay.
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(7, 4))
    else:
        fig = ax.figure

    ret = df[return_col].dropna()
    mu, std = ret.mean(), ret.std()

    ax.hist(ret * 100, bins=200, density=True, alpha=0.6,
            color=COLORS["signal"], label="Empirical")

    x = np.linspace(ret.quantile(0.001), ret.quantile(0.999), 300) * 100
    from scipy import stats
    normal_pdf = stats.norm.pdf(x, mu * 100, std * 100)
    ax.plot(x, normal_pdf, color="black", linewidth=2, label="Normal fit")

    ax.set_xlabel("1-Minute Log Return (%)")
    ax.set_ylabel("Density")
    ax.set_title("Distribution of SPY 1-Minute Returns (2008–2021)")
    ax.legend()

    # Add summary stats
    kurt = float(ret.kurtosis())
    ax.text(0.97, 0.95, f"Kurt={kurt:.1f}\nSkew={float(ret.skew()):.2f}",
            transform=ax.transAxes, ha="right", va="top",
            fontsize=9, bbox=dict(boxstyle="round", fc="white", alpha=0.8))

    return fig, ax


def plot_realized_vol(
    rv: pd.Series,
    ax: Optional[plt.Axes] = None,
    label_events: bool = True,
) -> tuple:
    """
    Plot rolling realized volatility with key market event annotations.
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(12, 3.5))
    else:
        fig = ax.figure

    ax.fill_between(rv.index, rv.values * 100, alpha=0.4, color=COLORS["vol"])
    ax.plot(rv.index, rv.values * 100, color=COLORS["vol"], linewidth=0.8)

    if label_events:
        events = {
            "2008-09-15": "GFC\n(Lehman)",
            "2010-05-06": "Flash\nCrash",
            "2020-03-16": "COVID-19",
        }
        for date_str, label in events.items():
            try:
                ts = pd.Timestamp(date_str)
                if ts in rv.index or (rv.index.min() <= ts <= rv.index.max()):
                    ax.axvline(ts, color="red", linewidth=1.2, linestyle="--", alpha=0.7)
                    ax.text(ts, rv.max() * 100 * 0.9, label,
                            fontsize=8, ha="center", va="top", color="red")
            except Exception:
                pass

    ax.set_ylabel("Annualized Realized Vol (%)")
    ax.set_xlabel("Date")
    ax.set_title("Rolling 21-Day Realized Volatility — SPY")

    return fig, ax


def plot_autocorrelation(
    series: pd.Series,
    max_lag: int = 30,
    ax: Optional[plt.Axes] = None,
) -> tuple:
    """
    Plot autocorrelation function of the signal series.
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 3.5))
    else:
        fig = ax.figure

    lags = np.arange(1, max_lag + 1)
    acf_vals = [series.dropna().autocorr(lag=l) for l in lags]

    # Confidence bounds (Bartlett's formula)
    n = len(series.dropna())
    ci = 1.96 / np.sqrt(n)

    ax.bar(lags, acf_vals, color=COLORS["signal"], alpha=0.7)
    ax.axhline(ci,  color="red", linestyle="--", linewidth=1.2, label="95% CI")
    ax.axhline(-ci, color="red", linestyle="--", linewidth=1.2)
    ax.axhline(0, color="black", linewidth=0.7)

    ax.set_xlabel("Lag (bars)")
    ax.set_ylabel("Autocorrelation")
    ax.set_title(f"Autocorrelation Function — {series.name or 'Signal'}")
    ax.legend()

    return fig, ax


# ---------------------------------------------------------------------------
# OU estimation plots
# ---------------------------------------------------------------------------

def plot_ou_fit(
    series: pd.Series,
    theta: float,
    sigma: float,
    dt: float,
    n_paths: int = 30,
    horizon_bars: int = 60,
    ax: Optional[plt.Axes] = None,
) -> tuple:
    """
    Plot the empirical series alongside simulated OU paths to validate the fit.
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 4))
    else:
        fig = ax.figure

    # Empirical (last horizon_bars bars)
    emp = series.dropna().iloc[-horizon_bars:]
    ax.plot(np.arange(len(emp)), emp.values * 100,
            color="black", linewidth=2, label="Empirical", zorder=5)

    # Simulated OU paths
    rng = np.random.default_rng(42)
    alpha0 = float(emp.iloc[0])
    for _ in range(n_paths):
        path = [alpha0]
        for __ in range(horizon_bars - 1):
            noise = rng.normal(0, sigma * np.sqrt(dt))
            path.append(path[-1] * (1 - theta * dt) + noise)
        ax.plot(np.arange(horizon_bars), np.array(path) * 100,
                alpha=0.15, linewidth=0.7, color=COLORS["signal"])

    ax.set_xlabel("Bars")
    ax.set_ylabel("Signal (%)")
    ax.set_title(f"OU Fit: θ={theta:.2f}/day, τ={np.log(2)/theta*390:.1f} min")
    ax.legend()

    return fig, ax


def plot_halflife_distribution(
    rolling_ou: pd.DataFrame,
    col: str = "halflife_mins",
    ax: Optional[plt.Axes] = None,
) -> tuple:
    """
    Plot the distribution of rolling half-life estimates across the sample.
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(7, 4))
    else:
        fig = ax.figure

    vals = rolling_ou[col].dropna()
    # Clip extreme outliers for display
    vals = vals.clip(0, vals.quantile(0.99))

    ax.hist(vals, bins=60, color=COLORS["signal"], alpha=0.7, edgecolor="white")
    ax.axvline(vals.median(), color="red", linewidth=2,
               label=f"Median: {vals.median():.1f} min")
    ax.axvline(vals.mean(), color="orange", linewidth=2, linestyle="--",
               label=f"Mean: {vals.mean():.1f} min")

    ax.set_xlabel("Half-Life (minutes)")
    ax.set_ylabel("Count")
    ax.set_title("Distribution of Rolling OU Half-Life Estimates")
    ax.legend()

    return fig, ax


# ---------------------------------------------------------------------------
# Optimization / theory plots
# ---------------------------------------------------------------------------

def plot_trading_schedules(
    schedules: dict,
    T_day: float,
    X: float = 1.0,
    phi: Optional[float] = None,
    ax: Optional[plt.Axes] = None,
) -> tuple:
    """
    Plot v*(t) for TWAP, AC, and Joint Optimal side by side.

    Parameters
    ----------
    schedules : dict
        Keys: 'twap', 'ac', 'joint'. Values: ExecutionSchedule objects.
    T_day : float
        Execution horizon in trading day units.
    X : float
        Total shares (for normalization).
    phi : float or None
        Coupling ratio (for title annotation).
    ax : plt.Axes or None

    Returns
    -------
    (fig, ax)
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 4))
    else:
        fig = ax.figure

    T_mins = T_day * 390

    for name, sched in schedules.items():
        t_mins = sched.t * 390  # convert to minutes
        v_norm = sched.v / X    # normalize by position size
        color  = COLORS.get(name, "gray")
        label  = {"twap": "TWAP", "ac": "Almgren-Chriss", "joint": "Joint Optimal"}[name]
        ax.plot(t_mins, v_norm, color=color, linewidth=2, label=label)

    ax.set_xlabel("Time (minutes)")
    ax.set_ylabel("Normalized Trading Rate v*(t)/X")
    phi_str = f"  [Φ = {phi:.2f}]" if phi is not None else ""
    ax.set_title(f"Optimal Execution Schedules{phi_str}")
    ax.legend()
    ax.set_xlim(0, T_mins)

    return fig, ax


def plot_inventory_trajectories(
    schedules: dict,
    T_day: float,
    X: float = 1.0,
    ax: Optional[plt.Axes] = None,
) -> tuple:
    """
    Plot remaining inventory x(t)/X for each strategy.
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 4))
    else:
        fig = ax.figure

    for name, sched in schedules.items():
        t_mins = sched.t * 390
        x_norm = sched.x / X
        color  = COLORS.get(name, "gray")
        label  = {"twap": "TWAP", "ac": "Almgren-Chriss", "joint": "Joint Optimal"}[name]
        ax.plot(t_mins, x_norm, color=color, linewidth=2, label=label)

    ax.set_xlabel("Time (minutes)")
    ax.set_ylabel("Remaining Inventory x(t)/X")
    ax.set_title("Inventory Liquidation Trajectories")
    ax.legend()
    ax.set_xlim(0, T_day * 390)
    ax.set_ylim(-0.05, 1.05)

    return fig, ax


def plot_phi_schedule_grid(
    phi_values: list[float],
    schedule_fn,
    X: float = 1.0,
    T_day: float = 30.0 / 390,
) -> tuple:
    """
    Grid plot of trading schedules for different Φ values.

    Parameters
    ----------
    phi_values : list of float
        Coupling ratios to plot.
    schedule_fn : callable
        Function(phi) → dict of ExecutionSchedule objects.
    X : float
        Position size for normalization.
    T_day : float
        Execution horizon.

    Returns
    -------
    (fig, axes)
    """
    n = len(phi_values)
    ncols = min(n, 3)
    nrows = (n + ncols - 1) // ncols

    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 3.5 * nrows),
                             sharey=True, sharex=True)
    axes = np.array(axes).flatten()

    for i, phi in enumerate(phi_values):
        schedules = schedule_fn(phi)
        plot_trading_schedules(schedules, T_day, X, phi=phi, ax=axes[i])
        if i > 0:
            axes[i].legend().remove()

    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)

    fig.suptitle("Trading Rate v*(t) for Different Coupling Ratios Φ = θ/κ",
                 fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    return fig, axes


def plot_ace_curve(
    ace_data: dict,
    ax: Optional[plt.Axes] = None,
) -> tuple:
    """
    Plot Alpha Capture Efficiency (ACE) as a function of Φ.

    Parameters
    ----------
    ace_data : dict
        Output of compute_ace_curve(), with keys: phi, ace_twap, ace_ac, ace_joint.

    Returns
    -------
    (fig, ax)
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 4))
    else:
        fig = ax.figure

    phi = ace_data["phi"]
    ax.plot(phi, ace_data["ace_joint"] * 100, color=COLORS["joint"],
            linewidth=2.5, label="Joint Optimal")
    ax.plot(phi, ace_data["ace_ac"] * 100, color=COLORS["ac"],
            linewidth=2, linestyle="--", label="Almgren-Chriss")
    ax.plot(phi, ace_data["ace_twap"] * 100, color=COLORS["twap"],
            linewidth=2, linestyle=":", label="TWAP")

    # Shade coupling regime
    ax.axvspan(0.5, 2.0, alpha=0.07, color="green", label="Coupling regime (0.5≤Φ≤2)")
    ax.axvline(1.0, color="green", linewidth=1, linestyle="--", alpha=0.5)

    ax.set_xlabel("Coupling Ratio Φ = θ/κ")
    ax.set_ylabel("Alpha Capture Efficiency (%)")
    ax.set_title("ACE vs. Coupling Ratio: When Does Joint Optimization Matter?")
    ax.legend()
    ax.set_xlim(phi.min(), phi.max())

    return fig, ax


# ---------------------------------------------------------------------------
# Backtest result plots
# ---------------------------------------------------------------------------

def plot_regime_performance(
    perf_table: pd.DataFrame,
    metric: str = "joint_mean",
    ax: Optional[plt.Axes] = None,
) -> tuple:
    """
    Bar chart of net alpha by Φ regime for each strategy.

    Parameters
    ----------
    perf_table : pd.DataFrame
        Output of regime_performance_table().
    metric : str
        Which metric to plot (e.g., 'joint_mean', 'ac_mean', 'twap_mean').
    ax : plt.Axes or None
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 4))
    else:
        fig = ax.figure

    regimes  = perf_table.index.tolist()
    x_pos    = np.arange(len(regimes))
    width    = 0.25
    strategies = ["twap", "ac", "joint"]
    labels     = ["TWAP", "Almgren-Chriss", "Joint Optimal"]

    for i, (strat, lab) in enumerate(zip(strategies, labels)):
        col = f"{strat}_mean"
        if col in perf_table.columns:
            vals = perf_table[col].values * 1e4  # convert to bps
            ax.bar(x_pos + i * width, vals, width, label=lab,
                   color=list(COLORS[s] for s in strategies)[i], alpha=0.85)

    ax.set_xticks(x_pos + width)
    ax.set_xticklabels([f"Φ {r}" for r in regimes])
    ax.set_xlabel("Coupling Regime")
    ax.set_ylabel("Mean Net Alpha (bps)")
    ax.set_title("Regime-Indexed Net Alpha by Strategy")
    ax.legend()
    ax.axhline(0, color="black", linewidth=0.8)

    return fig, ax


def plot_net_alpha_scatter(
    results: pd.DataFrame,
    strategy_a: str = "joint",
    strategy_b: str = "ac",
    ax: Optional[plt.Axes] = None,
) -> tuple:
    """
    Scatter plot of joint vs AC net alpha, colored by Φ regime.
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(6, 6))
    else:
        fig = ax.figure

    col_a = f"{strategy_a}_net_alpha"
    col_b = f"{strategy_b}_net_alpha"
    valid = results[[col_a, col_b, "phi_regime"]].dropna()

    regime_colors = {"slow": "#2166ac", "coupling": "#1a9641", "fast": "#d6604d"}

    for regime, grp in valid.groupby("phi_regime"):
        ax.scatter(
            grp[col_b] * 1e4, grp[col_a] * 1e4,
            alpha=0.5, s=15,
            color=regime_colors.get(str(regime), "gray"),
            label=f"Φ {regime}"
        )

    # 45-degree line (equal performance)
    lims = [
        min(valid[col_b].min(), valid[col_a].min()) * 1e4,
        max(valid[col_b].max(), valid[col_a].max()) * 1e4,
    ]
    ax.plot(lims, lims, "k--", linewidth=1, alpha=0.5, label="Equal performance")

    ax.set_xlabel(f"{strategy_b.upper()} Net Alpha (bps)")
    ax.set_ylabel(f"{strategy_a.upper()} Net Alpha (bps)")
    ax.set_title(f"{strategy_a.upper()} vs {strategy_b.upper()} Net Alpha by Φ Regime")
    ax.legend(markerscale=2)

    return fig, ax


def plot_annual_performance(
    results: pd.DataFrame,
    strategy: str = "joint",
    ax: Optional[plt.Axes] = None,
) -> tuple:
    """
    Bar chart of annual mean net alpha for a given strategy.
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 4))
    else:
        fig = ax.figure

    col = f"{strategy}_net_alpha"
    if col not in results.columns:
        ax.set_title(f"Column {col} not found")
        return fig, ax

    results = results.copy()
    results["year"] = pd.to_datetime(results["event_time"]).dt.year
    annual = results.groupby("year")[col].agg(["mean", "std", "count"])
    annual["se"] = annual["std"] / np.sqrt(annual["count"])

    years = annual.index.astype(int)
    vals  = annual["mean"].values * 1e4
    errs  = annual["se"].values * 1e4

    colors_bar = [COLORS["joint"] if v >= 0 else COLORS["ac"] for v in vals]
    ax.bar(years, vals, yerr=errs, color=colors_bar, alpha=0.8,
           capsize=3, error_kw={"linewidth": 1})

    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Year")
    ax.set_ylabel("Mean Net Alpha (bps)")
    ax.set_title(f"Annual Mean Net Alpha — {strategy.upper()} Strategy")
    ax.set_xticks(years)

    # Mark key events
    for yr, label in [(2008, "GFC"), (2010, "Flash"), (2020, "COVID")]:
        if yr in years:
            ax.text(yr, ax.get_ylim()[1] * 0.9, label, ha="center",
                    fontsize=8, color="red")

    return fig, ax
