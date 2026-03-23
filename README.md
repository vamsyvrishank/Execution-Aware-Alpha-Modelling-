# Execution-Aware Alpha Modeling
### Joint Optimization of Decaying Alpha Signals and Execution Schedules in Intraday Markets

**FE800 Financial Engineering Capstone — Spring 2026**

---

## Abstract

This project develops and empirically tests a joint optimization framework for intraday execution that simultaneously accounts for alpha signal decay and market impact. We model the intraday alpha signal as an Ornstein-Uhlenbeck (OU) process and augment the Almgren-Chriss (2001) execution cost minimization with an alpha capture term. The resulting optimal execution schedule has a closed-form solution and deviates from the standard AC schedule in a manner governed by the dimensionless coupling ratio $\Phi = \theta/\kappa$, where $\theta$ is the signal mean-reversion speed and $\kappa = \sqrt{\gamma\sigma^2/\eta}$ is the AC characteristic rate.

The central hypothesis — that joint optimization is most valuable when $\Phi \approx 1$ — is both analytically derived and empirically tested using 14 years of SPY 1-minute OHLCV data (2008–2021). We identify intraday signal events based on VWAP deviation and simulate three execution strategies (TWAP, standard AC, joint optimal) for each event, computing net alpha after realistic transaction costs. The hypothesis predicts — and we test — that the performance improvement is concentrated in the coupling regime ($0.5 \leq \Phi \leq 2$) and negligible in the slow ($\Phi < 0.5$) and fast ($\Phi > 2$) regimes.

The novel academic contribution is the specification of *when* joint optimization matters through a single, estimable, dimensionless parameter $\Phi$, rather than the generic claim that "adaptive execution is better."

---

## Theoretical Contribution

### 1. Signal Model: Ornstein-Uhlenbeck Alpha

The alpha signal $\alpha(t)$ follows an OU mean-reverting process:

$$d\alpha = -\theta \cdot \alpha \, dt + \sigma_\alpha \, dW$$

where $\theta$ is the mean-reversion speed (decay rate) and $\sigma_\alpha$ is the diffusion coefficient. The expected signal at time $s$ given current signal $\alpha_0$ is:

$$E[\alpha(s) \mid \alpha_0] = \alpha_0 \cdot e^{-\theta s}$$

The **half-life** of the signal is $\tau = \ln(2)/\theta$, which is directly estimable from intraday data via the Vasicek OLS regression.

### 2. Joint Execution Objective

We minimize the expected execution cost minus alpha capture:

$$\mathcal{J}[v] = \int_0^T \left[ \frac{\eta}{2} v(t)^2 + \frac{1}{2} \gamma \sigma^2 x(t)^2 - \alpha_0 e^{-\theta t} \cdot v(t) \right] dt$$

subject to $x(0) = X$, $x(T) = 0$, where $v(t) = -\dot{x}(t)$ is the trading rate and:
- $\eta$ = temporary market impact coefficient
- $\gamma$ = risk aversion parameter
- $\sigma$ = asset return volatility
- $\alpha_0 e^{-\theta t}$ = decaying alpha forecast

### 3. Closed-Form Solution

The Euler-Lagrange equation yields the ODE:

$$\ddot{x}(t) = \kappa^2 x(t) + \frac{\theta \alpha_0}{\eta} e^{-\theta t}, \quad \kappa = \sqrt{\frac{\gamma\sigma^2}{\eta}}$$

**General solution:**

$$x(t) = A\cosh(\kappa t) + B\sinh(\kappa t) + C e^{-\theta t}$$

where the particular solution coefficient is:

$$C = -\frac{\theta \alpha_0}{\eta(\theta^2 + \kappa^2)}$$

Applying boundary conditions $x(0) = X$, $x(T) = 0$:

$$A = X - C, \qquad B = -\frac{A\cosh(\kappa T) + C e^{-\theta T}}{\sinh(\kappa T)}$$

**Optimal trading rate** $v^*(t) = -\dot{x}(t)$:

$$v^*(t) = -A\kappa\sinh(\kappa t) - B\kappa\cosh(\kappa t) + C_v e^{-\theta t}$$

where $C_v = -C\theta = \dfrac{\theta^2 \alpha_0}{\eta(\theta^2 + \kappa^2)} > 0$ for $\alpha_0 > 0$.

### 4. The Coupling Ratio $\Phi$

Define the dimensionless coupling parameter:

$$\boxed{\Phi = \frac{\theta}{\kappa} = \frac{\ln(2)/\tau}{\sqrt{\gamma\sigma^2/\eta}}}$$

**Key analytical result:** The magnitude of the alpha-decay adjustment $|C|$ is maximized at $\Phi = 1$:

$$|C(\Phi)| = \frac{\alpha_0}{\eta \kappa} \cdot \frac{\Phi}{1 + \Phi^2}, \quad \text{maximized at } \Phi^* = 1$$

**Asymptotic behavior:**
- $\Phi \to 0$ (slow signal, $\tau \gg T$): $C \to 0$, optimal schedule → standard AC
- $\Phi = 1$ (coupling regime, $\tau \approx T$): maximum deviation from standard AC
- $\Phi \to \infty$ (fast signal, $\tau \ll T$): $C \to 0$, optimal schedule → standard AC

---

## Regime-Indexed Hypothesis

| Regime | $\Phi$ | Prediction |
|--------|--------|-----------|
| Slow | $< 0.5$ | Joint opt ≈ AC; no significant improvement |
| **Coupling** | **$0.5$–$2$** | **Joint opt > AC; statistically significant gain** |
| Fast | $> 2$ | Joint opt ≈ AC; alpha already decayed |

This is a **falsifiable, quantitative prediction**: not only that joint optimization helps, but precisely *when* it helps and *how much* it should help as a function of $\Phi$.

---

## Data Description

**Source:** SPY 1-minute OHLCV data, 2008–2021
**File:** `spy_1min_2008_2021_cleaned.csv` (~128 MB, ~2.07M rows)
**Session filter:** Regular NYSE session 09:30–16:00 ET (~1.37M bars)

**Columns:**
| Column | Description |
|--------|-------------|
| `date` | Timestamp (US/Eastern) |
| `open` | Bar open price |
| `high` | Bar high price |
| `low` | Bar low price |
| `close` | Bar close price |
| `volume` | Shares traded in bar |
| `barCount` | Number of trades in bar |
| `average` | Volume-weighted average price within bar (IB per-bar VWAP) |

**Derived signals:**
- **VWAP deviation**: `(close − VWAP) / VWAP` — the primary OU alpha signal
- **OFI proxy**: `(close − open) / (high − low)` — directional flow imbalance
- **Realized volatility**: 21-day rolling RV as VIX proxy

---

## Empirical Methodology

### Signal Parameter Estimation
- Fit OU model via Vasicek OLS: $\alpha_{t+1} = a + b\alpha_t + \varepsilon_t$, $\hat{\theta} = (1-\hat{b})/\Delta t$
- Rolling 30-day windows (1-day step) to capture non-stationarity
- Segment by volatility regime (low/medium/high) and time-of-day

### Market Impact Calibration
- Kyle lambda regression: $|r(t)| = \lambda\sqrt{V(t)} + \varepsilon$, giving $\hat{\eta} = \hat{\lambda}$
- Risk aversion $\gamma$ calibrated to institutional benchmark (sensitivity tested)
- Asset volatility $\sigma$ from 21-day rolling realized variance

### Backtest Design
- Signal events: |VWAP deviation| > 0.3% with 60-minute minimum gap
- Execution horizon: $T = 30$ minutes (sensitivity: 10–60 min)
- Position size: normalized to $X = 1$ share equivalent
- Transaction costs: quadratic impact + half-spread

### Statistical Testing
- Paired t-test within each $\Phi$ regime: $H_0: \mu_\text{joint} = \mu_\text{AC}$ vs. $H_1: \mu_\text{joint} > \mu_\text{AC}$
- One-sided at 5% significance level

---

## Notebook Guide

Run notebooks in order. Each notebook saves outputs to `data/` for the next.

| Notebook | Purpose | Inputs | Outputs |
|----------|---------|--------|---------|
| `01_data_loading_and_eda.ipynb` | Load data, compute VWAP/OFI/RV, EDA | Raw CSV | `spy_processed.parquet` |
| `02_signal_parameter_estimation.ipynb` | Fit OU, estimate η, compute κ and Φ | Processed data | `model_params.json`, `rolling_ou.parquet` |
| `03_joint_optimization_theory.ipynb` | Derive and visualize optimal schedule | Parameters | Theory plots |
| `04_backtest_and_validation.ipynb` | Run backtest, statistical tests | All above | `backtest_results.parquet` |
| `05_regime_analysis_and_robustness.ipynb` | Robustness, sensitivity, failure modes | All above | Summary figures |

---

## Key Results

*[This section to be filled in after running the full analysis pipeline.]*

**Preliminary structure:**
1. **OU half-life**: ~X minutes (full sample); varies from ~Y min (high vol) to ~Z min (low vol)
2. **Coupling ratio Φ**: Median ≈ X; all three regimes (slow/coupling/fast) represented
3. **Regime performance**:
   - Slow regime (Φ<0.5): [t-stat], [p-value] — [result]
   - Coupling regime (0.5≤Φ≤2): [t-stat], [p-value] — [result]
   - Fast regime (Φ>2): [t-stat], [p-value] — [result]
4. **ACE improvement**: Joint opt captures X% more alpha than AC in coupling regime

---

## Limitations and Future Work

### Current Limitations
1. **No L2 data**: OFI is proxied from OHLCV; impact model uses cross-sectional Kyle lambda
2. **Deterministic alpha decay**: Full OU control problem with stochastic alpha is intractable in closed form; we use the expected decay
3. **Discrete execution**: Model assumes continuous trading; real execution faces discrete lot sizes and queue position uncertainty
4. **Single asset**: Multi-asset joint optimization with correlated signals is left for future work
5. **Transaction cost underestimation**: Spread and impact estimates from quiet periods may underestimate costs during signal events

### Future Work
- Solve the stochastic control problem with OU noise in the alpha
- Extend to the Almgren-Chriss model with permanent impact
- Use TAQ data for precise millisecond-level impact estimation
- Multi-asset joint optimization with cross-sectional alpha decay
- Real-time adaptive $\Phi$ estimation and regime switching

---

## References

1. Almgren, R. and Chriss, N. (2001). "Optimal execution of portfolio transactions." *Journal of Risk*, 3(2), 5–39.
2. Almgren, R. (2003). "Optimal execution with nonlinear impact functions and trading-enhanced risk." *Applied Mathematical Finance*, 10(1), 1–18.
3. Vasicek, O. (1977). "An equilibrium characterization of the term structure." *Journal of Financial Economics*, 5(2), 177–188.
4. Kyle, A.S. (1985). "Continuous auctions and insider trading." *Econometrica*, 53(6), 1315–1335.
5. Gârleanu, N. and Pedersen, L.H. (2013). "Dynamic trading with predictable returns and transaction costs." *Journal of Finance*, 68(6), 2309–2340.
6. Cont, R. and Kukanov, A. (2017). "Optimal order placement in limit order markets." *Quantitative Finance*, 17(1), 21–39.
7. Cartea, Á., Jaimungal, S. and Penalva, J. (2015). *Algorithmic and High-Frequency Trading*. Cambridge University Press.
8. Lehalle, C.A. and Laruelle, S. (2018). *Market Microstructure in Practice*. World Scientific.
9. Kissell, R. (2013). *The Science of Algorithmic Trading and Portfolio Management*. Academic Press.

---

## Reproduction Instructions

### Environment Setup

```bash
# Python 3.10+
pip install numpy pandas scipy statsmodels matplotlib seaborn pyarrow
```

### Data Location

Place `spy_1min_2008_2021_cleaned.csv` at the project root level:
```
FE800/
├── Project/
│   ├── spy_1min_2008_2021_cleaned.csv   ← data file here
│   └── Execution-Aware-Alpha-Modeling/  ← this repo
│       ├── README.md
│       ├── src/
│       └── notebooks/
```

### Run Order

```bash
cd Execution-Aware-Alpha-Modeling/notebooks

# Run notebooks in order:
jupyter nbconvert --to notebook --execute 01_data_loading_and_eda.ipynb
jupyter nbconvert --to notebook --execute 02_signal_parameter_estimation.ipynb
jupyter nbconvert --to notebook --execute 03_joint_optimization_theory.ipynb
jupyter nbconvert --to notebook --execute 04_backtest_and_validation.ipynb
jupyter nbconvert --to notebook --execute 05_regime_analysis_and_robustness.ipynb
```

Or interactively:
```bash
jupyter lab  # then open notebooks in order
```

### Expected Runtime

| Notebook | Approximate Time |
|----------|-----------------|
| 01 EDA | 5–10 min |
| 02 Parameters | 10–20 min (rolling OU is slow) |
| 03 Theory | 2–5 min |
| 04 Backtest | 20–40 min (depends on event count) |
| 05 Robustness | 15–30 min |

### Reproducibility

All notebooks set `np.random.seed(42)`. Results are fully deterministic given the input data file.

---

## Project Structure

```
Execution-Aware-Alpha-Modeling/
├── README.md
├── src/
│   ├── __init__.py
│   ├── data_utils.py         # Data loading, VWAP, OFI, realized vol
│   ├── ou_estimation.py      # OU fitting, Kyle lambda, κ and Φ computation
│   ├── optimization.py       # TWAP, AC, joint optimal schedules; ACE
│   ├── backtest.py           # Signal events, simulation, statistical tests
│   └── plotting.py           # Publication-quality plotting utilities
├── notebooks/
│   ├── 01_data_loading_and_eda.ipynb
│   ├── 02_signal_parameter_estimation.ipynb
│   ├── 03_joint_optimization_theory.ipynb
│   ├── 04_backtest_and_validation.ipynb
│   └── 05_regime_analysis_and_robustness.ipynb
└── data/                     # Generated by running notebooks (not committed)
    ├── spy_processed.parquet
    ├── model_params.json
    ├── rolling_ou.parquet
    ├── backtest_results.parquet
    └── summary_figure.png
```
