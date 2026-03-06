"""
Synthetic data generator for SANOS simulation study.

Generates European and American option prices from a known Heston
stochastic volatility model, per Hans Buehler's recommendation:
simulate a known process, price Europeans + Americans, see what SANOS learns.

European prices: Monte Carlo discounted payoff
American prices: CRR binomial tree (more accurate than LSMC for single options)
"""

import numpy as np
import pandas as pd
from american_adjustments import bs_call, bs_put, bs_iv, crr_tree_price


def simulate_heston_paths(S0, r, q, v0, kappa, theta, xi, rho,
                          T_max, n_paths=100_000, dt_days=1):
    """
    Simulate Heston model paths via Euler-Maruyama.

    dS = (r - q) S dt + sqrt(v) S dW1
    dv = kappa (theta - v) dt + xi sqrt(v) dW2
    corr(dW1, dW2) = rho

    Returns
    -------
    S : array (n_steps+1, n_paths), spot paths
    t_grid : array (n_steps+1,), time grid
    """
    dt = dt_days / 365.25
    n_steps = int(T_max / dt) + 1
    t_grid = np.linspace(0, T_max, n_steps + 1)
    dt = t_grid[1] - t_grid[0]

    S = np.zeros((n_steps + 1, n_paths))
    v = np.zeros((n_steps + 1, n_paths))
    S[0] = S0
    v[0] = v0

    rng = np.random.default_rng(42)

    for i in range(n_steps):
        z1 = rng.standard_normal(n_paths)
        z2 = rho * z1 + np.sqrt(1 - rho**2) * rng.standard_normal(n_paths)

        v_pos = np.maximum(v[i], 0.0)
        sqrt_v = np.sqrt(v_pos)

        S[i+1] = S[i] * np.exp(
            (r - q - 0.5 * v_pos) * dt + sqrt_v * np.sqrt(dt) * z1
        )
        v[i+1] = v[i] + kappa * (theta - v_pos) * dt + xi * sqrt_v * np.sqrt(dt) * z2
        v[i+1] = np.maximum(v[i+1], 0.0)

    return S, t_grid


def price_europeans_mc(S_paths, t_grid, strikes, expiries, r, q):
    """
    Price European calls and puts via Monte Carlo.

    Parameters
    ----------
    S_paths : (n_steps+1, n_paths) array
    t_grid : (n_steps+1,) array
    strikes : array of strikes
    expiries : array of expiry times
    r, q : risk-free rate, dividend yield

    Returns
    -------
    DataFrame with columns: strike, T, eu_call, eu_put, mc_std_call, mc_std_put
    """
    rows = []
    for T in expiries:
        idx = np.argmin(np.abs(t_grid - T))
        S_T = S_paths[idx]
        df = np.exp(-r * T)

        for K in strikes:
            call_payoffs = np.maximum(S_T - K, 0.0) * df
            put_payoffs = np.maximum(K - S_T, 0.0) * df

            eu_call = np.mean(call_payoffs)
            eu_put = np.mean(put_payoffs)
            mc_std_call = np.std(call_payoffs) / np.sqrt(len(call_payoffs))
            mc_std_put = np.std(put_payoffs) / np.sqrt(len(put_payoffs))

            rows.append({
                "strike": K,
                "T": T,
                "eu_call": eu_call,
                "eu_put": eu_put,
                "mc_std_call": mc_std_call,
                "mc_std_put": mc_std_put,
            })

    return pd.DataFrame(rows)


def price_americans_tree(S0, strikes, expiries, r, q, sigma_surface,
                         n_steps=2000):
    """
    Price American calls and puts via CRR binomial tree.

    Parameters
    ----------
    S0 : float, spot price
    strikes : array of strikes
    expiries : array of expiry times
    r, q : risk-free rate, dividend yield
    sigma_surface : callable(K, T) -> sigma, or float for flat vol
    n_steps : int, number of tree steps

    Returns
    -------
    DataFrame with columns: strike, T, am_call, am_put
    """
    rows = []
    for T in expiries:
        for K in strikes:
            if callable(sigma_surface):
                sigma = sigma_surface(K, T)
            else:
                sigma = float(sigma_surface)

            am_call = crr_tree_price(S0, K, T, r, q, sigma, n_steps, is_call=True)
            am_put = crr_tree_price(S0, K, T, r, q, sigma, n_steps, is_call=False)

            rows.append({
                "strike": K,
                "T": T,
                "am_call": am_call,
                "am_put": am_put,
            })

    return pd.DataFrame(rows)


def generate_simulation_data(heston_params=None, n_paths=100_000):
    """
    Generate a complete simulation dataset.

    Parameters
    ----------
    heston_params : dict with keys S0, r, q, v0, kappa, theta, xi, rho
    n_paths : int, number of MC paths

    Returns
    -------
    DataFrame with columns: strike, T, spot, eu_call, eu_put, am_call, am_put, true_iv
    """
    if heston_params is None:
        heston_params = {
            "S0": 100.0,
            "r": 0.02,
            "q": 0.01,
            "v0": 0.04,        # initial variance (vol ~ 20%)
            "kappa": 2.0,      # mean reversion speed
            "theta": 0.04,     # long-run variance
            "xi": 0.3,         # vol of vol
            "rho": -0.7,       # correlation
        }

    S0 = heston_params["S0"]
    r = heston_params["r"]
    q = heston_params["q"]

    # Strike grid: 80% to 120% of spot
    strikes = np.linspace(0.80 * S0, 1.20 * S0, 21)

    # Expiry grid: 1 week to 6 months
    expiries = np.array([7, 14, 30, 60, 90, 180]) / 365.25

    T_max = max(expiries) + 0.01

    print("Simulating Heston paths...")
    S_paths, t_grid = simulate_heston_paths(
        S0=S0, r=r, q=q,
        v0=heston_params["v0"],
        kappa=heston_params["kappa"],
        theta=heston_params["theta"],
        xi=heston_params["xi"],
        rho=heston_params["rho"],
        T_max=T_max, n_paths=n_paths,
    )
    print(f"  {n_paths} paths, {len(t_grid)} time steps")

    print("Pricing Europeans (Monte Carlo)...")
    eu_df = price_europeans_mc(S_paths, t_grid, strikes, expiries, r, q)

    # Use flat vol approximation for tree (average implied vol from MC prices)
    avg_vol = np.sqrt(heston_params["v0"])

    # Compute implied vol from European MC prices for each option
    true_ivs = []
    for _, row in eu_df.iterrows():
        iv = bs_iv(row["eu_call"], S0, row["strike"], row["T"], r, q, is_call=True)
        true_ivs.append(iv)
    eu_df["true_iv"] = true_ivs

    # Use option-specific IV for tree pricing (more accurate)
    def sigma_from_iv(K, T):
        mask = (eu_df["strike"] == K) & (np.abs(eu_df["T"] - T) < 1e-6)
        if mask.any():
            iv = eu_df.loc[mask, "true_iv"].iloc[0]
            return iv if not np.isnan(iv) else avg_vol
        return avg_vol

    print("Pricing Americans (CRR tree)...")
    am_df = price_americans_tree(S0, strikes, expiries, r, q, sigma_from_iv, n_steps=2000)

    # Merge
    result = eu_df.merge(am_df, on=["strike", "T"])
    result["spot"] = S0

    # Add bid/ask spreads (synthetic: 1% of mid price, min $0.05)
    for col in ["eu_call", "eu_put", "am_call", "am_put"]:
        mid = result[col]
        spread = np.maximum(0.01 * mid, 0.05)
        result[f"{col}_bid"] = np.maximum(mid - 0.5 * spread, 0.01)
        result[f"{col}_ask"] = mid + 0.5 * spread

    # Compute early exercise premium
    result["eep_call"] = result["am_call"] - result["eu_call"]
    result["eep_put"] = result["am_put"] - result["eu_put"]

    print(f"Generated {len(result)} option prices across "
          f"{len(strikes)} strikes x {len(expiries)} expiries")
    print(f"  Mean EEP call: {result['eep_call'].mean():.4f}")
    print(f"  Mean EEP put:  {result['eep_put'].mean():.4f}")
    print(f"  Max  EEP call: {result['eep_call'].max():.4f}")
    print(f"  Max  EEP put:  {result['eep_put'].max():.4f}")

    return result
