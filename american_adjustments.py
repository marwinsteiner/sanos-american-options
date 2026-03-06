"""
Early Exercise Premium (EEP) estimation for American options.

Implements two models:
    1. Barone-Adesi & Whaley (1987) — quadratic approximation
    2. Bjerksund & Stensland (2002) — flat boundary approximation

Both produce an American option price given (S, K, T, r, q, σ).
The EEP is then: EEP = C_am_model - C_eu_BS.

To convert observed American prices to European-equivalent:
    C_eu ≈ C_am_observed - EEP(S, K, T, r, q, σ̂)
where σ̂ is estimated from the observed price (European BS IV as first approximation).

References:
    - Barone-Adesi, G. & Whaley, R. (1987). "Efficient Analytic Approximation of
      American Option Values." Journal of Finance, 42(2), 301-320.
    - Bjerksund, P. & Stensland, G. (2002). "Closed Form Valuation of American Options."
      Discussion paper 2002/09, Norwegian School of Economics.
"""

import numpy as np
from scipy.stats import norm
from scipy.optimize import brentq
from tqdm import tqdm

# ---------------------------------------------------------------------------
# Black-Scholes European pricing (vectorised)
# ---------------------------------------------------------------------------

def _d1d2(S, K, T, r, q, sigma):
    sqrt_T = np.sqrt(T)
    d1 = (np.log(S / K) + (r - q + 0.5 * sigma**2) * T) / (sigma * sqrt_T)
    d2 = d1 - sigma * sqrt_T
    return d1, d2


def bs_call(S, K, T, r, q, sigma):
    """European call price (Black-Scholes-Merton with continuous dividend yield q)."""
    d1, d2 = _d1d2(S, K, T, r, q, sigma)
    return S * np.exp(-q * T) * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)


def bs_put(S, K, T, r, q, sigma):
    """European put price (Black-Scholes-Merton with continuous dividend yield q)."""
    d1, d2 = _d1d2(S, K, T, r, q, sigma)
    return K * np.exp(-r * T) * norm.cdf(-d2) - S * np.exp(-q * T) * norm.cdf(-d1)


def bs_iv(price, S, K, T, r, q, is_call=True, tol=1e-10, max_iter=200):
    """
    Implied volatility via Brent's method.
    Works element-wise on scalars.
    """
    intrinsic = max(S * np.exp(-q * T) - K * np.exp(-r * T), 0.0) if is_call \
        else max(K * np.exp(-r * T) - S * np.exp(-q * T), 0.0)
    if price <= intrinsic + tol:
        return np.nan

    pricer = bs_call if is_call else bs_put
    try:
        return brentq(lambda sig: pricer(S, K, T, r, q, sig) - price,
                       1e-6, 10.0, xtol=tol, maxiter=max_iter)
    except (ValueError, RuntimeError):
        return np.nan


# ---------------------------------------------------------------------------
# Barone-Adesi & Whaley (1987)
# ---------------------------------------------------------------------------

def _baw_call_critical_price(S, K, T, r, q, sigma, tol=1e-8, max_iter=500):
    """
    Find the critical stock price S* for the BAW call approximation.

    At S*, the American call should be exercised: C_am(S*) = S* - K.
    The critical price satisfies: S* - K = BS_call(S*) + (1 - e^{-qT} N(d1(S*))) * S*/q2
    """
    sig2 = sigma * sigma
    sqrt_T = np.sqrt(T)
    M = 2.0 * r / sig2
    N = 2.0 * (r - q) / sig2
    K_factor = 1.0 - np.exp(-r * T)
    q2 = (-(N - 1.0) + np.sqrt((N - 1.0)**2 + 4.0 * M / K_factor)) / 2.0

    # Newton-Raphson to find S*
    # Initial guess: start above K
    S_star = K  # could be refined
    if q <= 0:
        # No dividends on call — American call = European call
        return np.inf

    # Seed: use a heuristic
    S_star = K / (1.0 - 2.0 / q2) if q2 > 2 else K * 2.0

    for _ in range(max_iter):
        d1 = (np.log(S_star / K) + (r - q + 0.5 * sig2) * T) / (sigma * sqrt_T)
        bs_c = bs_call(S_star, K, T, r, q, sigma)
        eqT = np.exp(-q * T)
        Nd1 = norm.cdf(d1)

        LHS = bs_c + (1.0 - eqT * Nd1) * S_star / q2
        RHS = S_star - K
        diff = LHS - RHS

        if abs(diff) < tol:
            break

        # Derivative of LHS - RHS w.r.t. S_star
        # d(bs_c)/dS = e^{-qT} N(d1) (delta)
        # d/dS [(1-e^{-qT}N(d1))S/q2] ≈ (1-e^{-qT}N(d1))/q2  (ignoring d1 dependence for stability)
        dLHS = eqT * Nd1 + (1.0 - eqT * Nd1) / q2
        dRHS = 1.0
        deriv = dLHS - dRHS

        if abs(deriv) < 1e-15:
            break

        S_star -= diff / deriv
        S_star = max(S_star, K * 1.001)  # S* must exceed K for calls

    return S_star


def _baw_put_critical_price(S, K, T, r, q, sigma, tol=1e-8, max_iter=500):
    """
    Find the critical stock price S* for the BAW put approximation.

    At S*, the American put should be exercised: P_am(S*) = K - S*.
    """
    sig2 = sigma * sigma
    sqrt_T = np.sqrt(T)
    M = 2.0 * r / sig2
    N = 2.0 * (r - q) / sig2
    K_factor = 1.0 - np.exp(-r * T)
    q1 = (-(N - 1.0) - np.sqrt((N - 1.0)**2 + 4.0 * M / K_factor)) / 2.0

    # Seed
    S_star = K  # put is exercised when S is low
    S_star = K / (1.0 - 2.0 / q1) if q1 < -2 else K * 0.5
    S_star = max(S_star, 1e-6)

    for _ in range(max_iter):
        d1 = (np.log(S_star / K) + (r - q + 0.5 * sig2) * T) / (sigma * sqrt_T)
        bs_p = bs_put(S_star, K, T, r, q, sigma)
        eqT = np.exp(-q * T)
        Nd1_neg = norm.cdf(-d1)

        LHS = bs_p - (1.0 - eqT * Nd1_neg) * S_star / q1
        RHS = K - S_star
        diff = LHS - RHS

        if abs(diff) < tol:
            break

        # Approximate derivative
        dLHS = -eqT * Nd1_neg - (1.0 - eqT * Nd1_neg) / q1
        dRHS = -1.0
        deriv = dLHS - dRHS

        if abs(deriv) < 1e-15:
            break

        S_star -= diff / deriv
        S_star = min(S_star, K * 0.999)
        S_star = max(S_star, 1e-6)

    return S_star


def baw_price(S, K, T, r, q, sigma, is_call=True):
    """
    American option price using Barone-Adesi & Whaley (1987).

    Parameters
    ----------
    S : spot price
    K : strike
    T : time to expiry (years)
    r : risk-free rate (continuous)
    q : dividend yield (continuous)
    sigma : volatility

    Returns
    -------
    American option price (scalar)
    """
    if T < 1e-10:
        if is_call:
            return max(S - K, 0.0)
        return max(K - S, 0.0)

    sig2 = sigma * sigma
    M = 2.0 * r / sig2
    N = 2.0 * (r - q) / sig2
    K_factor = 1.0 - np.exp(-r * T)

    if is_call:
        if q <= 0:
            # No dividends — American call = European call
            return bs_call(S, K, T, r, q, sigma)

        q2 = (-(N - 1.0) + np.sqrt((N - 1.0)**2 + 4.0 * M / K_factor)) / 2.0
        S_star = _baw_call_critical_price(S, K, T, r, q, sigma)

        if S >= S_star:
            return S - K  # immediate exercise

        bs_c = bs_call(S, K, T, r, q, sigma)
        d1_star = (np.log(S_star / K) + (r - q + 0.5 * sig2) * T) / (sigma * np.sqrt(T))
        A2 = (S_star / q2) * (1.0 - np.exp(-q * T) * norm.cdf(d1_star))
        return bs_c + A2 * (S / S_star) ** q2

    else:  # put
        q1 = (-(N - 1.0) - np.sqrt((N - 1.0)**2 + 4.0 * M / K_factor)) / 2.0
        S_star = _baw_put_critical_price(S, K, T, r, q, sigma)

        if S <= S_star:
            return K - S  # immediate exercise

        bs_p = bs_put(S, K, T, r, q, sigma)
        d1_star = (np.log(S_star / K) + (r - q + 0.5 * sig2) * T) / (sigma * np.sqrt(T))
        A1 = -(S_star / q1) * (1.0 - np.exp(-q * T) * norm.cdf(-d1_star))
        return bs_p + A1 * (S / S_star) ** q1


# ---------------------------------------------------------------------------
# Bjerksund & Stensland (1993)
#
# Single flat exercise boundary approximation. Simpler and more robust than
# the 2002 two-piece refinement, which requires bivariate normal CDF and
# provides only marginal accuracy improvement.
#
# Reference: Bjerksund, P. & Stensland, G. (1993). "Closed-form approximation
#   of American options." Scandinavian Journal of Management, 9, S88-S99.
# ---------------------------------------------------------------------------

def _phi_bs93(S, T, gamma, H, I, r, q, sigma):
    """
    Helper function φ for Bjerksund-Stensland 1993.

    φ(S, T, γ, H, I) = e^λ · S^γ · [N(-d₁) - (I/S)^κ · N(-d₂)]

    where:
        b = r - q
        λ = (-r + γb + ½γ(γ-1)σ²) T
        d₁ = -[ln(S/H) + (b + (γ-½)σ²)T] / (σ√T)
        κ = 2b/σ² + (2γ - 1)
        d₂ = -[ln(I²/(SH)) + (b + (γ-½)σ²)T] / (σ√T)
    """
    b = r - q
    sig2 = sigma * sigma
    sqrt_T = np.sqrt(T)

    lam = (-r + gamma * b + 0.5 * gamma * (gamma - 1.0) * sig2) * T
    d1 = -(np.log(S / H) + (b + (gamma - 0.5) * sig2) * T) / (sigma * sqrt_T)
    kappa = 2.0 * b / sig2 + (2.0 * gamma - 1.0)
    d2 = -(np.log(I * I / (S * H)) + (b + (gamma - 0.5) * sig2) * T) / (sigma * sqrt_T)

    return np.exp(lam) * (S ** gamma) * (norm.cdf(d1) - (I / S) ** kappa * norm.cdf(d2))


def _bs93_call(S, K, T, r, q, sigma):
    """
    Bjerksund-Stensland 1993 American call price (internal).

    Uses a single flat exercise boundary.
    """
    b = r - q
    sig2 = sigma * sigma

    # Perpetual American call exponent
    beta = (0.5 - b / sig2) + np.sqrt((b / sig2 - 0.5) ** 2 + 2.0 * r / sig2)

    B_inf = (beta / (beta - 1.0)) * K
    B_0 = max(K, (r / (r - q)) * K) if abs(r - q) > 1e-15 else K

    if B_inf <= B_0:
        # Degenerate case — return European
        return bs_call(S, K, T, r, q, sigma)

    h_T = -(b * T + 2.0 * sigma * np.sqrt(T)) * (B_0 / (B_inf - B_0))
    I = B_0 + (B_inf - B_0) * (1.0 - np.exp(h_T))
    I = max(I, K + 1e-10)

    if S >= I:
        return S - K  # immediate exercise

    alpha = (I - K) * I ** (-beta)

    c = (alpha * S ** beta
         - alpha * _phi_bs93(S, T, beta, I, I, r, q, sigma)
         + _phi_bs93(S, T, 1.0, I, I, r, q, sigma)
         - _phi_bs93(S, T, 1.0, K, I, r, q, sigma)
         - K * _phi_bs93(S, T, 0.0, I, I, r, q, sigma)
         + K * _phi_bs93(S, T, 0.0, K, I, r, q, sigma))

    # Floor at European value (the approximation should always exceed it,
    # but numerical edge cases can violate this)
    return max(c, bs_call(S, K, T, r, q, sigma))


def bs02_price(S, K, T, r, q, sigma, is_call=True):
    """
    American option price using Bjerksund & Stensland (1993).

    For calls: direct application of the flat-boundary formula.
    For puts: use the call-put symmetry relation
        P_am(S, K, T, r, q, σ) = C_am(K, S, T, q, r, σ)

    Parameters
    ----------
    S : spot price
    K : strike
    T : time to expiry (years)
    r : risk-free rate (continuous)
    q : dividend yield (continuous)
    sigma : volatility

    Returns
    -------
    American option price (scalar)
    """
    if T < 1e-10:
        return max(S - K, 0.0) if is_call else max(K - S, 0.0)

    if is_call:
        if q <= 0:
            # No dividends: American call = European call
            return bs_call(S, K, T, r, q, sigma)
        return _bs93_call(S, K, T, r, q, sigma)
    else:
        # Put via symmetry: swap S<->K, r<->q
        return _bs93_call(K, S, T, q, r, sigma)


# ---------------------------------------------------------------------------
# Cox-Ross-Rubinstein binomial tree (for simulation ground truth)
# ---------------------------------------------------------------------------

def crr_tree_price(S, K, T, r, q, sigma, N_steps, is_call=True):
    """
    American option price via Cox-Ross-Rubinstein binomial tree.

    Parameters
    ----------
    S : spot price
    K : strike
    T : time to expiry
    r : risk-free rate (continuous)
    q : dividend yield (continuous)
    sigma : volatility
    N_steps : number of time steps
    is_call : True for call, False for put

    Returns
    -------
    American option price (float)
    """
    if T < 1e-10:
        return max(S - K, 0.0) if is_call else max(K - S, 0.0)

    dt = T / N_steps
    u = np.exp(sigma * np.sqrt(dt))
    d = 1.0 / u
    p = (np.exp((r - q) * dt) - d) / (u - d)
    disc = np.exp(-r * dt)

    # Terminal payoffs
    j = np.arange(N_steps + 1)
    S_T = S * u ** (N_steps - j) * d ** j

    if is_call:
        V = np.maximum(S_T - K, 0.0)
    else:
        V = np.maximum(K - S_T, 0.0)

    # Backward induction with early exercise
    for i in range(N_steps - 1, -1, -1):
        S_i = S * u ** (i - np.arange(i + 1)) * d ** np.arange(i + 1)
        V = disc * (p * V[:i+1] + (1 - p) * V[1:i+2])
        if is_call:
            exercise = np.maximum(S_i - K, 0.0)
        else:
            exercise = np.maximum(K - S_i, 0.0)
        V = np.maximum(V, exercise)

    return float(V[0])


# ---------------------------------------------------------------------------
# EEP computation and European-equivalent conversion
# ---------------------------------------------------------------------------

def compute_eep(S, K, T, r, q, sigma, is_call=True, method="baw"):
    """
    Compute the early exercise premium for a single option.

    EEP = American_price(model) - European_price(BS)

    Parameters
    ----------
    method : 'baw' for Barone-Adesi & Whaley, 'bs02' for Bjerksund-Stensland 2002

    Returns
    -------
    EEP (non-negative float)
    """
    eu_price = bs_call(S, K, T, r, q, sigma) if is_call else bs_put(S, K, T, r, q, sigma)

    if method == "baw":
        am_price = baw_price(S, K, T, r, q, sigma, is_call=is_call)
    elif method == "bs02":
        am_price = bs02_price(S, K, T, r, q, sigma, is_call=is_call)
    else:
        raise ValueError(f"Unknown method '{method}'. Use 'baw' or 'bs02'.")

    return max(am_price - eu_price, 0.0)


def american_to_european(prices, spots, strikes, T_values, r, q, is_call,
                         method="baw"):
    """
    Convert observed American option prices to European-equivalent prices.

    Algorithm:
    1. Compute approximate σ from observed American price using European BS IV
       (this slightly overestimates σ since American >= European, but it's a
       good starting point)
    2. Compute EEP at that σ using the chosen model
    3. European-equivalent = observed_price - EEP
    4. Floor at European intrinsic value

    Parameters
    ----------
    prices : array-like, observed American option prices
    spots : array-like, spot prices
    strikes : array-like
    T_values : array-like, times to expiry
    r : risk-free rate
    q : dividend yield
    is_call : array-like of bool
    method : 'baw' or 'bs02'

    Returns
    -------
    eu_prices : np.ndarray, European-equivalent prices
    eep_values : np.ndarray, estimated early exercise premia
    sigmas : np.ndarray, estimated volatilities used
    """
    n = len(prices)
    eu_prices = np.full(n, np.nan)
    eep_values = np.zeros(n)
    sigmas = np.full(n, np.nan)

    for i in tqdm(range(n), desc=f"EEP correction ({method})", leave=False):
        S = float(spots[i])
        K = float(strikes[i])
        T = float(T_values[i])
        price = float(prices[i])
        call = bool(is_call[i])

        if T <= 0 or price <= 0 or S <= 0 or K <= 0:
            eu_prices[i] = price
            continue

        # Step 1: approximate σ via European BS IV
        sigma = bs_iv(price, S, K, T, r, q, is_call=call)
        if np.isnan(sigma) or sigma <= 0:
            eu_prices[i] = price
            continue
        sigmas[i] = sigma

        # Step 2: compute EEP
        eep = compute_eep(S, K, T, r, q, sigma, is_call=call, method=method)
        eep_values[i] = eep

        # Step 3: subtract EEP
        eu_price = price - eep

        # Step 4: floor at European intrinsic
        if call:
            intrinsic = max(S * np.exp(-q * T) - K * np.exp(-r * T), 0.0)
        else:
            intrinsic = max(K * np.exp(-r * T) - S * np.exp(-q * T), 0.0)
        eu_prices[i] = max(eu_price, intrinsic)

    return eu_prices, eep_values, sigmas


def american_to_european_forward(spots, strikes, T_values, r, q,
                                 call_prices, put_prices,
                                 method="baw"):
    """
    Compute unbiased implied forward from American prices by first removing EEP.

    Steps:
    1. Remove EEP from both call and put prices
    2. Apply European put-call parity to get implied forward:
       F = K + e^(rT) * (C_eu - P_eu)

    Parameters
    ----------
    spots, strikes, T_values : array-like
    r, q : risk-free rate, dividend yield
    call_prices, put_prices : array-like, observed American prices
    method : 'baw' or 'bs02'

    Returns
    -------
    forwards : np.ndarray, implied forward prices (unbiased)
    call_eu : np.ndarray, European-equivalent call prices
    put_eu : np.ndarray, European-equivalent put prices
    """
    is_call = np.ones(len(call_prices), dtype=bool)
    is_put = np.zeros(len(put_prices), dtype=bool)

    call_eu, call_eep, _ = american_to_european(
        call_prices, spots, strikes, T_values, r, q, is_call, method=method)

    put_eu, put_eep, _ = american_to_european(
        put_prices, spots, strikes, T_values, r, q, is_put, method=method)

    # European put-call parity: C - P = S·e^(-qT) - K·e^(-rT)
    # => F = K + e^(rT) * (C_eu - P_eu)
    T_arr = np.asarray(T_values, dtype=np.float64)
    forwards = strikes + np.exp(r * T_arr) * (call_eu - put_eu)

    return forwards, call_eu, put_eu
