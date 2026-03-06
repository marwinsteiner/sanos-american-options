"""
Cash-domain SANOS wrapper for American options.

Normalizes by spot (not forward) so that:
    K_norm = K / S   -> ATM at 1.0
    C_norm = C / S   -> always < 1.0 for calls

This preserves American no-arb conditions while fitting ExpiryData's
coordinate system. Linear mode only (vol_fac=0): no BS kernel, no implied vol.

Puts and calls are fit as separate surfaces.
"""

import math
import numpy as np
import pandas as pd
from smoothvol import ExpiryData, SmoothCallSurface, SmoothCallSurfaceConfig


def normalize_for_sanos(strikes, bids, asks, spot, T,
                        option_type="call", eps=1e-6, min_strikes=5):
    """
    Normalize American option data by spot and create ExpiryData.

    Parameters
    ----------
    strikes : array, raw dollar strikes
    bids, asks : arrays, raw dollar bid/ask prices
    spot : float, spot price
    T : float, time to expiry in years
    option_type : 'call' or 'put'
    eps : float, tolerance
    min_strikes : int, minimum number of valid strikes

    Returns
    -------
    ExpiryData or None if insufficient data
    """
    strikes = np.asarray(strikes, dtype=np.float64)
    bids = np.asarray(bids, dtype=np.float64)
    asks = np.asarray(asks, dtype=np.float64)

    # Normalize by spot
    K_norm = strikes / spot
    bid_norm = bids / spot
    ask_norm = asks / spot

    # Sort by strike
    order = np.argsort(K_norm)
    K_norm = K_norm[order]
    bid_norm = bid_norm[order]
    ask_norm = ask_norm[order]

    # Require strikes to surround 1.0
    if len(K_norm) < 2 or K_norm[0] >= 1.0 or K_norm[-1] <= 1.0:
        return None

    # Validity filters
    valid = (bid_norm > 0) & (ask_norm > bid_norm)

    if option_type == "call":
        valid &= (ask_norm < 1.0)
        intrinsic = np.maximum(1.0 - K_norm, 0.0)
    else:
        intrinsic = np.maximum(K_norm - 1.0, 0.0)

    valid &= (bid_norm >= intrinsic - eps)

    K_norm = K_norm[valid]
    bid_norm = bid_norm[valid]
    ask_norm = ask_norm[valid]

    if len(K_norm) < min_strikes:
        return None
    if K_norm[0] >= 1.0 or K_norm[-1] <= 1.0:
        return None

    sqrtT = math.sqrt(T)
    dte = int(round(T * 365.25))

    try:
        ed = ExpiryData(
            label=str(dte),
            strikes=K_norm,
            bids=bid_norm,
            asks=ask_norm,
            sqrtT=sqrtT,
            option_type=option_type,
            eps=eps,
        )
        return ed
    except Exception as e:
        print(f"  normalize_for_sanos failed (DTE={dte}): {e}")
        return None


def fit_cash_surface(df, spot_col="spot", strike_col="strike",
                     bid_col="bid_price", ask_col="ask_price",
                     T_col="t", expiry_col="expiry_date",
                     option_type="call", vol_fac=0, method="global",
                     bid_ask_mode="penalty", min_strikes=5):
    """
    Fit SANOS in cash/spot-normalized domain to American option data.

    Parameters
    ----------
    df : DataFrame with option data (single option type: all calls or all puts)
    option_type : 'call' or 'put'
    vol_fac : float, 0 for linear mode (required for Americans)
    method : 'global', 'iterative', or 'individual'

    Returns
    -------
    dict with keys:
        'surface': SmoothCallSurface or None
        'expiry_data': list of ExpiryData
        'spots': dict of {expiry: spot} for denormalization
    """
    if expiry_col not in df.columns and "expiry" in df.columns:
        expiry_col = "expiry"

    expiry_list = []
    spots_by_expiry = {}

    for expiry_val, edf in df.groupby(expiry_col):
        spot = edf[spot_col].median()
        T = edf[T_col].median()
        if T <= 0 or spot <= 0:
            continue

        # Aggregate per strike — multiple rows per strike are common in real data
        agg = edf.groupby(strike_col).agg(
            bid=(bid_col, "median"),
            ask=(ask_col, "median"),
        ).sort_index()

        strikes = agg.index.values
        bids = agg["bid"].values
        asks = agg["ask"].values

        ed = normalize_for_sanos(
            strikes, bids, asks, spot, T,
            option_type=option_type, min_strikes=min_strikes,
        )
        if ed is not None:
            expiry_list.append((T, ed))
            spots_by_expiry[expiry_val] = spot

    expiry_list.sort(key=lambda x: x[0])
    expiry_data = [ed for _, ed in expiry_list]

    if not expiry_data:
        print(f"  [{option_type}] No valid expiries survived filtering.")
        return {"surface": None, "expiry_data": [], "spots": spots_by_expiry}

    print(f"  [{option_type}] Built {len(expiry_data)} ExpiryData objects: "
          f"DTEs = [{', '.join(ed.label for ed in expiry_data)}]")

    config = SmoothCallSurfaceConfig(
        method=method,
        bid_ask_mode=bid_ask_mode,
        vol_fac=vol_fac,
    )

    try:
        surface = SmoothCallSurface(
            expiry_data,
            config=config,
            raise_on_error=False,
        )
    except Exception as e:
        print(f"  [{option_type}] SANOS fit failed: {e}")
        return {"surface": None, "expiry_data": expiry_data, "spots": spots_by_expiry}

    stats = surface.stats
    print(f"  [{option_type}] SANOS fit (vol_fac={vol_fac}):")
    print(f"    Bid/ask err:     L1={stats.bid_ask_err.l1:.6f}  max={stats.bid_ask_err.max:.6f}")
    print(f"    Bid/ask rel err: L1={stats.bid_ask_rel_err.l1:.6f}  max={stats.bid_ask_rel_err.max:.6f}")

    return {"surface": surface, "expiry_data": expiry_data, "spots": spots_by_expiry}


def denormalize_prices(fitted_norm_prices, spot):
    """Convert spot-normalized prices back to dollar prices."""
    return fitted_norm_prices * spot


def evaluate_fit(surface, expiry_data, spots_by_expiry):
    """
    Evaluate fit quality: compare fitted prices vs market bid/ask.

    Returns DataFrame with per-strike errors.
    """
    if surface is None:
        return None

    rows = []
    for jr in surface.results:
        spot = list(spots_by_expiry.values())[0]  # approximate
        for i in range(len(jr.strikes)):
            k = jr.strikes[i]
            bid = jr.bids[i]
            ask = jr.asks[i]
            fit = jr.fits[i]
            err = max(fit - ask, 0) + max(bid - fit, 0)
            rows.append({
                "dte": jr.label,
                "strike_norm": float(k),
                "bid_norm": float(bid),
                "ask_norm": float(ask),
                "fit_norm": float(fit),
                "err_norm": float(err),
                "in_spread": bid <= fit <= ask,
            })

    return pd.DataFrame(rows)
