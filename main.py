"""
SANOS applied to American-style options (SPY).

Pipeline:
1. Read enriched option data from ArcticDB (merged library from SVI project)
2. Take a cross-sectional snapshot at a given time
3. Estimate Early Exercise Premium (EEP) via BAW and/or Bjerksund-Stensland
4. Subtract EEP to get European-equivalent prices
5. Recompute implied forwards from European-equivalent prices (unbiased put-call parity)
6. Convert to "driftless" / pure domain (scale by corrected forward and discount factor)
7. Build smoothvol.ExpiryData per expiry
8. Fit SmoothCallSurface (SANOS)
9. Compare: raw American prices vs BAW-corrected vs BS02-corrected

References:
    - Buehler, H. et al. (2025). SANOS. https://arxiv.org/abs/2601.11209
    - Barone-Adesi, G. & Whaley, R. (1987). Efficient Analytic Approximation
      of American Option Values. Journal of Finance 42(2).
    - Bjerksund, P. & Stensland, G. (2002). Closed Form Valuation of
      American Options. Discussion paper 2002/09.
"""

import warnings
import os
import math
import numpy as np
import pandas as pd
import arcticdb as adb
from tqdm import tqdm
from smoothvol import ExpiryData, SmoothCallSurface, SmoothCallSurfaceConfig
from american_adjustments import (
    american_to_european,
    bs_call, bs_put, bs_iv,
    compute_eep,
)

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# ArcticDB connection — points at the SVI project's store
# ---------------------------------------------------------------------------
SVI_PROJECT_DIR = r"C:\Users\marwi\PycharmProjects\mean-reversion-strategy\mini_experiments\svi_calibration"
_MAP_SIZE = os.environ.get("ARCTICDB_MAP_SIZE", "50GB")
ac = adb.Arctic(rf"lmdb://{SVI_PROJECT_DIR}/.arcticdb/?map_size={_MAP_SIZE}")

RISK_FREE = 0.02
DIVIDEND_RATE = 0.011


def list_available_expiries():
    """List all expiry symbols available in the merged library."""
    lib = ac.get_library("merged")
    return lib.list_symbols()


def load_snapshot(expiry_symbols: list[str] | None = None,
                  time_bin: str | pd.Timestamp | None = None) -> pd.DataFrame:
    """
    Load a cross-sectional snapshot from the merged ArcticDB library.

    Parameters
    ----------
    expiry_symbols : list of expiry symbol keys (e.g. ['2025-04-17', '2025-05-16']).
                     If None, loads all available expiries.
    time_bin : specific 60s time bin to snapshot. If None, uses the last available bin.

    Returns
    -------
    DataFrame with all columns from merged library, filtered to the snapshot.
    """
    lib = ac.get_library("merged")

    if expiry_symbols is None:
        expiry_symbols = lib.list_symbols()

    frames = []
    for sym in expiry_symbols:
        df = lib.read(sym).data
        if df is None or df.empty:
            continue
        frames.append(df)

    if not frames:
        raise ValueError("No data found in merged library")

    data = pd.concat(frames, ignore_index=True)

    if "time_bin" in data.columns and not pd.api.types.is_datetime64_any_dtype(data["time_bin"]):
        data["time_bin"] = pd.to_datetime(data["time_bin"])

    if time_bin is not None:
        time_bin = pd.Timestamp(time_bin)
        data = data[data["time_bin"] == time_bin]
    else:
        last_bin = data["time_bin"].max()
        data = data[data["time_bin"] == last_bin]
        print(f"Using snapshot at time_bin={last_bin}")

    return data


# ---------------------------------------------------------------------------
# EEP correction
# ---------------------------------------------------------------------------

def apply_eep_correction(snapshot: pd.DataFrame, method: str = "baw") -> pd.DataFrame:
    """
    Apply Early Exercise Premium correction to a snapshot.

    For each option row, computes the EEP and subtracts it from bid/ask/mid
    to produce European-equivalent prices. Then recomputes implied forwards
    using clean European put-call parity.

    Parameters
    ----------
    snapshot : DataFrame with columns: bid_price, ask_price, mid_price, strike,
               t, spot, cp, implied_forward, call_mid, put_mid
    method : 'baw' or 'bs02'

    Returns
    -------
    DataFrame with added columns:
        eep_bid, eep_ask : EEP for bid and ask
        eu_bid, eu_ask, eu_mid : European-equivalent prices
        eu_forward : forward recomputed from European-equivalent prices
    """
    df = snapshot.copy()

    is_call = df["cp"].astype(str).str.lower().values == "c"
    spots = df["spot"].values
    strikes = df["strike"].values
    T_values = df["t"].values

    # Correct bid prices
    eu_bids, eep_bids, _ = american_to_european(
        df["bid_price"].values, spots, strikes, T_values,
        RISK_FREE, DIVIDEND_RATE, is_call, method=method,
    )

    # Correct ask prices
    eu_asks, eep_asks, _ = american_to_european(
        df["ask_price"].values, spots, strikes, T_values,
        RISK_FREE, DIVIDEND_RATE, is_call, method=method,
    )

    df["eep_bid"] = eep_bids
    df["eep_ask"] = eep_asks
    df["eu_bid"] = eu_bids
    df["eu_ask"] = eu_asks
    df["eu_mid"] = 0.5 * (eu_bids + eu_asks)

    # Recompute forward from European-equivalent call/put pairs.
    # For each (expiry, strike) pair that has both a call and a put,
    # use put-call parity: F = K + e^(rT) * (C_eu - P_eu).
    expiry_col = "expiry_date" if "expiry_date" in df.columns else "expiry"

    eu_calls = (
        df[is_call]
        .groupby([expiry_col, "strike"])
        .agg(eu_call_mid=("eu_mid", "median"), t=("t", "median"))
        .reset_index()
    )
    eu_puts = (
        df[~is_call]
        .groupby([expiry_col, "strike"])
        .agg(eu_put_mid=("eu_mid", "median"))
        .reset_index()
    )

    pairs = eu_calls.merge(eu_puts, on=[expiry_col, "strike"], how="inner")
    if not pairs.empty:
        pairs["eu_forward"] = (
            pairs["strike"]
            + np.exp(RISK_FREE * pairs["t"]) * (pairs["eu_call_mid"] - pairs["eu_put_mid"])
        )
        # Take median forward per expiry
        fwd_by_expiry = pairs.groupby(expiry_col)["eu_forward"].median().to_dict()
        df["eu_forward"] = df[expiry_col].map(fwd_by_expiry)
    else:
        # Fall back to original forward if no pairs available
        df["eu_forward"] = df["implied_forward"]

    return df


# ---------------------------------------------------------------------------
# Build ExpiryData from corrected prices
# ---------------------------------------------------------------------------

def build_expiry_data(snapshot: pd.DataFrame,
                      min_strikes: int = 5,
                      price_col_bid: str = "bid_price",
                      price_col_ask: str = "ask_price",
                      forward_col: str = "implied_forward") -> list[ExpiryData]:
    """
    Convert a snapshot into ExpiryData objects in the pure (driftless) domain.

    Pure domain:
        K_pure = K / F
        C_pure = C / (F * DF)

    Parameters
    ----------
    snapshot : DataFrame (possibly EEP-corrected)
    min_strikes : minimum strikes per expiry
    price_col_bid, price_col_ask : which columns to use for bid/ask prices
    forward_col : which column to use as the forward price

    Returns
    -------
    List of ExpiryData, sorted by T ascending.
    """
    df = snapshot.copy()

    # Basic validity filters
    df = df[df["iv"].notna() & (df["iv"] > 0) & (df["iv"] < 5.0)]
    df = df[df[forward_col].notna() & (df[forward_col] > 0)]
    df = df[df["t"].notna() & (df["t"] > 0)]
    df = df[df[price_col_bid].notna() & df[price_col_ask].notna()]

    # Use OTM options (relative to forward) to minimize exercise premium bias
    F_vals = df[forward_col]
    otm_mask = (
        ((df["cp"].astype(str).str.lower() == "c") & (df["strike"] >= F_vals)) |
        ((df["cp"].astype(str).str.lower() == "p") & (df["strike"] < F_vals))
    )
    df = df[otm_mask]

    # For puts, convert to call prices via put-call parity in pure domain:
    # C(K) = P(K) + F*DF - K*DF  =>  C_pure(K_pure) = P_pure(K_pure) + 1 - K_pure
    # We do this after converting to pure domain below.

    expiry_col = "expiry_date" if "expiry_date" in df.columns else "expiry"
    expiry_list = []

    for expiry_val, edf in df.groupby(expiry_col):
        F = edf[forward_col].median()
        T = edf["t"].median()
        sqrtT = math.sqrt(T)
        DF = math.exp(-RISK_FREE * T)

        # Split into calls and puts, aggregate per strike
        calls = edf[edf["cp"].astype(str).str.lower() == "c"]
        puts = edf[edf["cp"].astype(str).str.lower() == "p"]

        call_agg = calls.groupby("strike").agg(
            bid=(price_col_bid, "median"),
            ask=(price_col_ask, "median"),
        )
        put_agg = puts.groupby("strike").agg(
            bid=(price_col_bid, "median"),
            ask=(price_col_ask, "median"),
        )

        # Convert put prices to equivalent call prices via put-call parity:
        # C = P + S*e^(-qT) - K*e^(-rT)  (European)
        # In pure domain: C_pure = P_pure + 1 - K_pure
        # But working in dollar terms first:
        # C_dollar = P_dollar + F*DF - K*DF
        if not put_agg.empty:
            put_strikes = put_agg.index.values
            parity_offset = F * DF - put_strikes * DF
            put_as_call_bid = put_agg["bid"].values + parity_offset
            put_as_call_ask = put_agg["ask"].values + parity_offset
            put_as_call = pd.DataFrame(
                {"bid": put_as_call_bid, "ask": put_as_call_ask},
                index=put_strikes,
            )
        else:
            put_as_call = pd.DataFrame(columns=["bid", "ask"])

        # Combine: use direct call prices for K >= F, converted put prices for K < F
        combined = pd.concat([put_as_call, call_agg]).sort_index()
        # Drop duplicates (if a strike appears in both), keep the one from the correct side
        combined = combined[~combined.index.duplicated(keep="first")]
        combined = combined.sort_index()

        strikes_raw = combined.index.values.astype(np.float64)
        bids_raw = combined["bid"].values.astype(np.float64)
        asks_raw = combined["ask"].values.astype(np.float64)

        # Convert to pure domain
        pure_strikes = strikes_raw / F
        pure_bids = bids_raw / (F * DF)
        pure_asks = asks_raw / (F * DF)

        # SANOS requires strikes to surround 1.0
        if len(pure_strikes) < 2 or pure_strikes[0] >= 1.0 or pure_strikes[-1] <= 1.0:
            continue

        # Validity filters in pure domain
        valid = (
            (pure_bids > 0)
            & (pure_asks > pure_bids)
            & (pure_asks < 1.0)
        )
        intrinsic = np.maximum(1.0 - pure_strikes, 0.0)
        valid &= (pure_bids >= intrinsic - 1e-6)

        pure_strikes = pure_strikes[valid]
        pure_bids = pure_bids[valid]
        pure_asks = pure_asks[valid]

        if len(pure_strikes) < min_strikes:
            continue
        if pure_strikes[0] >= 1.0 or pure_strikes[-1] <= 1.0:
            continue

        dte = int(round(T * 365.25))
        label = str(dte)

        try:
            ed = ExpiryData(
                label=label,
                strikes=pure_strikes,
                bids=pure_bids,
                asks=pure_asks,
                sqrtT=sqrtT,
                eps=1e-6,
            )
            expiry_list.append((T, ed))
        except Exception as e:
            print(f"  Skipping expiry {expiry_val} (DTE={dte}): {e}")

    expiry_list.sort(key=lambda x: x[0])
    result = [ed for _, ed in expiry_list]

    if result:
        print(f"  Built {len(result)} ExpiryData objects: "
              f"DTEs = [{', '.join(ed.label for ed in result)}]")
    else:
        print("  No valid expiries survived filtering.")

    return result


# ---------------------------------------------------------------------------
# Fitting
# ---------------------------------------------------------------------------

def fit_sanos(expiry_data: list[ExpiryData],
              vol_fac: float = 0.5,
              method: str = "global",
              bid_ask_mode: str = "penalty",
              label: str = "") -> SmoothCallSurface | None:
    """Fit SANOS and print summary stats."""
    if not expiry_data:
        print(f"  [{label}] No expiry data to fit.")
        return None

    config = SmoothCallSurfaceConfig(
        method=method,
        bid_ask_mode=bid_ask_mode,
        vol_fac=vol_fac,
    )

    surface = SmoothCallSurface(
        expiry_data,
        config=config,
        raise_on_error=False,
    )

    stats = surface.stats
    tag = f" [{label}]" if label else ""
    print(f"  SANOS fit{tag} (vol_fac={vol_fac}):")
    print(f"    Bid/ask err:     L1={stats.bid_ask_err.l1:.6f}  max={stats.bid_ask_err.max:.6f}")
    print(f"    Bid/ask rel err: L1={stats.bid_ask_rel_err.l1:.6f}  max={stats.bid_ask_rel_err.max:.6f}")
    print(f"    IV bid/ask err:  L1={stats.iv_bid_ask_err.l1:.6f}  max={stats.iv_bid_ask_err.max:.6f}")

    return surface


# ---------------------------------------------------------------------------
# Comparison: raw vs BAW-corrected vs BS02-corrected
# ---------------------------------------------------------------------------

def compare_eep_methods(snapshot: pd.DataFrame,
                        vol_fac: float = 0.5,
                        show_plots: bool = True):
    """
    Run SANOS three ways and compare:
        1. Raw American prices (no correction)
        2. BAW EEP correction
        3. Bjerksund-Stensland 2002 EEP correction

    Returns dict of {label: SmoothCallSurface}.
    """
    results = {}

    # --- 1. Raw (no EEP correction) ---
    print("\n" + "=" * 60)
    print("Variant 1: RAW American prices (no EEP correction)")
    print("=" * 60)
    market_raw = build_expiry_data(snapshot)
    surface_raw = fit_sanos(market_raw, vol_fac=vol_fac, label="raw")
    results["raw"] = surface_raw

    # --- 2. BAW correction ---
    print("\n" + "=" * 60)
    print("Variant 2: BAW EEP correction (Barone-Adesi & Whaley 1987)")
    print("=" * 60)
    print("  Computing EEP (BAW)...")
    snap_baw = apply_eep_correction(snapshot, method="baw")
    n_corrected = (snap_baw["eep_bid"] > 0).sum() + (snap_baw["eep_ask"] > 0).sum()
    print(f"  {n_corrected} prices had non-zero EEP")
    if n_corrected > 0:
        print(f"  Mean EEP (bid): {snap_baw.loc[snap_baw['eep_bid'] > 0, 'eep_bid'].mean():.4f}")
        print(f"  Mean EEP (ask): {snap_baw.loc[snap_baw['eep_ask'] > 0, 'eep_ask'].mean():.4f}")
    market_baw = build_expiry_data(
        snap_baw, price_col_bid="eu_bid", price_col_ask="eu_ask", forward_col="eu_forward")
    surface_baw = fit_sanos(market_baw, vol_fac=vol_fac, label="BAW")
    results["baw"] = surface_baw

    # --- 3. BS02 correction ---
    print("\n" + "=" * 60)
    print("Variant 3: BS02 EEP correction (Bjerksund & Stensland 2002)")
    print("=" * 60)
    print("  Computing EEP (BS02)...")
    snap_bs02 = apply_eep_correction(snapshot, method="bs02")
    n_corrected = (snap_bs02["eep_bid"] > 0).sum() + (snap_bs02["eep_ask"] > 0).sum()
    print(f"  {n_corrected} prices had non-zero EEP")
    if n_corrected > 0:
        print(f"  Mean EEP (bid): {snap_bs02.loc[snap_bs02['eep_bid'] > 0, 'eep_bid'].mean():.4f}")
        print(f"  Mean EEP (ask): {snap_bs02.loc[snap_bs02['eep_ask'] > 0, 'eep_ask'].mean():.4f}")
    market_bs02 = build_expiry_data(
        snap_bs02, price_col_bid="eu_bid", price_col_ask="eu_ask", forward_col="eu_forward")
    surface_bs02 = fit_sanos(market_bs02, vol_fac=vol_fac, label="BS02")
    results["bs02"] = surface_bs02

    # --- Summary comparison ---
    print("\n" + "=" * 60)
    print("COMPARISON SUMMARY")
    print("=" * 60)
    print(f"{'Method':<12} {'BA L1':>10} {'BA max':>10} {'IV L1':>10} {'IV max':>10}")
    print("-" * 54)
    for name, surf in results.items():
        if surf is None:
            print(f"{name:<12} {'FAILED':>10}")
            continue
        s = surf.stats
        print(f"{name:<12} {s.bid_ask_err.l1:>10.6f} {s.bid_ask_err.max:>10.6f} "
              f"{s.iv_bid_ask_err.l1:>10.6f} {s.iv_bid_ask_err.max:>10.6f}")

    # --- EEP comparison between BAW and BS02 ---
    if "eu_bid" in snap_baw.columns and "eu_bid" in snap_bs02.columns:
        print("\nEEP comparison (BAW vs BS02):")
        baw_eep_total = snap_baw["eep_bid"].sum() + snap_baw["eep_ask"].sum()
        bs02_eep_total = snap_bs02["eep_bid"].sum() + snap_bs02["eep_ask"].sum()
        eep_diff = np.abs(snap_baw["eep_bid"] - snap_bs02["eep_bid"])
        print(f"  Total EEP (BAW):  {baw_eep_total:.4f}")
        print(f"  Total EEP (BS02): {bs02_eep_total:.4f}")
        print(f"  Mean |BAW - BS02| per option: {eep_diff.mean():.6f}")
        print(f"  Max  |BAW - BS02| per option: {eep_diff.max():.6f}")

        # Forward comparison
        fwd_diff = np.abs(snap_baw["eu_forward"] - snap_bs02["eu_forward"])
        valid_fwd = fwd_diff.notna()
        if valid_fwd.any():
            print(f"  Mean |F_BAW - F_BS02|: {fwd_diff[valid_fwd].mean():.6f}")
            print(f"  Max  |F_BAW - F_BS02|: {fwd_diff[valid_fwd].max():.6f}")

    # --- Plots ---
    if show_plots:
        for name, surf in results.items():
            if surf is not None:
                surf.plot(show=True, dt=name)

    return results


# ---------------------------------------------------------------------------
# Entry points
# ---------------------------------------------------------------------------

def run(time_bin: str | None = None,
        expiry_symbols: list[str] | None = None,
        vol_fac: float = 0.5,
        show_plots: bool = True):
    """
    End-to-end pipeline with BAW vs BS02 comparison.
    """
    print("=" * 60)
    print("SANOS for American-Style Options")
    print("=" * 60)

    print("\n[1/2] Loading snapshot from ArcticDB...")
    snapshot = load_snapshot(expiry_symbols=expiry_symbols, time_bin=time_bin)
    n_expiries = snapshot["expiry_date"].nunique() if "expiry_date" in snapshot.columns \
        else snapshot["expiry"].nunique()
    print(f"  {len(snapshot)} rows, {snapshot['strike'].nunique()} strikes, "
          f"{n_expiries} expiries")

    print("\n[2/2] Fitting SANOS: raw vs BAW vs BS02...")
    results = compare_eep_methods(snapshot, vol_fac=vol_fac, show_plots=show_plots)

    return results


if __name__ == "__main__":
    print("Available expiry symbols:")
    for sym in list_available_expiries():
        print(f"  {sym}")

    results = run()
