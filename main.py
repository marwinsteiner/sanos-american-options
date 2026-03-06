"""
SANOS for American-Style Options -- Cash Domain + Simulation Study.

Entry points:
    run_simulation()  - Simulate Heston, price EU/AM options, fit SANOS, compare
    run_market()      - Load real data from ArcticDB, fit cash-domain SANOS
    run_comparison()  - Side-by-side: cash-domain SANOS vs EEP-corrected pure-domain

References:
    - Buehler, H. et al. (2025). SANOS. https://arxiv.org/abs/2601.11209
    - Hans Buehler guidance: use cash prices (not pure domain) for Americans,
      linear mode (vol_fac=0), separate surfaces for puts and calls.
"""

import warnings
import os
import math
import numpy as np
import pandas as pd
from smoothvol import ExpiryData, SmoothCallSurface, SmoothCallSurfaceConfig
from american_adjustments import (
    american_to_european,
    bs_call, bs_put, bs_iv,
    compute_eep, crr_tree_price,
)
from cash_sanos import fit_cash_surface, normalize_for_sanos, evaluate_fit
from simulation import generate_simulation_data

warnings.filterwarnings("ignore")

RISK_FREE = 0.02
DIVIDEND_RATE = 0.011


# ---------------------------------------------------------------------------
# Simulation study
# ---------------------------------------------------------------------------

def run_simulation(heston_params=None, n_paths=100_000):
    """
    Full simulation study per Hans Buehler's recommendation.

    1. Generate synthetic European + American prices from Heston model
    2. Fit SANOS to European calls (pure domain baseline)
    3. Fit SANOS to American calls (cash/spot-normalized, linear mode)
    4. Fit SANOS to American puts (cash/spot-normalized, linear mode)
    5. Compare all vs ground truth
    """
    print("=" * 60)
    print("SIMULATION STUDY: Heston -> SANOS")
    print("=" * 60)

    # 1. Generate data
    sim_data = generate_simulation_data(heston_params, n_paths=n_paths)
    S0 = sim_data["spot"].iloc[0]

    # 2. Fit SANOS to European calls (pure domain baseline)
    print("\n" + "-" * 60)
    print("Fitting SANOS to European calls (pure domain)")
    print("-" * 60)
    eu_call_df = sim_data[["strike", "T", "spot", "eu_call", "eu_call_bid", "eu_call_ask", "true_iv"]].copy()
    eu_call_df.rename(columns={
        "eu_call_bid": "bid_price",
        "eu_call_ask": "ask_price",
    }, inplace=True)
    eu_call_df["expiry_date"] = eu_call_df["T"].apply(lambda t: f"T={t:.4f}")
    eu_call_df["t"] = eu_call_df["T"]

    # For pure domain: use F = S * exp((r-q)*T), DF = exp(-r*T)
    eu_expiry_data = _build_pure_domain_expiry_data(eu_call_df, S0, RISK_FREE, DIVIDEND_RATE)
    eu_surface = _fit_and_report(eu_expiry_data, vol_fac=0.5, label="EU calls (pure)")

    # 3. Fit SANOS to American calls (cash domain, linear)
    print("\n" + "-" * 60)
    print("Fitting SANOS to American calls (cash domain, linear)")
    print("-" * 60)
    am_call_df = sim_data[["strike", "T", "spot", "am_call_bid", "am_call_ask"]].copy()
    am_call_df.rename(columns={
        "am_call_bid": "bid_price",
        "am_call_ask": "ask_price",
    }, inplace=True)
    am_call_df["expiry_date"] = sim_data["T"].apply(lambda t: f"T={t:.4f}")
    am_call_df["t"] = sim_data["T"]

    am_call_result = fit_cash_surface(
        am_call_df, option_type="call", vol_fac=0, method="global",
    )

    # 4. Fit SANOS to American puts (cash domain, linear)
    print("\n" + "-" * 60)
    print("Fitting SANOS to American puts (cash domain, linear)")
    print("-" * 60)
    am_put_df = sim_data[["strike", "T", "spot", "am_put_bid", "am_put_ask"]].copy()
    am_put_df.rename(columns={
        "am_put_bid": "bid_price",
        "am_put_ask": "ask_price",
    }, inplace=True)
    am_put_df["expiry_date"] = sim_data["T"].apply(lambda t: f"T={t:.4f}")
    am_put_df["t"] = sim_data["T"]

    am_put_result = fit_cash_surface(
        am_put_df, option_type="put", vol_fac=0, method="global",
    )

    # 5. Compare vs ground truth
    print("\n" + "=" * 60)
    print("GROUND TRUTH COMPARISON")
    print("=" * 60)

    _compare_simulation_results(sim_data, am_call_result, am_put_result, S0)

    return {
        "sim_data": sim_data,
        "eu_surface": eu_surface,
        "am_call_result": am_call_result,
        "am_put_result": am_put_result,
    }


def _build_pure_domain_expiry_data(df, S0, r, q):
    """Build ExpiryData in pure domain from European call data."""
    expiry_data = []

    for expiry_val, edf in df.groupby("expiry_date"):
        T = edf["t"].median()
        F = S0 * np.exp((r - q) * T)
        DF = np.exp(-r * T)
        sqrtT = math.sqrt(T)

        strikes_raw = edf["strike"].values
        bids_raw = edf["bid_price"].values
        asks_raw = edf["ask_price"].values

        # Pure domain
        pure_strikes = strikes_raw / F
        pure_bids = bids_raw / (F * DF)
        pure_asks = asks_raw / (F * DF)

        # Sort
        order = np.argsort(pure_strikes)
        pure_strikes = pure_strikes[order]
        pure_bids = pure_bids[order]
        pure_asks = pure_asks[order]

        if len(pure_strikes) < 2 or pure_strikes[0] >= 1.0 or pure_strikes[-1] <= 1.0:
            continue

        valid = (pure_bids > 0) & (pure_asks > pure_bids) & (pure_asks < 1.0)
        intrinsic = np.maximum(1.0 - pure_strikes, 0.0)
        valid &= (pure_bids >= intrinsic - 1e-6)
        # Ensure bids are well above intrinsic (so IV can be computed)
        valid &= (pure_bids > intrinsic + 1e-4)

        pure_strikes = pure_strikes[valid]
        pure_bids = pure_bids[valid]
        pure_asks = pure_asks[valid]

        if len(pure_strikes) < 5 or pure_strikes[0] >= 1.0 or pure_strikes[-1] <= 1.0:
            continue

        dte = int(round(T * 365.25))
        try:
            ed = ExpiryData(
                label=str(dte),
                strikes=pure_strikes,
                bids=pure_bids,
                asks=pure_asks,
                sqrtT=sqrtT,
                eps=1e-6,
            )
            # Verify iv_bids are all valid
            if np.any(np.isnan(ed.iv_bids)) or np.any(np.isnan(ed.iv_asks)):
                good = ~np.isnan(ed.iv_bids) & ~np.isnan(ed.iv_asks)
                if good.sum() < 5:
                    print(f"  Skipping {expiry_val}: too many NaN IVs")
                    continue
                ed = ExpiryData(
                    label=str(dte),
                    strikes=pure_strikes[good],
                    bids=pure_bids[good],
                    asks=pure_asks[good],
                    sqrtT=sqrtT, eps=1e-6,
                )
            expiry_data.append((T, ed))
        except Exception as e:
            print(f"  Skipping {expiry_val}: {e}")

    expiry_data.sort(key=lambda x: x[0])
    return [ed for _, ed in expiry_data]


def _fit_and_report(expiry_data, vol_fac=0.5, label=""):
    """Fit SANOS and report stats."""
    if not expiry_data:
        print(f"  [{label}] No expiry data to fit.")
        return None

    print(f"  [{label}] {len(expiry_data)} expiries: "
          f"DTEs = [{', '.join(ed.label for ed in expiry_data)}]")

    config = SmoothCallSurfaceConfig(
        method="global",
        bid_ask_mode="penalty",
        vol_fac=vol_fac,
    )

    surface = SmoothCallSurface(
        expiry_data,
        config=config,
        raise_on_error=False,
    )

    stats = surface.stats
    print(f"  [{label}] SANOS fit (vol_fac={vol_fac}):")
    print(f"    Bid/ask err:     L1={stats.bid_ask_err.l1:.6f}  max={stats.bid_ask_err.max:.6f}")
    print(f"    Bid/ask rel err: L1={stats.bid_ask_rel_err.l1:.6f}  max={stats.bid_ask_rel_err.max:.6f}")
    if stats.iv_bid_ask_err.l1 > 0 or stats.iv_bid_ask_err.max > 0:
        print(f"    IV bid/ask err:  L1={stats.iv_bid_ask_err.l1:.6f}  max={stats.iv_bid_ask_err.max:.6f}")

    return surface


def _compare_simulation_results(sim_data, am_call_result, am_put_result, S0):
    """Compare fitted SANOS prices vs simulation ground truth."""
    # American calls
    if am_call_result["surface"] is not None:
        surface = am_call_result["surface"]
        print("\n  American CALL fit quality:")
        for jr in surface.results:
            T = jr.T
            dte = jr.label
            # Get ground truth for this expiry
            mask = np.abs(sim_data["T"] - T) < 1e-6
            if not mask.any():
                continue
            gt = sim_data[mask].sort_values("strike")

            # Fitted prices (normalized) -> dollar
            fitted_norm = jr.fits
            fitted_dollar = fitted_norm * S0
            gt_prices = gt["am_call"].values

            # Compare at market strikes (normalized)
            gt_strikes_norm = gt["strike"].values / S0
            gt_fitted = jr(gt_strikes_norm) * S0

            err = np.abs(gt_fitted - gt_prices)
            print(f"    DTE={dte}: mean_err=${err.mean():.4f}  max_err=${err.max():.4f}  "
                  f"mean_rel_err={np.mean(err / np.maximum(gt_prices, 0.01)):.4%}")

    # American puts
    if am_put_result["surface"] is not None:
        surface = am_put_result["surface"]
        print("\n  American PUT fit quality:")
        for jr in surface.results:
            T = jr.T
            dte = jr.label
            mask = np.abs(sim_data["T"] - T) < 1e-6
            if not mask.any():
                continue
            gt = sim_data[mask].sort_values("strike")

            gt_strikes_norm = gt["strike"].values / S0
            gt_fitted = jr(gt_strikes_norm) * S0
            gt_prices = gt["am_put"].values

            err = np.abs(gt_fitted - gt_prices)
            print(f"    DTE={dte}: mean_err=${err.mean():.4f}  max_err=${err.max():.4f}  "
                  f"mean_rel_err={np.mean(err / np.maximum(gt_prices, 0.01)):.4%}")

    # EEP analysis
    print("\n  Early Exercise Premium analysis:")
    for col, label in [("eep_call", "Call"), ("eep_put", "Put")]:
        eep = sim_data[col]
        print(f"    {label} EEP: mean={eep.mean():.4f}  max={eep.max():.4f}  "
              f"fraction>0.01: {(eep > 0.01).mean():.1%}")


# ---------------------------------------------------------------------------
# Market data (ArcticDB)
# ---------------------------------------------------------------------------

def _get_arctic_connection():
    """Lazy ArcticDB connection. Tries common project locations."""
    import arcticdb as adb
    import pathlib
    candidates = [
        pathlib.Path(r"D:\PycharmProjects\mean-reversion-strategy\mini_experiments\svi_calibration"),
        pathlib.Path(r"C:\Users\marwi\PycharmProjects\mean-reversion-strategy\mini_experiments\svi_calibration"),
    ]
    env_override = os.environ.get("SVI_PROJECT_DIR")
    if env_override:
        candidates.insert(0, pathlib.Path(env_override))

    for p in candidates:
        if (p / ".arcticdb").exists():
            SVI_PROJECT_DIR = str(p)
            break
    else:
        SVI_PROJECT_DIR = str(candidates[0])  # fallback

    _MAP_SIZE = os.environ.get("ARCTICDB_MAP_SIZE", "50GB")
    print(f"  ArcticDB path: {SVI_PROJECT_DIR}")
    return adb.Arctic(rf"lmdb://{SVI_PROJECT_DIR}/.arcticdb/?map_size={_MAP_SIZE}")


def _discover_time_bin(lib, symbol):
    """Read just the time_bin column from one symbol to find the last time_bin."""
    try:
        df = lib.read(symbol, columns=["time_bin"]).data
    except Exception:
        df = lib.read(symbol).data
    if "time_bin" in df.columns:
        if not pd.api.types.is_datetime64_any_dtype(df["time_bin"]):
            df["time_bin"] = pd.to_datetime(df["time_bin"])
        last_bin = df["time_bin"].max()
        del df
        return last_bin
    del df
    return None


def load_snapshot(expiry_symbols=None, time_bin=None, max_symbols=6):
    """
    Load a cross-sectional snapshot from the merged ArcticDB library.

    Loads one symbol at a time, filters to time_bin immediately to keep
    memory usage low. Prefers monthly expiries (3rd Friday) over weeklies.
    """
    ac = _get_arctic_connection()
    lib = ac.get_library("merged")

    all_symbols = lib.list_symbols()
    print(f"  Available symbols ({len(all_symbols)}): {sorted(all_symbols)[:10]}...")

    if expiry_symbols is None:
        # Prefer monthly expiries (typically 3rd Friday — days 15-21)
        # These have the most strikes and liquidity
        monthly = []
        weekly = []
        for sym in sorted(all_symbols):
            try:
                dt = pd.Timestamp(sym)
                if dt.day >= 15 and dt.day <= 21:
                    monthly.append(sym)
                else:
                    weekly.append(sym)
            except Exception:
                weekly.append(sym)
        expiry_symbols = (monthly + weekly)[:max_symbols]
        print(f"  Selected {len(expiry_symbols)} symbols: {expiry_symbols}")

    # Discover time_bin from first symbol if not provided
    if time_bin is None:
        print("  Discovering last time_bin...")
        discovered = _discover_time_bin(lib, expiry_symbols[0])
        if discovered is not None:
            time_bin = discovered
            print(f"  Using time_bin={time_bin}")
        else:
            print("  WARNING: Could not discover time_bin, will load all data")

    frames = []
    tb = pd.Timestamp(time_bin) if time_bin is not None else None
    for sym in expiry_symbols:
        try:
            # Try ArcticDB query filter to avoid loading full symbol
            if tb is not None:
                try:
                    from arcticdb import QueryBuilder
                    q = QueryBuilder()
                    q = q[q["time_bin"] == str(tb)]
                    df = lib.read(sym, query_builder=q).data
                except Exception:
                    # Fallback: load full then filter in Python
                    df = lib.read(sym).data
                    if "time_bin" in df.columns:
                        if not pd.api.types.is_datetime64_any_dtype(df["time_bin"]):
                            df["time_bin"] = pd.to_datetime(df["time_bin"])
                        df = df[df["time_bin"] == tb]
            else:
                df = lib.read(sym).data

            if df is None or df.empty:
                print(f"    {sym}: no data at this time_bin")
                continue
            frames.append(df)
            print(f"    {sym}: {len(df)} rows")
        except Exception as e:
            print(f"    {sym}: FAILED — {e}")
            continue

    if not frames:
        raise ValueError("No data found in merged library for the selected time_bin")

    data = pd.concat(frames, ignore_index=True)
    return data


def run_market(time_bin=None, expiry_symbols=None):
    """
    Fit cash-domain SANOS to real American option data from ArcticDB.
    """
    print("=" * 60)
    print("CASH-DOMAIN SANOS: Real Market Data")
    print("=" * 60)

    print("\n[1/3] Loading snapshot from ArcticDB...")
    snapshot = load_snapshot(expiry_symbols=expiry_symbols, time_bin=time_bin)
    expiry_col = "expiry_date" if "expiry_date" in snapshot.columns else "expiry"
    n_expiries = snapshot[expiry_col].nunique()
    print(f"  {len(snapshot)} rows, {snapshot['strike'].nunique()} strikes, "
          f"{n_expiries} expiries")

    # Split calls and puts
    is_call = snapshot["cp"].astype(str).str.lower() == "c"
    calls_df = snapshot[is_call].copy()
    puts_df = snapshot[~is_call].copy()

    # 2. Fit American calls
    print("\n[2/3] Fitting American calls (cash domain, linear)...")
    call_result = fit_cash_surface(
        calls_df, option_type="call", vol_fac=0, method="global",
    )

    # 3. Fit American puts
    print("\n[3/3] Fitting American puts (cash domain, linear)...")
    put_result = fit_cash_surface(
        puts_df, option_type="put", vol_fac=0, method="global",
    )

    return {"call": call_result, "put": put_result, "snapshot": snapshot}


def run_comparison(time_bin=None, expiry_symbols=None):
    """
    Compare cash-domain SANOS vs EEP-corrected pure-domain SANOS.
    """
    print("=" * 60)
    print("COMPARISON: Cash-Domain vs EEP-Corrected Pure-Domain")
    print("=" * 60)

    print("\nLoading snapshot...")
    snapshot = load_snapshot(expiry_symbols=expiry_symbols, time_bin=time_bin)

    # --- Cash-domain SANOS (calls) ---
    print("\n--- Cash-Domain SANOS (calls, linear) ---")
    is_call = snapshot["cp"].astype(str).str.lower() == "c"
    cash_result = fit_cash_surface(
        snapshot[is_call].copy(), option_type="call", vol_fac=0, method="global",
    )

    # --- EEP-corrected pure-domain (BAW) ---
    print("\n--- EEP-Corrected Pure-Domain (BAW, vol_fac=0.5) ---")
    from american_adjustments import american_to_european as ate
    snap_baw = _apply_eep_correction(snapshot, method="baw")
    pure_expiry_data = _build_pure_domain_from_corrected(snap_baw)
    pure_surface = _fit_and_report(pure_expiry_data, vol_fac=0.5, label="BAW pure")

    # Summary
    print("\n" + "=" * 60)
    print("COMPARISON SUMMARY")
    print("=" * 60)
    print(f"{'Method':<25} {'BA L1':>10} {'BA max':>10}")
    print("-" * 47)

    if cash_result["surface"] is not None:
        s = cash_result["surface"].stats
        print(f"{'Cash-domain (linear)':<25} {s.bid_ask_err.l1:>10.6f} {s.bid_ask_err.max:>10.6f}")

    if pure_surface is not None:
        s = pure_surface.stats
        print(f"{'BAW pure (vol_fac=0.5)':<25} {s.bid_ask_err.l1:>10.6f} {s.bid_ask_err.max:>10.6f}")

    return {"cash": cash_result, "pure": pure_surface}


def _apply_eep_correction(snapshot, method="baw"):
    """Apply EEP correction (same logic as before, inlined)."""
    df = snapshot.copy()
    is_call = df["cp"].astype(str).str.lower().values == "c"

    eu_bids, eep_bids, _ = american_to_european(
        df["bid_price"].values, df["spot"].values, df["strike"].values,
        df["t"].values, RISK_FREE, DIVIDEND_RATE, is_call, method=method,
    )
    eu_asks, eep_asks, _ = american_to_european(
        df["ask_price"].values, df["spot"].values, df["strike"].values,
        df["t"].values, RISK_FREE, DIVIDEND_RATE, is_call, method=method,
    )

    df["eu_bid"] = eu_bids
    df["eu_ask"] = eu_asks
    df["eu_mid"] = 0.5 * (eu_bids + eu_asks)

    expiry_col = "expiry_date" if "expiry_date" in df.columns else "expiry"
    eu_calls = df[is_call].groupby([expiry_col, "strike"]).agg(
        eu_call_mid=("eu_mid", "median"), t=("t", "median")).reset_index()
    eu_puts = df[~is_call].groupby([expiry_col, "strike"]).agg(
        eu_put_mid=("eu_mid", "median")).reset_index()

    pairs = eu_calls.merge(eu_puts, on=[expiry_col, "strike"], how="inner")
    if not pairs.empty:
        pairs["eu_forward"] = (
            pairs["strike"]
            + np.exp(RISK_FREE * pairs["t"]) * (pairs["eu_call_mid"] - pairs["eu_put_mid"])
        )
        fwd_by_expiry = pairs.groupby(expiry_col)["eu_forward"].median().to_dict()
        df["eu_forward"] = df[expiry_col].map(fwd_by_expiry)
    else:
        df["eu_forward"] = df.get("implied_forward", df["spot"])

    return df


def _build_pure_domain_from_corrected(df):
    """Build ExpiryData from EEP-corrected data (pure domain)."""
    df = df.copy()
    df = df[df["t"].notna() & (df["t"] > 0)]
    df = df[df["eu_bid"].notna() & df["eu_ask"].notna()]
    df = df[df["eu_forward"].notna() & (df["eu_forward"] > 0)]

    expiry_col = "expiry_date" if "expiry_date" in df.columns else "expiry"
    F_vals = df["eu_forward"]
    is_call = df["cp"].astype(str).str.lower() == "c"
    otm_mask = ((is_call) & (df["strike"] >= F_vals)) | ((~is_call) & (df["strike"] < F_vals))
    df = df[otm_mask]

    expiry_data = []
    for expiry_val, edf in df.groupby(expiry_col):
        F = edf["eu_forward"].median()
        T = edf["t"].median()
        DF = np.exp(-RISK_FREE * T)
        sqrtT = math.sqrt(T)

        calls = edf[edf["cp"].astype(str).str.lower() == "c"]
        puts = edf[edf["cp"].astype(str).str.lower() == "p"]

        call_agg = calls.groupby("strike").agg(bid=("eu_bid", "median"), ask=("eu_ask", "median"))
        put_agg = puts.groupby("strike").agg(bid=("eu_bid", "median"), ask=("eu_ask", "median"))

        if not put_agg.empty:
            put_strikes = put_agg.index.values
            parity_offset = F * DF - put_strikes * DF
            put_as_call = pd.DataFrame({
                "bid": put_agg["bid"].values + parity_offset,
                "ask": put_agg["ask"].values + parity_offset,
            }, index=put_strikes)
        else:
            put_as_call = pd.DataFrame(columns=["bid", "ask"])

        combined = pd.concat([put_as_call, call_agg]).sort_index()
        combined = combined[~combined.index.duplicated(keep="first")].sort_index()

        strikes_raw = combined.index.values.astype(np.float64)
        bids_raw = combined["bid"].values.astype(np.float64)
        asks_raw = combined["ask"].values.astype(np.float64)

        pure_strikes = strikes_raw / F
        pure_bids = bids_raw / (F * DF)
        pure_asks = asks_raw / (F * DF)

        if len(pure_strikes) < 2 or pure_strikes[0] >= 1.0 or pure_strikes[-1] <= 1.0:
            continue

        valid = (pure_bids > 0) & (pure_asks > pure_bids) & (pure_asks < 1.0)
        intrinsic = np.maximum(1.0 - pure_strikes, 0.0)
        valid &= (pure_bids >= intrinsic - 1e-6)

        pure_strikes = pure_strikes[valid]
        pure_bids = pure_bids[valid]
        pure_asks = pure_asks[valid]

        if len(pure_strikes) < 5 or pure_strikes[0] >= 1.0 or pure_strikes[-1] <= 1.0:
            continue

        dte = int(round(T * 365.25))
        try:
            ed = ExpiryData(
                label=str(dte), strikes=pure_strikes, bids=pure_bids,
                asks=pure_asks, sqrtT=sqrtT, eps=1e-6,
            )
            expiry_data.append((T, ed))
        except Exception as e:
            print(f"  Skipping {expiry_val}: {e}")

    expiry_data.sort(key=lambda x: x[0])
    return [ed for _, ed in expiry_data]


# ---------------------------------------------------------------------------
# Entry points
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys

    mode = sys.argv[1] if len(sys.argv) > 1 else "simulation"

    if mode == "simulation":
        results = run_simulation()
    elif mode == "market":
        results = run_market()
    elif mode == "comparison":
        results = run_comparison()
    else:
        print(f"Unknown mode '{mode}'. Use: simulation, market, comparison")
        sys.exit(1)
