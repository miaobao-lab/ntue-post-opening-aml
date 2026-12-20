"""Zero-PII Post-Opening Account Behavioral & 1-Hop Graph Feature Engineering (v2.2).

Computes window-normalized, dual-role account behavioral & unsupervised graph topology
signatures strictly inside a given observation window (zero future leakage, zero PII):
  1. Mule / Laundering Conduit Signals (詐騙收款人頭戶特徵):
     - Window-normalized tx rates, fan-in / fan-out degree rates
     - Pass-through ratio & closeness (fast in-and-out turnover)
     - 1-hop unsupervised graph neighborhood stats (neighbor fan-in / fan-out degree)
     - 1-hour burst concentration (rapid pass-through clustering)
     - Cross-bank transfer ratio & payment channel mix + in/out channel mismatch
     - Structured/round amount ratio, nighttime ratio, small probe deposit ratio
  2. Potential Victim Outflow Signals (疑似被害異常流出特徵):
     - Net outflow dominance ((out_sum - in_sum) / (out_sum + in_sum) -> +1.0)
     - Late-window outflow spike vs. early-window baseline
     - High single-transfer drain magnitude & cross-bank electronic outflow
"""

from __future__ import annotations

import numpy as np
import pandas as pd

FEATURE_COLUMNS = [
    "tx_per_window_day",
    "in_tx_per_day",
    "out_tx_per_day",
    "in_sum_log_per_day",
    "out_sum_log_per_day",
    "in_mean_log",
    "out_mean_log",
    "out_max_log",
    "in_degree_per_day",
    "out_degree_per_day",
    "in_out_degree_ratio",
    "pass_through_ratio",
    "pass_through_closeness",
    "net_outflow_ratio",
    "large_single_out_ratio",
    "night_tx_ratio",
    "small_probe_in_ratio",
    "cross_bank_ratio",
    "elec_transfer_ratio",
    "cash_ratio",
    "card_ratio",
    "crypto_ratio",
    "channel_diversity",
    "in_out_channel_mismatch",
    "round_amount_ratio",
    "burst_1h_ratio",
    "in_nbr_mean_out_deg_log",
    "out_nbr_mean_in_deg_log",
    "active_hours_ratio",
    "tx_per_active_day",
    "late_outflow_spike",
    "self_loop_ratio",
]


def _extract_bank_prefix(series: pd.Series) -> pd.Series:
    """Extract bank code before ':' if present (e.g., '070:100428A08' -> '070')."""
    s = series.astype("string")
    has_colon = s.str.contains(":", regex=False, na=False)
    if not has_colon.any():
        return pd.Series("", index=series.index, dtype="string")
    return s.str.split(":", n=1).str[0].fillna("")


def extract_account_features(
    tx_df: pd.DataFrame,
    small_probe_quantile: float = 0.15,
) -> pd.DataFrame:
    """Aggregate transaction-level universal DataFrame into window-normalized account features."""
    if tx_df.empty:
        return pd.DataFrame(columns=["account_id", *FEATURE_COLUMNS])

    df = tx_df.copy()
    # Use robust [p02, p98] span so sparse tail stragglers do not distort daily rates
    t_low = df["timestamp"].quantile(0.02)
    t_high = df["timestamp"].quantile(0.98)
    window_hours = max(float((t_high - t_low).total_seconds() / 3600.0), 1.0)
    window_days = max(window_hours / 24.0, 0.25)
    t_mid = t_low + (t_high - t_low) / 2

    hour = df["timestamp"].dt.hour
    df["is_night"] = ((hour >= 0) & (hour <= 5)).astype("int8")
    df["is_self"] = (df["from_acct"] == df["to_acct"]).astype("int8")
    df["is_late"] = (df["timestamp"] >= t_mid).astype("int8")
    df["hour_bucket"] = df["timestamp"].dt.floor("h")

    # Round/structured amount indicator (divisible by 100 or exact integer >= 1000)
    amt_arr = df["amount"].to_numpy(dtype="float64")
    df["is_round_amt"] = ((amt_arr >= 100.0) & (np.abs(amt_arr - np.round(amt_arr / 100.0) * 100.0) < 1e-3)).astype("int8")

    # Cross-bank signal (when bank prefix is encoded as 'bank:acct')
    from_bank = _extract_bank_prefix(df["from_acct"])
    to_bank = _extract_bank_prefix(df["to_acct"])
    df["is_cross_bank"] = ((from_bank != "") & (from_bank != to_bank)).astype("int8")

    # Generic payment channel flags (works across IBM AML, E.SUN, RBIH)
    ch_low = df["channel"].astype("string").str.lower().fillna("")
    df["is_elec"] = ch_low.isin(
        ["ach", "upi", "upc", "upd", "ipm", "ntd", "ftd", "rcd", "p2a", "transfer", "osko", "npp", "neft", "rtgs", "imps", "bank"]
    ).astype("int8")
    df["is_cash"] = ch_low.str.contains("cash", regex=False, na=False).astype("int8")
    df["is_card"] = ch_low.str.contains("card", regex=False, na=False).astype("int8")
    df["is_crypto"] = ch_low.str.contains("bitcoin|crypto|btc|usdt", regex=True, na=False).astype("int8")

    # Small probe deposit threshold strictly within current window
    pos_amts = df["amount"][df["amount"] > 0]
    probe_thr = float(pos_amts.quantile(small_probe_quantile)) if len(pos_amts) > 0 else 100.0
    df["is_small_probe"] = (df["amount"] <= probe_thr).astype("int8")

    # --- Outgoing side ---
    out_agg = (
        df.groupby("from_acct", sort=False)
        .agg(
            out_tx_count=("amount", "size"),
            out_sum=("amount", "sum"),
            out_mean=("amount", "mean"),
            out_max=("amount", "max"),
            out_degree=("to_acct", "nunique"),
            out_night=("is_night", "sum"),
            out_cross_bank=("is_cross_bank", "sum"),
            out_elec=("is_elec", "sum"),
            out_cash=("is_cash", "sum"),
            out_card=("is_card", "sum"),
            out_crypto=("is_crypto", "sum"),
            out_round=("is_round_amt", "sum"),
            out_channels=("channel", "nunique"),
            out_tmin=("timestamp", "min"),
            out_tmax=("timestamp", "max"),
            self_loop_count=("is_self", "sum"),
        )
        .rename_axis("account_id")
    )

    late_out = df[df["is_late"] == 1].groupby("from_acct", sort=False)["amount"].sum().rename("late_out_sum")
    early_out = df[df["is_late"] == 0].groupby("from_acct", sort=False)["amount"].sum().rename("early_out_sum")
    out_agg = out_agg.join(late_out, how="left").join(early_out, how="left")

    # --- Incoming side ---
    in_agg = (
        df.groupby("to_acct", sort=False)
        .agg(
            in_tx_count=("amount", "size"),
            in_sum=("amount", "sum"),
            in_mean=("amount", "mean"),
            in_degree=("from_acct", "nunique"),
            in_night=("is_night", "sum"),
            in_cross_bank=("is_cross_bank", "sum"),
            in_elec=("is_elec", "sum"),
            in_cash=("is_cash", "sum"),
            in_card=("is_card", "sum"),
            in_crypto=("is_crypto", "sum"),
            in_round=("is_round_amt", "sum"),
            in_small_probe=("is_small_probe", "sum"),
            in_channels=("channel", "nunique"),
            in_tmin=("timestamp", "min"),
            in_tmax=("timestamp", "max"),
        )
        .rename_axis("account_id")
    )

    # --- 1-Hop Unsupervised Graph Neighborhood Topology (zero label leakage) ---
    # Sender's out-degree mapped to each receiver, and receiver's in-degree mapped to each sender
    sender_out_deg = out_agg["out_degree"]
    recv_in_deg = in_agg["in_degree"]
    df["_src_out_deg"] = df["from_acct"].map(sender_out_deg).fillna(1.0).astype("float32")
    df["_dst_in_deg"] = df["to_acct"].map(recv_in_deg).fillna(1.0).astype("float32")
    in_nbr_out_deg = df.groupby("to_acct", sort=False)["_src_out_deg"].mean().rename("in_nbr_mean_out_deg")
    out_nbr_in_deg = df.groupby("from_acct", sort=False)["_dst_in_deg"].mean().rename("out_nbr_mean_in_deg")

    # --- 1-Hour Burst Concentration (max tx in a single hour / total tx) ---
    out_burst = df.groupby(["from_acct", "hour_bucket"], sort=False).size().groupby(level=0).max().rename("out_burst_max")
    in_burst = df.groupby(["to_acct", "hour_bucket"], sort=False).size().groupby(level=0).max().rename("in_burst_max")

    acct = (
        out_agg.join(in_agg, how="outer")
        .join(in_nbr_out_deg, how="left")
        .join(out_nbr_in_deg, how="left")
        .join(out_burst, how="left")
        .join(in_burst, how="left")
    )
    zero_cols = [
        "out_tx_count", "out_sum", "out_mean", "out_max", "out_degree",
        "out_night", "out_cross_bank", "out_elec", "out_cash", "out_card",
        "out_crypto", "out_round", "out_channels", "self_loop_count",
        "late_out_sum", "early_out_sum",
        "in_tx_count", "in_sum", "in_mean", "in_degree",
        "in_night", "in_cross_bank", "in_elec", "in_cash", "in_card",
        "in_crypto", "in_round", "in_small_probe", "in_channels",
        "in_nbr_mean_out_deg", "out_nbr_mean_in_deg", "out_burst_max", "in_burst_max",
    ]
    for col in zero_cols:
        acct[col] = acct[col].fillna(0.0)

    tx_total = np.maximum(acct["in_tx_count"] + acct["out_tx_count"], 1.0)
    total_vol = acct["in_sum"] + acct["out_sum"]

    tmin = acct[["out_tmin", "in_tmin"]].min(axis=1)
    tmax = acct[["out_tmax", "in_tmax"]].max(axis=1)
    span_hours = ((tmax - tmin).dt.total_seconds() / 3600.0).fillna(0.0).clip(lower=0.0)
    active_days = np.maximum(span_hours / 24.0, 0.25)

    pass_through = np.where(
        acct["in_sum"] > 0,
        np.clip(acct["out_sum"] / (acct["in_sum"] + 1e-6), 0.0, 5.0),
        0.0,
    )
    pass_through_close = np.where(
        (acct["in_sum"] > 0) & (acct["out_sum"] > 0),
        np.exp(-np.abs(np.log1p(acct["out_sum"]) - np.log1p(acct["in_sum"]))),
        0.0,
    )

    # Channel mismatch: absolute difference between incoming & outgoing electronic transfer share
    in_elec_share = acct["in_elec"] / np.maximum(acct["in_tx_count"], 1.0)
    out_elec_share = acct["out_elec"] / np.maximum(acct["out_tx_count"], 1.0)
    both_sides = ((acct["in_tx_count"] > 0) & (acct["out_tx_count"] > 0)).astype("float64")
    in_out_ch_mismatch = both_sides * np.abs(in_elec_share - out_elec_share)

    burst_max = np.maximum(acct["out_burst_max"], acct["in_burst_max"])

    features = pd.DataFrame(
        {
            "account_id": acct.index.astype("string"),
            "tx_per_window_day": ((acct["in_tx_count"] + acct["out_tx_count"]) / window_days).astype("float64"),
            "in_tx_per_day": (acct["in_tx_count"] / window_days).astype("float64"),
            "out_tx_per_day": (acct["out_tx_count"] / window_days).astype("float64"),
            "in_sum_log_per_day": np.log1p(np.clip(acct["in_sum"] / window_days, 0.0, None)),
            "out_sum_log_per_day": np.log1p(np.clip(acct["out_sum"] / window_days, 0.0, None)),
            "in_mean_log": np.log1p(np.clip(acct["in_mean"], 0.0, None)),
            "out_mean_log": np.log1p(np.clip(acct["out_mean"], 0.0, None)),
            "out_max_log": np.log1p(np.clip(acct["out_max"], 0.0, None)),
            "in_degree_per_day": (acct["in_degree"] / window_days).astype("float64"),
            "out_degree_per_day": (acct["out_degree"] / window_days).astype("float64"),
            "in_out_degree_ratio": (acct["in_degree"] + 1.0) / (acct["out_degree"] + 1.0),
            "pass_through_ratio": pass_through.astype("float64"),
            "pass_through_closeness": pass_through_close.astype("float64"),
            "net_outflow_ratio": (acct["out_sum"] - acct["in_sum"]) / (total_vol + 1e-6),
            "large_single_out_ratio": np.where(
                acct["out_sum"] > 0,
                acct["out_max"] / (acct["out_sum"] + 1e-6),
                0.0,
            ),
            "night_tx_ratio": (acct["in_night"] + acct["out_night"]) / tx_total,
            "small_probe_in_ratio": acct["in_small_probe"] / np.maximum(acct["in_tx_count"], 1.0),
            "cross_bank_ratio": (acct["in_cross_bank"] + acct["out_cross_bank"]) / tx_total,
            "elec_transfer_ratio": (acct["in_elec"] + acct["out_elec"]) / tx_total,
            "cash_ratio": (acct["in_cash"] + acct["out_cash"]) / tx_total,
            "card_ratio": (acct["in_card"] + acct["out_card"]) / tx_total,
            "crypto_ratio": (acct["in_crypto"] + acct["out_crypto"]) / tx_total,
            "channel_diversity": np.maximum(acct["in_channels"], acct["out_channels"]).astype("float64"),
            "in_out_channel_mismatch": in_out_ch_mismatch.astype("float64"),
            "round_amount_ratio": (acct["in_round"] + acct["out_round"]) / tx_total,
            "burst_1h_ratio": np.clip(burst_max / tx_total, 0.0, 1.0).astype("float64"),
            "in_nbr_mean_out_deg_log": np.log1p(np.clip(acct["in_nbr_mean_out_deg"], 0.0, None)),
            "out_nbr_mean_in_deg_log": np.log1p(np.clip(acct["out_nbr_mean_in_deg"], 0.0, None)),
            "active_hours_ratio": np.clip(span_hours / window_hours, 0.0, 1.0).astype("float64"),
            "tx_per_active_day": ((acct["in_tx_count"] + acct["out_tx_count"]) / active_days).astype("float64"),
            "late_outflow_spike": np.log1p(acct["late_out_sum"]) - np.log1p(acct["early_out_sum"]),
            "self_loop_ratio": acct["self_loop_count"] / tx_total,
        }
    ).reset_index(drop=True)

    return features


def build_ibm_account_labels(tx_df: pd.DataFrame) -> pd.DataFrame:
    """Derive Account-Level labels from IBM AML transaction flags."""
    illicit = tx_df[tx_df["is_illicit"] == 1]
    in_ill = illicit.groupby("to_acct", sort=False).size().rename("illicit_in_cnt")
    out_ill = illicit.groupby("from_acct", sort=False).size().rename("illicit_out_cnt")

    all_accts = pd.Index(
        pd.concat([tx_df["from_acct"], tx_df["to_acct"]], ignore_index=True).unique(),
        name="account_id",
    )
    lbl = pd.DataFrame(index=all_accts).join(in_ill, how="left").join(out_ill, how="left").fillna(0)
    lbl["illicit_in_cnt"] = lbl["illicit_in_cnt"].astype("int32")
    lbl["illicit_out_cnt"] = lbl["illicit_out_cnt"].astype("int32")
    lbl["is_mule"] = ((lbl["illicit_in_cnt"] + lbl["illicit_out_cnt"]) > 0).astype("int8")
    return lbl.reset_index()


def compute_victim_outflow_risk(
    features_df: pd.DataFrame,
    out_mag_ref_p75: float | None = None,
) -> np.ndarray:
    """Compute interpretable 0-1 Potential Victim Outflow Risk score.

    Captures accounts exhibiting sudden one-way fund drain (high net outflow dominance,
    sudden late-window outflow surge, high transfer magnitude relative to training p75,
    and cross-bank electronic transfer), distinct from two-way high-throughput mule conduits.
    """
    net_out = np.clip(features_df["net_outflow_ratio"].to_numpy(), 0.0, 1.0)
    spike = 1.0 / (1.0 + np.exp(-0.45 * (features_df["late_outflow_spike"].to_numpy() - 4.0)))
    out_mag = features_df["out_max_log"].to_numpy()
    if out_mag_ref_p75 is not None:
        p75 = float(out_mag_ref_p75)
    else:
        p75 = float(np.percentile(out_mag[out_mag > 0], 75)) if np.any(out_mag > 0) else 8.0
    mag_factor = 1.0 / (1.0 + np.exp(-0.6 * (out_mag - p75)))
    cross_elec = 0.5 * features_df["cross_bank_ratio"].to_numpy() + 0.5 * features_df["elec_transfer_ratio"].to_numpy()
    has_out = (features_df["out_tx_per_day"].to_numpy() > 0).astype("float64")

    raw = has_out * (0.30 * net_out + 0.30 * spike + 0.25 * mag_factor + 0.15 * cross_elec)
    return np.clip(raw, 0.0, 1.0)
