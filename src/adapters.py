"""Universal Zero-PII transaction adapters for multi-country post-opening fraud datasets.

Unifies:
- IBM AML (HI-Small_Trans.csv / LI-Small_Trans.csv)
- E.SUN AI CUP 2025 Taiwan Warning Accounts (acct_transaction.csv + acct_alert.csv)
- RBIH NFPC India Money Mule Challenge (transactions.csv + train_labels.csv)

Into a single canonical 6-column transaction schema:
  from_acct (str), to_acct (str), timestamp (datetime64[ns]),
  amount (float64), channel (str), is_illicit (int8)
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd

UNIVERSAL_COLUMNS = [
    "from_acct",
    "to_acct",
    "timestamp",
    "amount",
    "channel",
    "is_illicit",
]


def load_ibm_aml(
    csv_path: str | Path,
    nrows: int | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    """Load Kaggle IBM AML (`HI-Small_Trans.csv`) into universal schema.

    Note: IBM AML has duplicate column name `Account` (sender) and `Account.1` (receiver).
    We prefix accounts with bank code (`{bank}:{acct}`) to prevent cross-bank ID collision.
    """
    csv_path = Path(csv_path)
    if not csv_path.is_file():
        raise FileNotFoundError(
            f"找不到 IBM AML 資料檔：{csv_path}\n"
            "請從 Kaggle 下載 HI-Small_Trans.csv 並放入 data/raw/ 資料夾。"
        )

    usecols = [
        "Timestamp",
        "From Bank",
        "Account",
        "To Bank",
        "Account.1",
        "Amount Paid",
        "Payment Currency",
        "Payment Format",
        "Is Laundering",
    ]
    df = pd.read_csv(
        csv_path,
        usecols=usecols,
        nrows=nrows,
        dtype={
            "From Bank": "string",
            "Account": "string",
            "To Bank": "string",
            "Account.1": "string",
            "Payment Currency": "string",
            "Payment Format": "string",
            "Amount Paid": "float64",
            "Is Laundering": "int8",
        },
    )

    out = pd.DataFrame(
        {
            "from_acct": df["From Bank"].str.cat(df["Account"], sep=":"),
            "to_acct": df["To Bank"].str.cat(df["Account.1"], sep=":"),
            "timestamp": pd.to_datetime(df["Timestamp"], format="mixed", errors="coerce"),
            "amount": df["Amount Paid"].astype("float64"),
            "channel": df["Payment Format"].fillna("UNKNOWN").astype("string"),
            "is_illicit": df["Is Laundering"].astype("int8"),
        }
    )
    out = out.dropna(subset=["timestamp", "from_acct", "to_acct", "amount"]).reset_index(drop=True)
    return out, None


def load_esun_aicup2025(
    tx_csv: str | Path,
    alert_csv: str | Path | None = None,
    nrows: int | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    """Load Taiwan E.SUN AI CUP 2025 (`acct_transaction.csv` + `acct_alert.csv`).

    Handles flexible column naming from official T-Brain releases.
    """
    tx_path = Path(tx_csv)
    if not tx_path.is_file():
        raise FileNotFoundError(f"找不到玉山交易檔：{tx_path}")

    df = pd.read_csv(tx_path, nrows=nrows)
    cols = {c.lower(): c for c in df.columns}

    from_col = cols.get("from_acct") or cols.get("from_account") or list(df.columns)[0]
    to_col = cols.get("to_acct") or cols.get("to_account") or list(df.columns)[1]
    amt_col = cols.get("txn_amt") or cols.get("amount") or cols.get("amt")
    ch_col = cols.get("channel_type") or cols.get("currency_type") or cols.get("channel")

    if "txn_date" in cols and "txn_time" in cols:
        base_dt = pd.Timestamp("2025-01-01")
        days = pd.to_timedelta(pd.to_numeric(df[cols["txn_date"]], errors="coerce").fillna(0), unit="D")
        ts = base_dt + days + pd.to_timedelta(df[cols["txn_time"]].astype(str), errors="coerce").fillna(pd.Timedelta(0))
    elif "timestamp" in cols:
        ts = pd.to_datetime(df[cols["timestamp"]], errors="coerce")
    else:
        ts = pd.date_range("2025-01-01", periods=len(df), freq="min")

    out = pd.DataFrame(
        {
            "from_acct": df[from_col].astype("string"),
            "to_acct": df[to_col].astype("string"),
            "timestamp": ts,
            "amount": pd.to_numeric(df[amt_col], errors="coerce").fillna(0.0).astype("float64")
            if amt_col
            else np.zeros(len(df), dtype="float64"),
            "channel": df[ch_col].astype("string") if ch_col else pd.Series("BANK", index=df.index, dtype="string"),
            "is_illicit": np.zeros(len(df), dtype="int8"),
        }
    )

    alert_labels = None
    if alert_csv is not None and Path(alert_csv).is_file():
        adf = pd.read_csv(alert_csv)
        acols = {c.lower(): c for c in adf.columns}
        acct_col = acols.get("acct") or acols.get("account_id") or list(adf.columns)[0]
        alert_labels = pd.DataFrame(
            {
                "account_id": adf[acct_col].astype("string"),
                "is_mule": np.ones(len(adf), dtype="int8"),
            }
        ).drop_duplicates("account_id")

    return out.dropna(subset=["timestamp"]).reset_index(drop=True), alert_labels


def load_rbih_nfpc(
    tx_csv: str | Path,
    labels_csv: str | Path | None = None,
    nrows: int | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    """Load India RBIH NFPC (CSV or Parquet directory/file + train_labels) into universal schema.

    Supports official multi-part Parquet format (`part_*.parquet` + `train_labels.parquet`),
    mapping `txn_type == 'D'` (Debit/Outflow) and `'C'` (Credit/Inflow) into `(from_acct, to_acct)`
    and strictly enforcing `timestamp < mule_flag_date` when flag dates exist (zero post-freeze leakage).
    """
    tx_path = Path(tx_csv)
    if not tx_path.exists():
        raise FileNotFoundError(f"找不到 RBIH NFPC 交易資料：{tx_path}")

    acct_labels = None
    flag_dates: dict[str, pd.Timestamp] = {}
    labeled_ids: set[str] | None = None
    if labels_csv is not None and Path(labels_csv).is_file():
        lp = Path(labels_csv)
        ldf = pd.read_parquet(lp) if lp.suffix.lower() == ".parquet" else pd.read_csv(lp)
        lcols = {c.lower(): c for c in ldf.columns}
        aid = lcols.get("account_id") or list(ldf.columns)[0]
        lbl = lcols.get("is_mule") or list(ldf.columns)[-1]
        acct_labels = pd.DataFrame(
            {
                "account_id": ldf[aid].astype("string"),
                "is_mule": pd.to_numeric(ldf[lbl], errors="coerce").fillna(0).astype("int8"),
            }
        ).drop_duplicates("account_id")
        labeled_ids = set(acct_labels["account_id"].tolist())
        if "mule_flag_date" in lcols:
            fd_series = pd.to_datetime(ldf[lcols["mule_flag_date"]], errors="coerce")
            for a_val, dt_val in zip(ldf[aid].astype(str), fd_series):
                if pd.notna(dt_val):
                    flag_dates[a_val] = dt_val

    if tx_path.is_dir():
        parts = sorted(tx_path.glob("part_*.parquet"))
        if not parts:
            parts = sorted(tx_path.glob("*.parquet"))
        dfs = []
        for p in parts:
            d = pd.read_parquet(p, columns=["account_id", "transaction_timestamp", "channel", "amount", "txn_type", "counterparty_id"])
            if labeled_ids is not None:
                d = d[d["account_id"].isin(labeled_ids)]
            dfs.append(d)
        df = pd.concat(dfs, ignore_index=True)
    elif tx_path.suffix.lower() == ".parquet":
        df = pd.read_parquet(tx_path)
    else:
        df = pd.read_csv(tx_path, nrows=nrows)

    cols = {c.lower(): c for c in df.columns}
    ts_col = cols.get("transaction_timestamp") or cols.get("timestamp") or cols.get("date")
    amt_col = cols.get("amount") or cols.get("transaction_amount")
    ch_col = cols.get("channel") or cols.get("mode")

    ts = pd.to_datetime(df[ts_col], errors="coerce") if ts_col else pd.Series(pd.Timestamp("2025-01-01"), index=df.index)

    # Strictly filter out any post-flag transactions for labeled mule accounts (zero leakage)
    if flag_dates and "account_id" in cols:
        cutoffs = df[cols["account_id"]].astype(str).map(flag_dates)
        keep_mask = cutoffs.isna() | (ts < cutoffs)
        df = df[keep_mask].reset_index(drop=True)
        ts = ts[keep_mask].reset_index(drop=True)

    if "txn_type" in cols and "account_id" in cols and "counterparty_id" in cols:
        is_debit = df[cols["txn_type"]].astype(str).str.upper() == "D"
        acct_s = df[cols["account_id"]].astype("string")
        cp_s = df[cols["counterparty_id"]].astype("string")
        from_s = acct_s.where(is_debit, cp_s)
        to_s = cp_s.where(is_debit, acct_s)
    else:
        from_col = cols.get("from_account") or cols.get("account_id") or list(df.columns)[0]
        to_col = cols.get("to_account") or cols.get("counterparty_id") or list(df.columns)[1]
        from_s = df[from_col].astype("string")
        to_s = df[to_col].astype("string")

    out = pd.DataFrame(
        {
            "from_acct": from_s,
            "to_acct": to_s,
            "timestamp": ts,
            "amount": pd.to_numeric(df[amt_col], errors="coerce").fillna(0.0).abs().astype("float64")
            if amt_col
            else np.zeros(len(df), dtype="float64"),
            "channel": df[ch_col].astype("string") if ch_col else pd.Series("UPI", index=df.index, dtype="string"),
            "is_illicit": np.zeros(len(df), dtype="int8"),
        }
    )

    return out.dropna(subset=["timestamp"]).reset_index(drop=True), acct_labels


def load_dataset(
    source: Literal["ibm_aml", "esun_aicup2025", "rbih_nfpc"],
    tx_path: str | Path,
    label_path: str | Path | None = None,
    nrows: int | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    """Unified dispatcher returning (universal_tx_df, optional_account_labels_df)."""
    if source == "ibm_aml":
        return load_ibm_aml(tx_path, nrows=nrows)
    if source == "esun_aicup2025":
        return load_esun_aicup2025(tx_path, label_path, nrows=nrows)
    if source == "rbih_nfpc":
        return load_rbih_nfpc(tx_path, label_path, nrows=nrows)
    raise ValueError(f"不支援的資料來源：{source}")
