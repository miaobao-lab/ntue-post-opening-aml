"""End-to-end verification & security tests for Phase 2 Universal Post-Opening AML Pipeline."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from src.account_features import FEATURE_COLUMNS, compute_victim_outflow_risk, extract_account_features
from src.inference import PostOpeningAMLEngine
from src.train_pipeline import run_training
from verify_cases import verify_all_cases

ROOT_DIR = Path(__file__).resolve().parent.parent


def _make_synthetic_ibm_csv(path, n_rows: int = 3000) -> None:
    rng = np.random.default_rng(42)
    base = pd.Timestamp("2022-09-01 00:00:00")
    ts = [base + pd.Timedelta(minutes=int(m)) for m in np.sort(rng.integers(0, 14400, size=n_rows))]

    normal_accts = [f"N{i:04d}" for i in range(180)]
    mule_accts = [f"M{i:03d}" for i in range(15)]
    victim_accts = [f"V{i:03d}" for i in range(10)]

    rows = []
    for idx, t in enumerate(ts):
        if idx % 20 == 0:
            m = mule_accts[idx % len(mule_accts)]
            src = normal_accts[int(rng.integers(0, len(normal_accts)))]
            dst = mule_accts[(idx + 1) % len(mule_accts)]
            amt = float(rng.uniform(5000, 15000))
            rows.append([t.strftime("%Y/%m/%d %H:%M"), "10", src, "20", m, amt, "USD", amt, "USD", "ACH", 1])
            rows.append([(t + pd.Timedelta(minutes=5)).strftime("%Y/%m/%d %H:%M"), "20", m, "30", dst, amt * 0.98, "USD", amt * 0.98, "USD", "ACH", 1])
        elif idx % 50 == 0 and t >= pd.Timestamp("2022-09-07"):
            v = victim_accts[idx % len(victim_accts)]
            dst = mule_accts[idx % len(mule_accts)]
            amt = float(rng.uniform(20000, 50000))
            rows.append([t.strftime("%Y/%m/%d %H:%M"), "10", v, "20", dst, amt, "USD", amt, "USD", "ACH", 0])
        else:
            a, b = rng.choice(normal_accts, size=2, replace=False)
            amt = float(rng.uniform(20, 800))
            rows.append([t.strftime("%Y/%m/%d %H:%M"), "10", a, "10", b, amt, "USD", amt, "USD", "Credit Card", 0])

    df = pd.DataFrame(
        rows,
        columns=[
            "Timestamp",
            "From Bank",
            "Account",
            "To Bank",
            "Account.1",
            "Amount Received",
            "Receiving Currency",
            "Amount Paid",
            "Payment Currency",
            "Payment Format",
            "Is Laundering",
        ],
    )
    df.to_csv(path, index=False)


def test_ibm_aml_end_to_end_pipeline(tmp_path):
    csv_path = tmp_path / "HI-Small_Trans.csv"
    _make_synthetic_ibm_csv(csv_path, n_rows=2500)

    metrics = run_training("ibm_aml", csv_path, out_dir=tmp_path)

    assert metrics["source"] == "ibm_aml"
    assert metrics["splits"]["test_accounts"] > 0
    assert metrics["models"]["Ensemble_Blend"]["roc_auc"] is not None
    assert metrics["models"]["Ensemble_Blend"]["roc_auc"] > 0.75
    assert "behavioral_false_freeze_audit" in metrics
    bundle_path = tmp_path / "artifacts" / "ibm_aml_bundle.joblib"
    assert bundle_path.is_file()
    assert (tmp_path / "assets" / "ibm_aml_metrics.json").is_file()
    assert (tmp_path / "artifacts" / "ibm_aml_sample_accounts.csv").is_file()
    assert (tmp_path / "artifacts" / "ibm_aml_quadrant_sample.csv").is_file()

    eng = PostOpeningAMLEngine(bundle_path)
    sample_df = pd.read_csv(tmp_path / "artifacts" / "ibm_aml_sample_accounts.csv")
    row = sample_df.iloc[0].to_dict()
    diag = eng.diagnose_single(row)
    assert 0.0 <= diag["mule_prob"] <= 1.0
    assert 0.0 <= diag["victim_risk"] <= 1.0
    exp_df = eng.explain_single(row, top_k=6)
    assert len(exp_df) == 6


def test_victim_outflow_risk_separates_one_way_drain():
    tx = pd.DataFrame(
        [
            {"from_acct": "A", "to_acct": "B", "timestamp": pd.Timestamp("2025-01-01 10:00"), "amount": 500.0, "channel": "Credit Card", "is_illicit": 0},
            {"from_acct": "B", "to_acct": "A", "timestamp": pd.Timestamp("2025-01-02 10:00"), "amount": 500.0, "channel": "Credit Card", "is_illicit": 0},
            {"from_acct": "V", "to_acct": "M", "timestamp": pd.Timestamp("2025-01-09 22:00"), "amount": 90000.0, "channel": "ACH", "is_illicit": 0},
        ]
    )
    feats = extract_account_features(tx)
    assert list(feats.columns) == ["account_id", *FEATURE_COLUMNS]
    scores = dict(zip(feats["account_id"], compute_victim_outflow_risk(feats)))
    assert scores["V"] > scores["A"]


def test_verify_cases_6_of_6_pass():
    all_pass, results = verify_all_cases()
    assert len(results) == 6
    assert all_pass is True
    assert all(r["status"] == "PASS" for r in results)


def test_no_secrets_or_personal_info_leaked():
    forbidden = [
        re.compile(r"sk-[A-Za-z0-9]{20,}"),
        re.compile(r"ghp_[A-Za-z0-9]{20,}"),
        re.compile(r"AIza[0-9A-Za-z_-]{25,}"),
        re.compile(r"111532020"),
        re.compile(r"黃天駿"),
        re.compile(r"楊景元"),
    ]
    scan_files = [
        *ROOT_DIR.glob("*.py"),
        *ROOT_DIR.glob("*.md"),
        *(ROOT_DIR / "src").glob("*.py"),
        *(ROOT_DIR / "assets").glob("*.json"),
    ]
    for path in scan_files:
        text = path.read_text(encoding="utf-8", errors="ignore")
        for pat in forbidden:
            assert pat.search(text) is None, f"Sensitive pattern found in {path.name}"
