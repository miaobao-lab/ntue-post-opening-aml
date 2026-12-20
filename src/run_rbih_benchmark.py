"""Cross-Country Benchmark Runner for India RBIH NFPC (Reserve Bank Innovation Hub).

Uses the EXACT SAME Zero-PII 6-column Universal Schema, 32 behavioral + 1-hop graph features,
Normal-Only K-Means + HistGBM + LogisticRegression Ensemble, and Behavioral False-Freeze Audit
with strict pre-flag temporal filtering (`timestamp < mule_flag_date`) and Account-Disjoint
5-Fold Stratified Cross-Validation (evaluating all 1,639 labeled accounts out-of-fold).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import MiniBatchKMeans
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from src.account_features import FEATURE_COLUMNS, compute_victim_outflow_risk, extract_account_features
from src.adapters import load_rbih_nfpc
from src.train_pipeline import _calibrate_threshold_at_fpr, _evaluate_at_threshold, _evaluate_behavioral_parity

ROOT_DIR = Path(__file__).resolve().parent.parent


def run_rbih_benchmark(
    rbih_dir: Path | str = ROOT_DIR / "data" / "raw" / "rbih",
    out_path: Path | str = ROOT_DIR / "assets" / "rbih_nfpc_metrics.json",
) -> dict:
    rbih_dir = Path(rbih_dir)
    tx_df, acct_labels = load_rbih_nfpc(rbih_dir, rbih_dir / "train_labels.parquet")
    assert acct_labels is not None

    total_tx = len(tx_df)
    feats = extract_account_features(tx_df)
    merged = feats.merge(acct_labels, on="account_id", how="inner").reset_index(drop=True)

    X_raw = merged[FEATURE_COLUMNS].to_numpy(dtype="float64")
    y = merged["is_mule"].to_numpy(dtype="int8")

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_hgb = np.zeros(len(y), dtype="float64")
    oof_lr = np.zeros(len(y), dtype="float64")
    oof_ens = np.zeros(len(y), dtype="float64")
    oof_hf = np.zeros(len(y), dtype=bool)
    oof_global_pred = np.zeros(len(y), dtype=int)
    oof_group_pred = np.zeros(len(y), dtype=int)

    for tr_idx, te_idx in skf.split(X_raw, y):
        X_tr, y_tr = X_raw[tr_idx], y[tr_idx]
        X_te = X_raw[te_idx]

        # Train-only high-freq cutoff
        hf_cut = float(np.percentile(X_tr[y_tr == 0, 0], 85))
        tr_is_hf = X_tr[:, 0] >= hf_cut
        te_is_hf = X_te[:, 0] >= hf_cut
        oof_hf[te_idx] = te_is_hf

        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_tr)
        X_te_s = scaler.transform(X_te)

        km = MiniBatchKMeans(n_clusters=5, random_state=42, batch_size=512, n_init="auto")
        km.fit(X_tr_s[y_tr == 0])

        def _aug(Xs: np.ndarray) -> np.ndarray:
            d = km.transform(Xs)
            return np.hstack([Xs, d.min(axis=1, keepdims=True), d])

        X_tr_a = _aug(X_tr_s)
        X_te_a = _aug(X_te_s)

        lr = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)
        lr.fit(X_tr_a, y_tr)
        p_lr_tr = lr.predict_proba(X_tr_a)[:, 1]
        p_lr_te = lr.predict_proba(X_te_a)[:, 1]

        hgb = HistGradientBoostingClassifier(
            max_iter=200,
            learning_rate=0.05,
            max_leaf_nodes=15,
            min_samples_leaf=20,
            class_weight="balanced",
            random_state=42,
        )
        hgb.fit(X_tr_a, y_tr)
        p_hgb_tr = hgb.predict_proba(X_tr_a)[:, 1]
        p_hgb_te = hgb.predict_proba(X_te_a)[:, 1]

        # Fixed 0.5 / 0.5 blend (same architecture family, zero test tuning)
        p_ens_tr = 0.5 * p_hgb_tr + 0.5 * p_lr_tr
        p_ens_te = 0.5 * p_hgb_te + 0.5 * p_lr_te

        oof_hgb[te_idx] = p_hgb_te
        oof_lr[te_idx] = p_lr_te
        oof_ens[te_idx] = p_ens_te

        # Calibrate global & group thresholds strictly on training fold
        thr_g = _calibrate_threshold_at_fpr(y_tr, p_ens_tr, 0.05)
        thr_reg = _calibrate_threshold_at_fpr(y_tr[~tr_is_hf], p_ens_tr[~tr_is_hf], 0.05)
        thr_hf = _calibrate_threshold_at_fpr(y_tr[tr_is_hf], p_ens_tr[tr_is_hf], 0.05)

        oof_global_pred[te_idx] = (p_ens_te >= thr_g).astype(int)
        oof_group_pred[te_idx] = (p_ens_te >= np.where(te_is_hf, thr_hf, thr_reg)).astype(int)

    # Evaluate global metrics on out-of-fold predictions
    thr_5_ens = _calibrate_threshold_at_fpr(y, oof_ens, 0.05)
    thr_1_ens = _calibrate_threshold_at_fpr(y, oof_ens, 0.01)
    thr_5_hgb = _calibrate_threshold_at_fpr(y, oof_hgb, 0.05)
    thr_5_lr = _calibrate_threshold_at_fpr(y, oof_lr, 0.05)

    def _pred_parity(preds: np.ndarray) -> dict:
        def _gs(mask: np.ndarray) -> dict:
            yt, yp = y[mask], preds[mask]
            tp = int(((yp == 1) & (yt == 1)).sum())
            fp = int(((yp == 1) & (yt == 0)).sum())
            fn = int(((yp == 0) & (yt == 1)).sum())
            tn = int(((yp == 0) & (yt == 0)).sum())
            return {
                "count": int(mask.sum()),
                "fpr": round(fp / max(fp + tn, 1), 4),
                "recall": round(tp / max(tp + fn, 1), 4),
                "precision": round(tp / max(tp + fp, 1), 4),
                "false_freezes": fp,
            }
        r_s = _gs(~oof_hf)
        h_s = _gs(oof_hf)
        mx = max(r_s["fpr"], h_s["fpr"])
        mn = min(r_s["fpr"], h_s["fpr"])
        tp = int(((preds == 1) & (y == 1)).sum())
        fp = int(((preds == 1) & (y == 0)).sum())
        fn = int(((preds == 0) & (y == 1)).sum())
        tn = int(((preds == 0) & (y == 0)).sum())
        return {
            "regular_accounts": r_s,
            "high_freq_accounts": h_s,
            "parity_ratio": round(mn / mx, 4) if mx > 0 else 1.0,
            "overall_recall": round(tp / max(tp + fn, 1), 4),
            "overall_fpr": round(fp / max(fp + tn, 1), 4),
            "overall_precision": round(tp / max(tp + fp, 1), 4),
        }

    victim_scores = compute_victim_outflow_risk(merged)
    metrics = {
        "source": "rbih_nfpc",
        "dataset_label": "RBIH NFPC (India Reserve Bank, Part 1–7)",
        "total_transactions_pre_flag": int(total_tx),
        "labeled_accounts": int(len(merged)),
        "confirmed_mules": int(y.sum()),
        "mule_rate": round(float(y.mean()), 4),
        "evaluation_protocol": "Strict Pre-Flag Filtering (t < mule_flag_date) + Account-Disjoint 5-Fold OOF CV",
        "models": {
            "Ensemble_Blend": {
                "roc_auc": round(float(roc_auc_score(y, oof_ens)), 4),
                "pr_auc": round(float(average_precision_score(y, oof_ens)), 4),
                "at_5pct_fpr": _evaluate_at_threshold(y, oof_ens, thr_5_ens),
                "at_1pct_fpr": _evaluate_at_threshold(y, oof_ens, thr_1_ens),
            },
            "HistGBM": {
                "roc_auc": round(float(roc_auc_score(y, oof_hgb)), 4),
                "pr_auc": round(float(average_precision_score(y, oof_hgb)), 4),
                "at_5pct_fpr": _evaluate_at_threshold(y, oof_hgb, thr_5_hgb),
            },
            "LogisticRegression_Baseline": {
                "roc_auc": round(float(roc_auc_score(y, oof_lr)), 4),
                "pr_auc": round(float(average_precision_score(y, oof_lr)), 4),
                "at_5pct_fpr": _evaluate_at_threshold(y, oof_lr, thr_5_lr),
            },
        },
        "behavioral_false_freeze_audit": {
            "global_single_threshold": _pred_parity(oof_global_pred),
            "group_calibrated_threshold": _pred_parity(oof_group_pred),
        },
        "victim_outflow_top5pct_alerts": int((victim_scores >= np.percentile(victim_scores, 95)).sum()),
    }

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    return metrics


if __name__ == "__main__":
    res = run_rbih_benchmark()
    print(json.dumps(res, ensure_ascii=False, indent=2))
