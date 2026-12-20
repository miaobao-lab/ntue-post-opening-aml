"""Phase 2 Strict Temporal Training, Ensemble & Behavioral False-Freeze Audit Pipeline (v2.2).

Pipeline:
  1. Load universal transaction log via Zero-PII adapter (`ibm_aml` / `esun_aicup2025` / `rbih_nfpc`)
  2. Strict Temporal 3-Way Split (Train 65% / Val 15% / Blind Test 20% by timestamp)
  3. Extract 32 window-normalized account behavioral & 1-hop graph features strictly within each window
  4. Fit Train-Only StandardScaler + Normal-Only K-Means (K=5) + LogisticRegression + HistGBM
  5. Optimize Blend Ensemble weight `w * HistGBM + (1-w) * LR` strictly on Validation PR-AUC
  6. Calibrate 3-Tier Bank Triage (1% FPR Red, 5% FPR Yellow) AND Behavioral Group-Calibrated
     Thresholds (General vs. High-Frequency Active Accounts, protecting legitimate merchants/gig workers
     from false account freezes)
  7. Evaluate on unseen future Test window, compute Dual-Risk Profiling (Mule vs. Victim Outflow),
     and export lightweight bundle + curated test accounts for instant interactive dashboard inference.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Literal

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import MiniBatchKMeans
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score, roc_curve
from sklearn.preprocessing import StandardScaler

from src.account_features import (
    FEATURE_COLUMNS,
    build_ibm_account_labels,
    compute_victim_outflow_risk,
    extract_account_features,
)
from src.adapters import load_dataset


def _calibrate_threshold_at_fpr(y_true: np.ndarray, y_score: np.ndarray, max_fpr: float) -> float:
    if len(np.unique(y_true)) < 2:
        return 0.5
    fpr, _, thr = roc_curve(y_true, y_score)
    valid = np.where(fpr <= max_fpr)[0]
    if len(valid) == 0:
        return 0.5
    t = float(thr[valid[-1]])
    return float(np.clip(t, 1e-6, 1.0 - 1e-6))


def _evaluate_at_threshold(y_true: np.ndarray, y_score: np.ndarray, thr: float) -> dict:
    pred = (y_score >= thr).astype(int)
    tp = int(((pred == 1) & (y_true == 1)).sum())
    fp = int(((pred == 1) & (y_true == 0)).sum())
    fn = int(((pred == 0) & (y_true == 1)).sum())
    tn = int(((pred == 0) & (y_true == 0)).sum())
    recall = tp / max(tp + fn, 1)
    fpr = fp / max(fp + tn, 1)
    precision = tp / max(tp + fp, 1)
    return {
        "threshold": round(thr, 6),
        "recall": round(recall, 4),
        "fpr": round(fpr, 4),
        "precision": round(precision, 4),
        "f1": round(float(f1_score(y_true, pred, zero_division=0)), 4),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }


def _evaluate_behavioral_parity(
    y_true: np.ndarray,
    y_score: np.ndarray,
    is_high_freq: np.ndarray,
    thr_regular: float,
    thr_high_freq: float,
) -> dict:
    """Evaluate False-Freeze Rate across General vs. High-Frequency Active Accounts."""
    thrs = np.where(is_high_freq, thr_high_freq, thr_regular)
    pred = (y_score >= thrs).astype(int)

    reg_mask = ~is_high_freq
    hf_mask = is_high_freq

    def _group_stats(mask: np.ndarray) -> dict:
        yt, yp = y_true[mask], pred[mask]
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

    reg_s = _group_stats(reg_mask)
    hf_s = _group_stats(hf_mask)
    tp_all = int(((pred == 1) & (y_true == 1)).sum())
    fp_all = int(((pred == 1) & (y_true == 0)).sum())
    fn_all = int(((pred == 0) & (y_true == 1)).sum())
    tn_all = int(((pred == 0) & (y_true == 0)).sum())

    max_fpr = max(reg_s["fpr"], hf_s["fpr"])
    min_fpr = min(reg_s["fpr"], hf_s["fpr"])
    parity_ratio = round(min_fpr / max_fpr, 4) if max_fpr > 0 else 1.0

    return {
        "thr_regular": round(thr_regular, 6),
        "thr_high_freq": round(thr_high_freq, 6),
        "regular_accounts": reg_s,
        "high_freq_accounts": hf_s,
        "parity_ratio": parity_ratio,
        "overall_recall": round(tp_all / max(tp_all + fn_all, 1), 4),
        "overall_fpr": round(fp_all / max(fp_all + tn_all, 1), 4),
        "overall_precision": round(tp_all / max(tp_all + fp_all, 1), 4),
    }


def run_training(
    source: Literal["ibm_aml", "esun_aicup2025", "rbih_nfpc"],
    tx_path: str | Path,
    label_path: str | Path | None = None,
    nrows: int | None = None,
    out_dir: str | Path = ".",
) -> dict:
    out_root = Path(out_dir)
    (out_root / "artifacts").mkdir(parents=True, exist_ok=True)
    (out_root / "assets").mkdir(parents=True, exist_ok=True)

    tx_df, ext_labels = load_dataset(source, tx_path, label_path, nrows=nrows)
    tx_df = tx_df.sort_values("timestamp").reset_index(drop=True)

    # Strict temporal cutoffs (65% Train / 15% Val / 20% Test)
    n = len(tx_df)
    t_val_start = tx_df["timestamp"].iloc[int(n * 0.65)]
    t_test_start = tx_df["timestamp"].iloc[int(n * 0.80)]

    tx_train = tx_df[tx_df["timestamp"] < t_val_start]
    tx_val = tx_df[(tx_df["timestamp"] >= t_val_start) & (tx_df["timestamp"] < t_test_start)]
    tx_test = tx_df[tx_df["timestamp"] >= t_test_start]

    def _window_dataset(w_df: pd.DataFrame) -> pd.DataFrame:
        feats = extract_account_features(w_df)
        if ext_labels is not None:
            merged = feats.merge(ext_labels[["account_id", "is_mule"]], on="account_id", how="left")
            merged["is_mule"] = merged["is_mule"].fillna(0).astype("int8")
            merged["illicit_in_cnt"] = 0
            merged["illicit_out_cnt"] = 0
        else:
            lbl = build_ibm_account_labels(w_df)
            merged = feats.merge(lbl[["account_id", "is_mule", "illicit_in_cnt", "illicit_out_cnt"]], on="account_id", how="left")
            merged["is_mule"] = merged["is_mule"].fillna(0).astype("int8")
            merged["illicit_in_cnt"] = merged["illicit_in_cnt"].fillna(0).astype("int32")
            merged["illicit_out_cnt"] = merged["illicit_out_cnt"].fillna(0).astype("int32")
        return merged

    df_train = _window_dataset(tx_train)
    df_val = _window_dataset(tx_val)
    df_test = _window_dataset(tx_test)

    X_train_raw = df_train[FEATURE_COLUMNS].to_numpy(dtype="float64")
    y_train = df_train["is_mule"].to_numpy(dtype="int8")
    X_val_raw = df_val[FEATURE_COLUMNS].to_numpy(dtype="float64")
    y_val = df_val["is_mule"].to_numpy(dtype="int8")
    X_test_raw = df_test[FEATURE_COLUMNS].to_numpy(dtype="float64")
    y_test = df_test["is_mule"].to_numpy(dtype="int8")

    # Behavioral activity tier cutoff strictly learned from Training normal accounts (Top 15% active = merchant/gig proxy)
    train_norm_tx = df_train.loc[y_train == 0, "tx_per_window_day"].to_numpy()
    high_freq_cutoff = float(np.percentile(train_norm_tx, 85)) if len(train_norm_tx) > 0 else 2.0
    val_is_hf = df_val["tx_per_window_day"].to_numpy() >= high_freq_cutoff
    test_is_hf = df_test["tx_per_window_day"].to_numpy() >= high_freq_cutoff

    # Stage 1: Train-Only Scaler + Normal-Only K-Means (K=5)
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train_raw)
    X_val_s = scaler.transform(X_val_raw)
    X_test_s = scaler.transform(X_test_raw)

    normal_mask = y_train == 0
    n_clusters = min(5, max(2, int(normal_mask.sum()) // 10))
    kmeans = MiniBatchKMeans(n_clusters=n_clusters, random_state=42, batch_size=2048, n_init="auto")
    kmeans.fit(X_train_s[normal_mask])

    def _append_anomaly(Xs: np.ndarray) -> np.ndarray:
        dists = kmeans.transform(Xs)
        d_min = dists.min(axis=1, keepdims=True)
        return np.hstack([Xs, d_min, dists])

    X_train_aug = _append_anomaly(X_train_s)
    X_val_aug = _append_anomaly(X_val_s)
    X_test_aug = _append_anomaly(X_test_s)

    # Stage 2: Logistic Regression + HistGBM + Val-Selected Blend Ensemble
    lr = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)
    lr.fit(X_train_aug, y_train)
    val_p_lr = lr.predict_proba(X_val_aug)[:, 1]
    test_p_lr = lr.predict_proba(X_test_aug)[:, 1]

    hgb = HistGradientBoostingClassifier(
        max_iter=300,
        learning_rate=0.05,
        max_leaf_nodes=63,
        min_samples_leaf=50,
        class_weight="balanced",
        random_state=42,
    )
    hgb.fit(X_train_aug, y_train)
    val_p_hgb = hgb.predict_proba(X_val_aug)[:, 1]
    test_p_hgb = hgb.predict_proba(X_test_aug)[:, 1]

    # Select optimal blend weight strictly on Validation PR-AUC
    best_w = 0.5
    best_val_ap = -1.0
    if len(np.unique(y_val)) > 1:
        for w in [0.2, 0.35, 0.5, 0.65, 0.8]:
            cand = w * val_p_hgb + (1.0 - w) * val_p_lr
            ap = float(average_precision_score(y_val, cand))
            if ap > best_val_ap:
                best_val_ap = ap
                best_w = w
    val_p_ens = best_w * val_p_hgb + (1.0 - best_w) * val_p_lr
    test_p_ens = best_w * test_p_hgb + (1.0 - best_w) * test_p_lr

    # Calibrate 3-Tier thresholds strictly on Validation set
    thr_ens_red = _calibrate_threshold_at_fpr(y_val, val_p_ens, max_fpr=0.01)
    thr_ens_yellow = _calibrate_threshold_at_fpr(y_val, val_p_ens, max_fpr=0.05)
    thr_hgb_5 = _calibrate_threshold_at_fpr(y_val, val_p_hgb, max_fpr=0.05)
    thr_hgb_1 = _calibrate_threshold_at_fpr(y_val, val_p_hgb, max_fpr=0.01)
    thr_lr_5 = _calibrate_threshold_at_fpr(y_val, val_p_lr, max_fpr=0.05)

    # Behavioral Group-Calibrated Thresholds (Regular vs. High-Frequency Active Accounts, target 5% FPR each)
    thr_reg_5 = _calibrate_threshold_at_fpr(y_val[~val_is_hf], val_p_ens[~val_is_hf], max_fpr=0.05) if (~val_is_hf).any() else thr_ens_yellow
    thr_hf_5 = _calibrate_threshold_at_fpr(y_val[val_is_hf], val_p_ens[val_is_hf], max_fpr=0.05) if val_is_hf.any() else thr_ens_yellow

    parity_global = _evaluate_behavioral_parity(y_test, test_p_ens, test_is_hf, thr_ens_yellow, thr_ens_yellow)
    parity_grouped = _evaluate_behavioral_parity(y_test, test_p_ens, test_is_hf, thr_reg_5, thr_hf_5)

    # Permutation importance on up to 15,000 validation accounts (fast & clean)
    rng = np.random.default_rng(42)
    imp_n = min(len(X_val_aug), 15000)
    imp_idx = rng.choice(len(X_val_aug), size=imp_n, replace=False)
    perm = permutation_importance(
        hgb,
        X_val_aug[imp_idx],
        y_val[imp_idx],
        scoring="roc_auc" if len(np.unique(y_val[imp_idx])) > 1 else "accuracy",
        n_repeats=3,
        random_state=42,
        n_jobs=-1,
    )
    aug_names = [*FEATURE_COLUMNS, "km_min_dist", *[f"km_dist_c{i}" for i in range(n_clusters)]]
    top_imp = sorted(
        [{"feature": name, "importance": round(float(val), 5)} for name, val in zip(aug_names, perm.importances_mean)],
        key=lambda x: x["importance"],
        reverse=True,
    )[:12]

    # Dual-Risk Profiling on Blind Test accounts (using Train-only p75 magnitude reference)
    train_out_mag = df_train["out_max_log"].to_numpy()
    out_mag_ref_p75 = float(np.percentile(train_out_mag[train_out_mag > 0], 75)) if np.any(train_out_mag > 0) else 8.0
    victim_scores = compute_victim_outflow_risk(df_test, out_mag_ref_p75=out_mag_ref_p75)
    victim_p985 = float(np.percentile(victim_scores, 98.5)) if len(victim_scores) > 0 else 0.80

    # Compute km_min_dist for interpretability
    test_km_min = kmeans.transform(X_test_s).min(axis=1)
    normal_km_median = float(np.median(kmeans.transform(X_train_s[normal_mask]).min(axis=1)))

    # Group-calibrated threshold per test account
    test_grp_thr = np.where(test_is_hf, thr_hf_5, thr_reg_5)
    df_test_full = df_test.copy()
    df_test_full["is_high_freq"] = test_is_hf.astype("int8")
    df_test_full["km_min_dist"] = test_km_min
    df_test_full["mule_risk_prob"] = test_p_ens
    df_test_full["victim_outflow_risk"] = victim_scores
    df_test_full["global_flagged"] = (test_p_ens >= thr_ens_yellow).astype("int8")
    df_test_full["grouped_flagged"] = (test_p_ens >= test_grp_thr).astype("int8")
    df_test_full["triage"] = np.where(
        test_p_ens >= thr_ens_red,
        "紅燈-高危人頭暫控/照會",
        np.where(test_p_ens >= test_grp_thr, "黃燈-強化盡職調查(EDD)", "綠燈-正常監測"),
    )

    # Curate 8 representative unseen blind-test accounts for live dashboard demo
    curated_rows = []
    specs = [
        ("CASE_MULE_RED", "高危人頭中繼戶（紅燈攔截）", (df_test_full["is_mule"] == 1) & (df_test_full["mule_risk_prob"] >= thr_ens_red), "mule_risk_prob", False),
        ("CASE_MERCHANT_RESCUED", "高頻活絡正常戶（防誤鎖平反）", (df_test_full["is_mule"] == 0) & (df_test_full["is_high_freq"] == 1) & (df_test_full["global_flagged"] == 1) & (df_test_full["grouped_flagged"] == 0), "mule_risk_prob", False),
        ("CASE_VICTIM_DRAIN", "疑似被害異常流出戶（關懷勸阻）", (df_test_full["victim_outflow_risk"] >= victim_p985) & (df_test_full["mule_risk_prob"] < thr_ens_red), "victim_outflow_risk", False),
        ("CASE_DUAL_CRITICAL", "雙重極危異常戶（人頭＋大額流出）", (df_test_full["is_mule"] == 1) & (df_test_full["mule_risk_prob"] >= thr_ens_yellow) & (df_test_full["victim_outflow_risk"] >= victim_p985), "victim_outflow_risk", False),
        ("CASE_MULE_YELLOW", "灰區可疑轉帳戶（黃燈 EDD 覆核）", (df_test_full["is_mule"] == 1) & (df_test_full["mule_risk_prob"] >= test_grp_thr) & (df_test_full["mule_risk_prob"] < thr_ens_red), "mule_risk_prob", False),
        ("CASE_NORMAL_LOW", "一般正常往來戶（綠燈零打擾）", (df_test_full["is_mule"] == 0) & (df_test_full["mule_risk_prob"] < 0.08) & (df_test_full["victim_outflow_risk"] < 0.25), "tx_per_window_day", False),
    ]
    used_ids: set[str] = set()
    for cid, title, mask, sort_col, asc in specs:
        sub = df_test_full[mask & (~df_test_full["account_id"].isin(used_ids))]
        if not sub.empty:
            row = sub.sort_values(sort_col, ascending=asc).iloc[0].to_dict()
            row["case_id"] = cid
            row["case_title"] = title
            used_ids.add(str(row["account_id"]))
            curated_rows.append(row)

    sample_df = pd.DataFrame(curated_rows) if curated_rows else df_test_full.head(6)
    sample_df.to_csv(out_root / "artifacts" / f"{source}_sample_accounts.csv", index=False)

    # Save a lightweight 2,500-account stratified sample for live 2D Dual-Risk Quadrant scatter plot
    mules_sub = df_test_full[df_test_full["is_mule"] == 1].sample(n=min(600, int((df_test_full["is_mule"] == 1).sum())), random_state=42)
    norms_sub = df_test_full[df_test_full["is_mule"] == 0].sample(n=min(1900, int((df_test_full["is_mule"] == 0).sum())), random_state=42)
    quad_df = pd.concat([mules_sub, norms_sub], ignore_index=True)[
        ["account_id", "is_mule", "is_high_freq", "mule_risk_prob", "victim_outflow_risk", "tx_per_window_day", "elec_transfer_ratio", "cross_bank_ratio", "triage"]
    ]
    quad_df.to_csv(out_root / "artifacts" / f"{source}_quadrant_sample.csv", index=False)

    metrics = {
        "source": source,
        "total_transactions": int(n),
        "feature_count": len(FEATURE_COLUMNS),
        "ensemble_hgb_weight": best_w,
        "high_freq_cutoff_tx_per_day": round(high_freq_cutoff, 4),
        "normal_km_median": round(normal_km_median, 4),
        "splits": {
            "train_accounts": int(len(df_train)),
            "train_mules": int(y_train.sum()),
            "val_accounts": int(len(df_val)),
            "val_mules": int(y_val.sum()),
            "test_accounts": int(len(df_test)),
            "test_mules": int(y_test.sum()),
            "val_start": str(t_val_start),
            "test_start": str(t_test_start),
        },
        "models": {
            "Ensemble_Blend": {
                "roc_auc": round(float(roc_auc_score(y_test, test_p_ens)), 4) if len(np.unique(y_test)) > 1 else None,
                "pr_auc": round(float(average_precision_score(y_test, test_p_ens)), 4) if len(np.unique(y_test)) > 1 else None,
                "at_5pct_fpr": _evaluate_at_threshold(y_test, test_p_ens, thr_ens_yellow),
                "at_1pct_fpr": _evaluate_at_threshold(y_test, test_p_ens, thr_ens_red),
            },
            "HistGBM": {
                "roc_auc": round(float(roc_auc_score(y_test, test_p_hgb)), 4) if len(np.unique(y_test)) > 1 else None,
                "pr_auc": round(float(average_precision_score(y_test, test_p_hgb)), 4) if len(np.unique(y_test)) > 1 else None,
                "at_5pct_fpr": _evaluate_at_threshold(y_test, test_p_hgb, thr_hgb_5),
                "at_1pct_fpr": _evaluate_at_threshold(y_test, test_p_hgb, thr_hgb_1),
            },
            "LogisticRegression_Baseline": {
                "roc_auc": round(float(roc_auc_score(y_test, test_p_lr)), 4) if len(np.unique(y_test)) > 1 else None,
                "pr_auc": round(float(average_precision_score(y_test, test_p_lr)), 4) if len(np.unique(y_test)) > 1 else None,
                "at_5pct_fpr": _evaluate_at_threshold(y_test, test_p_lr, thr_lr_5),
            },
        },
        "behavioral_false_freeze_audit": {
            "global_single_threshold": parity_global,
            "group_calibrated_threshold": parity_grouped,
        },
        "dual_risk_summary": {
            "flagged_red_accounts": int((test_p_ens >= thr_ens_red).sum()),
            "flagged_yellow_accounts": int(((test_p_ens >= test_grp_thr) & (test_p_ens < thr_ens_red)).sum()),
            "victim_alert_threshold_p985": round(victim_p985, 4),
            "high_victim_outflow_alerts": int((victim_scores >= victim_p985).sum()),
            "dual_critical_accounts": int(((test_p_ens >= test_grp_thr) & (victim_scores >= victim_p985)).sum()),
        },
        "top_feature_importance": top_imp,
    }

    # Feature medians from training normal accounts for live local occlusion explanation
    normal_medians = {
        col: float(np.median(df_train.loc[normal_mask, col].to_numpy()))
        for col in FEATURE_COLUMNS
    }

    bundle = {
        "source": source,
        "feature_columns": FEATURE_COLUMNS,
        "scaler": scaler,
        "kmeans": kmeans,
        "hgb": hgb,
        "lr": lr,
        "ensemble_hgb_weight": best_w,
        "thr_red": thr_ens_red,
        "thr_yellow_global": thr_ens_yellow,
        "thr_regular_5": thr_reg_5,
        "thr_high_freq_5": thr_hf_5,
        "high_freq_cutoff": high_freq_cutoff,
        "victim_alert_threshold": victim_p985,
        "out_mag_ref_p75": out_mag_ref_p75,
        "normal_km_median": normal_km_median,
        "normal_medians": normal_medians,
    }
    joblib.dump(bundle, out_root / "artifacts" / f"{source}_bundle.joblib", compress=3)
    with open(out_root / "assets" / f"{source}_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Phase 2 Post-Opening Account Dual-Risk Engine")
    parser.add_argument("--source", choices=["ibm_aml", "esun_aicup2025", "rbih_nfpc"], default="ibm_aml")
    parser.add_argument("--tx", required=True, help="Path to transaction CSV")
    parser.add_argument("--labels", default=None, help="Optional account labels CSV")
    parser.add_argument("--nrows", type=int, default=None, help="Optional row cap for quick test")
    parser.add_argument("--out-dir", default=".", help="Output project root")
    args = parser.parse_args()

    res = run_training(args.source, args.tx, args.labels, args.nrows, args.out_dir)
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
