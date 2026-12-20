"""Offline Inference, Dual-Risk Diagnosis & Local Occlusion Explainability for Phase 2."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.account_features import FEATURE_COLUMNS, compute_victim_outflow_risk

FEATURE_ZH_LABELS = {
    "tx_per_window_day": "日均總交易筆數",
    "in_tx_per_day": "日均轉入筆數",
    "out_tx_per_day": "日均轉出筆數",
    "in_sum_log_per_day": "日均轉入金額 (log)",
    "out_sum_log_per_day": "日均轉出金額 (log)",
    "in_mean_log": "單筆平均轉入額 (log)",
    "out_mean_log": "單筆平均轉出額 (log)",
    "out_max_log": "單筆最大轉出額 (log)",
    "in_degree_per_day": "日均不同匯入來源數",
    "out_degree_per_day": "日均不同轉出對象數",
    "in_out_degree_ratio": "匯入/轉出對象數比",
    "pass_through_ratio": "轉出/轉入金額快進快出比",
    "pass_through_closeness": "快進快出貼近度 (近1最像人頭)",
    "net_outflow_ratio": "單向淨流出佔比 (+1全轉出)",
    "large_single_out_ratio": "單筆最大轉出佔總流出比",
    "night_tx_ratio": "深夜 (00-05時) 交易佔比",
    "small_probe_in_ratio": "微額測試入帳佔比",
    "cross_bank_ratio": "跨行轉帳比例",
    "elec_transfer_ratio": "電子跨行轉帳 (ACH/即時轉) 比例",
    "cash_ratio": "現金交易比例",
    "card_ratio": "刷卡交易比例",
    "crypto_ratio": "加密貨幣相關比例",
    "channel_diversity": "使用支付通路數",
    "in_out_channel_mismatch": "轉入/轉出通路切換落差",
    "round_amount_ratio": "整數金額 (拆單/整百) 比例",
    "burst_1h_ratio": "單小時最高交易集中度",
    "in_nbr_mean_out_deg_log": "上游匯款對象平均轉出度 (1-Hop)",
    "out_nbr_mean_in_deg_log": "下游收款對象平均匯入度 (1-Hop)",
    "active_hours_ratio": "活躍時長佔觀測視窗比",
    "tx_per_active_day": "活躍日均交易密度",
    "late_outflow_spike": "後期突發流出飆升指標",
    "self_loop_ratio": "自轉交易佔比",
    "km_min_dist": "K-Means 正常群聚偏離距離",
}


class PostOpeningAMLEngine:
    """Fast offline dual-risk account diagnosis engine."""

    def __init__(self, bundle_path: str | Path) -> None:
        self.bundle_path = Path(bundle_path)
        self.bundle = joblib.load(self.bundle_path)
        self.feature_columns: list[str] = list(self.bundle["feature_columns"])
        self.scaler = self.bundle["scaler"]
        self.kmeans = self.bundle["kmeans"]
        self.hgb = self.bundle["hgb"]
        self.lr = self.bundle["lr"]
        self.hgb_weight: float = float(self.bundle["ensemble_hgb_weight"])
        self.thr_red: float = float(self.bundle["thr_red"])
        self.thr_yellow_global: float = float(self.bundle["thr_yellow_global"])
        self.thr_regular_5: float = float(self.bundle["thr_regular_5"])
        self.thr_high_freq_5: float = float(self.bundle["thr_high_freq_5"])
        self.high_freq_cutoff: float = float(self.bundle["high_freq_cutoff"])
        self.victim_thr: float = float(self.bundle["victim_alert_threshold"])
        self.out_mag_ref_p75: float = float(self.bundle.get("out_mag_ref_p75", 8.0))
        self.normal_km_median: float = float(self.bundle["normal_km_median"])
        self.normal_medians: dict[str, float] = dict(self.bundle["normal_medians"])

    def _transform_aug(self, X_raw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        Xs = self.scaler.transform(X_raw)
        dists = self.kmeans.transform(Xs)
        d_min = dists.min(axis=1, keepdims=True)
        return np.hstack([Xs, d_min, dists]), d_min[:, 0]

    def _predict_probs(self, X_aug: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        p_hgb = self.hgb.predict_proba(X_aug)[:, 1]
        p_lr = self.lr.predict_proba(X_aug)[:, 1]
        p_ens = self.hgb_weight * p_hgb + (1.0 - self.hgb_weight) * p_lr
        return p_ens, p_hgb, p_lr

    def diagnose_single(self, feature_dict: dict[str, float]) -> dict:
        """Diagnose a single account with Dual-Risk scores and Behavioral Group Parity."""
        row = {col: float(feature_dict.get(col, self.normal_medians.get(col, 0.0))) for col in self.feature_columns}
        df_one = pd.DataFrame([row])
        X_raw = df_one[self.feature_columns].to_numpy(dtype="float64")
        X_aug, d_min = self._transform_aug(X_raw)
        p_ens, p_hgb, p_lr = self._predict_probs(X_aug)

        mule_prob = float(p_ens[0])
        victim_score = float(compute_victim_outflow_risk(df_one, out_mag_ref_p75=self.out_mag_ref_p75)[0])
        is_hf = bool(row["tx_per_window_day"] >= self.high_freq_cutoff)
        group_thr = self.thr_high_freq_5 if is_hf else self.thr_regular_5

        global_flagged = bool(mule_prob >= self.thr_yellow_global)
        grouped_flagged = bool(mule_prob >= group_thr)
        merchant_rescued = bool(is_hf and global_flagged and (not grouped_flagged))
        victim_flagged = bool(victim_score >= self.victim_thr)

        if mule_prob >= self.thr_red and victim_flagged:
            quadrant = "🚨 雙重極危（人頭中繼＋大額異常流出）"
        elif mule_prob >= self.thr_red:
            quadrant = "🔴 高危人頭中繼（暫控照會／調降額度）"
        elif victim_flagged and grouped_flagged:
            quadrant = "🟠 高危交集（強化 EDD＋關懷勸阻）"
        elif victim_flagged:
            quadrant = "💜 疑似被害異常流出（啟動關懷勸阻）"
        elif grouped_flagged:
            quadrant = "🟡 灰區可疑行為（強化盡職調查 EDD）"
        else:
            quadrant = "🟢 正常交易監測（零打擾放行）"

        return {
            "mule_prob": mule_prob,
            "hgb_prob": float(p_hgb[0]),
            "lr_prob": float(p_lr[0]),
            "victim_risk": victim_score,
            "km_min_dist": float(d_min[0]),
            "is_high_freq": is_hf,
            "global_threshold": self.thr_yellow_global,
            "group_threshold": group_thr,
            "red_threshold": self.thr_red,
            "victim_threshold": self.victim_thr,
            "global_flagged": global_flagged,
            "grouped_flagged": grouped_flagged,
            "merchant_rescued": merchant_rescued,
            "victim_flagged": victim_flagged,
            "quadrant_label": quadrant,
        }

    def explain_single(self, feature_dict: dict[str, float], top_k: int = 8) -> pd.DataFrame:
        """Vectorized local occlusion feature attribution (baseline = normal training median)."""
        base_row = np.array(
            [float(feature_dict.get(col, self.normal_medians.get(col, 0.0))) for col in self.feature_columns],
            dtype="float64",
        )
        X_batch = np.tile(base_row, (len(self.feature_columns) + 1, 1))
        for i, col in enumerate(self.feature_columns):
            X_batch[i + 1, i] = self.normal_medians.get(col, 0.0)

        X_aug, _ = self._transform_aug(X_batch)
        p_ens, _, _ = self._predict_probs(X_aug)
        p0 = float(p_ens[0])
        deltas = (p0 - p_ens[1:]) * 100.0  # percentage points contribution

        rows = []
        for i, col in enumerate(self.feature_columns):
            rows.append(
                {
                    "feature": col,
                    "label": FEATURE_ZH_LABELS.get(col, col),
                    "value": round(float(base_row[i]), 3),
                    "normal_median": round(float(self.normal_medians.get(col, 0.0)), 3),
                    "delta_pp": round(float(deltas[i]), 2),
                }
            )
        df = pd.DataFrame(rows)
        df["abs_delta"] = df["delta_pp"].abs()
        return df.sort_values("abs_delta", ascending=False).head(top_k).drop(columns=["abs_delta"]).reset_index(drop=True)
