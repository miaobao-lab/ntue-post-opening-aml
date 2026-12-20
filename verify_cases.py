"""One-command CLI verification for 6 curated blind-test post-opening accounts.

Usage:
    python verify_cases.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

from src.account_features import FEATURE_COLUMNS
from src.inference import PostOpeningAMLEngine

ROOT_DIR = Path(__file__).resolve().parent
BUNDLE_PATH = ROOT_DIR / "artifacts" / "ibm_aml_bundle.joblib"
SAMPLES_PATH = ROOT_DIR / "artifacts" / "ibm_aml_sample_accounts.csv"


def verify_all_cases() -> tuple[bool, list[dict]]:
    if not BUNDLE_PATH.is_file():
        raise FileNotFoundError(f"找不到預訓練模型檔：{BUNDLE_PATH}")
    if not SAMPLES_PATH.is_file():
        raise FileNotFoundError(f"找不到測試案例檔：{SAMPLES_PATH}")

    engine = PostOpeningAMLEngine(BUNDLE_PATH)
    df = pd.read_csv(SAMPLES_PATH)

    results: list[dict] = []
    all_pass = True

    for _, row in df.iterrows():
        cid = str(row["case_id"])
        title = str(row["case_title"])
        acct_id = str(row["account_id"])
        feat = {col: float(row[col]) for col in FEATURE_COLUMNS}
        diag = engine.diagnose_single(feat)

        exp_prob = float(row["mule_risk_prob"])
        exp_vic = float(row["victim_outflow_risk"])
        exp_global = int(row["global_flagged"])
        exp_grouped = int(row["grouped_flagged"])

        prob_ok = abs(diag["mule_prob"] - exp_prob) < 1e-4
        vic_ok = abs(diag["victim_risk"] - exp_vic) < 1e-4
        flag_ok = (int(diag["global_flagged"]) == exp_global) and (int(diag["grouped_flagged"]) == exp_grouped)

        # Semantic check per curated scenario
        if cid == "CASE_MERCHANT_RESCUED":
            sem_ok = bool(diag["merchant_rescued"])
            expected_desc = "傳統誤鎖 → 分群放行 (平反)"
        elif cid == "CASE_MULE_RED":
            sem_ok = bool(diag["mule_prob"] >= diag["red_threshold"])
            expected_desc = "紅燈高危人頭暫控"
        elif cid == "CASE_VICTIM_DRAIN":
            sem_ok = bool(diag["victim_flagged"])
            expected_desc = "被害異常流出關懷勸阻"
        elif cid == "CASE_DUAL_CRITICAL":
            sem_ok = bool(diag["grouped_flagged"] and diag["victim_flagged"])
            expected_desc = "人頭＋流出雙重警戒"
        elif cid == "CASE_MULE_YELLOW":
            sem_ok = bool(diag["grouped_flagged"] and diag["mule_prob"] < diag["red_threshold"])
            expected_desc = "黃燈強化盡職調查 (EDD)"
        else:
            sem_ok = bool((not diag["grouped_flagged"]) and (not diag["victim_flagged"]))
            expected_desc = "綠燈正常監測放行"

        passed = prob_ok and vic_ok and flag_ok and sem_ok
        if not passed:
            all_pass = False

        results.append(
            {
                "case_id": cid,
                "case_title": title,
                "account_id": acct_id,
                "true_label": "涉詐/洗錢" if int(row["is_mule"]) == 1 else "正常戶",
                "mule_prob": round(diag["mule_prob"], 4),
                "victim_risk": round(diag["victim_risk"], 4),
                "expected": expected_desc,
                "actual": diag["quadrant_label"],
                "status": "PASS" if passed else "FAIL",
            }
        )

    return all_pass, results


def main() -> int:
    all_pass, results = verify_all_cases()
    print("=" * 92)
    print("打詐不誤鎖：銀行開戶後人頭帳戶與被害流出雙向診斷系統｜6 筆盲測案例一鍵驗收")
    print("=" * 92)
    for r in results:
        print(
            f"[{r['status']}] {r['case_id']:<22} | 帳戶 {r['account_id']:<18} | "
            f"人頭 {r['mule_prob']*100:5.2f}% | 流出 {r['victim_risk']*100:5.1f}% | "
            f"預期: {r['expected']} -> 實際: {r['actual']}"
        )
    passed_cnt = sum(1 for r in results if r["status"] == "PASS")
    print("-" * 92)
    print(f"驗收總結：{passed_cnt} / {len(results)} 筆全數符合預期（{'ALL PASS' if all_pass else 'FAILED'}）")
    return 0 if all_pass else 1


if __name__ == "__main__":
    sys.exit(main())
