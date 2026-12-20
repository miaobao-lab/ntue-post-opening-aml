# 🛡️ 打詐不誤鎖：銀行開戶後人頭帳戶與被害流出雙向診斷系統（Zero-PII Universal AML Engine）

🌐 **線上免安裝即時體驗**：https://ntue-post-opening-aml-nbadvb76vczjigdu8ys8gh.streamlit.app/  
⚡ **自動化保活**：本倉庫已配置 GitHub Actions（`.github/workflows/keep-alive.yml`），每 6 小時自動巡檢喚醒雲端系統。

專為**台灣銀行實務環境（雙證件即可開戶、防詐重點在開戶後持續監測與避免無辜凍結正常帳戶）**及**AIM 2026 AI 程式設計組／外部金融 AI 競賽**打造的零個資、跨國通用開戶後帳戶診斷引擎。

---

## 🌐 雙國 922 萬筆真實交易跨洲實證（同一套 32 維零個資引擎，零改動直測）

| 資料集 | 金融法規與交易情境 | 嚴格防洩漏規模 | 最佳 ROC-AUC | PR-AUC（倍數） | 5% 校準抓詐 / 實際誤鎖 | 紅燈 1% 精準度（誤鎖） |
| --- | --- | --- | :---: | :---: | :---: | :---: |
| **IBM AML (HI-Small)** | 跨國多幣別銀行間轉帳網路 | **5,078,345 筆** / 356,396 盲測戶 | **0.9215**（Ensemble） | **0.2245**（36.2x） | **57.8%** / 3.99% | **22.3%**（0.66%） |
| **印度央行 RBIH NFPC** | 低門檻開戶＋24H UPI 即時轉帳 | **4,145,882 筆事前**（`t < flag_date`） / 1,632 戶 | **0.8651**（HistGBM） | **0.4014**（16.4x） | **65.0%** / 3.27% | **60.0%**（0.63%） |
| **玉山 AI CUP 2025** | 台灣銀行去識別化警示帳戶 | 原 T-Brain 賽後下架轉跳 TrendAI | Adapter 已封裝就緒 | 6 欄零個資相容 | 網頁上傳 CSV 即跑 | 無縫接軌台灣銀行 |

---

## 🧠 核心設計亮點

1. **零個資跨國通用介面（Zero-PII 6-Column Adapter）**
   - 完全不依賴姓名、年齡或 KYC 個資，僅需 `(from_acct, to_acct, timestamp, amount, channel, is_illicit)` 即可跨國、跨行無縫遷移（內建 `load_ibm_aml`、`load_rbih_nfpc`、`load_esun_aicup2025`）。
   - 以穩健 `[p02, p98]` 視窗跨度正規化消除尾端稀疏日期導致的速率漂移，並嚴格防堵時間與通報後資料洩漏。
2. **雙向帳戶風險診斷（Dual-Risk Profiling）**
   - **人頭收款／中繼風險（Supervised Ensemble）**：結合 32 維行為特徵、1-Hop 無監督金流圖譜鄰居度數、Normal-Only K-Means（`K=5`）異常距離，以及驗證集 PR-AUC 權重最佳化之 `0.35 HistGBM + 0.65 LogisticRegression` 融合模型。
   - **疑似被害異常流出風險（Unsupervised Outflow Drain Score）**：同步偵測「平穩帳戶突發單向大額跨行轉出」（Top 1.5% 關懷勸阻訊號），並嚴謹區分監督／無監督驗證邊界。
3. **台灣商戶／外送員防誤鎖機制（Behavioral Group-Calibrated Threshold）**
   - 依日均交易活躍層級（一般戶 vs. 高頻活絡戶 Top 15%）於驗證集獨立校準 5% 誤鎖上限，將高頻正常戶誤鎖率由 **14.60% 驟降至 5.56%**（救回 5,688 戶，均衡比由 `0.1158` 躍升至 `0.9424`），且整體抓詐率反由 `57.79%` 提升至 `66.92%`。

---

## ⚡ 10 秒本機離線驗收（免下載原始大檔）

```bash
# 1. 安裝鎖定版本套件
pip install -r requirements.txt

# 2. 一鍵核對 6 筆未來盲測帳戶（6/6 PASS）
python verify_cases.py

# 3. 執行自動化單元與零個資／零金鑰外洩安全測試（4/4 PASS）
pytest -v

# 4. 啟動 Apple 霧面玻璃互動診斷網頁
streamlit run app.py
```

### 選配：使用原始公開資料重現訓練
```bash
# IBM AML (508 萬筆)
python -m src.train_pipeline --source ibm_aml --tx data/raw/HI-Small_Trans.csv

# 印度央行 RBIH NFPC (事前防洩漏 5-Fold 跨帳戶驗證)
python -m src.run_rbih_benchmark
```
