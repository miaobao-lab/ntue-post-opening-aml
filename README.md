# 🛡️ 打詐不誤鎖：銀行開戶後人頭帳戶與被害流出雙向診斷系統（Zero-PII Universal AML Engine）

🌐 **線上免安裝即時體驗**：https://ntue-post-opening-aml-nbadvb76vczjigdu8ys8gh.streamlit.app/

專為**台灣銀行實務環境（雙證件即可開戶、重點在開戶後持續監測與避免無辜凍結正常帳戶）**及**AI 程式設計組／外部金融 AI 競賽（玉山 AI CUP / 金控反詐競賽）**打造的零個資、跨國通用開戶後帳戶診斷引擎。

## 核心設計亮點

1. **零個資跨國通用介面（Zero-PII 6-Column Adapter）**
   - 完全不依賴姓名、年齡或 KYC 個資，僅需 `(from_acct, to_acct, timestamp, amount, channel, is_illicit)` 即可跨國、跨行無縫切換：
     - 🌐 **IBM AML (`HI-Small_Trans.csv`)**：已完成 **5,078,345 筆交易 / 515K 帳戶** 嚴格時序實測
     - 🇹🇼 **玉山 AI CUP 2025（台灣警示帳戶）**：`src/adapters.py::load_esun_aicup2025` 已就緒
     - 🇮🇳 **RBIH NFPC（亞洲即時轉帳人頭戶）**：`src/adapters.py::load_rbih_nfpc` 已就緒
2. **雙向帳戶風險診斷（Dual-Risk Profiling）**
   - **人頭收款／中繼風險（Supervised Ensemble）**：結合 32 維視窗正規化行為特徵、1-Hop 無監督金流圖譜鄰居特徵、Normal-Only K-Means 異常距離，以及驗證集權重最佳化之 `HistGBM + LogisticRegression` 融合模型。
   - **疑似被害異常流出風險（Unsupervised Outflow Drain Score）**：同步偵測「長期平穩突發單向大額跨行轉出」之疑似被詐帳戶，彌補單純人頭模型盲區。
3. **台灣商戶／外送員防誤鎖機制（Behavioral Group-Calibrated Threshold）**
   - 將 Phase 1 的分群校準框架從歐美年齡偏見升級為「**一般帳戶 vs. 高頻活絡戶（Top 15% 日均交易量）**」防誤鎖均衡校準，大幅壓低高頻正常戶誤鎖率。

## 快速執行

```bash
# 1. 執行端對端單元測試
pytest -v

# 2. 以 IBM AML 訓練並進行嚴格時序盲測
python -m src.train_pipeline --source ibm_aml --tx data/raw/HI-Small_Trans.csv

# 3. 啟動 Phase 2 雙向診斷互動儀表板
streamlit run app.py
```
