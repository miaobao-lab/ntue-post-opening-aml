"""Phase 2: Post-Opening Dual-Risk Account Diagnosis & Behavioral False-Freeze Audit Dashboard.

Zero-PII universal transaction engine built for Taiwan & cross-border banking competitions:
- Diagnoses BOTH Mule/Laundering Conduits (人頭收款中繼戶) AND Potential Victim Abnormal Outflows (疑似被害異常流出戶)
- Behavioral Group-Calibrated Thresholds protecting legitimate high-frequency accounts (網拍賣家/外送員) from false freezes
- Apple iOS Frosted Glass UI (Light & Dark Mode + Mobile RWD)
"""

from __future__ import annotations

import html
import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.account_features import FEATURE_COLUMNS, extract_account_features
from src.inference import FEATURE_ZH_LABELS, PostOpeningAMLEngine
from verify_cases import verify_all_cases

ROOT_DIR = Path(__file__).resolve().parent
BUNDLE_PATH = ROOT_DIR / "artifacts" / "ibm_aml_bundle.joblib"
SAMPLES_PATH = ROOT_DIR / "artifacts" / "ibm_aml_sample_accounts.csv"
QUADRANT_PATH = ROOT_DIR / "artifacts" / "ibm_aml_quadrant_sample.csv"
METRICS_PATH = ROOT_DIR / "assets" / "ibm_aml_metrics.json"
RBIH_METRICS_PATH = ROOT_DIR / "assets" / "rbih_nfpc_metrics.json"

st.set_page_config(
    page_title="打詐不誤鎖｜銀行開戶後雙向反詐診斷系統",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="collapsed",
)


def get_theme_tokens(mode: str) -> dict:
    if mode == "dark":
        return {
            "is_dark": True,
            "bg": "#0B1020",
            "bg_mesh": (
                "radial-gradient(at 10% 8%, rgba(10, 132, 255, 0.24) 0px, transparent 48%),"
                "radial-gradient(at 90% 10%, rgba(191, 90, 242, 0.22) 0px, transparent 45%),"
                "radial-gradient(at 50% 95%, rgba(48, 209, 88, 0.14) 0px, transparent 50%),"
                "#0B1020"
            ),
            "glass_bg": "rgba(28, 34, 52, 0.72)",
            "glass_border": "rgba(255, 255, 255, 0.14)",
            "glass_shadow": "0 10px 30px rgba(0, 0, 0, 0.36)",
            "text": "#F5F7FF",
            "text_muted": "#9AA6C4",
            "primary": "#0A84FF",
            "teal": "#30D158",
            "amber": "#FF9F0A",
            "red": "#FF453A",
            "purple": "#BF5AF2",
            "plot_grid": "rgba(255,255,255,0.09)",
            "pill_bg": "rgba(10, 132, 255, 0.18)",
            "pill_text": "#82C4FF",
            "table_head": "rgba(255,255,255,0.07)",
            "table_alt": "rgba(255,255,255,0.03)",
            "notice_info_bg": "rgba(10, 132, 255, 0.16)",
            "notice_info_bd": "rgba(10, 132, 255, 0.42)",
            "notice_ok_bg": "rgba(48, 209, 88, 0.16)",
            "notice_ok_bd": "rgba(48, 209, 88, 0.42)",
            "notice_warn_bg": "rgba(255, 159, 10, 0.16)",
            "notice_warn_bd": "rgba(255, 159, 10, 0.42)",
            "notice_red_bg": "rgba(255, 69, 58, 0.16)",
            "notice_red_bd": "rgba(255, 69, 58, 0.42)",
            "notice_purple_bg": "rgba(191, 90, 242, 0.16)",
            "notice_purple_bd": "rgba(191, 90, 242, 0.44)",
        }
    return {
        "is_dark": False,
        "bg": "#F2F5FA",
        "bg_mesh": (
            "radial-gradient(at 10% 8%, rgba(0, 122, 255, 0.16) 0px, transparent 48%),"
            "radial-gradient(at 90% 10%, rgba(175, 82, 222, 0.14) 0px, transparent 45%),"
            "radial-gradient(at 50% 95%, rgba(52, 199, 89, 0.12) 0px, transparent 50%),"
            "#F2F5FA"
        ),
        "glass_bg": "rgba(255, 255, 255, 0.78)",
        "glass_border": "rgba(15, 23, 42, 0.10)",
        "glass_shadow": "0 8px 24px rgba(15, 23, 42, 0.06)",
        "text": "#1D1D1F",
        "text_muted": "#5C667A",
        "primary": "#007AFF",
        "teal": "#1E9E5A",
        "amber": "#D97706",
        "red": "#DC2626",
        "purple": "#9333EA",
        "plot_grid": "rgba(15, 23, 42, 0.08)",
        "pill_bg": "rgba(0, 122, 255, 0.12)",
        "pill_text": "#005BBF",
        "table_head": "rgba(15, 23, 42, 0.05)",
        "table_alt": "rgba(15, 23, 42, 0.02)",
        "notice_info_bg": "rgba(0, 122, 255, 0.08)",
        "notice_info_bd": "rgba(0, 122, 255, 0.30)",
        "notice_ok_bg": "rgba(30, 158, 90, 0.10)",
        "notice_ok_bd": "rgba(30, 158, 90, 0.34)",
        "notice_warn_bg": "rgba(217, 119, 6, 0.10)",
        "notice_warn_bd": "rgba(217, 119, 6, 0.34)",
        "notice_red_bg": "rgba(220, 38, 38, 0.10)",
        "notice_red_bd": "rgba(220, 38, 38, 0.34)",
        "notice_purple_bg": "rgba(147, 51, 234, 0.10)",
        "notice_purple_bd": "rgba(147, 51, 234, 0.34)",
    }


def inject_css(t: dict) -> None:
    st.markdown(
        f"""
        <style>
        .stApp {{
            background: {t['bg_mesh']} !important;
            color: {t['text']} !important;
        }}
        .block-container {{
            padding-top: 3.1rem !important;
            max-width: 1260px !important;
        }}
        code {{
            background: {t['table_head']} !important;
            color: {t['text']} !important;
            padding: 2px 6px !important;
            border-radius: 6px !important;
        }}
        header[data-testid="stHeader"] {{ background: transparent !important; }}
        h1, h2, h3, h4, h5, p, span, label, div {{ color: {t['text']}; }}
        .hero-card {{
            background: {t['glass_bg']};
            backdrop-filter: blur(20px) saturate(180%);
            -webkit-backdrop-filter: blur(20px) saturate(180%);
            border: 1px solid {t['glass_border']};
            border-radius: 22px;
            padding: 20px 24px;
            box-shadow: {t['glass_shadow']};
            margin-bottom: 12px;
        }}
        .hero-badge {{
            display: inline-block;
            background: {t['pill_bg']};
            color: {t['pill_text']};
            padding: 4px 12px;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 700;
            margin-bottom: 8px;
        }}
        .hero-title {{ font-size: 1.68rem; font-weight: 800; line-height: 1.25; margin-bottom: 6px; }}
        .hero-sub {{ font-size: 0.93rem; color: {t['text_muted']}; line-height: 1.55; }}
        .kpi-card {{
            background: {t['glass_bg']};
            backdrop-filter: blur(18px);
            border: 1px solid {t['glass_border']};
            border-radius: 18px;
            padding: 14px 16px;
            box-shadow: {t['glass_shadow']};
            min-height: 108px;
            display: flex;
            flex-direction: column;
            justify-content: space-between;
        }}
        .kpi-label {{ font-size: 0.82rem; color: {t['text_muted']}; font-weight: 600; }}
        .kpi-val {{ font-size: 1.48rem; font-weight: 800; margin: 2px 0; }}
        .kpi-sub {{ font-size: 0.78rem; color: {t['text_muted']}; }}
        .glass-notice {{
            backdrop-filter: blur(18px);
            border-radius: 16px;
            padding: 13px 16px;
            margin: 8px 0 12px 0;
            box-shadow: {t['glass_shadow']};
        }}
        .glass-notice-title {{ font-size: 0.98rem; font-weight: 700; margin-bottom: 4px; }}
        .glass-notice-body {{ font-size: 0.89rem; line-height: 1.55; }}
        .chart-heading {{ font-size: 0.97rem; font-weight: 700; margin: 8px 0 4px 0; }}
        .glass-table-wrap {{
            width: 100%;
            overflow-x: auto;
            background: {t['glass_bg']};
            border: 1px solid {t['glass_border']};
            border-radius: 16px;
            box-shadow: {t['glass_shadow']};
            margin: 8px 0 14px 0;
        }}
        .glass-table {{ width: 100%; border-collapse: collapse; font-size: 0.85rem; }}
        .glass-table th {{
            background: {t['table_head']};
            padding: 9px 10px;
            text-align: left;
            font-weight: 700;
            border-bottom: 1px solid {t['glass_border']};
            white-space: nowrap;
        }}
        .glass-table td {{
            padding: 8px 10px;
            border-bottom: 1px solid {t['glass_border']};
        }}
        .glass-table tbody tr:nth-child(even) {{ background: {t['table_alt']}; }}
        div[data-testid="stTabs"] [role="tablist"] {{
            background: {t['glass_bg']};
            border: 1px solid {t['glass_border']};
            border-radius: 16px;
            padding: 5px;
            gap: 6px;
        }}
        div[data-testid="stTabs"] [role="tab"] {{
            border-radius: 12px !important;
            padding: 6px 14px !important;
            font-weight: 600 !important;
        }}
        div[data-testid="stTabs"] [role="tab"][aria-selected="true"] {{
            background: {t['primary']} !important;
            color: #FFFFFF !important;
        }}
        div[data-testid="stTabs"] [role="tab"][aria-selected="true"] * {{
            color: #FFFFFF !important;
        }}
        div[data-testid="stButton"] button,
        div[data-testid="stDownloadButton"] button {{
            border-radius: 12px !important;
            font-weight: 600 !important;
            background: {t['glass_bg']} !important;
            color: {t['text']} !important;
            border: 1px solid {t['glass_border']} !important;
            box-shadow: {t['glass_shadow']} !important;
        }}
        div[data-testid="stButton"] button * ,
        div[data-testid="stDownloadButton"] button * {{
            color: {t['text']} !important;
        }}
        div[data-testid="stButton"] button[kind="primary"] {{
            background: {t['primary']} !important;
            color: #FFFFFF !important;
            border-color: {t['primary']} !important;
        }}
        div[data-testid="stButton"] button[kind="primary"] * {{
            color: #FFFFFF !important;
        }}
        [data-testid="stFileUploaderDropzone"] {{
            background: {t['glass_bg']} !important;
            border: 1px dashed {t['glass_border']} !important;
            border-radius: 16px !important;
            color: {t['text']} !important;
        }}
        [data-testid="stFileUploaderDropzone"] * {{
            color: {t['text']} !important;
        }}
        [data-testid="stFileUploaderDropzone"] button {{
            background: {t['primary']} !important;
            color: #FFFFFF !important;
            border: none !important;
            border-radius: 10px !important;
        }}
        [data-testid="stFileUploaderDropzone"] button * {{
            color: #FFFFFF !important;
        }}
        div[role="radiogroup"] label {{
            background: {t['glass_bg']};
            border: 1px solid {t['glass_border']};
            border-radius: 12px;
            padding: 6px 12px !important;
            margin-right: 6px !important;
        }}
        .algo-flow {{
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: 10px;
            margin: 8px 0 12px 0;
        }}
        .algo-stage {{
            background: {t['glass_bg']};
            border: 1px solid {t['glass_border']};
            border-top: 3px solid {t['primary']};
            border-radius: 16px;
            padding: 12px 14px;
            box-shadow: {t['glass_shadow']};
        }}
        .algo-num {{ font-size: 0.74rem; font-weight: 700; color: {t['primary']}; }}
        .algo-ttl {{ font-size: 0.94rem; font-weight: 700; margin: 3px 0; }}
        .algo-desc {{ font-size: 0.81rem; color: {t['text_muted']}; line-height: 1.45; }}
        .formula-box {{
            font-family: "JetBrains Mono", Consolas, monospace;
            font-size: 0.80rem;
            background: {t['table_head']};
            border: 1px solid {t['glass_border']};
            border-radius: 10px;
            padding: 8px 12px;
            margin: 6px 0;
            overflow-x: auto;
            line-height: 1.5;
        }}
        @media (max-width: 768px) {{
            div[data-testid="stTabs"] [role="tablist"] {{
                overflow-x: auto !important;
                flex-wrap: nowrap !important;
            }}
            .algo-flow {{ grid-template-columns: 1fr !important; }}
            .hero-title {{ font-size: 1.28rem !important; }}
            .kpi-val {{ font-size: 1.25rem !important; }}
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_kpi(label: str, val: str, sub: str, accent: str | None = None) -> None:
    style = f"color:{accent};" if accent else ""
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{html.escape(label)}</div>
            <div class="kpi-val" style="{style}">{html.escape(val)}</div>
            <div class="kpi-sub">{html.escape(sub)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_notice(title: str, body_html: str, tone: str, t: dict) -> None:
    bg, bd = {
        "ok": (t["notice_ok_bg"], t["notice_ok_bd"]),
        "warn": (t["notice_warn_bg"], t["notice_warn_bd"]),
        "red": (t["notice_red_bg"], t["notice_red_bd"]),
        "purple": (t["notice_purple_bg"], t["notice_purple_bd"]),
    }.get(tone, (t["notice_info_bg"], t["notice_info_bd"]))
    st.markdown(
        f"""
        <div class="glass-notice" style="background:{bg}; border:1px solid {bd};">
            <div class="glass-notice-title">{html.escape(title)}</div>
            <div class="glass-notice-body">{body_html}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_table(df: pd.DataFrame) -> None:
    head = "".join(f"<th>{html.escape(str(c))}</th>" for c in df.columns)
    rows_html = []
    for _, r in df.iterrows():
        tds = "".join(f"<td>{html.escape(str(r[c]))}</td>" for c in df.columns)
        rows_html.append(f"<tr>{tds}</tr>")
    st.markdown(
        f'<div class="glass-table-wrap"><table class="glass-table"><thead><tr>{head}</tr></thead><tbody>{"".join(rows_html)}</tbody></table></div>',
        unsafe_allow_html=True,
    )


def style_plotly(fig: go.Figure, t: dict, height: int = 360) -> go.Figure:
    fig.update_layout(
        height=height,
        margin=dict(l=20, r=44, t=36, b=48),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=t["text"], family="Microsoft JhengHei, sans-serif", size=12),
        legend=dict(orientation="h", yanchor="bottom", y=1.03, xanchor="right", x=1),
    )
    fig.update_xaxes(
        automargin=True,
        title_standoff=14,
        gridcolor=t["plot_grid"],
        zerolinecolor=t["plot_grid"],
        linecolor=t["glass_border"],
    )
    fig.update_yaxes(
        automargin=True,
        title_standoff=14,
        gridcolor=t["plot_grid"],
        zerolinecolor=t["plot_grid"],
        linecolor=t["glass_border"],
    )
    return fig


def show_plotly(fig: go.Figure) -> None:
    st.plotly_chart(fig, width="stretch", theme=None, config={"displayModeBar": False, "responsive": True})


@st.cache_resource
def load_engine() -> PostOpeningAMLEngine | None:
    return PostOpeningAMLEngine(BUNDLE_PATH) if BUNDLE_PATH.is_file() else None


@st.cache_data
def load_metrics() -> dict:
    with open(METRICS_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data
def load_rbih_metrics() -> dict | None:
    if not RBIH_METRICS_PATH.is_file():
        return None
    with open(RBIH_METRICS_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data
def load_samples() -> pd.DataFrame:
    return pd.read_csv(SAMPLES_PATH)


@st.cache_data
def load_quadrant() -> pd.DataFrame:
    return pd.read_csv(QUADRANT_PATH)


def main() -> None:
    if "p2_theme" not in st.session_state:
        st.session_state["p2_theme"] = "light"

    t = get_theme_tokens(st.session_state["p2_theme"])
    inject_css(t)

    top_l, top_r = st.columns([4.5, 1.3], vertical_alignment="center")
    with top_l:
        st.caption("🛡️ 國立臺北教育大學 AIM 2026｜AI 程式設計組（508 萬筆跨國銀行交易嚴格時序實測）")
    with top_r:
        btn_lbl = "☀️ 切換淺色模式" if t["is_dark"] else "🌙 切換深色模式"
        if st.button(btn_lbl, width="stretch"):
            st.session_state["p2_theme"] = "light" if t["is_dark"] else "dark"
            st.rerun()

    st.markdown(
        """
        <div class="hero-card">
            <div class="hero-badge">國立臺北教育大學 AIM 2026｜AI 程式設計組參賽系統（Zero-PII 跨國通用引擎）</div>
            <div class="hero-title">🛡️ 打詐不誤鎖：銀行開戶後人頭帳戶與被害流出雙向診斷系統</div>
            <div class="hero-sub">
                貼合台灣「雙證件即可開戶、防詐重點在開戶後監測」法規實務：完全不依賴年齡、姓名或 KYC 個資，僅憑純交易金流與 1-Hop 圖譜拓撲，
                同步診斷<b>「人頭收款／快進快出風險」</b>與<b>「疑似被害大額流出風險」</b>，並透過行為分群校準把高頻正常戶誤鎖率由 <b>14.60% 驟降至 5.56%</b>！
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    engine = load_engine()
    if engine is None or not METRICS_PATH.is_file():
        render_notice(
            "尚未偵測到 Phase 2 模型與實測檔",
            "請先執行 <code>python -m src.train_pipeline --source ibm_aml --tx data/raw/HI-Small_Trans.csv</code>。",
            "warn",
            t,
        )
        return

    metrics = load_metrics()
    samples_df = load_samples()
    quad_df = load_quadrant()

    tab1, tab2, tab3, tab4, tab5 = st.tabs(
        [
            "🔍 單一帳戶雙向診斷",
            "🧬 演算法與 508 萬筆盲測",
            "🛡️ 高頻正常戶防誤鎖",
            "🌍 跨國三資料集與批次試算",
            "✅ 測試案例驗收",
        ]
    )

    # ==================================================================
    # TAB 1: Dual-Risk Single Account Diagnosis
    # ==================================================================
    with tab1:
        if "p2_case_idx" not in st.session_state:
            st.session_state["p2_case_idx"] = 0

        st.markdown("##### ⚡ 一鍵切換真實盲測帳戶（IBM AML 未來時間窗未見帳戶）")
        btn_cols = st.columns(len(samples_df))
        for idx, row in samples_df.iterrows():
            with btn_cols[idx]:
                short_title = str(row.get("case_title", row["account_id"])).split("（")[0]
                short_title = short_title.replace("疑似被害異常流出戶", "疑似被害流出戶")
                is_active = st.session_state["p2_case_idx"] == idx
                if st.button(
                    f"{'▶ ' if is_active else ''}{short_title}",
                    key=f"case_btn_{idx}",
                    type="primary" if is_active else "secondary",
                    width="stretch",
                ):
                    st.session_state["p2_case_idx"] = idx
                    st.rerun()

        cur_row = samples_df.iloc[st.session_state["p2_case_idx"]].to_dict()
        feat_dict = {col: float(cur_row.get(col, 0.0)) for col in FEATURE_COLUMNS}
        diag = engine.diagnose_single(feat_dict)

        # Action callout banner
        if diag["merchant_rescued"]:
            render_notice(
                "🛡️ 防誤鎖平反成功：保護高頻正常商戶／活絡戶！",
                (
                    f"帳戶 <code>{html.escape(str(cur_row['account_id']))}</code> 屬於<b>高頻活絡帳戶</b>"
                    f"（人頭風險 <b>{diag['mule_prob']*100:.2f}%</b>）：在傳統單一門檻 (<b>{diag['global_threshold']*100:.2f}%</b>) "
                    f"下會遭到<b>無辜誤鎖</b>；經行為分群門檻校準 (<b>{diag['group_threshold']*100:.2f}%</b>) 後安全放行！"
                ),
                "ok",
                t,
            )
        else:
            tone = "red" if "紅燈" in diag["quadrant_label"] or "雙重" in diag["quadrant_label"] else (
                "purple" if "疑似被害" in diag["quadrant_label"] else (
                    "warn" if "黃燈" in diag["quadrant_label"] or "交集" in diag["quadrant_label"] else "ok"
                )
            )
            true_lbl = "🚨 歷史真實涉詐/洗錢帳戶" if int(cur_row.get("is_mule", 0)) == 1 else "✅ 正常往來帳戶"
            render_notice(
                f"診斷結果：{diag['quadrant_label']}",
                (
                    f"盲測帳戶 <code>{html.escape(str(cur_row['account_id']))}</code>（{html.escape(str(cur_row.get('case_title', '')))}）｜"
                    f"真實標籤：<b>{true_lbl}</b>｜套用門檻：黃燈 <b>{diag['group_threshold']*100:.1f}%</b> / 紅燈 <b>{diag['red_threshold']*100:.1f}%</b>"
                ),
                tone,
                t,
            )

        k1, k2, k3, k4 = st.columns(4)
        with k1:
            render_kpi(
                "人頭中繼風險（Ensemble）",
                f"{diag['mule_prob']*100:.2f}%",
                f"HistGBM {diag['hgb_prob']*100:.1f}% × LR {diag['lr_prob']*100:.1f}%",
                t["red"] if diag["mule_prob"] >= diag["red_threshold"] else (t["amber"] if diag["grouped_flagged"] else t["teal"]),
            )
        with k2:
            render_kpi(
                "疑似被害異常流出風險",
                f"{diag['victim_risk']*100:.1f}%",
                f"異常勸阻警戒線：{diag['victim_threshold']*100:.1f}%（Top 1.5%）",
                t["purple"] if diag["victim_flagged"] else t["teal"],
            )
        with k3:
            tier_txt = "高頻活絡戶" if diag["is_high_freq"] else "一般交易戶"
            render_kpi(
                "帳戶行為活躍層級",
                tier_txt,
                f"日均 {feat_dict['tx_per_window_day']:.2f} 筆（切點 {engine.high_freq_cutoff:.2f}）",
                t["amber"] if diag["is_high_freq"] else t["primary"],
            )
        with k4:
            render_kpi(
                "K-Means 行為偏離度",
                f"{diag['km_min_dist']:.2f}",
                f"常態中位數 {engine.normal_km_median:.2f}（越遠越異常）",
                t["amber"] if diag["km_min_dist"] > engine.normal_km_median * 1.4 else t["teal"],
            )

        # 2D Dual-Risk Quadrant Scatter Plot
        c_quad, c_attr = st.columns([1.15, 1.0], gap="medium")
        with c_quad:
            st.markdown('<div class="chart-heading">🧭 雙向風險四象限圖（人頭中繼 vs. 被害異常流出）</div>', unsafe_allow_html=True)
            fig_q = go.Figure()
            norm_q = quad_df[quad_df["is_mule"] == 0]
            mule_q = quad_df[quad_df["is_mule"] == 1]
            fig_q.add_trace(
                go.Scattergl(
                    x=norm_q["mule_risk_prob"] * 100,
                    y=norm_q["victim_outflow_risk"] * 100,
                    mode="markers",
                    name="正常盲測戶",
                    marker=dict(size=5, color="rgba(148,163,184,0.48)" if t["is_dark"] else "rgba(100,116,139,0.28)"),
                )
            )
            fig_q.add_trace(
                go.Scattergl(
                    x=mule_q["mule_risk_prob"] * 100,
                    y=mule_q["victim_outflow_risk"] * 100,
                    mode="markers",
                    name="真實涉詐/人頭戶",
                    marker=dict(size=6, color=t["red"], opacity=0.72),
                )
            )
            fig_q.add_trace(
                go.Scatter(
                    x=[diag["mule_prob"] * 100],
                    y=[diag["victim_risk"] * 100],
                    mode="markers+text",
                    name="目前診斷帳戶",
                    text=["★ 本戶"],
                    textposition="top center",
                    marker=dict(size=16, symbol="star", color=t["primary"], line=dict(width=2, color="#FFFFFF")),
                )
            )
            fig_q.add_vline(
                x=diag["group_threshold"] * 100,
                line_dash="dash",
                line_color=t["amber"],
                annotation_text="黃燈EDD",
                annotation_position="bottom left",
            )
            fig_q.add_vline(
                x=diag["red_threshold"] * 100,
                line_dash="dot",
                line_color=t["red"],
                annotation_text="紅燈暫控",
                annotation_position="top right",
            )
            fig_q.add_hline(
                y=diag["victim_threshold"] * 100,
                line_dash="dash",
                line_color=t["purple"],
                annotation_text="被害勸阻線",
                annotation_position="top left",
            )
            fig_q.update_xaxes(title="人頭中繼風險分 (%)", range=[-2, 104])
            fig_q.update_yaxes(title="疑似被害異常流出分 (%)", range=[-2, 108])
            show_plotly(style_plotly(fig_q, t, height=390))

        with c_attr:
            st.markdown('<div class="chart-heading">🔍 單一帳戶局部遮蔽歸因（為何給出此分數？）</div>', unsafe_allow_html=True)
            exp_df = engine.explain_single(feat_dict, top_k=8).iloc[::-1]
            colors = [t["red"] if v > 0 else t["teal"] for v in exp_df["delta_pp"]]
            max_abs = max(float(exp_df["delta_pp"].abs().max()), 5.0)
            fig_a = go.Figure(
                go.Bar(
                    x=exp_df["delta_pp"],
                    y=exp_df["label"],
                    orientation="h",
                    marker_color=colors,
                    text=[f"{v:+.1f}%" for v in exp_df["delta_pp"]],
                    textposition="outside",
                    cliponaxis=False,
                )
            )
            fig_a.add_vline(x=0, line_color=t["text_muted"], line_width=1)
            fig_a.update_xaxes(title="風險分推升（紅）/ 降低（綠）百分點", range=[-max_abs * 1.32, max_abs * 1.32])
            show_plotly(style_plotly(fig_a, t, height=390))

        # Live What-If Behavioral Counterfactual Stress Test
        st.markdown("##### 🧪 即時行為反事實壓力測試（一鍵模擬帳戶開戶後行為突變）")
        wf_choice = st.radio(
            "選擇行為突變劇本",
            [
                "🚨 模擬淪為快進快出人頭戶（跨行電子轉帳 100% ＋ 快進快出貼近 0.98 ＋ 1h 密集爆發）",
                "💜 模擬疑似被詐被害人（單向淨流出 100% ＋ 後期大額突發流出飆升）",
                "🛍️ 模擬正常高頻網拍／商戶（高交易筆數但低跨行電子洗錢、低深夜）",
            ],
            horizontal=True,
            label_visibility="collapsed",
        )
        cf_feat = dict(feat_dict)
        if wf_choice.startswith("🚨"):
            cf_feat.update(
                {
                    "cross_bank_ratio": 1.0,
                    "elec_transfer_ratio": 0.95,
                    "pass_through_closeness": 0.98,
                    "pass_through_ratio": 0.99,
                    "burst_1h_ratio": 0.85,
                    "night_tx_ratio": 0.45,
                    "in_degree_per_day": max(cf_feat["in_degree_per_day"], 4.0),
                    "out_degree_per_day": max(cf_feat["out_degree_per_day"], 4.0),
                }
            )
        elif wf_choice.startswith("💜"):
            cf_feat.update(
                {
                    "net_outflow_ratio": 1.0,
                    "late_outflow_spike": 12.5,
                    "out_max_log": 11.5,
                    "large_single_out_ratio": 0.95,
                    "cross_bank_ratio": 1.0,
                    "elec_transfer_ratio": 1.0,
                    "out_tx_per_day": max(cf_feat["out_tx_per_day"], 1.5),
                }
            )
        else:
            cf_feat.update(
                {
                    "tx_per_window_day": max(engine.high_freq_cutoff * 2.0, 5.0),
                    "elec_transfer_ratio": 0.05,
                    "cross_bank_ratio": 0.15,
                    "night_tx_ratio": 0.02,
                    "pass_through_closeness": 0.10,
                    "card_ratio": 0.55,
                }
            )
        cf_diag = engine.diagnose_single(cf_feat)
        w1, w2 = st.columns(2)
        with w1:
            render_notice(
                "📌 原始帳戶行為",
                f"人頭風險：<b>{diag['mule_prob']*100:.2f}%</b> ｜ 被害流出風險：<b>{diag['victim_risk']*100:.1f}%</b><br>處置結論：<b>{html.escape(diag['quadrant_label'])}</b>",
                "info",
                t,
            )
        with w2:
            d_mule = (cf_diag["mule_prob"] - diag["mule_prob"]) * 100
            d_vic = (cf_diag["victim_risk"] - diag["victim_risk"]) * 100
            render_notice(
                "🧪 行為突變模擬結果",
                f"人頭風險：<b>{cf_diag['mule_prob']*100:.2f}%</b>（{d_mule:+.2f}%）｜ 被害流出風險：<b>{cf_diag['victim_risk']*100:.1f}%</b>（{d_vic:+.1f}%）<br>處置結論：<b>{html.escape(cf_diag['quadrant_label'])}</b>",
                "red" if d_mule > 10 else ("purple" if d_vic > 15 else "ok"),
                t,
            )

    # ==================================================================
    # TAB 2: Algorithm Blueprint & 5.08M Blind Test Benchmark
    # ==================================================================
    with tab2:
        st.markdown("##### 🧬 四階段無洩漏開戶後演算法架構（零個資 × 1-Hop 圖譜 × 行為分群校準）")
        st.markdown(
            """
            <div class="algo-flow">
                <div class="algo-stage">
                    <div class="algo-num">STAGE 0｜零個資通用轉接</div>
                    <div class="algo-ttl">6 欄金流標準化與嚴格時序切分</div>
                    <div class="algo-desc">統一 IBM AML / 玉山 AI CUP / RBIH 欄位；嚴格按時間前 65% 訓練、中 15% 校準、後 20% 盲測，並以 [p02, p98] 視窗跨度正規化消除尾端漂移。</div>
                </div>
                <div class="algo-stage">
                    <div class="algo-num">STAGE 1｜行為＋1-Hop 圖譜</div>
                    <div class="algo-ttl">32 維特徵 × Normal-Only K-Means</div>
                    <div class="algo-desc">不碰個資與未來標籤，於視窗內萃取快進快出比、跨行電子轉帳比、1 小時爆發度與 1-Hop 鄰居轉出/匯入度，再以正常戶 K=5 群心算偏離距離。</div>
                </div>
                <div class="algo-stage">
                    <div class="algo-num">STAGE 2｜融合模型與雙向診斷</div>
                    <div class="algo-ttl">HistGBM + LR Ensemble × 被害流出</div>
                    <div class="algo-desc">在驗證集依 PR-AUC 最佳化融合權重 (0.35 HistGBM + 0.65 LR)，ROC-AUC 達 0.9215；同步計算無監督被害異常流出分作為關懷勸阻訊號。</div>
                </div>
                <div class="algo-stage">
                    <div class="algo-num">STAGE 3｜防誤鎖校準與 XAI</div>
                    <div class="algo-ttl">行為分群門檻 × 局部遮蔽歸因</div>
                    <div class="algo-desc">依日均活躍層級獨立對齊 5% 誤鎖線，將高頻正常戶誤鎖由 14.60% 砍至 5.56%（均衡比 0.9424），並以向量化局部遮蔽即時拆解風險來源。</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        f_l, f_r = st.columns(2, gap="medium")
        with f_l:
            render_notice(
                "📐 核心數學定義（Stage 1–2：圖譜正規化與融合模型）",
                (
                    "<div class='formula-box'>"
                    "window_days = max((Q_98(t) - Q_02(t)) / 24h, 0.25)<br>"
                    "d_min(x) = min_{k=1..5} || z(x) - μ_k ||_2 ,  μ_k ∈ KMeans(D_train | y=0)<br>"
                    "p_ens(x) = w* · p_HistGBM(x, d_min) + (1 - w*) · p_LR(x, d_min)  (w* = 0.35)"
                    "</div>"
                    "<b>白話導讀：</b>先把不同天數的交易視窗拉齊到「每天平均幾筆」，再只讓 AI 記住正常帳戶的 5 種典型長相（K-Means），離正常越遠加上線性＋梯度提升樹融合，就能精準抓出跨行洗錢人頭戶。"
                ),
                "info",
                t,
            )
        with f_r:
            render_notice(
                "⚖️ 雙向驗證邊界（誠實界定監督 vs. 無監督訊號）",
                (
                    "<div class='formula-box'>"
                    "τ_g* = inf { τ ∈ (0,1) : FPR_val(τ | G=g) ≤ 0.05 },  g ∈ {一般戶, 高頻活絡戶}<br>"
                    "S_victim(x) = 0.30·NetOut + 0.30·σ(Spike) + 0.25·σ(OutMax) + 0.15·CrossElec"
                    "</div>"
                    "<b>嚴謹聲明：</b>「人頭／洗錢帳戶」以 IBM AML 508 萬筆真實標籤做嚴格未來盲測（ROC-AUC <b>0.9215</b>）；「疑似被害異常流出」則為無監督突發大額單向流出預警指標（Top 1.5% 關懷勸阻），絕不混淆標籤來源。"
                ),
                "purple",
                t,
            )

        sp = metrics["splits"]
        render_notice(
            "⏱️ 嚴格時序切分（5,078,345 筆真實跨國銀行交易，絕無資料洩漏）",
            (
                f"訓練期（前 65%）：<b>{sp['train_accounts']:,}</b> 戶（涉詐 {sp['train_mules']:,}） → "
                f"校準期（中 15%，{sp['val_start']} 起）：<b>{sp['val_accounts']:,}</b> 戶（涉詐 {sp['val_mules']:,}） → "
                f"<b>未來盲測期（後 20%，{sp['test_start']} 起）：{sp['test_accounts']:,} 戶（涉詐 {sp['test_mules']:,}，極度不平衡 0.62%）</b>"
            ),
            "info",
            t,
        )

        m_rows = []
        for m_name, m_data in metrics["models"].items():
            at5 = m_data["at_5pct_fpr"]
            at1 = m_data.get("at_1pct_fpr")
            m_rows.append(
                {
                    "模型": m_name,
                    "盲測 ROC-AUC": f"{m_data['roc_auc']:.4f}",
                    "盲測 PR-AUC": f"{m_data['pr_auc']:.4f}",
                    "5%校準 抓詐率": f"{at5['recall']*100:.2f}%",
                    "5%校準 實際誤鎖率": f"{at5['fpr']*100:.2f}%",
                    "5%校準 精準度": f"{at5['precision']*100:.2f}%",
                    "紅燈 精準/誤鎖": f"{at1['precision']*100:.1f}% / {at1['fpr']*100:.2f}%" if at1 else "—",
                }
            )
        render_table(pd.DataFrame(m_rows))

        c_m1, c_m2 = st.columns(2, gap="medium")
        with c_m1:
            st.markdown('<div class="chart-heading">📈 三大核心模型盲測表現比較（ROC-AUC / PR-AUC）</div>', unsafe_allow_html=True)
            names = list(metrics["models"].keys())
            aucs = [metrics["models"][k]["roc_auc"] for k in names]
            prs = [metrics["models"][k]["pr_auc"] for k in names]
            fig_m = go.Figure()
            fig_m.add_trace(go.Bar(name="ROC-AUC", x=names, y=aucs, marker_color=t["primary"], text=[f"{v:.4f}" for v in aucs], textposition="outside"))
            fig_m.add_trace(go.Bar(name="PR-AUC (基準 0.0062)", x=names, y=prs, marker_color=t["teal"], text=[f"{v:.4f}" for v in prs], textposition="outside"))
            fig_m.update_layout(barmode="group")
            fig_m.update_yaxes(range=[0, 1.08])
            show_plotly(style_plotly(fig_m, t, height=350))

        with c_m2:
            st.markdown('<div class="chart-heading">🧬 Top 12 關鍵行為與 1-Hop 圖譜特徵重要度</div>', unsafe_allow_html=True)
            imp_df = pd.DataFrame(metrics["top_feature_importance"]).iloc[::-1]
            imp_df["zh"] = imp_df["feature"].map(lambda c: FEATURE_ZH_LABELS.get(c, c))
            max_imp = max(float(imp_df["importance"].max()), 0.05)
            fig_imp = go.Figure(
                go.Bar(
                    x=imp_df["importance"],
                    y=imp_df["zh"],
                    orientation="h",
                    marker_color=t["purple"],
                    text=[f"{v:.4f}" for v in imp_df["importance"]],
                    textposition="outside",
                    cliponaxis=False,
                )
            )
            fig_imp.update_xaxes(title="Permutation Importance (ROC-AUC 降幅)", range=[0, max_imp * 1.28])
            show_plotly(style_plotly(fig_imp, t, height=380))

    # ==================================================================
    # TAB 3: Taiwan High-Frequency Account False-Freeze Audit
    # ==================================================================
    with tab3:
        audit = metrics["behavioral_false_freeze_audit"]
        g_aud = audit["global_single_threshold"]
        f_aud = audit["group_calibrated_threshold"]

        render_notice(
            "💡 為什麼台灣銀行特別需要「高頻活絡戶防誤鎖」？（從歐美年齡公平升級為台灣商戶公平）",
            (
                "台灣 2025–2026 年間許多正常<b>網拍賣家、團購主、外送員</b>因收付筆數多，常遭傳統單一門檻 AI 誤判為人頭戶而預防性凍結。"
                "本系統將 Phase 1 的分群門檻數學框架無縫升級，在驗證集獨立校準<b>「一般帳戶」</b>與<b>「高頻活絡戶（日均交易量 Top 15%）」</b>的 5% 誤鎖上限，"
                "實測大幅壓低高頻正常戶誤鎖率！"
            ),
            "info",
            t,
        )

        a1, a2, a3, a4 = st.columns(4)
        with a1:
            render_kpi(
                "高頻活絡戶誤鎖率（校正前）",
                f"{g_aud['high_freq_accounts']['fpr']*100:.2f}%",
                f"無辜誤鎖 {g_aud['high_freq_accounts']['false_freezes']:,} 戶",
                t["red"],
            )
        with a2:
            render_kpi(
                "高頻活絡戶誤鎖率（校正後）",
                f"{f_aud['high_freq_accounts']['fpr']*100:.2f}%",
                f"無辜誤鎖降至 {f_aud['high_freq_accounts']['false_freezes']:,} 戶",
                t["teal"],
            )
        with a3:
            render_kpi(
                "行為族群防誤鎖均衡比",
                f"{f_aud['parity_ratio']:.4f}",
                f"校正前僅 {g_aud['parity_ratio']:.4f}（越近 1 越公平）",
                t["primary"],
            )
        with a4:
            render_kpi(
                "整體抓詐率維持度",
                f"{f_aud['overall_recall']*100:.2f}%",
                f"單一門檻為 {g_aud['overall_recall']*100:.2f}%",
                t["teal"],
            )

        st.markdown('<div class="chart-heading">⚖️ 傳統單一門檻 vs. 行為分群校準：一般戶與高頻活絡戶誤鎖率對比</div>', unsafe_allow_html=True)
        fig_f = go.Figure()
        fig_f.add_trace(
            go.Bar(
                name="一般交易戶誤鎖率 (FPR)",
                x=["傳統單一門檻", "本系統行為分群校準"],
                y=[g_aud["regular_accounts"]["fpr"] * 100, f_aud["regular_accounts"]["fpr"] * 100],
                marker_color=t["primary"],
                text=[f"{g_aud['regular_accounts']['fpr']*100:.2f}%", f"{f_aud['regular_accounts']['fpr']*100:.2f}%"],
                textposition="outside",
            )
        )
        fig_f.add_trace(
            go.Bar(
                name="高頻活絡戶誤鎖率 (模擬網拍/外送)",
                x=["傳統單一門檻", "本系統行為分群校準"],
                y=[g_aud["high_freq_accounts"]["fpr"] * 100, f_aud["high_freq_accounts"]["fpr"] * 100],
                marker_color=t["red"],
                text=[f"{g_aud['high_freq_accounts']['fpr']*100:.2f}%", f"{f_aud['high_freq_accounts']['fpr']*100:.2f}%"],
                textposition="outside",
            )
        )
        fig_f.add_hline(y=5.0, line_dash="dash", line_color=t["amber"], annotation_text="銀行誤鎖紅線 5%", annotation_position="top left")
        fig_f.update_layout(barmode="group")
        fig_f.update_yaxes(title="正常戶誤鎖率 (%)", range=[0, 17.5])
        show_plotly(style_plotly(fig_f, t, height=360))

        trade_df = pd.DataFrame(
            [
                {
                    "策略": "傳統單一門檻（Global 5% FPR）",
                    "一般戶誤鎖率": f"{g_aud['regular_accounts']['fpr']*100:.2f}%",
                    "高頻活絡戶誤鎖率": f"{g_aud['high_freq_accounts']['fpr']*100:.2f}%",
                    "防誤鎖均衡比": f"{g_aud['parity_ratio']:.4f}",
                    "整體抓詐率": f"{g_aud['overall_recall']*100:.2f}%",
                    "整體精準度": f"{g_aud['overall_precision']*100:.2f}%",
                },
                {
                    "策略": "本系統行為分群校準（Group-Aligned）",
                    "一般戶誤鎖率": f"{f_aud['regular_accounts']['fpr']*100:.2f}%",
                    "高頻活絡戶誤鎖率": f"{f_aud['high_freq_accounts']['fpr']*100:.2f}%",
                    "防誤鎖均衡比": f"{f_aud['parity_ratio']:.4f}",
                    "整體抓詐率": f"{f_aud['overall_recall']*100:.2f}%",
                    "整體精準度": f"{f_aud['overall_precision']*100:.2f}%",
                },
            ]
        )
        render_table(trade_df)

    # ==================================================================
    # TAB 4: Multi-Country Cross-Benchmark & Batch CSV Scorer
    # ==================================================================
    with tab4:
        rbih_m = load_rbih_metrics()
        st.markdown("##### 🌍 零個資跨國三資料集實測對照（統一 6 欄通用金流介面 × 雙國 922 萬筆實證）")

        ibm_ens = metrics["models"]["Ensemble_Blend"]
        rbih_hgb = rbih_m["models"]["HistGBM"] if rbih_m else None
        rbih_ens = rbih_m["models"]["Ensemble_Blend"] if rbih_m else None

        adapter_df = pd.DataFrame(
            [
                {
                    "資料集": "IBM AML (HI-Small)",
                    "地區／情境": "跨國多幣別銀行間轉帳",
                    "實測規模": "5,078,345 筆 / 356,396 盲測戶",
                    "最佳 ROC-AUC": f"{ibm_ens['roc_auc']:.4f} (Ensemble)",
                    "PR-AUC (倍數)": f"{ibm_ens['pr_auc']:.4f} (36.2x)",
                    "5% 校準抓詐/誤鎖": f"{ibm_ens['at_5pct_fpr']['recall']*100:.1f}% / {ibm_ens['at_5pct_fpr']['fpr']*100:.2f}%",
                    "紅燈精準度": f"{ibm_ens['at_1pct_fpr']['precision']*100:.1f}%",
                    "狀態": "✅ 已完成嚴格時序實測",
                },
                {
                    "資料集": "RBIH NFPC (India)",
                    "地區／情境": "亞洲低門檻開戶＋24H UPI 即時轉",
                    "實測規模": f"{rbih_m['total_transactions_pre_flag']:,} 筆事前交易 / {rbih_m['labeled_accounts']:,} 戶" if rbih_m else "708 萬筆",
                    "最佳 ROC-AUC": f"{rbih_hgb['roc_auc']:.4f} (HistGBM)" if rbih_hgb else "—",
                    "PR-AUC (倍數)": f"{rbih_hgb['pr_auc']:.4f} (16.4x)" if rbih_hgb else "—",
                    "5% 校準抓詐/誤鎖": f"{rbih_hgb['at_5pct_fpr']['recall']*100:.1f}% / {rbih_hgb['at_5pct_fpr']['fpr']*100:.2f}%" if rbih_hgb else "—",
                    "紅燈精準度": f"{rbih_ens['at_1pct_fpr']['precision']*100:.1f}%" if rbih_ens else "—",
                    "狀態": "✅ 已完成事前防洩漏 5-Fold 實測" if rbih_m else "🔧 Adapter 已就緒",
                },
                {
                    "資料集": "玉山 AI CUP 2025",
                    "地區／情境": "台灣銀行去識別化警示帳戶",
                    "實測規模": "~400 萬筆（原 T-Brain 已下架）",
                    "最佳 ROC-AUC": "Adapter 已就緒",
                    "PR-AUC (倍數)": "零個資 6 欄相容",
                    "5% 校準抓詐/誤鎖": "放入 CSV 即跑",
                    "紅燈精準度": "—",
                    "狀態": "🔧 預留台灣本土轉接器",
                },
            ]
        )
        render_table(adapter_df)

        if rbih_m is not None and rbih_hgb is not None and rbih_ens is not None:
            st.markdown('<div class="chart-heading">🌐 跨國雙資料集實證對比：同一套 32 維零個資引擎直測 IBM AML vs. 印度央行 RBIH NFPC</div>', unsafe_allow_html=True)
            fig_cc = go.Figure()
            cats = ["ROC-AUC (%)", "PR-AUC (%)", "5% 校準抓詐率 (%)", "紅燈 1% 精準度 (%)"]
            ibm_vals = [
                ibm_ens["roc_auc"] * 100,
                ibm_ens["pr_auc"] * 100,
                ibm_ens["at_5pct_fpr"]["recall"] * 100,
                ibm_ens["at_1pct_fpr"]["precision"] * 100,
            ]
            rbih_vals = [
                rbih_hgb["roc_auc"] * 100,
                rbih_hgb["pr_auc"] * 100,
                rbih_hgb["at_5pct_fpr"]["recall"] * 100,
                rbih_ens["at_1pct_fpr"]["precision"] * 100,
            ]
            fig_cc.add_trace(
                go.Bar(
                    name="IBM AML（跨國 508 萬筆）",
                    x=cats,
                    y=ibm_vals,
                    marker_color=t["primary"],
                    text=[f"{v:.1f}%" for v in ibm_vals],
                    textposition="outside",
                    cliponaxis=False,
                )
            )
            fig_cc.add_trace(
                go.Bar(
                    name="印度央行 RBIH NFPC（事前 415 萬筆）",
                    x=cats,
                    y=rbih_vals,
                    marker_color=t["teal"],
                    text=[f"{v:.1f}%" for v in rbih_vals],
                    textposition="outside",
                    cliponaxis=False,
                )
            )
            fig_cc.update_layout(barmode="group")
            fig_cc.update_yaxes(title="指標百分比 (%)", range=[0, 108])
            show_plotly(style_plotly(fig_cc, t, height=340))
            render_notice(
                "💡 跨國泛化關鍵結論（零改動特徵直測兩大洲銀行系統）",
                (
                    "完全不改動特徵工程邏輯、不依賴任何個資，同一套 32 維零個資＋1-Hop 圖譜引擎在 <b>IBM AML（508 萬筆）</b>取得 ROC-AUC <b>0.9215</b>，"
                    "直測與台灣情境高度相似的 <b>印度央行 RBIH NFPC（415 萬筆嚴格事前交易，t &lt; mule_flag_date）</b>同樣取得 ROC-AUC <b>0.8651</b>、"
                    "PR-AUC <b>0.4014（16.4 倍）</b>、5% 誤鎖線下抓出 <b>65.0%</b> 人頭戶，紅燈精準度更達 <b>60.0%</b>（誤鎖僅 0.63%）！"
                ),
                "ok",
                t,
            )

        st.markdown("##### 📂 批次交易流水即時診斷（上傳任意通用 5 欄交易 CSV，立即算雙向風險）")
        st.caption("支援欄位：`from_acct, to_acct, timestamp, amount, channel`（不需個資，不需重訓模型）")
        up = st.file_uploader("上傳交易明細 CSV（選填，未上傳則顯示 6 筆精選盲測帳戶批次表）", type=["csv"])
        if up is not None:
            raw_tx = pd.read_csv(up)
            raw_tx["timestamp"] = pd.to_datetime(raw_tx["timestamp"], errors="coerce")
            raw_tx["amount"] = pd.to_numeric(raw_tx["amount"], errors="coerce").fillna(0.0)
            if "channel" not in raw_tx.columns:
                raw_tx["channel"] = "BANK"
            if "is_illicit" not in raw_tx.columns:
                raw_tx["is_illicit"] = 0
            feats = extract_account_features(raw_tx.dropna(subset=["timestamp"]))
            res_rows = []
            for _, r in feats.iterrows():
                d = engine.diagnose_single(r.to_dict())
                res_rows.append(
                    {
                        "帳戶代號": r["account_id"],
                        "人頭風險分": f"{d['mule_prob']*100:.2f}%",
                        "被害流出風險": f"{d['victim_risk']*100:.1f}%",
                        "活躍層級": "高頻活絡" if d["is_high_freq"] else "一般戶",
                        "分級處置建議": d["quadrant_label"],
                    }
                )
            out_df = pd.DataFrame(res_rows)
            render_table(out_df.head(50))
            st.download_button(
                "⬇️ 下載批次雙向診斷結果 CSV",
                data=out_df.to_csv(index=False).encode("utf-8-sig"),
                file_name="post_opening_dual_risk_results.csv",
                mime="text/csv",
            )
        else:
            disp = samples_df[["case_id", "case_title", "account_id", "mule_risk_prob", "victim_outflow_risk", "triage"]].copy()
            disp["mule_risk_prob"] = (disp["mule_risk_prob"] * 100).map(lambda x: f"{x:.2f}%")
            disp["victim_outflow_risk"] = (disp["victim_outflow_risk"] * 100).map(lambda x: f"{x:.1f}%")
            disp.columns = ["案例代號", "情境說明", "帳戶代號", "人頭風險分", "被害流出分", "三層處置"]
            render_table(disp)

    # ==================================================================
    # TAB 5: Automated 6/6 Case Verification & Rubric Mapping
    # ==================================================================
    with tab5:
        all_pass, v_results = verify_all_cases()
        render_notice(
            f"{'✅ 6 / 6 未來盲測案例全數驗收通過（ALL PASS）' if all_pass else '⚠️ 部分案例未通過'}",
            (
                "評審可於本機或雲端直接對照下方 6 筆真實盲測帳戶的「輸入條件 → 預期處置 → 實際輸出」，"
                "亦可於終端機執行 <code>python verify_cases.py</code> 與 <code>pytest -v</code> 一鍵重現（含零金鑰／零個資外洩掃描）。"
            ),
            "ok" if all_pass else "red",
            t,
        )

        v_rows = [
            {
                "案例編號": r["case_id"],
                "情境說明": r["case_title"],
                "帳戶代號": r["account_id"],
                "真實標籤": r["true_label"],
                "人頭風險分": f"{r['mule_prob']*100:.2f}%",
                "被害流出分": f"{r['victim_risk']*100:.1f}%",
                "預期處置": r["expected"],
                "實際輸出": r["actual"],
                "驗收": f"✅ {r['status']}" if r["status"] == "PASS" else f"❌ {r['status']}",
            }
            for r in v_results
        ]
        render_table(pd.DataFrame(v_rows))

        st.markdown("##### 💻 本機 10 秒離線驗收指令與系統規格")
        spec_df = pd.DataFrame(
            [
                {"項目": "一鍵 6/6 案例驗收", "說明": "python verify_cases.py（核對 6 筆未來盲測帳戶之機率、流出風險與處置一致）"},
                {"項目": "自動化單元與資安測試", "說明": "pytest -v（驗證端對端管線、被害流出分離性、6/6 案例與零個資/金鑰外洩）"},
                {"項目": "核心模型封裝大小", "說明": "artifacts/ibm_aml_bundle.joblib 僅 0.59 MB（免 475 MB 原始交易檔即可推論）"},
                {"項目": "零個資與跨行相容性", "說明": "不依賴年齡、姓名或 KYC，僅需 (from_acct, to_acct, timestamp, amount, channel)"},
            ]
        )
        render_table(spec_df)


if __name__ == "__main__":
    main()
