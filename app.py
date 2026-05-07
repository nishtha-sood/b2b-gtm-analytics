"""
app.py  —  B2B GTM Funnel & Unit Economics Dashboard
Run:  streamlit run app.py
"""

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).parent / "src"))

from metrics import (
    calculate_cac,
    calculate_funnel_conversion,
    calculate_ltv,
    calculate_payback_period,
    generate_budget_reallocation_scenarios,
    unit_economics_summary,
    DEFAULT_MONTHLY_SPEND,
    CHANNELS,
    CHURN_BY_SEGMENT,
)

# ─── Colour palette ───────────────────────────────────────────────────────────
NAV   = "#1F3864"
BLUE  = "#2E86AB"
GREEN = "#3BB273"
AMBER = "#F4A261"
RED   = "#E63946"
GREY  = "#6C757D"
LIGHT = "#F8F9FA"

CHANNEL_COLORS = {
    "Outbound Email":  "#4E79A7",
    "LinkedIn Ads":    "#F28E2B",
    "Paid Search":     "#E15759",
    "Referral":        "#76B7B2",
    "Inbound Organic": "#59A14F",
}

# ─── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="B2B GTM Analytics",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(f"""
<style>
    [data-testid="stSidebar"] {{
        background-color: {NAV};
    }}
    [data-testid="stSidebar"] * {{
        color: white !important;
    }}
    [data-testid="stSidebar"] .stSelectbox label,
    [data-testid="stSidebar"] .stMultiSelect label,
    [data-testid="stSidebar"] .stDateInput label,
    [data-testid="stSidebar"] .stSlider label {{
        color: #CBD5E1 !important;
        font-size: 0.85rem;
    }}
    .metric-card {{
        background: white;
        border-radius: 8px;
        padding: 18px 22px;
        border-left: 4px solid {BLUE};
        box-shadow: 0 1px 4px rgba(0,0,0,0.08);
    }}
    .metric-label {{ font-size: 0.78rem; color: {GREY}; text-transform: uppercase; letter-spacing: 0.05em; }}
    .metric-value {{ font-size: 1.8rem; font-weight: 700; color: {NAV}; line-height: 1.2; }}
    .metric-delta {{ font-size: 0.82rem; margin-top: 4px; }}
    .insight-box {{
        background: #EFF6FF;
        border-left: 3px solid {BLUE};
        border-radius: 4px;
        padding: 10px 14px;
        font-size: 0.87rem;
        color: #1e40af;
        margin-bottom: 8px;
    }}
    .page-title {{ color: {NAV}; font-size: 1.6rem; font-weight: 700; margin-bottom: 0; }}
    .page-subtitle {{ color: {GREY}; font-size: 0.92rem; margin-top: 2px; }}
    h3 {{ color: {NAV}; }}
    .stTabs [data-baseweb="tab-list"] {{ gap: 4px; }}
    .stTabs [data-baseweb="tab"] {{
        background-color: #f1f5f9;
        border-radius: 6px 6px 0 0;
        padding: 8px 18px;
        color: {GREY};
    }}
    .stTabs [aria-selected="true"] {{
        background-color: {BLUE} !important;
        color: white !important;
    }}
</style>
""", unsafe_allow_html=True)


# ─── Data loading ─────────────────────────────────────────────────────────────

@st.cache_data
def load_data():
    base = Path(__file__).parent
    pipeline = pd.read_csv(base / "data" / "pipeline_data.csv", parse_dates=[
        "lead_date", "mql_date", "sql_date", "opportunity_date", "close_date"
    ])
    spend = pd.read_csv(base / "data" / "monthly_spend.csv")
    return pipeline, spend


pipeline_raw, spend_df = load_data()


# ─── Sidebar navigation & global filters ──────────────────────────────────────

with st.sidebar:
    st.markdown(f"<div style='font-size:1.1rem;font-weight:700;margin-bottom:6px;color:white;'>📊 GTM Analytics</div>", unsafe_allow_html=True)
    st.markdown("<div style='font-size:0.75rem;color:#94A3B8;margin-bottom:18px;'>B2B SaaS · 24-Month Dataset</div>", unsafe_allow_html=True)

    page = st.selectbox(
        "Navigation",
        [
            "Executive Summary",
            "Funnel Analysis",
            "Unit Economics",
            "Budget Scenario Modeling",
            "Rep & Pipeline Health",
        ],
        label_visibility="collapsed",
    )

    st.markdown("---")
    st.markdown("<div style='font-size:0.78rem;color:#94A3B8;text-transform:uppercase;letter-spacing:0.05em;margin-bottom:8px;'>Global Filters</div>", unsafe_allow_html=True)

    sel_channels = st.multiselect(
        "Channels",
        CHANNELS,
        default=CHANNELS,
    )
    sel_sizes = st.multiselect(
        "Company Size",
        ["SMB", "Mid-Market", "Enterprise"],
        default=["SMB", "Mid-Market", "Enterprise"],
    )
    date_min = pipeline_raw["lead_date"].min().date()
    date_max = pipeline_raw["lead_date"].max().date()
    date_range = st.date_input(
        "Lead Date Range",
        value=(date_min, date_max),
        min_value=date_min,
        max_value=date_max,
    )

    st.markdown("---")
    st.markdown(
        "<div style='font-size:0.72rem;color:#64748B;'>Data: 24 months Jan 2023–Dec 2024<br>"
        "1,000 leads · Seed: 42</div>",
        unsafe_allow_html=True,
    )


# ─── Apply filters ────────────────────────────────────────────────────────────

d0, d1 = (date_range[0], date_range[1]) if len(date_range) == 2 else (date_min, date_max)
pipeline = pipeline_raw[
    (pipeline_raw["lead_source"].isin(sel_channels)) &
    (pipeline_raw["company_size"].isin(sel_sizes)) &
    (pipeline_raw["lead_date"].dt.date >= d0) &
    (pipeline_raw["lead_date"].dt.date <= d1)
].copy()

won = pipeline[pipeline["deal_status"] == "Closed Won"]


# ─── Helper: metric card ──────────────────────────────────────────────────────

def metric_card(col, label: str, value: str, delta: str = "", delta_color: str = GREEN):
    with col:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
            {"<div class='metric-delta' style='color:" + delta_color + ";'>" + delta + "</div>" if delta else ""}
        </div>""", unsafe_allow_html=True)


def insight(text: str):
    st.markdown(f'<div class="insight-box">💡 {text}</div>', unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 1 — EXECUTIVE SUMMARY
# ══════════════════════════════════════════════════════════════════════════════

if page == "Executive Summary":
    st.markdown('<div class="page-title">Executive Summary</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-subtitle">24-Month GTM Performance · Jan 2023 – Dec 2024</div>', unsafe_allow_html=True)
    st.markdown("---")

    # KPI cards
    total_pipeline = pipeline[pipeline["deal_status"].isin(["Closed Won", "Open"])]["deal_value"].sum()
    cac_map  = calculate_cac(spend_df, pipeline)
    valid_cac = [v for v in cac_map.values() if not np.isnan(v) and v > 0]
    avg_cac  = np.mean(valid_cac) if valid_cac else 0

    ue = unit_economics_summary(pipeline, spend_df)
    best_ch = ue.dropna(subset=["ltv_cac_ratio"]).iloc[0] if not ue.empty else None
    best_label = f"{best_ch['channel']} ({best_ch['ltv_cac_ratio']:.1f}×)" if best_ch is not None else "N/A"

    paybacks = ue.dropna(subset=["payback_months"])
    avg_payback = paybacks["payback_months"].mean() if not paybacks.empty else 0

    c1, c2, c3, c4 = st.columns(4)
    metric_card(c1, "Total Pipeline Value",    f"${total_pipeline/1e6:.2f}M")
    metric_card(c2, "Blended Avg CAC",         f"${avg_cac:,.0f}", delta_color=AMBER)
    metric_card(c3, "Best LTV:CAC Channel",    best_label, delta_color=GREEN)
    metric_card(c4, "Avg Payback Period",       f"{avg_payback:.1f} mo",
                delta="⚠ Paid Search: 16+ mo" if avg_payback > 12 else "", delta_color=RED)

    st.markdown("<br>", unsafe_allow_html=True)

    col_left, col_right = st.columns([3, 2])

    with col_left:
        st.markdown("### Funnel Waterfall — All Channels")
        funnel_all = calculate_funnel_conversion(pipeline)
        totals = funnel_all[["leads","mqls","sqls","opps","won"]].sum()
        stages = ["Leads", "MQLs", "SQLs", "Opportunities", "Closed Won"]
        values = [int(totals["leads"]), int(totals["mqls"]), int(totals["sqls"]),
                  int(totals["opps"]),  int(totals["won"])]

        fig = go.Figure(go.Funnel(
            y=stages, x=values,
            textinfo="value+percent initial",
            marker=dict(color=[NAV, BLUE, "#4A9DC4", "#6EB8D6", GREEN]),
            connector=dict(line=dict(color="#CBD5E1", width=1)),
        ))
        fig.update_layout(
            margin=dict(l=10, r=10, t=30, b=10),
            height=340,
            paper_bgcolor="white",
            plot_bgcolor="white",
            font=dict(size=13),
        )
        st.plotly_chart(fig, use_container_width=True)
        insight(f"Overall lead→close conversion: {values[-1]/values[0]*100:.1f}%. "
                f"Referral leads convert at 26%, 7× better than Outbound Email.")

    with col_right:
        st.markdown("### Channel Mix vs. Revenue Won")
        ch_leads = pipeline.groupby("lead_source").size().reset_index(name="leads")
        ch_rev   = won.groupby("lead_source")["deal_value"].sum().reset_index(name="revenue")
        ch_mix   = ch_leads.merge(ch_rev, on="lead_source", how="left").fillna(0)

        fig2 = go.Figure()
        fig2.add_trace(go.Bar(
            name="Lead Share %",
            x=ch_mix["lead_source"],
            y=ch_mix["leads"] / ch_mix["leads"].sum() * 100,
            marker_color=BLUE, opacity=0.7,
        ))
        fig2.add_trace(go.Bar(
            name="Revenue Share %",
            x=ch_mix["lead_source"],
            y=ch_mix["revenue"] / ch_mix["revenue"].sum() * 100,
            marker_color=GREEN, opacity=0.85,
        ))
        fig2.update_layout(
            barmode="group",
            margin=dict(l=10, r=10, t=30, b=60),
            height=340,
            legend=dict(orientation="h", y=-0.25),
            paper_bgcolor="white",
            plot_bgcolor="white",
            xaxis_tickangle=-20,
            yaxis_title="Share (%)",
        )
        st.plotly_chart(fig2, use_container_width=True)
        insight("Referral is 8% of leads but drives a disproportionate share of revenue — the clearest reallocation signal.")

    st.markdown("### Monthly Pipeline Generation Trend")
    monthly = pipeline.groupby(pipeline["lead_date"].dt.strftime("%Y-%m")).agg(
        leads=("lead_id", "count"),
        mqls=("mql_date", lambda x: x.notna().sum()),
        opps=("opportunity_date", lambda x: x.notna().sum()),
    ).reset_index().rename(columns={"lead_date": "month"})
    monthly = monthly.sort_values("month")
    monthly["leads_3mo_avg"] = monthly["leads"].rolling(3).mean()

    fig3 = go.Figure()
    fig3.add_trace(go.Bar(
        x=monthly["month"], y=monthly["leads"],
        name="New Leads", marker_color=BLUE, opacity=0.5,
    ))
    fig3.add_trace(go.Scatter(
        x=monthly["month"], y=monthly["leads_3mo_avg"],
        name="3-Month Rolling Avg", line=dict(color=RED, width=2.5),
    ))
    fig3.add_trace(go.Scatter(
        x=monthly["month"], y=monthly["mqls"],
        name="MQLs", line=dict(color=GREEN, dash="dot", width=2),
    ))
    fig3.update_layout(
        margin=dict(l=10, r=10, t=30, b=60),
        height=280,
        legend=dict(orientation="h", y=-0.3),
        paper_bgcolor="white",
        plot_bgcolor="white",
        xaxis_title="Month",
        yaxis_title="Count",
        xaxis_tickangle=-45,
    )
    st.plotly_chart(fig3, use_container_width=True)
    insight("Q4 seasonality is pronounced — Oct–Dec generates ~30% more pipeline. "
            "Q1 is consistently the weakest quarter; use it for process optimization, not attainment pressure.")


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 2 — FUNNEL ANALYSIS
# ══════════════════════════════════════════════════════════════════════════════

elif page == "Funnel Analysis":
    st.markdown('<div class="page-title">Funnel Analysis</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-subtitle">Stage-by-stage conversion with drop-off diagnostics</div>', unsafe_allow_html=True)
    st.markdown("---")

    funnel_df = calculate_funnel_conversion(pipeline)

    col1, col2 = st.columns([3, 2])

    with col1:
        st.markdown("### Stage Conversion by Channel")
        stages_display = ["lead_to_mql", "mql_to_sql", "sql_to_opp", "opp_to_won"]
        stage_labels   = ["Lead→MQL", "MQL→SQL", "SQL→Opp", "Opp→Won"]

        fig = go.Figure()
        for i, (col_name, label) in enumerate(zip(stages_display, stage_labels)):
            fig.add_trace(go.Bar(
                name=label,
                x=funnel_df["channel"],
                y=funnel_df[col_name],
                marker_color=[NAV, BLUE, BLUE, GREEN][i],
                opacity=[0.6, 0.7, 0.8, 1.0][i],
            ))
        fig.update_layout(
            barmode="group",
            yaxis_title="Conversion Rate (%)",
            xaxis_tickangle=-15,
            margin=dict(l=10, r=10, t=30, b=80),
            height=380,
            legend=dict(orientation="h", y=-0.35),
            paper_bgcolor="white", plot_bgcolor="white",
        )
        st.plotly_chart(fig, use_container_width=True)
        insight("Referral dominates at every stage. Outbound Email loses 50% of leads before MQL — "
                "the SDR motion needs tighter ICP targeting.")

    with col2:
        st.markdown("### Overall Close Rate by Channel")
        funnel_sorted = funnel_df.sort_values("overall_close", ascending=True)
        colors = [CHANNEL_COLORS.get(ch, BLUE) for ch in funnel_sorted["channel"]]
        fig2 = go.Figure(go.Bar(
            x=funnel_sorted["overall_close"],
            y=funnel_sorted["channel"],
            orientation="h",
            marker_color=colors,
            text=[f"{v:.1f}%" for v in funnel_sorted["overall_close"]],
            textposition="outside",
        ))
        fig2.update_layout(
            xaxis_title="Close Rate (%)",
            margin=dict(l=10, r=40, t=30, b=30),
            height=380,
            paper_bgcolor="white", plot_bgcolor="white",
        )
        st.plotly_chart(fig2, use_container_width=True)

    st.markdown("### Funnel Drop-off Heatmap")
    stages_heat = ["lead_to_mql", "mql_to_sql", "sql_to_opp", "opp_to_won"]
    labels_heat = ["Lead → MQL", "MQL → SQL", "SQL → Opp", "Opp → Won"]

    heat_data = funnel_df.set_index("channel")[stages_heat]
    heat_data.columns = labels_heat

    # Drop-off = 100 - conversion
    dropoff = 100 - heat_data

    fig3 = go.Figure(go.Heatmap(
        z=dropoff.values,
        x=labels_heat,
        y=dropoff.index.tolist(),
        colorscale=[[0, "#DCFCE7"], [0.5, AMBER], [1.0, RED]],
        text=dropoff.round(1).astype(str).values + "%",
        texttemplate="%{text}",
        textfont={"size": 13},
        zmin=0, zmax=80,
        showscale=True,
        colorbar=dict(title="Drop-off %"),
    ))
    fig3.update_layout(
        height=280,
        margin=dict(l=10, r=10, t=30, b=10),
        paper_bgcolor="white",
        xaxis_title="Funnel Stage",
        yaxis_title="Channel",
    )
    st.plotly_chart(fig3, use_container_width=True)
    insight("Outbound Email has a 61% Lead→MQL drop-off — the highest of any channel. "
            "This is where SDR hours are being consumed with the lowest ROI.")

    st.markdown("### Funnel Volume by Channel")
    vol_fig = go.Figure()
    for ch in funnel_df["channel"]:
        row = funnel_df[funnel_df["channel"] == ch].iloc[0]
        vol_fig.add_trace(go.Bar(
            name=ch,
            x=["Leads", "MQLs", "SQLs", "Opps", "Won"],
            y=[row["leads"], row["mqls"], row["sqls"], row["opps"], row["won"]],
            marker_color=CHANNEL_COLORS.get(ch, BLUE),
        ))
    vol_fig.update_layout(
        barmode="group",
        height=300,
        margin=dict(l=10, r=10, t=30, b=60),
        legend=dict(orientation="h", y=-0.35),
        yaxis_title="Count",
        paper_bgcolor="white", plot_bgcolor="white",
    )
    st.plotly_chart(vol_fig, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 3 — UNIT ECONOMICS
# ══════════════════════════════════════════════════════════════════════════════

elif page == "Unit Economics":
    st.markdown('<div class="page-title">Unit Economics</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-subtitle">CAC · LTV · Payback Period · LTV:CAC by channel and segment</div>', unsafe_allow_html=True)
    st.markdown("---")

    ue = unit_economics_summary(pipeline, spend_df)

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### CAC by Channel")
        cac_df = ue.dropna(subset=["cac"]).sort_values("cac")
        # Overlay: spend per channel
        ch_spend = spend_df.groupby("channel")["spend"].sum().reset_index()
        cac_merged = cac_df.merge(ch_spend, left_on="channel", right_on="channel", how="left")

        fig = go.Figure()
        fig.add_trace(go.Bar(
            x=cac_merged["channel"], y=cac_merged["cac"],
            name="CAC ($)", marker_color=BLUE,
            text=[f"${v:,.0f}" for v in cac_merged["cac"]],
            textposition="outside",
        ))
        fig.add_trace(go.Scatter(
            x=cac_merged["channel"],
            y=cac_merged["spend"] / cac_merged["spend"].max() * cac_merged["cac"].max(),
            name="Rel. Spend (scaled)", mode="lines+markers",
            line=dict(color=RED, width=2, dash="dot"),
            yaxis="y",
        ))
        fig.update_layout(
            yaxis_title="CAC (USD)",
            height=340,
            margin=dict(l=10, r=10, t=30, b=60),
            legend=dict(orientation="h", y=-0.35),
            paper_bgcolor="white", plot_bgcolor="white",
            xaxis_tickangle=-15,
        )
        st.plotly_chart(fig, use_container_width=True)
        insight("Paid Search CAC is 17× higher than Referral. Despite 22% of the budget, it produces negative unit economics (LTV:CAC < 1).")

    with col2:
        st.markdown("### LTV:CAC Ratio by Channel")
        ue_sorted = ue.dropna(subset=["ltv_cac_ratio"]).sort_values("ltv_cac_ratio", ascending=True)

        def bar_color(ratio):
            if ratio >= 5: return GREEN
            if ratio >= 3: return AMBER
            return RED

        colors = [bar_color(r) for r in ue_sorted["ltv_cac_ratio"]]

        fig2 = go.Figure(go.Bar(
            x=ue_sorted["ltv_cac_ratio"],
            y=ue_sorted["channel"],
            orientation="h",
            marker_color=colors,
            text=[f"{v:.1f}×" for v in ue_sorted["ltv_cac_ratio"]],
            textposition="outside",
        ))
        fig2.add_vline(x=3, line_color=AMBER, line_dash="dash", annotation_text="3× threshold")
        fig2.add_vline(x=5, line_color=GREEN, line_dash="dash", annotation_text="5× excellent")
        fig2.update_layout(
            xaxis_title="LTV:CAC Ratio",
            height=340,
            margin=dict(l=10, r=60, t=30, b=30),
            paper_bgcolor="white", plot_bgcolor="white",
        )
        st.plotly_chart(fig2, use_container_width=True)
        insight("Only Referral and Inbound Organic clear the 3× benchmark. Paid Search at 0.95× means every customer costs more to acquire than they generate in lifetime value.")

    col3, col4 = st.columns(2)

    with col3:
        st.markdown("### Payback Period by Channel")
        pp_df = ue.dropna(subset=["payback_months"]).sort_values("payback_months")

        def pb_color(months):
            if months < 12:  return GREEN
            if months < 18:  return AMBER
            return RED

        pb_colors = [pb_color(m) for m in pp_df["payback_months"]]

        fig3 = go.Figure(go.Bar(
            x=pp_df["channel"], y=pp_df["payback_months"],
            marker_color=pb_colors,
            text=[f"{v:.1f} mo" for v in pp_df["payback_months"]],
            textposition="outside",
        ))
        fig3.add_hline(y=12, line_color=GREEN, line_dash="dash",
                       annotation_text="12-mo benchmark", annotation_position="top right")
        fig3.update_layout(
            yaxis_title="Payback Period (months)",
            height=320,
            margin=dict(l=10, r=10, t=30, b=60),
            paper_bgcolor="white", plot_bgcolor="white",
            xaxis_tickangle=-15,
        )
        st.plotly_chart(fig3, use_container_width=True)
        insight("Referral payback is <1 month. Paid Search at 16+ months ties up capital for over a year before breaking even.")

    with col4:
        st.markdown("### LTV by Customer Segment")
        ltv_map = calculate_ltv(pipeline)
        seg_order = ["Enterprise", "Mid-Market", "SMB"]
        ltv_vals  = [ltv_map.get(s, 0) for s in seg_order]

        fig4 = go.Figure(go.Bar(
            x=seg_order, y=ltv_vals,
            marker_color=[NAV, BLUE, GREY],
            text=[f"${v:,.0f}" for v in ltv_vals],
            textposition="outside",
        ))

        # Overlay churn annotation
        for i, (seg, val) in enumerate(zip(seg_order, ltv_vals)):
            churn = CHURN_BY_SEGMENT.get(seg, 0)
            fig4.add_annotation(
                x=seg, y=val * 0.45,
                text=f"{churn*100:.0f}% churn",
                showarrow=False,
                font=dict(color="white", size=11),
            )

        fig4.update_layout(
            yaxis_title="LTV (USD)",
            height=320,
            margin=dict(l=10, r=10, t=30, b=30),
            paper_bgcolor="white", plot_bgcolor="white",
        )
        st.plotly_chart(fig4, use_container_width=True)
        insight("Enterprise LTV is 4× SMB, driven by higher ACV and 6% churn vs. 22% for SMB. "
                "A 5-point SMB churn reduction would increase SMB LTV by ~$2K per customer.")

    st.markdown("### Unit Economics Summary Table")
    display_ue = ue.copy()
    display_ue["avg_acv"]       = display_ue["avg_acv"].apply(lambda x: f"${x:,.0f}" if pd.notna(x) else "—")
    display_ue["cac"]           = display_ue["cac"].apply(lambda x: f"${x:,.0f}" if pd.notna(x) else "—")
    display_ue["ltv"]           = display_ue["ltv"].apply(lambda x: f"${x:,.0f}" if pd.notna(x) else "—")
    display_ue["ltv_cac_ratio"] = display_ue["ltv_cac_ratio"].apply(lambda x: f"{x:.2f}×" if pd.notna(x) else "—")
    display_ue["payback_months"]= display_ue["payback_months"].apply(lambda x: f"{x:.1f} mo" if pd.notna(x) else "—")
    display_ue["close_rate_pct"]= display_ue["close_rate_pct"].apply(lambda x: f"{x:.1f}%" if pd.notna(x) else "—")
    st.dataframe(
        display_ue[["channel","customers_won","avg_acv","cac","ltv","ltv_cac_ratio","payback_months","close_rate_pct"]],
        use_container_width=True,
        hide_index=True,
        column_config={
            "channel":          "Channel",
            "customers_won":    "Customers Won",
            "avg_acv":          "Avg ACV",
            "cac":              "CAC",
            "ltv":              "LTV",
            "ltv_cac_ratio":    "LTV:CAC",
            "payback_months":   "Payback",
            "close_rate_pct":   "Close Rate",
        }
    )


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 4 — BUDGET SCENARIO MODELING
# ══════════════════════════════════════════════════════════════════════════════

elif page == "Budget Scenario Modeling":
    st.markdown('<div class="page-title">Budget Scenario Modeling</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-subtitle">Model the ARR impact of reallocating spend across channels</div>', unsafe_allow_html=True)
    st.markdown("---")

    col_left, col_right = st.columns([2, 3])

    with col_left:
        st.markdown("### Current Budget Allocation")
        spend_labels = list(DEFAULT_MONTHLY_SPEND.keys())
        spend_values = list(DEFAULT_MONTHLY_SPEND.values())
        fig_pie = go.Figure(go.Pie(
            labels=spend_labels,
            values=spend_values,
            hole=0.5,
            marker_colors=[CHANNEL_COLORS.get(c, BLUE) for c in spend_labels],
            textinfo="label+percent",
            textfont=dict(size=11),
        ))
        fig_pie.add_annotation(
            text=f"${sum(spend_values):,}/mo",
            x=0.5, y=0.5, font_size=14,
            showarrow=False,
        )
        fig_pie.update_layout(
            height=300,
            margin=dict(l=10, r=10, t=30, b=10),
            paper_bgcolor="white",
            showlegend=False,
        )
        st.plotly_chart(fig_pie, use_container_width=True)
        insight("Paid Search + LinkedIn = 68% of budget yet deliver some of the weakest unit economics. "
                "Referral at 4% of budget drives the highest LTV:CAC.")

    with col_right:
        st.markdown("### Pre-Built Scenario Comparison")

        scenarios_df = generate_budget_reallocation_scenarios(DEFAULT_MONTHLY_SPEND, pipeline)

        scenario_names  = scenarios_df["scenario"].tolist()
        proj_arr        = scenarios_df["projected_annual_arr"].tolist()
        incremental     = scenarios_df["incremental_arr"].tolist()

        bar_colors = [GREY] + [GREEN if x > 0 else RED for x in incremental[1:]]
        fig_bars = go.Figure()
        fig_bars.add_trace(go.Bar(
            x=scenario_names,
            y=[v / 1000 for v in proj_arr],
            marker_color=bar_colors,
            text=[f"${v/1000:.0f}K" for v in proj_arr],
            textposition="outside",
            name="Projected ARR",
        ))
        fig_bars.add_trace(go.Scatter(
            x=scenario_names,
            y=[v / 1000 for v in incremental],
            mode="lines+markers",
            name="Incremental ARR vs. Current",
            line=dict(color=RED, width=2),
            marker=dict(size=8),
            yaxis="y2",
        ))
        fig_bars.update_layout(
            yaxis=dict(title="Projected ARR ($K)"),
            yaxis2=dict(title="Incremental ARR ($K)", overlaying="y", side="right"),
            height=330,
            margin=dict(l=10, r=60, t=30, b=80),
            legend=dict(orientation="h", y=-0.45),
            paper_bgcolor="white", plot_bgcolor="white",
            xaxis_tickangle=-15,
        )
        st.plotly_chart(fig_bars, use_container_width=True)

    st.markdown("### Scenario Detail")
    tabs = st.tabs([n.split("—")[0].strip() for n in scenario_names[1:]])

    for tab_obj, (_, row) in zip(tabs, scenarios_df.iterrows()):
        if row["scenario"] == "Current Allocation":
            continue
        with tab_obj:
            inc_arr = row["incremental_arr"]
            inc_color = GREEN if inc_arr >= 0 else RED
            c1, c2, c3 = st.columns(3)
            with c1:
                st.metric("Projected ARR", f"${row['projected_annual_arr']:,.0f}")
            with c2:
                st.metric("Incremental ARR",
                          f"${abs(inc_arr):,.0f}",
                          delta=f"{'↑' if inc_arr >= 0 else '↓'} vs. current")
            with c3:
                st.metric("Blended CAC",
                          f"${row['blended_cac']:,.0f}" if row['blended_cac'] else "N/A")

            st.markdown(f"**Strategy:** {row['notes']}")

            alloc = row["allocation"]
            prev  = DEFAULT_MONTHLY_SPEND
            alloc_df = pd.DataFrame([
                {
                    "Channel": ch,
                    "Current ($)": f"${prev[ch]:,.0f}",
                    "Proposed ($)": f"${alloc.get(ch, prev[ch]):,.0f}",
                    "Change": f"{'▲' if alloc.get(ch, prev[ch]) > prev[ch] else '▼' if alloc.get(ch, prev[ch]) < prev[ch] else '='} "
                              f"${abs(alloc.get(ch, prev[ch]) - prev[ch]):,.0f}/mo",
                }
                for ch in CHANNELS
            ])
            st.dataframe(alloc_df, hide_index=True, use_container_width=True)

    st.markdown("### Interactive Budget Slider")
    st.caption("Drag sliders to model a custom allocation. Total spend is shown — scenarios are budget-neutral by default.")

    s_cols = st.columns(len(CHANNELS))
    custom_spend = {}
    for col_obj, ch in zip(s_cols, CHANNELS):
        with col_obj:
            custom_spend[ch] = st.slider(
                ch, 0, 20000, DEFAULT_MONTHLY_SPEND[ch], step=250, label_visibility="visible"
            )

    custom_scenarios = {"Custom Allocation": custom_spend}
    custom_result = generate_budget_reallocation_scenarios(DEFAULT_MONTHLY_SPEND, pipeline, custom_scenarios)
    custom_row = custom_result[custom_result["scenario"] == "Custom Allocation"].iloc[0]
    baseline_row = custom_result[custom_result["scenario"] == "Current Allocation"].iloc[0]

    c1, c2, c3, c4 = st.columns(4)
    metric_card(c1, "Custom Monthly Budget",  f"${sum(custom_spend.values()):,}")
    metric_card(c2, "Projected Annual ARR",   f"${custom_row['projected_annual_arr']:,.0f}")
    metric_card(c3, "Incremental ARR",
                f"${abs(custom_row['incremental_arr']):,.0f}",
                delta="▲ gain" if custom_row["incremental_arr"] >= 0 else "▼ loss",
                delta_color=GREEN if custom_row["incremental_arr"] >= 0 else RED)
    metric_card(c4, "Blended CAC",
                f"${custom_row['blended_cac']:,.0f}" if custom_row["blended_cac"] else "N/A")


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 5 — REP & PIPELINE HEALTH
# ══════════════════════════════════════════════════════════════════════════════

elif page == "Rep & Pipeline Health":
    st.markdown('<div class="page-title">Rep & Pipeline Health</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-subtitle">Sales rep performance, pipeline coverage, and deal velocity</div>', unsafe_allow_html=True)
    st.markdown("---")

    # ── Rep performance table ──
    st.markdown("### Sales Rep Performance")
    QUOTA = 400_000  # annual quota proxy

    rep_stats = pipeline.groupby("sales_rep").apply(lambda g: pd.Series({
        "deals_worked":  len(g[g["deal_status"].isin(["Closed Won", "Closed Lost"])]),
        "deals_won":     (g["deal_status"] == "Closed Won").sum(),
        "deals_lost":    (g["deal_status"] == "Closed Lost").sum(),
        "total_revenue": g.loc[g["deal_status"] == "Closed Won", "deal_value"].sum(),
        "avg_deal_size": g.loc[g["deal_status"] == "Closed Won", "deal_value"].mean(),
        "avg_cycle":     g.loc[g["deal_status"] == "Closed Won", "days_to_close"].mean(),
    }), include_groups=False).reset_index()

    rep_stats["win_rate_pct"] = (
        rep_stats["deals_won"] / rep_stats["deals_worked"].replace(0, np.nan) * 100
    ).round(1)
    rep_stats["quota_attainment"] = (rep_stats["total_revenue"] / QUOTA * 100).round(1)

    col1, col2 = st.columns([3, 2])

    with col1:
        fig_rep = go.Figure()
        colors_rep = [GREEN if q >= 100 else AMBER if q >= 75 else RED
                      for q in rep_stats["quota_attainment"]]
        fig_rep.add_trace(go.Bar(
            x=rep_stats["sales_rep"],
            y=rep_stats["quota_attainment"],
            marker_color=colors_rep,
            text=[f"{q:.0f}%" for q in rep_stats["quota_attainment"]],
            textposition="outside",
        ))
        fig_rep.add_hline(y=100, line_color=GREY, line_dash="dash",
                          annotation_text="Quota (100%)", annotation_position="top right")
        fig_rep.update_layout(
            title="Quota Attainment by Rep (proxy: $400K/yr)",
            yaxis_title="Attainment %",
            height=340,
            margin=dict(l=10, r=10, t=40, b=30),
            paper_bgcolor="white", plot_bgcolor="white",
        )
        st.plotly_chart(fig_rep, use_container_width=True)

    with col2:
        st.markdown("### Win Rate vs. Avg Deal Size")
        fig_scatter = go.Figure()
        for _, row in rep_stats.iterrows():
            fig_scatter.add_trace(go.Scatter(
                x=[row["win_rate_pct"]],
                y=[row["avg_deal_size"] if not np.isnan(row["avg_deal_size"]) else 0],
                mode="markers+text",
                marker=dict(size=row["total_revenue"] / 5000 + 10, color=NAV, opacity=0.8),
                text=[row["sales_rep"]],
                textposition="top center",
                name=row["sales_rep"],
                showlegend=False,
            ))
        fig_scatter.update_layout(
            xaxis_title="Win Rate (%)",
            yaxis_title="Avg Deal Size ($)",
            height=340,
            margin=dict(l=10, r=10, t=40, b=30),
            paper_bgcolor="white", plot_bgcolor="white",
        )
        st.plotly_chart(fig_scatter, use_container_width=True)

    rep_display = rep_stats.copy()
    rep_display["total_revenue"]  = rep_display["total_revenue"].apply(lambda x: f"${x:,.0f}")
    rep_display["avg_deal_size"]  = rep_display["avg_deal_size"].apply(
        lambda x: f"${x:,.0f}" if not np.isnan(x) else "—")
    rep_display["avg_cycle"]      = rep_display["avg_cycle"].apply(
        lambda x: f"{x:.0f} days" if not np.isnan(x) else "—")
    rep_display["win_rate_pct"]   = rep_display["win_rate_pct"].apply(
        lambda x: f"{x:.1f}%" if not np.isnan(x) else "—")
    rep_display["quota_attainment"] = rep_display["quota_attainment"].apply(lambda x: f"{x:.1f}%")

    st.dataframe(
        rep_display[["sales_rep","deals_won","deals_lost","win_rate_pct",
                     "avg_deal_size","total_revenue","avg_cycle","quota_attainment"]],
        use_container_width=True, hide_index=True,
        column_config={
            "sales_rep": "Rep", "deals_won": "Won", "deals_lost": "Lost",
            "win_rate_pct": "Win Rate", "avg_deal_size": "Avg Deal",
            "total_revenue": "Total Revenue", "avg_cycle": "Avg Cycle",
            "quota_attainment": "Quota Attainment",
        }
    )
    insight("Rep A's win rate is ~2× Rep E's. The gap in ACV is equally large — "
            "Rep E likely needs discovery coaching and stronger ICP qualification.")

    st.markdown("---")
    col3, col4 = st.columns([2, 3])

    with col3:
        st.markdown("### Pipeline Coverage Gauge")
        QUARTERLY_TARGET = 500_000
        open_pipeline = pipeline[pipeline["deal_status"] == "Open"]["deal_value"].sum()
        coverage = open_pipeline / QUARTERLY_TARGET

        fig_gauge = go.Figure(go.Indicator(
            mode="gauge+number+delta",
            value=round(coverage, 2),
            delta={"reference": 3.0, "valueformat": ".1f"},
            title={"text": "Coverage Ratio (target: 3×)", "font": {"size": 14}},
            gauge={
                "axis": {"range": [0, 6], "tickwidth": 1},
                "bar": {"color": NAV},
                "steps": [
                    {"range": [0, 2], "color": "#FEE2E2"},
                    {"range": [2, 3], "color": "#FEF3C7"},
                    {"range": [3, 6], "color": "#D1FAE5"},
                ],
                "threshold": {
                    "line": {"color": RED, "width": 3},
                    "thickness": 0.8, "value": 3,
                },
            },
            number={"suffix": "×", "valueformat": ".1f"},
        ))
        fig_gauge.update_layout(
            height=300,
            margin=dict(l=20, r=20, t=60, b=20),
            paper_bgcolor="white",
        )
        st.plotly_chart(fig_gauge, use_container_width=True)
        st.metric("Open Pipeline Value", f"${open_pipeline:,.0f}")
        st.metric("Quarterly Target",    f"${QUARTERLY_TARGET:,.0f}")

    with col4:
        st.markdown("### Open Pipeline by Stage & Age")
        open_deals = pipeline[pipeline["deal_status"] == "Open"].copy()
        today = pd.Timestamp("2025-01-01")  # reference date: end of dataset window

        open_deals["days_open"] = (today - open_deals["lead_date"]).dt.days
        open_deals["age_bucket"] = pd.cut(
            open_deals["days_open"],
            bins=[0, 30, 60, 90, 365, 9999],
            labels=["<30 days", "30–60 days", "61–90 days", "91–365 days", ">365 days"],
        )
        open_deals["stage"] = open_deals.apply(
            lambda r: "Opportunity" if pd.notna(r["opportunity_date"])
                      else "SQL"   if pd.notna(r["sql_date"])
                      else "MQL"   if pd.notna(r["mql_date"])
                      else "Lead",
            axis=1,
        )

        heat = open_deals.groupby(["stage", "age_bucket"], observed=True)["deal_value"].sum().unstack(fill_value=0)
        heat = heat.reindex(["Lead", "MQL", "SQL", "Opportunity"])

        fig_heat2 = go.Figure(go.Heatmap(
            z=heat.values / 1000,
            x=heat.columns.astype(str).tolist(),
            y=heat.index.tolist(),
            colorscale=[[0, LIGHT], [0.5, BLUE], [1.0, NAV]],
            text=(heat.values / 1000).round(0).astype(int).astype(str),
            texttemplate="$%{text}K",
            textfont={"size": 11},
            showscale=True,
            colorbar=dict(title="Pipeline ($K)"),
        ))
        fig_heat2.update_layout(
            height=300,
            margin=dict(l=10, r=10, t=30, b=30),
            paper_bgcolor="white",
            xaxis_title="Deal Age",
            yaxis_title="Funnel Stage",
        )
        st.plotly_chart(fig_heat2, use_container_width=True)

        stuck = open_deals[open_deals["days_open"] > 60]
        st.warning(
            f"⚠ {len(stuck)} open deals ({len(stuck)/len(open_deals)*100:.0f}% of pipeline) "
            f"have been open >60 days — worth a pipeline review call."
        )
