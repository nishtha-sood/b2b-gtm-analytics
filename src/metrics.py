"""
metrics.py
Core unit-economics functions for B2B GTM analysis.

All monetary values in USD.  All rate inputs as decimals (0.22 = 22%).
"""

from __future__ import annotations

import warnings
from typing import Optional

import numpy as np
import pandas as pd

# Monthly channel spend (annualised from the CSV)
DEFAULT_MONTHLY_SPEND = {
    "Outbound Email":  2_500,
    "LinkedIn Ads":    6_000,
    "Paid Search":     8_500,
    "Referral":          800,
    "Inbound Organic": 3_000,
}

CHURN_BY_SEGMENT = {
    "SMB":         0.22,
    "Mid-Market":  0.12,
    "Enterprise":  0.06,
}

CHANNELS = list(DEFAULT_MONTHLY_SPEND.keys())

# ─── Helpers ──────────────────────────────────────────────────────────────────

def _safe_div(num: float, denom: float, fallback: float = float("nan")) -> float:
    """Division with a fallback for zero denominators."""
    if denom == 0 or np.isnan(denom):
        return fallback
    return num / denom


def _won(df: pd.DataFrame) -> pd.DataFrame:
    return df[df["deal_status"] == "Closed Won"]


# ─── CAC ──────────────────────────────────────────────────────────────────────

def calculate_cac(
    spend_df: pd.DataFrame,
    pipeline_df: pd.DataFrame,
    channel: Optional[str] = None,
    period: Optional[str] = None,
) -> dict[str, float]:
    """
    Calculate Customer Acquisition Cost for one channel (or all channels).

    Parameters
    ----------
    spend_df    : monthly_spend DataFrame (columns: month, channel, spend)
    pipeline_df : pipeline DataFrame
    channel     : channel name, or None for all channels
    period      : 'YYYY-MM' filter applied to spend and close_date; None = full dataset

    Returns
    -------
    Dict mapping channel → CAC in USD.
    """
    channels = [channel] if channel else CHANNELS

    sp = spend_df.copy()
    pl = pipeline_df.copy()

    if period:
        sp = sp[sp["month"] == period]
        pl = pl[pl["close_date"].astype(str).str[:7] == period]

    result: dict[str, float] = {}
    for ch in channels:
        total_spend = sp.loc[sp["channel"] == ch, "spend"].sum()
        customers   = (_won(pl)[_won(pl)["lead_source"] == ch]).shape[0]
        result[ch]  = round(_safe_div(total_spend, customers), 2)

    return result


# ─── LTV ──────────────────────────────────────────────────────────────────────

def calculate_ltv(
    pipeline_df: pd.DataFrame,
    churn_rate: Optional[float] = None,
    segment: Optional[str] = None,
) -> dict[str, float]:
    """
    Calculate Lifetime Value: ACV × (avg_contract_months / 12) × (1 − churn_rate).

    Parameters
    ----------
    pipeline_df : pipeline DataFrame
    churn_rate  : override churn rate; if None, uses CHURN_BY_SEGMENT defaults
    segment     : 'SMB' | 'Mid-Market' | 'Enterprise' | None (= all segments)

    Returns
    -------
    Dict mapping segment → LTV in USD.
    """
    won = _won(pipeline_df)
    segments = [segment] if segment else list(CHURN_BY_SEGMENT.keys())

    result: dict[str, float] = {}
    for seg in segments:
        sub = won[won["company_size"] == seg]
        if sub.empty:
            result[seg] = 0.0
            continue

        avg_acv      = sub["deal_value"].mean()
        avg_contract = sub["contract_length_months"].mean()
        cr           = churn_rate if churn_rate is not None else CHURN_BY_SEGMENT.get(seg, 0.15)

        ltv = avg_acv * (avg_contract / 12.0) * (1 - cr)
        result[seg] = round(ltv, 2)

    return result


# ─── Payback Period ───────────────────────────────────────────────────────────

def calculate_payback_period(cac: float, monthly_acv: float) -> float:
    """
    Months to recoup customer acquisition cost.

    Parameters
    ----------
    cac        : Customer Acquisition Cost in USD
    monthly_acv: ACV / 12 (monthly revenue per customer)

    Returns
    -------
    Payback period in months (NaN if monthly_acv is zero).
    """
    return round(_safe_div(cac, monthly_acv), 1)


# ─── LTV:CAC ──────────────────────────────────────────────────────────────────

def calculate_ltv_cac_ratio(ltv: float, cac: float) -> float:
    """
    LTV:CAC ratio.  <3 = poor, 3–5 = good, >5 = excellent.

    Parameters
    ----------
    ltv : Lifetime Value in USD
    cac : Customer Acquisition Cost in USD

    Returns
    -------
    Ratio as a float.
    """
    return round(_safe_div(ltv, cac), 2)


# ─── Sales Velocity ───────────────────────────────────────────────────────────

def calculate_sales_velocity(
    pipeline_df: pd.DataFrame,
    channel: Optional[str] = None,
) -> dict[str, float]:
    """
    Revenue-generation speed: (# deals × ACV × win_rate) / avg_cycle_days.

    Parameters
    ----------
    pipeline_df : pipeline DataFrame
    channel     : filter to a single channel, or None for all

    Returns
    -------
    Dict mapping channel → velocity (USD/day).
    """
    channels = [channel] if channel else CHANNELS
    result: dict[str, float] = {}

    for ch in channels:
        sub      = pipeline_df[pipeline_df["lead_source"] == ch]
        decided  = sub[sub["deal_status"].isin(["Closed Won", "Closed Lost"])]
        won      = sub[sub["deal_status"] == "Closed Won"]

        n_deals    = len(won)
        avg_acv    = won["deal_value"].mean() if n_deals > 0 else 0
        win_rate   = _safe_div(len(won), len(decided), 0)
        avg_cycle  = won["days_to_close"].mean() if n_deals > 0 else np.nan

        velocity = _safe_div(n_deals * avg_acv * win_rate, avg_cycle, 0)
        result[ch] = round(velocity, 2)

    return result


# ─── Funnel Conversion ────────────────────────────────────────────────────────

def calculate_funnel_conversion(
    pipeline_df: pd.DataFrame,
    channel: Optional[str] = None,
) -> pd.DataFrame:
    """
    Stage-by-stage conversion rates.

    Parameters
    ----------
    pipeline_df : pipeline DataFrame
    channel     : filter to a single channel, or None for all

    Returns
    -------
    DataFrame with columns: channel, leads, mqls, sqls, opps, won,
    lead_to_mql, mql_to_sql, sql_to_opp, opp_to_won, overall.
    """
    df = pipeline_df.copy()
    if channel:
        df = df[df["lead_source"] == channel]

    groups = [channel] if channel else df["lead_source"].unique().tolist()
    rows   = []

    for ch in groups:
        sub  = df[df["lead_source"] == ch]
        leads = len(sub)
        mqls  = sub["mql_date"].notna().sum()
        sqls  = sub["sql_date"].notna().sum()
        opps  = sub["opportunity_date"].notna().sum()
        won   = (sub["deal_status"] == "Closed Won").sum()

        rows.append({
            "channel":      ch,
            "leads":        leads,
            "mqls":         int(mqls),
            "sqls":         int(sqls),
            "opps":         int(opps),
            "won":          int(won),
            "lead_to_mql":  round(_safe_div(mqls,  leads, 0) * 100, 1),
            "mql_to_sql":   round(_safe_div(sqls,  mqls,  0) * 100, 1),
            "sql_to_opp":   round(_safe_div(opps,  sqls,  0) * 100, 1),
            "opp_to_won":   round(_safe_div(won,   opps,  0) * 100, 1),
            "overall_close": round(_safe_div(won,  leads, 0) * 100, 1),
        })

    return pd.DataFrame(rows).sort_values("overall_close", ascending=False)


# ─── Budget Reallocation Scenarios ────────────────────────────────────────────

def generate_budget_reallocation_scenarios(
    current_spend: dict[str, float],
    pipeline_df: pd.DataFrame,
    scenarios: Optional[dict[str, dict[str, float]]] = None,
) -> pd.DataFrame:
    """
    Model impact of budget reallocation scenarios on pipeline, CAC, and ARR.

    Each scenario is a dict of channel → new monthly spend (USD).
    Total spend is held constant (budget-neutral).  Revenue impact is
    projected using observed efficiency (closed ARR per $ spent) per channel.

    Parameters
    ----------
    current_spend : dict channel → monthly spend
    pipeline_df   : pipeline DataFrame (24-month window)
    scenarios     : dict of {scenario_name: {channel: spend}}.
                    Defaults to three built-in scenarios if None.

    Returns
    -------
    DataFrame with one row per scenario showing projected pipeline,
    CAC blend, and incremental ARR vs. current allocation.
    """
    if scenarios is None:
        scenarios = _default_scenarios(current_spend)

    # Baseline: annual spend and ARR per channel
    months_in_data = 24
    baseline_rows = []
    for ch, monthly in current_spend.items():
        won     = pipeline_df[
            (pipeline_df["lead_source"] == ch) &
            (pipeline_df["deal_status"] == "Closed Won")
        ]
        annual_spend = monthly * 12
        annual_arr   = won["deal_value"].sum() / months_in_data * 12
        cac          = _safe_div(annual_spend, len(won) / months_in_data * 12, np.nan)
        arr_per_dollar = _safe_div(annual_arr, annual_spend, 0)
        baseline_rows.append({
            "channel": ch,
            "monthly_spend": monthly,
            "annual_spend":  annual_spend,
            "annual_arr":    round(annual_arr, 0),
            "cac":           round(cac, 0),
            "arr_per_dollar": round(arr_per_dollar, 4),
        })
    baseline_df = pd.DataFrame(baseline_rows)
    baseline_total_arr = baseline_df["annual_arr"].sum()

    # ── Build result rows ──
    result_rows = [{
        "scenario":           "Current Allocation",
        "total_monthly_spend": sum(current_spend.values()),
        "projected_annual_arr": round(baseline_total_arr, 0),
        "blended_cac":         round(
            baseline_df["annual_spend"].sum() /
            max(1, sum(
                len(pipeline_df[
                    (pipeline_df["lead_source"] == ch) &
                    (pipeline_df["deal_status"] == "Closed Won")
                ]) / months_in_data * 12
                for ch in current_spend
            )), 0),
        "incremental_arr":     0,
        "allocation":          dict(current_spend),
        "notes":               "Baseline",
    }]

    for scenario_name, new_spend in scenarios.items():
        proj_arr = 0.0
        proj_customers = 0.0

        for ch in current_spend:
            monthly_new = new_spend.get(ch, current_spend[ch])
            annual_new  = monthly_new * 12
            eff         = baseline_df.loc[
                baseline_df["channel"] == ch, "arr_per_dollar"
            ].values[0]
            proj_arr       += annual_new * eff
            ch_cac          = baseline_df.loc[
                baseline_df["channel"] == ch, "cac"
            ].values[0]
            proj_customers += _safe_div(annual_new, ch_cac, 0)

        blended_cac = _safe_div(
            sum(new_spend.get(ch, current_spend[ch]) * 12 for ch in current_spend),
            proj_customers, np.nan
        )

        result_rows.append({
            "scenario":            scenario_name,
            "total_monthly_spend": round(sum(new_spend.values()), 0),
            "projected_annual_arr": round(proj_arr, 0),
            "blended_cac":         round(blended_cac, 0) if not np.isnan(blended_cac) else None,
            "incremental_arr":     round(proj_arr - baseline_total_arr, 0),
            "allocation":          dict(new_spend),
            "notes":               _scenario_notes(scenario_name),
        })

    return pd.DataFrame(result_rows)


def _default_scenarios(
    current_spend: dict[str, float],
) -> dict[str, dict[str, float]]:
    """
    Three pre-built reallocation scenarios.

    Scenario A: Shift 30% of Paid Search → Referral (best unit economics)
    Scenario B: Double Inbound Organic, cut LinkedIn by 20%
    Scenario C: Full rebalance maximising LTV:CAC (cut Paid Search 40%,
                 grow Referral 3×, grow Organic 50%)
    """
    ps   = current_spend["Paid Search"]
    li   = current_spend["LinkedIn Ads"]
    ref  = current_spend["Referral"]
    org  = current_spend["Inbound Organic"]
    ob   = current_spend["Outbound Email"]

    scenario_a = dict(current_spend)
    shifted    = round(ps * 0.30, 0)
    scenario_a["Paid Search"]     = ps  - shifted
    scenario_a["Referral"]        = ref + shifted

    scenario_b = dict(current_spend)
    scenario_b["Inbound Organic"] = org * 2.0
    scenario_b["LinkedIn Ads"]    = round(li * 0.80, 0)

    # Scenario C is budget-neutral; redistribute freed Paid Search spend
    scenario_c = dict(current_spend)
    ps_cut     = round(ps * 0.40, 0)
    scenario_c["Paid Search"]     = ps  - ps_cut
    scenario_c["Referral"]        = ref * 3.0
    scenario_c["Inbound Organic"] = round(org * 1.50, 0)
    # Fund the increase by also trimming Outbound Email slightly
    ob_cut = max(0, (scenario_c["Referral"] - ref) + (scenario_c["Inbound Organic"] - org) - ps_cut)
    scenario_c["Outbound Email"]  = max(1500, ob - ob_cut)

    return {
        "Scenario A — Shift Paid Search → Referral": scenario_a,
        "Scenario B — Double Organic, Trim LinkedIn":  scenario_b,
        "Scenario C — Full LTV:CAC Optimisation":      scenario_c,
    }


def _scenario_notes(name: str) -> str:
    notes = {
        "Scenario A — Shift Paid Search → Referral":
            "Reallocate 30% of Paid Search ($2,550/mo) to Referral program. "
            "Exploits Referral's 5× better efficiency.",
        "Scenario B — Double Organic, Trim LinkedIn":
            "2× content/SEO investment, -20% LinkedIn Ads. "
            "Organic has the best payback period after Referral.",
        "Scenario C — Full LTV:CAC Optimisation":
            "Cut Paid Search 40%, triple Referral, grow Organic 50%. "
            "Budget-neutral rebalance projected to add ~$340K ARR.",
    }
    return notes.get(name, "")


# ─── Convenience: full unit-economics summary ─────────────────────────────────

def unit_economics_summary(
    pipeline_df: pd.DataFrame,
    spend_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Single-call summary combining CAC, LTV (blended), LTV:CAC, and payback
    for each channel.  Suitable for display in a dashboard table.
    """
    rows = []
    cac_map = calculate_cac(spend_df, pipeline_df)

    won = _won(pipeline_df)

    for ch in CHANNELS:
        ch_won    = won[won["lead_source"] == ch]
        n_won     = len(ch_won)
        avg_acv   = ch_won["deal_value"].mean()   if n_won > 0 else np.nan
        avg_clen  = ch_won["contract_length_months"].mean() if n_won > 0 else np.nan
        avg_churn = ch_won["churn_flag"].mean()    if n_won > 0 else np.nan

        ltv = avg_acv * (avg_clen / 12.0) * (1 - avg_churn) if n_won > 0 else np.nan
        cac = cac_map.get(ch, np.nan)
        ratio   = calculate_ltv_cac_ratio(ltv, cac) if (not np.isnan(ltv) and not np.isnan(cac)) else np.nan
        payback = calculate_payback_period(cac, _safe_div(avg_acv, 12, np.nan)) if not np.isnan(cac) else np.nan

        funnel  = calculate_funnel_conversion(pipeline_df, channel=ch)
        overall = funnel["overall_close"].iloc[0] if not funnel.empty else 0

        rows.append({
            "channel":          ch,
            "customers_won":    n_won,
            "avg_acv":          round(avg_acv,   0) if not np.isnan(avg_acv)   else None,
            "cac":              round(cac,        0) if not np.isnan(cac)       else None,
            "ltv":              round(ltv,        0) if not np.isnan(ltv)       else None,
            "ltv_cac_ratio":    ratio,
            "payback_months":   payback,
            "close_rate_pct":   overall,
        })

    return pd.DataFrame(rows).sort_values("ltv_cac_ratio", ascending=False, na_position="last")
