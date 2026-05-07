"""
generate_data.py
Generates a realistic 1,000-row B2B SaaS pipeline dataset for
professional services firms (accounting, legal, consulting).

Seed: 42 — all results are reproducible.

Target close rates (from lead): Outbound ~3.5%, LinkedIn ~8%,
Paid Search ~7%, Referral ~25%, Inbound Organic ~12%.
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import os

RNG = np.random.default_rng(42)

# ─── Constants ────────────────────────────────────────────────────────────────

CHANNELS   = ["Outbound Email", "LinkedIn Ads", "Paid Search", "Referral", "Inbound Organic"]
CHANNEL_MIX = [0.40, 0.20, 0.22, 0.08, 0.10]

# Calibrated so compounded lead→won matches targets:
# Outbound: 0.50*0.40*0.55*0.32 ≈ 3.5%
# LinkedIn: 0.58*0.50*0.62*0.45 ≈ 8.1%
# Paid:     0.55*0.48*0.60*0.44 ≈ 7.0%
# Referral: 0.82*0.78*0.88*0.45 ≈ 25.3%
# Organic:  0.68*0.58*0.68*0.45 ≈ 12.1%
CHANNEL_FUNNEL = {
    "Outbound Email":  {"mql": 0.50, "sql": 0.40, "opp": 0.55, "won": 0.32},
    "LinkedIn Ads":    {"mql": 0.58, "sql": 0.50, "opp": 0.62, "won": 0.45},
    "Paid Search":     {"mql": 0.55, "sql": 0.48, "opp": 0.60, "won": 0.44},
    "Referral":        {"mql": 0.82, "sql": 0.78, "opp": 0.88, "won": 0.45},
    "Inbound Organic": {"mql": 0.68, "sql": 0.58, "opp": 0.68, "won": 0.45},
}

CHANNEL_ACV = {
    "Outbound Email":  {"mean": 9000,  "std": 2000},
    "LinkedIn Ads":    {"mean": 14000, "std": 3500},
    "Paid Search":     {"mean": 12000, "std": 3000},
    "Referral":        {"mean": 28000, "std": 6000},
    "Inbound Organic": {"mean": 16000, "std": 4500},
}

COMPANY_SIZES = ["SMB", "Mid-Market", "Enterprise"]
SIZE_MIX      = [0.50, 0.35, 0.15]
SIZE_ACV_MULT = {"SMB": 0.75, "Mid-Market": 1.00, "Enterprise": 2.80}
SIZE_CYCLE    = {"SMB": 1.0,  "Mid-Market": 1.45, "Enterprise": 2.15}
SIZE_CHURN    = {"SMB": 0.22, "Mid-Market": 0.12, "Enterprise": 0.06}

INDUSTRIES = ["Accounting", "Legal", "Management Consulting", "Financial Advisory"]
IND_MIX    = [0.30, 0.28, 0.25, 0.17]

REGIONS    = ["Northeast", "Southeast", "Midwest", "West", "International"]
REGION_MIX = [0.28, 0.18, 0.20, 0.22, 0.12]

REPS = ["Rep A", "Rep B", "Rep C", "Rep D", "Rep E"]
# win_mult also applied at the won stage
REP_PERF = {
    "Rep A": {"win_mult": 1.38, "acv_mult": 1.22},   # top performer
    "Rep B": {"win_mult": 1.12, "acv_mult": 1.06},
    "Rep C": {"win_mult": 1.00, "acv_mult": 1.00},   # baseline
    "Rep D": {"win_mult": 0.88, "acv_mult": 0.96},
    "Rep E": {"win_mult": 0.65, "acv_mult": 0.84},   # underperformer
}

CONTRACT_LENGTHS = [12, 24, 36]
CONTRACT_MIX     = [0.50, 0.35, 0.15]

START_DATE = datetime(2023, 1, 1)
END_DATE   = datetime(2024, 12, 31)
N_LEADS    = 1000

# Q4 close-heavy, Q1 slowest — affects lead date distribution
MONTH_WEIGHT = {
    1: 0.60, 2: 0.68, 3: 0.85,
    4: 0.90, 5: 0.95, 6: 1.00,
    7: 0.90, 8: 0.88, 9: 1.05,
    10: 1.15, 11: 1.20, 12: 1.30,
}

# ─── Helper functions ─────────────────────────────────────────────────────────

def weighted_random_dates(start: datetime, end: datetime, n: int) -> list[datetime]:
    """Sample lead dates with month-based seasonal weighting."""
    delta_days = (end - start).days
    day_offsets = np.arange(delta_days)
    dates       = [start + timedelta(days=int(d)) for d in day_offsets]

    weights = np.array([
        MONTH_WEIGHT[(start + timedelta(days=int(d))).month]
        for d in day_offsets
    ], dtype=float)
    weights /= weights.sum()

    chosen = RNG.choice(day_offsets, size=n, p=weights, replace=True)
    return [start + timedelta(days=int(d)) for d in chosen]


def jitter_days(base: int, low: int, high: int) -> int:
    return max(1, base + int(RNG.integers(low, high + 1)))


# ─── Main generation ──────────────────────────────────────────────────────────

def generate_pipeline(n: int = N_LEADS) -> pd.DataFrame:
    rows = []

    # Lead dates use seasonal weighting (more Q4 leads → more Q4 closes)
    lead_dates = weighted_random_dates(
        START_DATE, END_DATE - timedelta(days=60), n
    )

    channels  = RNG.choice(CHANNELS,       size=n, p=CHANNEL_MIX)
    sizes     = RNG.choice(COMPANY_SIZES,  size=n, p=SIZE_MIX)
    industries = RNG.choice(INDUSTRIES,    size=n, p=IND_MIX)
    regions   = RNG.choice(REGIONS,        size=n, p=REGION_MIX)
    reps      = RNG.choice(REPS,           size=n)
    contracts = RNG.choice(CONTRACT_LENGTHS, size=n, p=CONTRACT_MIX)
    draws     = RNG.uniform(0, 1, size=(n, 6))  # [mql, sql, opp, won, churn, lost_timing]

    for i in range(n):
        ch    = channels[i]
        sz    = sizes[i]
        ind   = industries[i]
        reg   = regions[i]
        rep   = reps[i]
        clen  = contracts[i]
        ld    = lead_dates[i]
        d     = draws[i]
        f     = CHANNEL_FUNNEL[ch]
        rp    = REP_PERF[rep]

        mql_date = sql_date = opp_date = close_date = None
        deal_status  = "Open"
        deal_value   = 0.0
        days_to_close = None
        churn_flag   = 0

        # ── MQL ──
        if d[0] < f["mql"]:
            mql_date = ld + timedelta(days=jitter_days(10, -4, 12))

            # ── SQL ──
            if d[1] < f["sql"]:
                sql_date = mql_date + timedelta(days=jitter_days(12, -3, 10))

                # ── Opportunity ──
                if d[2] < f["opp"]:
                    opp_date = sql_date + timedelta(days=jitter_days(15, -4, 12))

                    # ── Won / Lost — rep multiplier applied here ──
                    effective_won = min(f["won"] * rp["win_mult"], 0.92)
                    if d[3] < effective_won:
                        base_days = {"SMB": 35, "Mid-Market": 60, "Enterprise": 105}[sz]
                        cycle_days = int(
                            base_days * SIZE_CYCLE[sz] * RNG.uniform(0.75, 1.35)
                        )
                        cd = opp_date + timedelta(days=cycle_days)

                        if cd <= END_DATE:
                            deal_status   = "Closed Won"
                            close_date    = cd
                            days_to_close = (cd - ld).days

                            base_acv = float(RNG.normal(
                                CHANNEL_ACV[ch]["mean"], CHANNEL_ACV[ch]["std"]
                            ))
                            deal_value = max(2500,
                                round(base_acv * SIZE_ACV_MULT[sz] * rp["acv_mult"], -2)
                            )
                            churn_flag = int(d[4] < SIZE_CHURN[sz])
                        else:
                            deal_status = "Open"   # Still in-flight at data cutoff
                    else:
                        deal_status = "Closed Lost"
                        lost_days   = int(RNG.integers(25, 100))
                        cd          = opp_date + timedelta(days=lost_days)
                        close_date  = cd if cd <= END_DATE else None
                        if close_date is None:
                            deal_status = "Open"

        rows.append({
            "lead_id":                f"L{i+1:04d}",
            "lead_source":            ch,
            "lead_date":              ld.date(),
            "mql_date":               mql_date.date() if mql_date else None,
            "sql_date":               sql_date.date() if sql_date else None,
            "opportunity_date":       opp_date.date() if opp_date else None,
            "close_date":             close_date.date() if close_date else None,
            "deal_status":            deal_status,
            "deal_value":             round(deal_value, 2),
            "contract_length_months": int(clen),
            "industry":               ind,
            "company_size":           sz,
            "region":                 reg,
            "sales_rep":              rep,
            "days_to_close":          int(days_to_close) if days_to_close is not None else None,
            "churn_flag":             churn_flag,
        })

    return pd.DataFrame(rows)


def generate_monthly_spend() -> pd.DataFrame:
    """Monthly channel spend Jan 2023 – Dec 2024 with ±8% MoM variance."""
    base = {
        "Outbound Email":  2500,
        "LinkedIn Ads":    6000,
        "Paid Search":     8500,
        "Referral":        800,
        "Inbound Organic": 3000,
    }
    records = []
    cur = START_DATE
    while cur <= END_DATE:
        for channel, spend in base.items():
            records.append({
                "month":   cur.strftime("%Y-%m"),
                "channel": channel,
                "spend":   round(spend * float(RNG.uniform(0.92, 1.08)), 2),
            })
        cur = (cur.replace(day=1) + timedelta(days=32)).replace(day=1)
    return pd.DataFrame(records)


# ─── Entry point ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    out_dir = os.path.join(os.path.dirname(__file__), "..", "data")
    os.makedirs(out_dir, exist_ok=True)

    print("Generating pipeline data …")
    df = generate_pipeline()
    df.to_csv(os.path.join(out_dir, "pipeline_data.csv"), index=False)
    print(f"  → {len(df)} rows written to data/pipeline_data.csv")

    won = df[df.deal_status == "Closed Won"]
    print(f"\nSanity checks:")
    print(f"  Closed Won : {len(won):>4} ({len(won)/len(df)*100:.1f}%)")
    print(f"  Closed Lost: {len(df[df.deal_status=='Closed Lost']):>4}")
    print(f"  Open       : {len(df[df.deal_status=='Open']):>4}")
    print(f"  Avg ACV (won): ${won.deal_value.mean():,.0f}")

    print(f"\nClose rate by channel:")
    for ch in CHANNELS:
        ch_df  = df[df.lead_source == ch]
        ch_won = ch_df[ch_df.deal_status == "Closed Won"]
        if len(ch_won) > 0:
            print(f"  {ch:<22} {len(ch_df):>4} leads  {len(ch_won):>3} won  "
                  f"{len(ch_won)/len(ch_df)*100:.1f}%  "
                  f"ACV ${ch_won.deal_value.mean():,.0f}")
        else:
            print(f"  {ch:<22} {len(ch_df):>4} leads    0 won")

    print(f"\nChurn by size:")
    for sz in ["SMB", "Mid-Market", "Enterprise"]:
        sub = won[won.company_size == sz]
        if len(sub):
            print(f"  {sz:<14} {sub.churn_flag.mean()*100:.1f}% churn  ({len(sub)} won)")

    print("\nGenerating monthly spend …")
    sp = generate_monthly_spend()
    sp.to_csv(os.path.join(out_dir, "monthly_spend.csv"), index=False)
    print(f"  → {len(sp)} rows written to data/monthly_spend.csv")
    print("\nDone.")
