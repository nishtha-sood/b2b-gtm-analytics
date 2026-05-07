-- ============================================================
-- B2B GTM Funnel & Unit Economics — SQL Analysis
-- Database: SQLite (pipeline.db)
-- Tables:   pipeline  (pipeline_data.csv)
--           monthly_spend (monthly_spend.csv)
-- Author:   GTM Analytics
-- ============================================================


-- ============================================================
-- 1. FULL FUNNEL CONVERSION WATERFALL BY CHANNEL
--
-- Business question: Where does each channel lose prospects,
-- and what is the cumulative conversion rate at every stage?
-- This surfaces the highest-leverage drop-off points by channel.
-- ============================================================

WITH stage_counts AS (
    SELECT
        lead_source,
        COUNT(*)                                         AS total_leads,
        COUNT(mql_date)                                  AS mqls,
        COUNT(sql_date)                                  AS sqls,
        COUNT(opportunity_date)                          AS opportunities,
        COUNT(CASE WHEN deal_status = 'Closed Won' THEN 1 END) AS closed_won
    FROM pipeline
    GROUP BY lead_source
)
SELECT
    lead_source,
    total_leads,
    mqls,
    ROUND(100.0 * mqls          / NULLIF(total_leads,  0), 1) AS lead_to_mql_pct,
    sqls,
    ROUND(100.0 * sqls          / NULLIF(mqls,         0), 1) AS mql_to_sql_pct,
    opportunities,
    ROUND(100.0 * opportunities / NULLIF(sqls,         0), 1) AS sql_to_opp_pct,
    closed_won,
    ROUND(100.0 * closed_won    / NULLIF(opportunities, 0), 1) AS opp_to_won_pct,
    ROUND(100.0 * closed_won    / NULLIF(total_leads,  0), 1) AS overall_close_pct
FROM stage_counts
ORDER BY overall_close_pct DESC;


-- ============================================================
-- 2. CAC BY CHANNEL
--
-- Business question: What does it cost to acquire one paying
-- customer from each channel?  Compares total annual program
-- spend against customers actually closed.
-- Also includes a month-over-month CAC trend for the trailing
-- 12 months to spot efficiency changes.
-- ============================================================

-- 2a. Annual CAC by channel
WITH annual_spend AS (
    SELECT
        channel,
        SUM(spend) AS total_annual_spend
    FROM monthly_spend
    GROUP BY channel
),
annual_won AS (
    SELECT
        lead_source,
        COUNT(*) AS customers_acquired
    FROM pipeline
    WHERE deal_status = 'Closed Won'
    GROUP BY lead_source
)
SELECT
    s.channel,
    ROUND(s.total_annual_spend, 0)                           AS total_spend_usd,
    COALESCE(w.customers_acquired, 0)                        AS customers_acquired,
    ROUND(s.total_annual_spend / NULLIF(w.customers_acquired, 0), 0) AS cac_usd,
    ROUND(s.total_annual_spend / NULLIF(w.customers_acquired, 0) / 12, 0) AS cac_monthly_equiv
FROM annual_spend s
LEFT JOIN annual_won w ON s.channel = w.lead_source
ORDER BY cac_usd ASC;

-- 2b. Trailing-12-month CAC trend (monthly rolling)
WITH monthly_won AS (
    SELECT
        lead_source,
        strftime('%Y-%m', close_date) AS close_month,
        COUNT(*) AS won_count
    FROM pipeline
    WHERE deal_status = 'Closed Won'
      AND close_date IS NOT NULL
    GROUP BY lead_source, close_month
)
SELECT
    ms.channel,
    ms.month,
    ROUND(ms.spend, 0)           AS monthly_spend,
    COALESCE(mw.won_count, 0)    AS won_count,
    ROUND(ms.spend / NULLIF(mw.won_count, 0), 0) AS monthly_cac
FROM monthly_spend ms
LEFT JOIN monthly_won mw
    ON ms.channel = mw.lead_source AND ms.month = mw.close_month
ORDER BY ms.channel, ms.month;


-- ============================================================
-- 3. LTV CALCULATION BY SEGMENT
--
-- Business question: What is the lifetime value of a customer
-- in each segment?  Formula: ACV × avg_contract_months/12 ×
-- (1 − churn_rate).  Surfaces where to focus retention effort.
-- ============================================================

WITH segment_metrics AS (
    SELECT
        company_size,
        COUNT(*) AS n_customers,
        ROUND(AVG(deal_value), 0)                AS avg_acv,
        ROUND(AVG(contract_length_months), 1)    AS avg_contract_months,
        ROUND(AVG(CAST(churn_flag AS FLOAT)), 3) AS churn_rate
    FROM pipeline
    WHERE deal_status = 'Closed Won'
    GROUP BY company_size
)
SELECT
    company_size,
    n_customers,
    avg_acv,
    avg_contract_months,
    ROUND(churn_rate * 100, 1)                                      AS churn_pct,
    ROUND(avg_acv * (avg_contract_months / 12.0) * (1 - churn_rate), 0) AS ltv_usd
FROM segment_metrics
ORDER BY ltv_usd DESC;


-- ============================================================
-- 4. LTV:CAC RATIO BY CHANNEL — EFFICIENCY RATING
--
-- Business question: Which channels deliver the best return on
-- customer-acquisition investment?
-- Ratings: <3x = poor (unsustainable), 3–5x = good,
--          >5x = excellent (scale immediately).
-- ============================================================

WITH cac_by_channel AS (
    SELECT
        s.channel,
        ROUND(SUM(s.spend) / NULLIF(COUNT(p.lead_id), 0), 0) AS cac_usd
    FROM monthly_spend s
    LEFT JOIN pipeline p
        ON s.channel = p.lead_source AND p.deal_status = 'Closed Won'
    GROUP BY s.channel
),
ltv_by_channel AS (
    SELECT
        lead_source AS channel,
        ROUND(
            AVG(deal_value)
            * AVG(contract_length_months) / 12.0
            * (1 - AVG(CAST(churn_flag AS FLOAT))),
            0
        ) AS ltv_usd
    FROM pipeline
    WHERE deal_status = 'Closed Won'
    GROUP BY lead_source
)
SELECT
    c.channel,
    c.cac_usd,
    COALESCE(l.ltv_usd, 0)          AS ltv_usd,
    ROUND(COALESCE(l.ltv_usd, 0) * 1.0 / NULLIF(c.cac_usd, 0), 2) AS ltv_cac_ratio,
    CASE
        WHEN COALESCE(l.ltv_usd, 0) * 1.0 / NULLIF(c.cac_usd, 0) > 5  THEN 'Excellent (>5x)'
        WHEN COALESCE(l.ltv_usd, 0) * 1.0 / NULLIF(c.cac_usd, 0) >= 3 THEN 'Good (3–5x)'
        ELSE 'Poor (<3x)'
    END AS efficiency_rating
FROM cac_by_channel c
LEFT JOIN ltv_by_channel l USING (channel)
ORDER BY ltv_cac_ratio DESC;


-- ============================================================
-- 5. PAYBACK PERIOD BY CHANNEL
--
-- Business question: How many months does it take to recover the
-- cost of acquiring a customer from each channel?
-- Formula: CAC / (ACV / 12).  Benchmark: <12 months = strong.
-- ============================================================

WITH cac_data AS (
    SELECT
        s.channel,
        ROUND(SUM(s.spend) / NULLIF(COUNT(p.lead_id), 0), 0) AS cac_usd,
        ROUND(AVG(p.deal_value), 0)                           AS avg_acv,
        ROUND(AVG(p.deal_value) / 12.0, 0)                   AS monthly_revenue
    FROM monthly_spend s
    LEFT JOIN pipeline p
        ON s.channel = p.lead_source AND p.deal_status = 'Closed Won'
    GROUP BY s.channel
)
SELECT
    channel,
    cac_usd,
    avg_acv,
    monthly_revenue,
    ROUND(cac_usd * 1.0 / NULLIF(monthly_revenue, 0), 1) AS payback_months,
    CASE
        WHEN cac_usd * 1.0 / NULLIF(monthly_revenue, 0) < 12 THEN 'Strong (<12 mo)'
        WHEN cac_usd * 1.0 / NULLIF(monthly_revenue, 0) < 18 THEN 'Acceptable (12–18 mo)'
        ELSE 'Weak (>18 mo)'
    END AS payback_rating
FROM cac_data
ORDER BY payback_months ASC;


-- ============================================================
-- 6. SALES VELOCITY BY CHANNEL
--
-- Business question: Which channel generates revenue the fastest?
-- Formula: (# deals × ACV × win_rate) / avg_sales_cycle_days
-- Higher = more revenue per day of pipeline.
-- ============================================================

WITH velocity_inputs AS (
    SELECT
        lead_source,
        COUNT(*) FILTER (WHERE deal_status = 'Closed Won')                            AS won_deals,
        COUNT(*) FILTER (WHERE deal_status IN ('Closed Won','Closed Lost'))           AS decided_deals,
        ROUND(AVG(deal_value) FILTER (WHERE deal_status = 'Closed Won'), 0)           AS avg_acv,
        ROUND(AVG(days_to_close) FILTER (WHERE deal_status = 'Closed Won'), 0)        AS avg_cycle_days,
        COUNT(*) AS total_leads
    FROM pipeline
    GROUP BY lead_source
)
SELECT
    lead_source,
    won_deals,
    avg_acv,
    ROUND(100.0 * won_deals / NULLIF(decided_deals, 0), 1)  AS win_rate_pct,
    avg_cycle_days,
    ROUND(
        won_deals * avg_acv
        * (1.0 * won_deals / NULLIF(decided_deals, 0))
        / NULLIF(avg_cycle_days, 0),
        0
    ) AS sales_velocity_usd_per_day
FROM velocity_inputs
ORDER BY sales_velocity_usd_per_day DESC;


-- ============================================================
-- 7. REP PERFORMANCE ANALYSIS
--
-- Business question: Which reps are over- or under-performing?
-- Proxy quota: each rep should close $100K/quarter = $400K/year.
-- Surfaces win rate, ACV, and deal volume per rep.
-- ============================================================

WITH rep_stats AS (
    SELECT
        sales_rep,
        COUNT(*)                                               AS total_deals_worked,
        COUNT(*) FILTER (WHERE deal_status = 'Closed Won')    AS deals_closed,
        COUNT(*) FILTER (WHERE deal_status = 'Closed Lost')   AS deals_lost,
        ROUND(AVG(deal_value) FILTER (WHERE deal_status = 'Closed Won'), 0) AS avg_deal_size,
        ROUND(SUM(deal_value) FILTER (WHERE deal_status = 'Closed Won'), 0) AS total_revenue,
        ROUND(AVG(days_to_close) FILTER (WHERE deal_status = 'Closed Won'), 0) AS avg_cycle_days
    FROM pipeline
    GROUP BY sales_rep
)
SELECT
    sales_rep,
    total_deals_worked,
    deals_closed,
    deals_lost,
    ROUND(100.0 * deals_closed / NULLIF(deals_closed + deals_lost, 0), 1) AS win_rate_pct,
    avg_deal_size,
    total_revenue,
    avg_cycle_days,
    -- Quota attainment proxy: $400K annual target
    ROUND(100.0 * total_revenue / 400000.0, 1)                            AS quota_attainment_pct
FROM rep_stats
ORDER BY total_revenue DESC;


-- ============================================================
-- 8. PIPELINE COVERAGE RATIO
--
-- Business question: Does the open pipeline adequately cover
-- the quarterly revenue target?  Target: $500K/quarter.
-- Healthy coverage = 3× to 5× pipeline-to-target.
-- ============================================================

WITH quarterly_pipeline AS (
    SELECT
        CASE
            WHEN strftime('%m', COALESCE(opportunity_date, lead_date)) IN ('01','02','03') THEN 'Q1'
            WHEN strftime('%m', COALESCE(opportunity_date, lead_date)) IN ('04','05','06') THEN 'Q2'
            WHEN strftime('%m', COALESCE(opportunity_date, lead_date)) IN ('07','08','09') THEN 'Q3'
            ELSE 'Q4'
        END AS quarter,
        strftime('%Y', COALESCE(opportunity_date, lead_date)) AS year,
        SUM(CASE WHEN deal_status = 'Open' THEN deal_value ELSE 0 END)       AS open_pipeline,
        SUM(CASE WHEN deal_status = 'Closed Won' THEN deal_value ELSE 0 END) AS closed_revenue,
        COUNT(*) FILTER (WHERE deal_status = 'Open')                          AS open_deals
    FROM pipeline
    WHERE opportunity_date IS NOT NULL OR deal_status = 'Open'
    GROUP BY year, quarter
)
SELECT
    year,
    quarter,
    ROUND(open_pipeline, 0)   AS open_pipeline_usd,
    ROUND(closed_revenue, 0)  AS closed_revenue_usd,
    open_deals,
    500000                    AS quarterly_target_usd,
    ROUND(open_pipeline / 500000.0, 2) AS coverage_ratio,
    CASE
        WHEN open_pipeline / 500000.0 >= 3 THEN 'Healthy (≥3×)'
        WHEN open_pipeline / 500000.0 >= 2 THEN 'At Risk (2–3×)'
        ELSE 'Critical (<2×)'
    END AS coverage_status
FROM quarterly_pipeline
ORDER BY year, quarter;


-- ============================================================
-- 9. COHORT RETENTION ANALYSIS
--
-- Business question: Of customers closed in Q1 2023, how many
-- are likely to have renewed based on contract length and
-- churn flag?  Estimates ARR at risk and renewal probability.
-- ============================================================

WITH q1_2023_cohort AS (
    SELECT
        lead_id,
        lead_source,
        company_size,
        deal_value,
        contract_length_months,
        close_date,
        churn_flag,
        -- Expected renewal date
        DATE(close_date, '+' || contract_length_months || ' months') AS expected_renewal_date
    FROM pipeline
    WHERE deal_status = 'Closed Won'
      AND strftime('%Y', close_date)  = '2023'
      AND strftime('%m', close_date) IN ('01','02','03')
)
SELECT
    COUNT(*)                                           AS cohort_size,
    ROUND(SUM(deal_value), 0)                         AS cohort_arr_usd,
    SUM(churn_flag)                                    AS expected_churned,
    COUNT(*) - SUM(churn_flag)                        AS expected_renewed,
    ROUND(100.0 * (1 - AVG(CAST(churn_flag AS FLOAT))), 1) AS retention_rate_pct,
    ROUND(SUM(deal_value) * (1 - AVG(CAST(churn_flag AS FLOAT))), 0) AS retained_arr_usd,
    ROUND(SUM(deal_value) * AVG(CAST(churn_flag AS FLOAT)), 0)       AS arr_at_risk_usd,
    MIN(expected_renewal_date)  AS earliest_renewal,
    MAX(expected_renewal_date)  AS latest_renewal
FROM q1_2023_cohort;

-- Cohort detail by segment
SELECT
    company_size,
    COUNT(*)                                           AS n,
    ROUND(AVG(deal_value), 0)                         AS avg_acv,
    SUM(churn_flag)                                    AS churned,
    ROUND(100.0 * (1 - AVG(CAST(churn_flag AS FLOAT))), 1) AS retention_pct
FROM (
    SELECT company_size, deal_value, churn_flag
    FROM pipeline
    WHERE deal_status = 'Closed Won'
      AND strftime('%Y', close_date)  = '2023'
      AND strftime('%m', close_date) IN ('01','02','03')
) cohort
GROUP BY company_size;


-- ============================================================
-- 10. MoM PIPELINE GENERATION TREND WITH 3-MONTH ROLLING AVG
--
-- Business question: Is pipeline generation trending up or down?
-- The 3-month rolling average smooths out one-off spikes and
-- reveals the underlying growth trajectory.
-- ============================================================

WITH monthly_pipeline AS (
    SELECT
        strftime('%Y-%m', lead_date) AS month,
        COUNT(*)                     AS new_leads,
        COUNT(mql_date)              AS mqls_generated,
        COUNT(opportunity_date)      AS opps_generated,
        ROUND(SUM(CASE WHEN opportunity_date IS NOT NULL
                       THEN deal_value ELSE 0 END), 0) AS opp_pipeline_value
    FROM pipeline
    GROUP BY month
),
rolling AS (
    SELECT
        month,
        new_leads,
        mqls_generated,
        opps_generated,
        opp_pipeline_value,
        ROUND(AVG(new_leads) OVER (
            ORDER BY month
            ROWS BETWEEN 2 PRECEDING AND CURRENT ROW
        ), 1) AS leads_3mo_avg,
        ROUND(AVG(opp_pipeline_value) OVER (
            ORDER BY month
            ROWS BETWEEN 2 PRECEDING AND CURRENT ROW
        ), 0) AS pipeline_3mo_avg
    FROM monthly_pipeline
)
SELECT * FROM rolling ORDER BY month;
