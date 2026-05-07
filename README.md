# B2B GTM Funnel & Unit Economics Analysis

**[→ View Live Dashboard](https://b2b-gtm-analytics.streamlit.app)**

---

A end-to-end growth analytics project built to answer a question most B2B SaaS companies get wrong: *which acquisition channels are actually worth the money?*

The analysis covers 1,000 leads across a 24-month pipeline for a professional services SaaS company (accounting, legal, consulting). It looks at where deals drop off, what each customer actually costs to acquire, and what happens to revenue if you move budget from the worst-performing channel to the best.

---

## What I found

- **Referral has a 45× LTV:CAC ratio** — and only gets 4% of the budget
- **Paid Search is destroying value** — LTV:CAC of 1.6× means every customer costs more to acquire than they're worth over their lifetime
- **Inbound Organic is the quiet winner** — second-best unit economics, consistently underfunded
- **One rep generates 3× the revenue of another** on the same deal volume — a coaching problem, not a hiring one
- **A budget-neutral reallocation** (same total spend, just shifted) projects +$759K ARR

---

## What's in the dashboard

Five pages, all interactive:

- **Executive Summary** — funnel waterfall, channel mix vs. revenue, pipeline trend
- **Funnel Analysis** — stage-by-stage drop-off by channel, conversion heatmap
- **Unit Economics** — CAC, LTV:CAC, payback period, LTV by segment
- **Budget Scenarios** — model any spend allocation and see projected ARR impact in real time
- **Rep & Pipeline Health** — quota attainment, win rates, deal age, pipeline coverage

---

## Stack

Python · SQL · Pandas · Plotly · Streamlit · SQLite
