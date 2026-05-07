"""
pipeline_etl.py
Loads pipeline_data.csv and monthly_spend.csv into a local SQLite
database (data/pipeline.db), runs lightweight transformations, and
validates row counts + key field distributions.

Run:  python3 src/pipeline_etl.py
"""

import os
import sqlite3
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
DB_PATH  = DATA_DIR / "pipeline.db"


def load_csv(filename: str) -> pd.DataFrame:
    path = DATA_DIR / filename
    if not path.exists():
        raise FileNotFoundError(
            f"{filename} not found. Run `python3 src/generate_data.py` first."
        )
    return pd.read_csv(path, parse_dates=False)


def transform_pipeline(df: pd.DataFrame) -> pd.DataFrame:
    """Clean types and add derived columns."""
    date_cols = ["lead_date", "mql_date", "sql_date", "opportunity_date", "close_date"]
    for col in date_cols:
        df[col] = pd.to_datetime(df[col], errors="coerce")

    df["deal_value"]            = pd.to_numeric(df["deal_value"], errors="coerce").fillna(0)
    df["contract_length_months"] = df["contract_length_months"].astype("Int64")
    df["days_to_close"]          = pd.to_numeric(df["days_to_close"], errors="coerce")
    df["churn_flag"]             = df["churn_flag"].astype("Int64")

    # Derived columns
    df["close_year_month"] = df["close_date"].dt.strftime("%Y-%m")
    df["lead_year_month"]  = df["lead_date"].dt.strftime("%Y-%m")
    df["close_quarter"]    = df["close_date"].dt.to_period("Q").astype(str)
    df["lead_quarter"]     = df["lead_date"].dt.to_period("Q").astype(str)

    # Monthly recurring revenue proxy
    df["mrr"] = df.apply(
        lambda r: r["deal_value"] / r["contract_length_months"]
        if pd.notna(r["contract_length_months"]) and r["contract_length_months"] > 0
        else 0,
        axis=1,
    )

    return df


def transform_spend(df: pd.DataFrame) -> pd.DataFrame:
    df["spend"] = pd.to_numeric(df["spend"], errors="coerce").fillna(0)
    return df


def write_to_sqlite(pipeline: pd.DataFrame, spend: pd.DataFrame, db_path: Path) -> None:
    """Write both tables to SQLite, replacing any existing data."""
    conn = sqlite3.connect(db_path)

    # Write dates as strings (SQLite has no native date type)
    pipeline_out = pipeline.copy()
    for col in ["lead_date", "mql_date", "sql_date", "opportunity_date", "close_date"]:
        pipeline_out[col] = pipeline_out[col].dt.strftime("%Y-%m-%d")

    pipeline_out.to_sql("pipeline",      conn, if_exists="replace", index=False)
    spend.to_sql(       "monthly_spend", conn, if_exists="replace", index=False)

    conn.close()


def validate(pipeline: pd.DataFrame, spend: pd.DataFrame) -> None:
    """Print a quick data-quality report."""
    print("\n── Validation Report ─────────────────────────────")
    print(f"  pipeline rows  : {len(pipeline):,}")
    print(f"  monthly_spend  : {len(spend):,}")

    won = pipeline[pipeline.deal_status == "Closed Won"]
    print(f"\n  deal_status breakdown:")
    for status, cnt in pipeline.deal_status.value_counts().items():
        print(f"    {status:<14}: {cnt:>4} ({cnt/len(pipeline)*100:.1f}%)")

    print(f"\n  Closed Won ACV  : ${won.deal_value.mean():,.0f} avg  /  ${won.deal_value.median():,.0f} median")
    print(f"  Null MQL dates  : {pipeline.mql_date.isna().sum()}")
    print(f"  Null close dates (won): {won.close_date.isna().sum()} (should be 0)")
    print(f"\n  deal_value < 0  : {(pipeline.deal_value < 0).sum()}")
    print(f"  days_to_close < 0: {(pipeline.days_to_close.dropna() < 0).sum()}")
    print("────────────────────────────────────────────────────\n")


def run_sql_queries(db_path: Path) -> None:
    """Execute the funnel_analysis.sql queries and print row counts."""
    sql_path = BASE_DIR / "sql" / "funnel_analysis.sql"
    if not sql_path.exists():
        print("  funnel_analysis.sql not found — skipping SQL verification")
        return

    raw = sql_path.read_text()
    # Split on double-newlines before SELECT; naive but works for our file
    statements = [s.strip() for s in raw.split(";") if s.strip()]

    conn = sqlite3.connect(db_path)
    print("── SQL Query Verification ────────────────────────")
    ok = err = 0
    for i, stmt in enumerate(statements, 1):
        if not any(kw in stmt.upper() for kw in ("SELECT", "WITH")):
            continue
        try:
            df = pd.read_sql_query(stmt, conn)
            print(f"  Query {i:>2}: {len(df):>4} rows returned ✓")
            ok += 1
        except Exception as e:
            print(f"  Query {i:>2}: ERROR — {e}")
            err += 1
    conn.close()
    print(f"\n  {ok} queries passed, {err} failed")
    print("─────────────────────────────────────────────────\n")


# ─── Entry point ──────────────────────────────────────────────────────────────

def main() -> None:
    print("Loading CSVs …")
    pipeline = transform_pipeline(load_csv("pipeline_data.csv"))
    spend    = transform_spend(load_csv("monthly_spend.csv"))

    validate(pipeline, spend)

    print(f"Writing to {DB_PATH} …")
    write_to_sqlite(pipeline, spend, DB_PATH)
    print("  ✓ pipeline.db created")

    run_sql_queries(DB_PATH)
    print("ETL complete.")


if __name__ == "__main__":
    main()
