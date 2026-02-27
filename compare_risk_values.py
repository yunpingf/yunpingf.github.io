"""
compare_risk_values.py
----------------------
Compare risk values across two folders of CSV files, one file per book.

Each CSV has columns:
    ticket_name     - name of the position/ticket
    account_name    - account the ticket belongs to
    pricing_model   - model used for pricing
    risk_value      - the risk value to compare

Join key: (ticket_name, account_name)

Outputs:
    output/differences_detail.csv  - every differing ticket, one row per diff
    output/summary.csv             - one row per book with aggregate stats
"""

import os
import pandas as pd
from pathlib import Path

# ---------------------------------------------------------------------------
# Configuration — update these paths and settings before running
# ---------------------------------------------------------------------------

FOLDER_A = "/path/to/folder_a"          # first set of CSV files
FOLDER_B = "/path/to/folder_b"          # second set of CSV files
OUTPUT_DIR = "/path/to/output"          # where results are written

# Column names in your CSV files
TICKET_COL       = "ticket_name"
ACCOUNT_COL      = "account_name"
PRICING_MODEL_COL = "pricing_model"
RISK_VALUE_COL   = "risk_value"

# Tickets are matched on this combined key
JOIN_KEY = [TICKET_COL, ACCOUNT_COL]

# Minimum absolute difference to be included in the detail output.
# Set to 0 to capture every floating-point difference.
DIFF_THRESHOLD = 0.0

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_csv(path: Path) -> pd.DataFrame:
    """Load a CSV and validate that required columns are present."""
    df = pd.read_csv(path)
    required = [TICKET_COL, ACCOUNT_COL, PRICING_MODEL_COL, RISK_VALUE_COL]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"{path.name}: missing columns {missing}. Found: {list(df.columns)}")
    return df


def compare_book(book_name: str, path_a: Path, path_b: Path) -> tuple[pd.DataFrame, dict]:
    """
    Compare the risk values for one book.

    Returns:
        detail_df  — rows where risk values differ (or tickets only in one file)
        stats      — dict of summary stats for this book
    """
    df_a = load_csv(path_a)
    df_b = load_csv(path_b)

    # Deduplicate on join key (keep last occurrence; warn if duplicates found)
    for label, df in [("A", df_a), ("B", df_b)]:
        dupes = df.duplicated(subset=JOIN_KEY, keep=False)
        if dupes.any():
            print(f"  WARNING [{book_name}] folder_{label} has {dupes.sum()} duplicate "
                  f"(ticket, account) rows — keeping last occurrence per key.")
        df.drop_duplicates(subset=JOIN_KEY, keep="last", inplace=True)

    # Merge on join key — outer join to capture tickets missing from either side
    merged = df_a.merge(
        df_b,
        on=JOIN_KEY,
        how="outer",
        suffixes=("_a", "_b"),
        indicator=True,
    )

    risk_a = f"{RISK_VALUE_COL}_a"
    risk_b = f"{RISK_VALUE_COL}_b"
    pm_a   = f"{PRICING_MODEL_COL}_a"
    pm_b   = f"{PRICING_MODEL_COL}_b"

    # Compute difference
    merged["diff"]     = merged[risk_b] - merged[risk_a]
    merged["abs_diff"] = merged["diff"].abs()

    # Percentage difference (relative to folder_a value; NaN when value_a == 0)
    merged["pct_diff"] = merged.apply(
        lambda r: (r["diff"] / r[risk_a] * 100) if r[risk_a] not in (0, None) and pd.notna(r[risk_a]) else float("nan"),
        axis=1,
    )

    # Categorise each row
    def categorise(row):
        if row["_merge"] == "left_only":
            return "only_in_A"
        if row["_merge"] == "right_only":
            return "only_in_B"
        if row["abs_diff"] > DIFF_THRESHOLD:
            return "value_differs"
        return "match"

    merged["status"] = merged.apply(categorise, axis=1)

    # Build detail output — exclude rows that matched within threshold
    detail = merged[merged["status"] != "match"].copy()
    detail.insert(0, "book", book_name)
    detail = detail.rename(columns={
        risk_a: "risk_value_a",
        risk_b: "risk_value_b",
        pm_a:   "pricing_model_a",
        pm_b:   "pricing_model_b",
    })

    keep_cols = [
        "book", TICKET_COL, ACCOUNT_COL,
        "pricing_model_a", "pricing_model_b",
        "risk_value_a", "risk_value_b",
        "diff", "abs_diff", "pct_diff", "status",
    ]
    detail = detail[[c for c in keep_cols if c in detail.columns]]

    # Summary stats
    value_diff_rows = merged[merged["status"] == "value_differs"]
    stats = {
        "book":              book_name,
        "tickets_in_a":      len(df_a),
        "tickets_in_b":      len(df_b),
        "tickets_matched":   (merged["_merge"] == "both").sum(),
        "only_in_a":         (merged["status"] == "only_in_A").sum(),
        "only_in_b":         (merged["status"] == "only_in_B").sum(),
        "value_diffs":       len(value_diff_rows),
        "max_abs_diff":      value_diff_rows["abs_diff"].max() if len(value_diff_rows) else 0,
        "total_abs_diff":    value_diff_rows["abs_diff"].sum() if len(value_diff_rows) else 0,
    }

    return detail, stats


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    folder_a = Path(FOLDER_A)
    folder_b = Path(FOLDER_B)
    output_dir = Path(OUTPUT_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)

    files_a = {f.name for f in folder_a.glob("*.csv")}
    files_b = {f.name for f in folder_b.glob("*.csv")}

    only_in_a  = sorted(files_a - files_b)
    only_in_b  = sorted(files_b - files_a)
    in_both    = sorted(files_a & files_b)

    print(f"Files in folder A only : {len(only_in_a)}")
    print(f"Files in folder B only : {len(only_in_b)}")
    print(f"Files in both folders  : {len(in_both)}")

    if only_in_a:
        print(f"  Unmatched A: {only_in_a[:5]}{'...' if len(only_in_a) > 5 else ''}")
    if only_in_b:
        print(f"  Unmatched B: {only_in_b[:5]}{'...' if len(only_in_b) > 5 else ''}")

    all_details = []
    all_summaries = []
    errors = []

    for i, filename in enumerate(in_both, 1):
        book_name = Path(filename).stem
        print(f"[{i}/{len(in_both)}] Comparing {filename} ...", end=" ")
        try:
            detail, stats = compare_book(
                book_name,
                folder_a / filename,
                folder_b / filename,
            )
            all_details.append(detail)
            all_summaries.append(stats)
            n_diff = stats["value_diffs"] + stats["only_in_a"] + stats["only_in_b"]
            print(f"{n_diff} discrepancies")
        except Exception as exc:
            print(f"ERROR — {exc}")
            errors.append({"book": book_name, "error": str(exc)})

    # Write detail output
    if all_details:
        detail_df = pd.concat(all_details, ignore_index=True)
        detail_path = output_dir / "differences_detail.csv"
        detail_df.to_csv(detail_path, index=False)
        print(f"\nDetail written  : {detail_path}  ({len(detail_df):,} rows)")
    else:
        print("\nNo differences found.")

    # Write summary
    summary_df = pd.DataFrame(all_summaries)
    summary_path = output_dir / "summary.csv"
    summary_df.to_csv(summary_path, index=False)
    print(f"Summary written : {summary_path}  ({len(summary_df)} books)")

    # Write unmatched file list
    if only_in_a or only_in_b:
        unmatched = (
            [{"folder": "A", "filename": f} for f in only_in_a] +
            [{"folder": "B", "filename": f} for f in only_in_b]
        )
        unmatched_path = output_dir / "unmatched_files.csv"
        pd.DataFrame(unmatched).to_csv(unmatched_path, index=False)
        print(f"Unmatched files : {unmatched_path}")

    if errors:
        error_path = output_dir / "errors.csv"
        pd.DataFrame(errors).to_csv(error_path, index=False)
        print(f"Errors          : {error_path}  ({len(errors)} books failed)")

    print("\nDone.")


if __name__ == "__main__":
    main()
