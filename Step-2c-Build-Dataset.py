"""
STEP 2b: Build the dataset with exact papers_count

Inputs
------
output/time_series_features_triple_sorting_complete.csv   (sampled metrics, Step 2)
output/paper_counts_by_year.csv                           (exact counts, Step-2b-FetchPapers-Papercount.py)

Output
------
output/time_series_features_groupby.csv

What changes
------------
* papers_count            -> replaced by the exact OpenAlex count
* papers_count_sampled    -> the sampled value (kept for comparison)
* papers_count_source     -> always "exact_group_by"
* All other columns (citations, authors, institutions, countries, open access,
  international collaboration, author counts) are copied unchanged. They are
  still computed from the sample and are NOT exact.
* sampled_metrics_scaled  -> always False; reminder that those columns
  were not rescaled to the exact paper counts.

The original files are never modified. No API calls are made.
"""

import os
import sys

import pandas as pd

OUTPUT_DIR = "output"
OLD_FILE = f"{OUTPUT_DIR}/time_series_features_triple_sorting_complete.csv"
COUNTS_FILE = f"{OUTPUT_DIR}/paper_counts_by_year.csv"
NEW_FILE = f"{OUTPUT_DIR}/time_series_features_groupby.csv"
EXCLUDED_FILE = f"{OUTPUT_DIR}/excluded_topics_groupby.csv"
OTHER_COUNTS_FILE = f"{OUTPUT_DIR}/other_counts_by_year.csv"  # optional, from Step-2d-FetchPapers-Othercounts.py

INCOMPLETE_FILE = f"{OUTPUT_DIR}/excluded_topics_oa_incomplete.csv"  # written only with --exact-only

KEY = ["topic_id", "year"]

# --exact-only: keep only topics whose open-access / collaboration counts are exact for every year
# (use while the Step-2d-FetchPapers-Othercounts.py fetch is still unfinished). Default: off.
EXACT_ONLY = "--exact-only" in sys.argv


def main():
    for path in (OLD_FILE, COUNTS_FILE):
        if not os.path.exists(path):
            sys.exit(f"Missing input file: {path}")

    old = pd.read_csv(OLD_FILE)
    exact = pd.read_csv(COUNTS_FILE, usecols=KEY + ["papers_count"])

    if old.duplicated(KEY).any() or exact.duplicated(KEY).any():
        sys.exit("Duplicate topic_id/year rows found in an input file; aborting.")

    exact = exact.rename(columns={"papers_count": "papers_count_exact"})
    merged = old.merge(exact, on=KEY, how="left", validate="one_to_one")

    missing = merged["papers_count_exact"].isna().sum()
    if missing:
        sys.exit(
            f"{missing} rows in the sampled dataset have no exact count "
            "(topic/year not in paper_counts_by_year.csv); aborting."
        )

    merged = merged.rename(columns={"papers_count": "papers_count_sampled"})
    merged["papers_count"] = merged["papers_count_exact"].astype("int64")
    merged = merged.drop(columns=["papers_count_exact"])
    merged["papers_count_source"] = "exact_group_by"
    merged["sampled_metrics_scaled"] = False

    extra_cols = ["papers_count_sampled", "papers_count_source", "sampled_metrics_scaled"]

    # Optional: exact open-access / international-collaboration counts
    # (Step-2d-FetchPapers-Othercounts.py). Only used for topics fully present in that file.
    if os.path.exists(OTHER_COUNTS_FILE):
        other = pd.read_csv(OTHER_COUNTS_FILE).rename(
            columns={"oa_count": "oa_count_exact", "intl_collab_count": "intl_collab_count_exact"}
        )
        if other.duplicated(KEY).any():
            sys.exit("Duplicate topic_id/year rows in other_counts_by_year.csv; aborting.")
        merged = merged.merge(other, on=KEY, how="left", validate="one_to_one")
        have = merged["oa_count_exact"].notna()
        print(f"Exact OA / collaboration counts available for {have.sum():,} of {len(merged):,} rows")

        if EXACT_ONLY:
            # Keep only topics whose OA / collaboration counts are exact in every year.
            complete = have.groupby(merged["topic_id"]).transform("all")
            dropped = merged.loc[~complete, ["topic_id", "topic_name", "subfield_name", "field_name"]].drop_duplicates("topic_id")
            dropped["exclusion_reason"] = "oa_collab_fetch_incomplete"
            dropped.to_csv(INCOMPLETE_FILE, index=False)
            print(f"--exact-only: dropping {len(dropped)} topics without complete exact OA/collab counts -> {INCOMPLETE_FILE}")
            merged = merged[complete].copy()
            have = have[complete]

        merged["oa_count_sampled"] = merged["oa_count"]
        merged["intl_collab_count_sampled"] = merged["intl_collab_count"]
        merged["oa_count"] = merged["oa_count_exact"].where(have, merged["oa_count"]).astype("int64")
        merged["intl_collab_count"] = (
            merged["intl_collab_count_exact"].where(have, merged["intl_collab_count"]).astype("int64")
        )
        denom = merged["papers_count"].where(merged["papers_count"] > 0)
        oa_pct = (merged["oa_count"] / denom * 100).round(2).fillna(0.0)
        ic_pct = (merged["intl_collab_count"] / denom * 100).round(2).fillna(0.0)
        merged["oa_percentage"] = oa_pct.where(have, merged["oa_percentage"])
        merged["intl_collab_rate"] = ic_pct.where(have, merged["intl_collab_rate"])
        merged["oa_collab_source"] = have.map({True: "exact_group_by", False: "sampled"})
        merged = merged.drop(columns=["oa_count_exact", "intl_collab_count_exact"])
        extra_cols += ["oa_count_sampled", "intl_collab_count_sampled", "oa_collab_source"]

    # Same column order as the input file, then the helper columns at the end.
    merged = merged[list(old.columns) + extra_cols]

    # Topics that OpenAlex now reports with zero works in every year (taxonomy changed
    # since the sample was collected). Excluded from the main file, listed separately.
    totals = merged.groupby("topic_id")["papers_count"].sum()
    empty_ids = sorted(totals[totals == 0].index)
    if empty_ids:
        excluded = (
            merged[merged["topic_id"].isin(empty_ids)]
            .groupby(["topic_id", "topic_name", "subfield_name", "field_name"], as_index=False)["papers_count_sampled"]
            .sum()
            .rename(columns={"papers_count_sampled": "sampled_papers_total"})
        )
        excluded["exclusion_reason"] = "exact_count_zero_in_all_years"
        excluded.to_csv(EXCLUDED_FILE, index=False)
        merged = merged[~merged["topic_id"].isin(empty_ids)].copy()
        print(f"Excluded {len(empty_ids)} topics with 0 works in OpenAlex -> {EXCLUDED_FILE}")

    merged.to_csv(NEW_FILE, index=False)

    # ---- Summary / sanity checks ----
    print(f"Wrote {NEW_FILE}: {merged.shape[0]:,} rows, {merged.shape[1]} columns")
    print(f"Topics: {merged['topic_id'].nunique():,} | years {merged['year'].min()}-{merged['year'].max()}")

    changed = (merged["papers_count"] != merged["papers_count_sampled"]).sum()
    print(f"Rows where papers_count changed: {changed:,} of {len(merged):,}")

    yearly = merged.groupby("year")[["papers_count_sampled", "papers_count"]].sum().loc[2015:2025]
    print("\nTotal papers per year, 2015-2025 (sampled -> exact):")
    print(yearly.to_string(formatters={c: "{:,.0f}".format for c in yearly.columns}))

    # Sampled counts should never exceed the exact count; if they do, the filters differ.
    over = (merged["papers_count_sampled"] > merged["papers_count"]).sum()
    print(f"\nRows where sampled count > exact count (should be ~0): {over:,}")

    # Sampled open-access / collaboration counts cannot exceed the exact paper count.
    for col in ("oa_count", "intl_collab_count"):
        bad = (merged[col] > merged["papers_count"]).sum()
        print(f"Rows where sampled {col} > exact papers_count (should be 0): {bad:,}")

    print(
        "\nNote: citations, authors, institutions, countries, open access and collaboration "
        "columns are still from the sample (not exact)."
    )


if __name__ == "__main__":
    main()
