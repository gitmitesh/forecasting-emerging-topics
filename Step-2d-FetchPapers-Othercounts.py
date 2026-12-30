"""
STEP 2 (alt, part 2): Exact yearly open-access and international-collaboration counts

Same idea as Step-2b-FetchPapers-Papercount.py: let OpenAlex count for us with
group_by=publication_year, so nothing is downloaded or sampled, and the numbers
come from the same OpenAlex snapshot as the exact papers_count.

Two requests per topic (same base filters as Step 2):
    oa_count           -> base filter + is_oa:true
    intl_collab_count  -> base filter + countries_distinct_count:>1
                          (Step 2 counted a paper as international when its
                           authorships contained more than one distinct country)

Topics: every topic in output/time_series_features_groupby.csv (so the 17 topics
that OpenAlex now reports as empty are skipped automatically). Falls back to
output/topics_Physical_Sciences.csv if that file does not exist yet.

Output: output/other_counts_by_year.csv
    topic_id, year, oa_count, intl_collab_count
Zero-filled for 2000-2025. Resumable: topics already in the file are skipped.
Existing CSVs are not modified. Step-2c-Build-Dataset.py merges this file in.

Usage (PowerShell, from this folder)
------------------------------------
    python Step-2d-FetchPapers-Othercounts.py --topic T10374   # one topic, printed, no file written
    python Step-2d-FetchPapers-Othercounts.py --limit 3        # quick test
    python Step-2d-FetchPapers-Othercounts.py                  # all topics (resumes)

TLS: verification stays ON (uses truststore / REQUESTS_CA_BUNDLE like the paper-count script).
Optional env var OPENALEX_EMAIL is sent as `mailto` (polite pool).
"""

import argparse
import csv
import importlib.util
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
import requests

# Reuse the HTTP/throttle/retry helpers from the paper-count script (hyphenated filename).
_spec = importlib.util.spec_from_file_location(
    "papercount", os.path.join(os.path.dirname(os.path.abspath(__file__)), "Step-2b-FetchPapers-Papercount.py")
)
pc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pc)

OUTPUT_DIR = pc.OUTPUT_DIR
GROUPBY_DATASET = f"{OUTPUT_DIR}/time_series_features_groupby.csv"
OUTPUT_FILE = f"{OUTPUT_DIR}/other_counts_by_year.csv"
FIELDNAMES = ["topic_id", "year", "oa_count", "intl_collab_count"]

EXTRA_FILTERS = {
    "oa_count": "is_oa:true",
    "intl_collab_count": "countries_distinct_count:>1",
}


def fetch_extra_counts(topic_short_id):
    """Return {metric: {year: count}} plus {metric: api_total}."""
    result, totals = {}, {}
    for metric, extra in EXTRA_FILTERS.items():
        data = pc.openalex_get(
            "/works",
            {"filter": f"{pc.build_filter(topic_short_id)},{extra}", "group_by": "publication_year"},
        )
        counts = {y: 0 for y in range(pc.START_YEAR, pc.END_YEAR + 1)}
        for g in data.get("group_by", []):
            try:
                year = int(g["key"])
            except (KeyError, TypeError, ValueError):
                continue
            if pc.START_YEAR <= year <= pc.END_YEAR:
                counts[year] = int(g["count"])
        result[metric] = counts
        totals[metric] = data.get("meta", {}).get("count")
    return result, totals


def load_topic_ids():
    if os.path.exists(GROUPBY_DATASET):
        ids = pd.read_csv(GROUPBY_DATASET, usecols=["topic_id"])["topic_id"].unique().tolist()
        source = GROUPBY_DATASET
    else:
        t = pd.read_csv(pc.TOPICS_FILE)
        ids = t["id"].astype(str).str.split("/").str[-1].tolist()
        source = pc.TOPICS_FILE
    return ids, source


def load_done():
    if not os.path.exists(OUTPUT_FILE):
        return set()
    try:
        return set(pd.read_csv(OUTPUT_FILE, usecols=["topic_id"])["topic_id"].unique())
    except Exception:
        return set()


def append_rows(rows):
    with pc._write_lock:
        new_file = not os.path.exists(OUTPUT_FILE)
        with open(OUTPUT_FILE, "a", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDNAMES)
            if new_file:
                w.writeheader()
            w.writerows(rows)


def process_topic(tid):
    counts, totals = fetch_extra_counts(tid)
    rows = [
        {
            "topic_id": tid,
            "year": y,
            "oa_count": counts["oa_count"][y],
            "intl_collab_count": counts["intl_collab_count"][y],
        }
        for y in range(pc.START_YEAR, pc.END_YEAR + 1)
    ]
    warning = None
    for metric in EXTRA_FILTERS:
        if totals[metric] is not None and sum(counts[metric].values()) != totals[metric]:
            warning = f"{tid}: {metric} yearly sum != API total ({totals[metric]:,})"
    return rows, warning


def main():
    ap = argparse.ArgumentParser(description="Exact yearly OA / intl-collab counts per topic (OpenAlex group_by).")
    ap.add_argument("--limit", type=int, default=None, help="Process only the first N pending topics.")
    ap.add_argument("--topic", type=str, default=None, help="One topic id (e.g. T10374); print only.")
    args = ap.parse_args()

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    if args.topic:
        tid = args.topic.split("/")[-1]
        counts, totals = fetch_extra_counts(tid)
        total_papers = pc.fetch_yearly_counts(tid)[0]
        print(f"Topic {tid}  (API totals: OA {totals['oa_count']:,}, intl collab {totals['intl_collab_count']:,})")
        print("  year   papers      oa    oa%   intl   intl%")
        for y in range(pc.START_YEAR, pc.END_YEAR + 1):
            p, o, c = total_papers[y], counts["oa_count"][y], counts["intl_collab_count"][y]
            po = f"{o / p * 100:5.1f}" if p else "  n/a"
            pcn = f"{c / p * 100:5.1f}" if p else "  n/a"
            print(f"  {y}  {p:7,}  {o:6,}  {po}  {c:6,}  {pcn}")
        return

    ids, source = load_topic_ids()
    done = load_done()
    pending = [t for t in ids if t not in done]
    if args.limit:
        pending = pending[: args.limit]
    print(f"Topics from {source}: {len(ids)} | already done: {len(done)} | to process now: {len(pending)}")
    if not pending:
        print("Nothing to do.")
        return

    started, completed, failed, warnings = time.time(), 0, [], []
    # Each topic makes 2 requests; the shared throttle keeps the overall rate under the limit.
    with ThreadPoolExecutor(max_workers=pc.MAX_WORKERS) as pool:
        futures = {pool.submit(process_topic, t): t for t in pending}
        try:
            for fut in as_completed(futures):
                tid = futures[fut]
                try:
                    rows, warning = fut.result()
                except requests.exceptions.SSLError as exc:
                    print(f"\nTLS certificate verification failed. Install truststore or set REQUESTS_CA_BUNDLE.\nDetail: {exc}")
                    for f in futures:
                        f.cancel()
                    sys.exit(1)
                except Exception as exc:  # noqa: BLE001
                    failed.append((tid, str(exc)))
                    print(f"  FAILED {tid}: {exc}")
                    if pc._budget_exhausted.is_set():
                        for f in futures:
                            f.cancel()
                        break
                    continue
                append_rows(rows)
                completed += 1
                if warning:
                    warnings.append(warning)
                if completed % 25 == 0 or completed == len(pending):
                    print(f"  {completed}/{len(pending)} topics done ({completed / max(time.time() - started, 1e-9):.1f} topics/s)")
        except KeyboardInterrupt:
            print("\nInterrupted. Completed topics are saved; re-run to resume.")
            for f in futures:
                f.cancel()

    print(f"\nDone: {completed} topics written to {OUTPUT_FILE}")
    if warnings:
        print(f"{len(warnings)} sanity warnings (first 5):")
        for w in warnings[:5]:
            print(f"  - {w}")
    if failed:
        print(f"{len(failed)} topics failed (re-run to retry): {[t for t, _ in failed][:10]}")


if __name__ == "__main__":
    main()
