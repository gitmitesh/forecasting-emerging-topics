"""
STEP 2 (alt): Exact yearly paper counts per topic via OpenAlex group_by

Why this exists
---------------
Step-2a-FetchPapers-Sampled.py downloads a SAMPLE of about 28,000 papers per topic
(10k most cited + 10k most recent + 12k baseline from 2015-2019) and counts the
sampled papers per year. Because every year is sampled differently, the
resulting `papers_count` is distorted (2020-2023 under-covered, 2024-2025
over-covered and capped at about 10k), which makes growth features misleading.

This script asks OpenAlex to do the counting on its side instead:

    GET /works?filter=<topic + same quality filters as Step 2>&group_by=publication_year

The response is a short table (year -> count), so NO papers are downloaded and
there is no sampling and no 10k cap. It takes about one request per topic.

Scope
-----
Only `papers_count` is produced here. The other Step-2 columns (citations,
unique authors/institutions/countries, open access, international
collaboration, author counts) are NOT touched by this script.

Filters are intentionally identical to Step-2a-FetchPapers-Sampled.py:
    type:article|review, is_retracted:false, is_paratext:false

Output
------
output/paper_counts_by_year.csv with columns:
    topic_id, topic_name, subfield_name, field_name, year, papers_count
One row per topic per year (START_YEAR..END_YEAR), zero-filled for years with no papers.
The existing time_series_features_*.csv files are NOT modified.

Usage (PowerShell, from this folder)
------------------------------------
    python Step-2b-FetchPapers-Papercount.py --limit 3          # quick test on 3 topics
    python Step-2b-FetchPapers-Papercount.py                    # all topics (resumes automatically)
    python Step-2b-FetchPapers-Papercount.py --topic T10374     # one topic, printed to screen

TLS / corporate proxy
---------------------
Certificate verification is ON. If your network re-signs HTTPS traffic with a
corporate certificate, either:
  * set REQUESTS_CA_BUNDLE to the path of your corporate root CA (.pem), or
  * `pip install truststore` (this script then uses the Windows certificate store).

Optional environment variable
-----------------------------
OPENALEX_EMAIL  - if set, sent as `mailto` to use OpenAlex's polite pool.
                  (Kept out of the source file on purpose.)
"""

import argparse
import csv
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
import requests

# Use the OS certificate store when available (helps behind corporate TLS inspection).
try:
    import truststore

    truststore.inject_into_ssl()
except ImportError:
    pass

# ============================================
# CONFIGURATION
# ============================================

OPENALEX_BASE_URL = "https://api.openalex.org"
OUTPUT_DIR = "output"
TOPICS_FILE = f"{OUTPUT_DIR}/topics_Physical_Sciences.csv"  # 1,543 topics (First + Second batches)
OUTPUT_FILE = f"{OUTPUT_DIR}/paper_counts_by_year.csv"

START_YEAR = 2000
END_YEAR = 2025

# Same quality filters as Step-2a-FetchPapers-Sampled.py
QUALITY_FILTERS = ["type:article|review", "is_retracted:false", "is_paratext:false"]

MAX_WORKERS = 5
REQUESTS_PER_SECOND = 8  # OpenAlex allows ~10 req/s without a key; stay under it
MAX_RETRIES = 5
REQUEST_TIMEOUT = 60

OPENALEX_EMAIL = os.environ.get("OPENALEX_EMAIL")

FIELDNAMES = ["topic_id", "topic_name", "subfield_name", "field_name", "year", "papers_count"]

_rate_lock = threading.Lock()
_next_slot = 0.0
_write_lock = threading.Lock()
_budget_exhausted = threading.Event()


# ============================================
# HELPERS
# ============================================

def _throttle():
    """Space requests across all threads to at most REQUESTS_PER_SECOND."""
    global _next_slot
    with _rate_lock:
        now = time.monotonic()
        wait = _next_slot - now
        _next_slot = max(now, _next_slot) + 1.0 / REQUESTS_PER_SECOND
    if wait > 0:
        time.sleep(wait)


def openalex_get(endpoint, params):
    """GET with throttling, retry/backoff, and graceful stop on budget exhaustion."""
    if _budget_exhausted.is_set():
        raise RuntimeError("OpenAlex budget exhausted; stopping.")

    params = dict(params)
    if OPENALEX_EMAIL:
        params["mailto"] = OPENALEX_EMAIL

    last_error = None
    for attempt in range(1, MAX_RETRIES + 1):
        _throttle()
        try:
            resp = requests.get(
                f"{OPENALEX_BASE_URL}{endpoint}", params=params, timeout=REQUEST_TIMEOUT
            )
        except requests.exceptions.SSLError:
            # Do not retry or bypass: tell the user how to fix trust instead.
            raise
        except requests.exceptions.RequestException as exc:
            last_error = exc
            time.sleep(min(2 ** attempt, 30))
            continue

        if resp.status_code == 200:
            return resp.json()

        if resp.status_code == 429:
            body = ""
            try:
                body = resp.text
            except Exception:
                pass
            if "Insufficient budget" in body or "dailyRemainingUsd" in body:
                _budget_exhausted.set()
                raise RuntimeError("OpenAlex budget exhausted (resets at midnight UTC).")
            retry_after = resp.headers.get("Retry-After")
            time.sleep(float(retry_after) if retry_after and retry_after.isdigit() else min(2 ** attempt, 30))
            last_error = RuntimeError("HTTP 429")
            continue

        if resp.status_code >= 500:
            last_error = RuntimeError(f"HTTP {resp.status_code}")
            time.sleep(min(2 ** attempt, 30))
            continue

        # 4xx other than 429: not retryable
        raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:300]}")

    raise RuntimeError(f"Failed after {MAX_RETRIES} attempts: {last_error}")


def build_filter(topic_short_id):
    parts = [f"topics.id:{topic_short_id}", f"publication_year:{START_YEAR}-{END_YEAR}"]
    parts.extend(QUALITY_FILTERS)
    return ",".join(parts)


def fetch_yearly_counts(topic_short_id):
    """
    Return ({year: count} for START_YEAR..END_YEAR zero-filled, total_reported_by_api).
    """
    data = openalex_get(
        "/works",
        {"filter": build_filter(topic_short_id), "group_by": "publication_year"},
    )
    groups = data.get("group_by", [])
    total_reported = data.get("meta", {}).get("count")

    counts = {year: 0 for year in range(START_YEAR, END_YEAR + 1)}
    for g in groups:
        try:
            year = int(g["key"])
        except (KeyError, TypeError, ValueError):
            continue
        if START_YEAR <= year <= END_YEAR:
            counts[year] = int(g["count"])
    return counts, total_reported


def load_topics():
    df = pd.read_csv(TOPICS_FILE)
    df["topic_id"] = df["id"].astype(str).str.split("/").str[-1]
    return df


def load_done_topic_ids():
    if not os.path.exists(OUTPUT_FILE):
        return set()
    try:
        return set(pd.read_csv(OUTPUT_FILE, usecols=["topic_id"])["topic_id"].unique())
    except Exception:
        return set()


def append_rows(rows):
    with _write_lock:
        new_file = not os.path.exists(OUTPUT_FILE)
        with open(OUTPUT_FILE, "a", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
            if new_file:
                writer.writeheader()
            writer.writerows(rows)


def process_topic(topic):
    """Fetch counts for one topic and return (rows, warning_or_None)."""
    tid = topic["topic_id"]
    counts, total_reported = fetch_yearly_counts(tid)

    warning = None
    summed = sum(counts.values())
    if total_reported is not None and summed != total_reported:
        warning = (
            f"{tid}: sum of yearly counts ({summed:,}) != API total ({total_reported:,}); "
            "some papers may have no/other publication_year"
        )

    rows = [
        {
            "topic_id": tid,
            "topic_name": topic["display_name"],
            "subfield_name": topic.get("subfield_name", ""),
            "field_name": topic.get("field_name", ""),
            "year": year,
            "papers_count": counts[year],
        }
        for year in range(START_YEAR, END_YEAR + 1)
    ]
    return rows, warning


# ============================================
# MAIN
# ============================================

def main():
    parser = argparse.ArgumentParser(description="Exact yearly paper counts per topic (OpenAlex group_by).")
    parser.add_argument("--limit", type=int, default=None, help="Process only the first N pending topics (testing).")
    parser.add_argument("--topic", type=str, default=None, help="Fetch a single topic id (e.g. T10374), print only, no file written.")
    args = parser.parse_args()

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Single-topic print mode (no file writes)
    if args.topic:
        tid = args.topic.split("/")[-1]
        counts, total = fetch_yearly_counts(tid)
        print(f"Topic {tid}  (API total in {START_YEAR}-{END_YEAR}: {total:,})" if total is not None else f"Topic {tid}")
        for year in range(START_YEAR, END_YEAR + 1):
            print(f"  {year}: {counts[year]:,}")
        return

    topics = load_topics()
    done = load_done_topic_ids()
    pending = topics[~topics["topic_id"].isin(done)]
    if args.limit:
        pending = pending.head(args.limit)

    print(f"Topics total: {len(topics)} | already done: {len(done)} | to process now: {len(pending)}")
    if pending.empty:
        print("Nothing to do.")
        return

    started = time.time()
    completed = 0
    failed = []
    warnings = []

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        futures = {pool.submit(process_topic, t): t["topic_id"] for t in pending.to_dict("records")}
        try:
            for fut in as_completed(futures):
                tid = futures[fut]
                try:
                    rows, warning = fut.result()
                except requests.exceptions.SSLError as exc:
                    print(
                        "\nTLS certificate verification failed. Set REQUESTS_CA_BUNDLE to your corporate "
                        "root CA (.pem) or `pip install truststore`, then re-run (progress is kept).\n"
                        f"Detail: {exc}"
                    )
                    for f in futures:
                        f.cancel()
                    sys.exit(1)
                except Exception as exc:  # noqa: BLE001
                    failed.append((tid, str(exc)))
                    print(f"  FAILED {tid}: {exc}")
                    if _budget_exhausted.is_set():
                        for f in futures:
                            f.cancel()
                        break
                    continue

                append_rows(rows)
                completed += 1
                if warning:
                    warnings.append(warning)
                if completed % 25 == 0 or completed == len(pending):
                    rate = completed / max(time.time() - started, 1e-9)
                    print(f"  {completed}/{len(pending)} topics done ({rate:.1f} topics/s)")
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
