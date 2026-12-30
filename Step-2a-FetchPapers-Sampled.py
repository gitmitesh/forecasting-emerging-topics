"""
STEP 2a (optional): Fetch a Sample of Papers per Topic and Build Sampled Yearly Features

This script:
1. Loads all topics from output/topics_Physical_Sciences.csv (Step 1)
2. For each topic, fetches a sample of papers from OpenAlex (2000-2025) IN PARALLEL using TRIPLE-SORTING strategy
3. Aggregates the sampled papers into yearly features
4. Writes output/time_series_features_triple_sorting_complete.csv (one row per topic and year)

The values come from a sample, so they are not exact counts. Step 2c replaces papers_count with the exact
counts from Step 2b and adds the exact open-access and collaboration counts from Step 2d. The citation, author,
institution and country columns remain sampled values and are not used in any model.

PARALLEL PROCESSING:
- Uses ThreadPoolExecutor to process multiple topics simultaneously
- Thread-safe locks ensure safe concurrent file writes and API rate limiting
- With 10 workers + email rate limits: ~5-6 hours for 1,543 topics
- Maintains resume capability via step2_progress.json

TRIPLE-SORTING STRATEGY (to reduce sampling bias):
- First 10,000 papers: sorted by cited_by_count DESC (most impactful papers)
- Next 10,000 papers: sorted by publication_date DESC (most recent papers)
- 12,000 papers from 2015-2019: no sort (pseudo-random sample from baseline period)
- Total: ~28,000 unique papers per topic (after deduplication)
- Ensures influential papers, recent developments, AND representative baseline coverage

Why Triple-Sorting?
- Sorting only by citations and recency captures mostly elite (highly-cited) papers in 2015-2019
- That would create artificial growth signals (growth confounded with coverage improvement)
- The random 2015-2019 sample improves baseline representativeness
- Result: More reliable growth rates, quality trajectories, and model features

Features extracted:
- papers_count (by year)
- citations_received (by year from counts_by_year)
- unique_authors (by year)
- unique_institutions (by year)
- unique_countries (by year)
- oa_percentage (by year)
- international_collab_rate (by year)
- avg_authors_per_paper (by year)
"""

import requests
import json
import csv
import urllib3
from collections import defaultdict
from datetime import datetime
import time
import os
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
import pandas as pd

# Suppress SSL warnings
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

# ============================================
# CONFIGURATION
# ============================================

OPENALEX_BASE_URL = "https://api.openalex.org"
OUTPUT_DIR = "output"
PROGRESS_FILE = f"{OUTPUT_DIR}/step2_progress.json"

# OpenAlex Polite Pool - add your email for faster rate limits (100 req/s vs 10 req/s)
# See: https://docs.openalex.org/how-to-use-the-api/rate-limits-and-authentication
# Read from the environment so no personal address is stored in the source (same as Steps 2b and 2d).
OPENALEX_EMAIL = os.environ.get("OPENALEX_EMAIL")

# OpenAlex now requires a free API key to page past the first page of results (cursor paging).
# Set it as an environment variable (never store it in the code). It is sent in a request header, not in the URL.
OPENALEX_API_KEY = os.environ.get("OPENALEX_API_KEY")
HEADERS = {"Authorization": f"Bearer {OPENALEX_API_KEY}"} if OPENALEX_API_KEY else {}

# Input: the topic list written by Step 1 (all topics are processed in one run)
INPUT_FILE = "output/topics_Physical_Sciences.csv"

# Result file. Read at the start (topics already downloaded are skipped) and updated at the end.
# Step 2c reads this file.
EXISTING_CSV = f"{OUTPUT_DIR}/time_series_features_triple_sorting_complete.csv"

# Temporary output file (will be merged into EXISTING_CSV at the end)
OUTPUT_FILE = f"{OUTPUT_DIR}/time_series_features_temp.csv"

# Year range for time series
START_YEAR = 2000
END_YEAR = 2025

# Pagination settings
PER_PAGE = 200  # Max allowed by OpenAlex
MAX_PAGES_PER_SORT = 50  # Pages per sorting method (50 pages × 200 = 10,000 papers per sort)
MAX_PAGES_FOR_BASELINE = 60  # Pages for baseline random sample (60 pages × 200 = 12,000 papers)
                              # Total: ~28,000 papers (10K cited + 10K recent + 12K baseline sample)

# Parallel processing settings
MAX_WORKERS = 10  # Number of parallel workers (topics processed simultaneously)
                  # Increased from 5 to 10 with faster rate limits (50 req/s with email)
                  # Estimated time: ~5-6 hours for 1,543 topics (doubled data collection)

# Testing/limiting parameter
MAX_TOPICS_TO_PROCESS = None  # Set to a number (e.g., 2, 5, 10) for testing, or None for all topics
                              # Example: MAX_TOPICS_TO_PROCESS = 3  (process only 3 topics)

# Rate limiting (be nice to OpenAlex API)
# With email: 100 requests/second | Without email: 10 requests/second
REQUESTS_PER_SECOND = 50  # Conservative: 50 req/s (OpenAlex allows up to 100 with email)
REQUEST_DELAY = 1.0 / REQUESTS_PER_SECOND

# Thread-safe locks for shared resources (RLock allows reentrant locking)
write_lock = threading.RLock()
progress_lock = threading.RLock()
rate_limit_lock = threading.Lock()

# Shared flag for budget exhaustion (thread-safe)
budget_exhausted = threading.Event()  # Event is thread-safe

# Create output directory if it doesn't exist
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ============================================
# HELPER FUNCTIONS
# ============================================

def openalex_get(endpoint, params=None):
    """Fetch data from OpenAlex API with thread-safe rate limiting and budget detection"""
    # Check if budget already exhausted (fail fast)
    if budget_exhausted.is_set():
        raise Exception("OpenAlex budget exhausted. Processing stopped.")
    
    url = f"{OPENALEX_BASE_URL}{endpoint}"
    
    # Add email to params for faster rate limits (Polite Pool)
    if params is None:
        params = {}
    if OPENALEX_EMAIL:
        params['mailto'] = OPENALEX_EMAIL
    
    # Thread-safe rate limiting
    with rate_limit_lock:
        time.sleep(REQUEST_DELAY)
    
    response = requests.get(url, params=params, headers=HEADERS, verify=False)
    
    # Check for budget exhaustion (429 with specific message)
    if response.status_code == 429:
        try:
            error_data = response.json()
            error_message = error_data.get('message', '')
            
            # Detect budget exhaustion specifically
            if 'Insufficient budget' in error_message or 'dailyRemainingUsd' in error_data:
                budget_exhausted.set()  # Set flag for all threads
                print(f"\n{'=' * 80}")
                print(f"🛑 OPENALEX BUDGET EXHAUSTED")
                print(f"{'=' * 80}")
                print(f"Message: {error_message}")
                print(f"Daily remaining: ${error_data.get('dailyRemainingUsd', 0)}")
                print(f"Prepaid remaining: ${error_data.get('prepaidRemainingUsd', 0)}")
                print(f"\n⏸️  Processing will stop gracefully. Already completed topics are saved.")
                print(f"⏰ Budget resets at midnight UTC.")
                print(f"💰 Add more funds at: https://openalex.org/pricing")
                print(f"{'=' * 80}\n")
                raise Exception("OpenAlex budget exhausted")
        except (ValueError, KeyError):
            pass  # Not a JSON response or missing expected fields
    
    if response.status_code != 200:
        print(f"Error {response.status_code}: {response.text}")
    response.raise_for_status()
    return response.json()

def save_progress(progress_data):
    """Save progress to file for resumption (thread-safe)"""
    with progress_lock:
        with open(PROGRESS_FILE, 'w', encoding='utf-8') as f:
            json.dump(progress_data, f, indent=2)

def load_progress():
    """Load progress from file (thread-safe)"""
    with progress_lock:
        if os.path.exists(PROGRESS_FILE):
            with open(PROGRESS_FILE, 'r', encoding='utf-8') as f:
                return json.load(f)
        return {"completed_subfields": [], "last_updated": None}

def save_time_series_batch(time_series_data, mode='a'):
    """Save time series data to CSV (thread-safe append mode for incremental saves)"""
    if not time_series_data:
        return
    
    with write_lock:
        file_exists = os.path.exists(OUTPUT_FILE)
        
        with open(OUTPUT_FILE, mode, encoding='utf-8', newline='') as f:
            fieldnames = [
                'topic_id', 'topic_name', 'subfield_name', 'field_name',
                'year', 'papers_count', 'citations_received',
                'unique_authors', 'unique_institutions', 'unique_countries',
                'oa_count', 'oa_percentage',
                'intl_collab_count', 'intl_collab_rate',
                'total_author_count', 'avg_authors_per_paper'
            ]
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            
            if not file_exists or mode == 'w':
                writer.writeheader()
            
            writer.writerows(time_series_data)

def load_topics(path):
    """Read the topic list (CSV from Step 1) as a list of dictionaries with the keys used below
    (id, display_name, subfield_name, field_name)."""
    return pd.read_csv(path).to_dict("records")


def identify_topics_to_reprocess(existing_csv_path, all_topics):
    """Identify topics that have all-zero data and need reprocessing"""
    print(f"\n📊 Checking existing CSV file: {existing_csv_path}")
    
    if not os.path.exists(existing_csv_path):
        print(f"  ℹ️ No existing CSV found. Will process all topics.")
        return set([topic['id'] for topic in all_topics])
    
    try:
        # Load existing CSV
        df = pd.read_csv(existing_csv_path)
        print(f"  ✅ Loaded {len(df)} rows from existing CSV")
        print(f"  ✅ Found data for {df['topic_id'].nunique()} unique topics")
        
        # Define columns to check for all-zero condition
        check_columns = [
            'papers_count', 'citations_received', 'unique_authors',
            'unique_institutions', 'unique_countries', 'oa_count',
            'oa_percentage', 'intl_collab_count', 'intl_collab_rate',
            'total_author_count', 'avg_authors_per_paper'
        ]
        
        # Group by topic_id and check if ALL rows for a topic have ALL zeros in check columns
        topics_with_all_zeros = set()
        
        for topic_id in df['topic_id'].unique():
            topic_data = df[df['topic_id'] == topic_id]
            
            # Check if ALL rows for this topic have zeros in ALL check columns
            all_zeros = (topic_data[check_columns] == 0).all().all()
            
            if all_zeros:
                topics_with_all_zeros.add(topic_id)  # Store short ID (T12345)
        
        print(f"\n  📋 Analysis Results:")
        print(f"    • Topics with data (non-zero): {df['topic_id'].nunique() - len(topics_with_all_zeros)}")
        print(f"    • Topics with all zeros (need reprocessing): {len(topics_with_all_zeros)}")
        
        # Get all topic IDs from the input topics list (extract short IDs for comparison)
        # JSON has full URLs like "https://openalex.org/T12345", CSV has just "T12345"
        all_topic_ids_short = set([topic['id'].split('/')[-1] for topic in all_topics])  # Extract short IDs
        csv_topic_ids = set(df['topic_id'].unique())
        
        # Topics to reprocess: either have all zeros OR not in existing CSV
        topics_not_in_csv = all_topic_ids_short - csv_topic_ids
        topics_to_reprocess_short = topics_with_all_zeros.union(topics_not_in_csv)
        
        # Convert back to full URLs for consistency with topic['id'] format
        topics_to_reprocess = set([
            topic['id'] for topic in all_topics 
            if topic['id'].split('/')[-1] in topics_to_reprocess_short
        ])
        
        if topics_not_in_csv:
            print(f"    • Topics not in existing CSV (new): {len(topics_not_in_csv)}")
        
        print(f"\n  🎯 Total topics to process: {len(topics_to_reprocess)}")
        
        if topics_to_reprocess:
            print(f"\n  ℹ️ Sample topics to reprocess:")
            for i, topic_id in enumerate(list(topics_to_reprocess)[:5], 1):
                topic_name = next((t['display_name'] for t in all_topics if t['id'] == topic_id), 'Unknown')
                print(f"    {i}. {topic_id.split('/')[-1]}: {topic_name}")
            if len(topics_to_reprocess) > 5:
                print(f"    ... and {len(topics_to_reprocess) - 5} more")
        
        return topics_to_reprocess
        
    except Exception as e:
        print(f"  ⚠️ Error reading existing CSV: {e}")
        print(f"  ℹ️ Will process all topics as fallback")
        return set([topic['id'] for topic in all_topics])

def merge_and_save_results(existing_csv_path, output_csv_path, new_topics_ids):
    """Merge new results with existing CSV, replacing data for reprocessed topics"""
    print(f"\n📊 Merging results...")
    
    if not os.path.exists(existing_csv_path):
        # First run - copy temp file to existing location
        if os.path.exists(output_csv_path):
            import shutil
            shutil.copy(output_csv_path, existing_csv_path)
            print(f"  ✅ Created initial CSV: {existing_csv_path}")
            temp_df = pd.read_csv(existing_csv_path)
            print(f"  ✅ Total rows: {len(temp_df)}")
            print(f"  ✅ Total unique topics: {temp_df['topic_id'].nunique()}")
        else:
            print(f"  ⚠️ No new data file found. Nothing to save.")
        return
    
    try:
        # Convert full topic URLs to short IDs for comparison with CSV
        # new_topics_ids has format: https://openalex.org/T12345
        # CSV has format: T12345
        new_topics_ids_short = set([tid.split('/')[-1] for tid in new_topics_ids])
        
        # Load existing data
        existing_df = pd.read_csv(existing_csv_path)
        print(f"  ✅ Loaded {len(existing_df)} rows from existing CSV")
        
        # Load new data (from OUTPUT_FILE which contains only newly processed topics)
        if not os.path.exists(output_csv_path):
            print(f"  ⚠️ No new data file found. Keeping existing CSV unchanged.")
            return
        
        new_df = pd.read_csv(output_csv_path)
        print(f"  ✅ Loaded {len(new_df)} rows from new data")
        
        # Remove old data for topics that were reprocessed
        existing_df_filtered = existing_df[~existing_df['topic_id'].isin(new_topics_ids_short)]
        print(f"  ✅ Removed {len(existing_df) - len(existing_df_filtered)} old rows for reprocessed topics")
        
        # Combine existing (non-reprocessed) + new (reprocessed) data
        merged_df = pd.concat([existing_df_filtered, new_df], ignore_index=True)
        print(f"  ✅ Merged dataset: {len(merged_df)} total rows")
        
        # Sort by topic_id and year for consistency
        merged_df = merged_df.sort_values(['topic_id', 'year']).reset_index(drop=True)
        
        # Save back to the existing CSV path
        merged_df.to_csv(existing_csv_path, index=False)
        print(f"  ✅ Saved merged data to: {existing_csv_path}")
        print(f"  ✅ Total unique topics in final CSV: {merged_df['topic_id'].nunique()}")
        
        # Keep temporary file for verification (not deleting)
        if output_csv_path != existing_csv_path and os.path.exists(output_csv_path):
            print(f"  ℹ️  Temporary file kept for verification: {output_csv_path}")
        
    except Exception as e:
        print(f"  ⚠️ Error during merge: {e}")
        print(f"  ℹ️ Original files preserved. Please merge manually if needed.")

# ============================================
# PAPER FETCHING AND AGGREGATION
# ============================================

def fetch_papers_with_sort(topic_id, topic_short_id, filter_string, select_fields, sort_order, max_pages, sort_label):
    """Helper function to fetch papers with a specific sort order (or no sort for random)"""
    papers_fetched = []
    page = 1
    cursor = "*"
    thread_name = threading.current_thread().name
    
    print(f"  📥 [{thread_name}][{topic_short_id}] Fetching {sort_label}...")
    
    while cursor and page <= max_pages:
        params = {
            "filter": filter_string,
            "select": select_fields,
            "per-page": PER_PAGE,
            "cursor": cursor,
        }
        
        # Only add sort if provided (None = pseudo-random order)
        if sort_order:
            params["sort"] = sort_order
        
        try:
            response = openalex_get("/works", params=params)
            
            meta = response.get('meta', {})
            results = response.get('results', [])
            
            if not results:
                break
            
            papers_fetched.extend(results)
            
            # Progress update every 10 pages
            if page % 10 == 0:
                print(f"    [{thread_name}][{topic_short_id}] Page {page}: {len(papers_fetched)} papers so far...")
            
            # Get next cursor
            next_cursor = meta.get('next_cursor')
            if not next_cursor or next_cursor == cursor:
                break
            
            cursor = next_cursor
            page += 1
            
        except Exception as e:
            print(f"    ⚠️  [{thread_name}][{topic_short_id}] Error fetching page {page}: {e}")
            break
    
    print(f"    ✅ [{thread_name}][{topic_short_id}] Fetched {len(papers_fetched)} papers ({sort_label})")
    return papers_fetched

def fetch_papers_for_topic(topic):
    """Fetch papers for a topic using dual-sorting strategy and aggregate by year"""
    
    topic_id = topic['id']
    topic_short_id = topic_id.split('/')[-1]
    topic_name = topic['display_name']
    subfield_name = topic.get('subfield_name', '')
    field_name = topic.get('field_name', '')
    
    print(f"\nProcessing: {topic_name} (ID: {topic_short_id})")
    print(f"  Subfield: {subfield_name}")
    print(f"  Field: {field_name}")
    
    # Build filter
    filters = [
        f"topics.id:{topic_id}",
        f"publication_year:{START_YEAR}-{END_YEAR}",
        "type:article|review",
        "is_retracted:false",
        "is_paratext:false"
    ]
    filter_string = ",".join(filters)
    
    # Select only needed fields to reduce response size
    select_fields = "id,publication_year,cited_by_count,counts_by_year,authorships,open_access"
    
    # Fetch papers with TRIPLE-sorting strategy
    thread_name = threading.current_thread().name
    print(f"  🎯 [{thread_name}][{topic_short_id}] Strategy: Triple-sorting (cited + recent + baseline sample)")
    
    # 1. Fetch most cited papers (ALL YEARS - captures influential papers)
    cited_papers = fetch_papers_with_sort(
        topic_id, topic_short_id, filter_string, select_fields,
        "cited_by_count:desc",
        MAX_PAGES_PER_SORT,
        "most cited papers"
    )
    
    # 2. Fetch most recent papers (2020-2025 focus - comprehensive recent coverage)
    recent_papers = fetch_papers_with_sort(
        topic_id, topic_short_id, filter_string, select_fields,
        "publication_date:desc",
        MAX_PAGES_PER_SORT,
        "most recent papers"
    )
    
    # 3. Fetch random sample from 2015-2019 baseline period
    # This reduces sampling bias by capturing non-elite papers from baseline
    baseline_filters = [
        f"topics.id:{topic_id}",
        "publication_year:2015-2019",  # Focus on baseline period
        "type:article|review",
        "is_retracted:false",
        "is_paratext:false"
    ]
    baseline_filter_string = ",".join(baseline_filters)
    
    baseline_papers = fetch_papers_with_sort(
        topic_id, topic_short_id, baseline_filter_string, select_fields,
        None,  # No sort = pseudo-random order (database insertion order)
        MAX_PAGES_FOR_BASELINE,
        "baseline period sample (2015-2019)"
    )
    
    # Combine and deduplicate papers from all three sources
    all_papers = {}
    for paper in cited_papers + recent_papers + baseline_papers:
        paper_id = paper.get('id')
        if paper_id and paper_id not in all_papers:
            all_papers[paper_id] = paper
    
    total_papers = len(all_papers)
    print(f"  📊 [{thread_name}][{topic_short_id}] Total unique papers: {total_papers} (after deduplication)")
    print(f"  📈 [{thread_name}][{topic_short_id}] Sources: {len(cited_papers)} cited + {len(recent_papers)} recent + {len(baseline_papers)} baseline")
    
    # Initialize yearly aggregators
    yearly_data = defaultdict(lambda: {
        'papers': [],
        'unique_authors': set(),
        'unique_institutions': set(),
        'unique_countries': set(),
        'oa_count': 0,
        'intl_collab_count': 0,
        'total_author_count': 0
    })
    
    # Initialize citations by year tracker
    citations_by_year = defaultdict(int)
    
    # Process all unique papers
    print(f"  ⚙️  [{thread_name}][{topic_short_id}] Aggregating papers by year...")
    for paper in all_papers.values():
        year = paper.get('publication_year')
        if not year or year < START_YEAR or year > END_YEAR:
            continue
        
        # Store paper ID
        yearly_data[year]['papers'].append(paper.get('id'))
        
        # Extract authors and institutions
        authorships = paper.get('authorships', [])
        paper_countries = set()
        
        for authorship in authorships:
            # Author
            author = authorship.get('author', {})
            author_id = author.get('id')
            if author_id:
                yearly_data[year]['unique_authors'].add(author_id)
            
            # Institutions
            institutions = authorship.get('institutions', [])
            for inst in institutions:
                inst_id = inst.get('id')
                if inst_id:
                    yearly_data[year]['unique_institutions'].add(inst_id)
            
            # Countries
            countries = authorship.get('countries', [])
            for country in countries:
                yearly_data[year]['unique_countries'].add(country)
                paper_countries.add(country)
        
        # Count authors for average calculation
        yearly_data[year]['total_author_count'] += len(authorships)
        
        # International collaboration (multiple countries on one paper)
        if len(paper_countries) > 1:
            yearly_data[year]['intl_collab_count'] += 1
        
        # Open Access
        open_access = paper.get('open_access', {})
        if open_access and open_access.get('is_oa'):
            yearly_data[year]['oa_count'] += 1
        
        # Citations by year
        counts_by_year = paper.get('counts_by_year', [])
        for count_entry in counts_by_year:
            cite_year = count_entry.get('year')
            cite_count = count_entry.get('cited_by_count', 0)
            if cite_year and START_YEAR <= cite_year <= END_YEAR:
                citations_by_year[cite_year] += cite_count
    
    print(f"  ✅ [{thread_name}][{topic_short_id}] Aggregation completed: {total_papers} unique papers processed")
    print(f"  📊 [{thread_name}][{topic_short_id}] Building time series aggregations for {END_YEAR - START_YEAR + 1} years...")
    
    # Convert to final time series format
    time_series = []
    
    for year in range(START_YEAR, END_YEAR + 1):
        year_data = yearly_data[year]
        papers_count = len(year_data['papers'])
        
        # Calculate percentages and averages
        oa_percentage = (year_data['oa_count'] / papers_count * 100) if papers_count > 0 else 0
        intl_collab_rate = (year_data['intl_collab_count'] / papers_count * 100) if papers_count > 0 else 0
        avg_authors = (year_data['total_author_count'] / papers_count) if papers_count > 0 else 0
        
        time_series.append({
            'topic_id': topic_short_id,
            'topic_name': topic_name,
            'subfield_name': subfield_name,
            'field_name': field_name,
            'year': year,
            'papers_count': papers_count,
            'citations_received': citations_by_year.get(year, 0),
            'unique_authors': len(year_data['unique_authors']),
            'unique_institutions': len(year_data['unique_institutions']),
            'unique_countries': len(year_data['unique_countries']),
            'oa_count': year_data['oa_count'],
            'oa_percentage': round(oa_percentage, 2),
            'intl_collab_count': year_data['intl_collab_count'],
            'intl_collab_rate': round(intl_collab_rate, 2),
            'total_author_count': year_data['total_author_count'],
            'avg_authors_per_paper': round(avg_authors, 2)
        })
    
    print(f"  💾 [{thread_name}][{topic_short_id}] Saving {len(time_series)} yearly records to CSV...")
    return time_series

# ============================================
# MAIN PROCESSING
# ============================================

def process_single_topic(topic, idx, total_topics, completed_subfields_set, progress):
    """Process a single topic (worker function for parallel execution)"""
    topic_id = topic['id']
    topic_short_id = topic_id.split('/')[-1]
    topic_name = topic['display_name']
    
    # Check if budget exhausted (stop processing new topics)
    if budget_exhausted.is_set():
        print(f"[{idx}/{total_topics}] ⏸️  Skipping {topic_name} (budget exhausted)")
        return None
    
    # Skip if already completed
    if topic_id in completed_subfields_set:
        print(f"[{idx}/{total_topics}] Skipping {topic_name} (already completed)")
        return None
    
    start_time = time.time()
    thread_name = threading.current_thread().name
    print(f"\n{'=' * 80}")
    print(f"[{thread_name}][{idx}/{total_topics}] Processing topic {idx} of {total_topics} - Started at {datetime.now().strftime('%H:%M:%S')}")
    print(f"{'=' * 80}")
    
    try:
        # Fetch and aggregate papers
        time_series = fetch_papers_for_topic(topic)
        
        # Save incrementally (thread-safe)
        save_time_series_batch(time_series, mode='a')
        print(f"  ✅ [{thread_name}][{topic_short_id}] CSV write completed")
        
        # Update progress (thread-safe)
        with progress_lock:
            progress['completed_subfields'].append(topic_id)
            progress['last_updated'] = datetime.now().isoformat()
            save_progress(progress)
        
        elapsed = time.time() - start_time
        print(f"  ✅ [{thread_name}][{topic_short_id}] Topic completed in {elapsed:.1f} seconds")
        return topic_id
        
    except Exception as e:
        print(f"  ❌ [{thread_name}][{topic_short_id}] Error processing {topic_name}: {e}")
        print(f"  Continuing with next topic...")
        return None

def main():
    start_time = time.time()
    start_datetime = datetime.now()
    
    print("=" * 80)
    print("STEP 2: Fetch Paper-Level Data and Build Time Series Features")
    print("=" * 80)
    print(f"Started at: {start_datetime.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Input file: {INPUT_FILE}")
    print(f"Year range: {START_YEAR}-{END_YEAR}")
    print(f"Output file: {OUTPUT_FILE}")
    print(f"Parallel workers: {MAX_WORKERS}")
    print()
    
    # Load topics from Step 1
    print(f"Loading topics from {INPUT_FILE}...")
    topics = load_topics(INPUT_FILE)
    
    print(f"Found {len(topics)} topics in input file")
    print()
    
    # Identify topics that need reprocessing (all-zero data or missing from CSV)
    topics_needing_reprocess = identify_topics_to_reprocess(EXISTING_CSV, topics)
    
    # Load progress
    progress = load_progress()
    completed_subfields = set(progress.get('completed_subfields', []))
    
    if completed_subfields:
        print(f"\nResuming: {len(completed_subfields)} topics already completed in this session")
        print()
    else:
        # Fresh start - delete old temp file and create new one with headers
        if os.path.exists(OUTPUT_FILE):
            os.remove(OUTPUT_FILE)
            print(f"🗑️  Removed old temp file: {OUTPUT_FILE}")
        save_time_series_batch([], mode='w')  # This will create empty file with headers on first write
        print(f"📝 Starting fresh - new temp file will be created")
    
    # Prepare topics to process: topics needing reprocess AND not yet completed in current session
    total_topics = len(topics)
    topics_to_process = [
        (idx, topic) 
        for idx, topic in enumerate(topics, 1)
        if topic['id'] in topics_needing_reprocess and topic['id'] not in completed_subfields
    ]
    
    # Apply MAX_TOPICS_TO_PROCESS limit if set (for testing)
    if MAX_TOPICS_TO_PROCESS is not None and MAX_TOPICS_TO_PROCESS > 0:
        original_count = len(topics_to_process)
        topics_to_process = topics_to_process[:MAX_TOPICS_TO_PROCESS]
        if original_count > MAX_TOPICS_TO_PROCESS:
            print(f"\n⚠️ TEST MODE: Limited to first {MAX_TOPICS_TO_PROCESS} topics (out of {original_count} that need processing)")
    
    remaining_count = len(topics_to_process)
    print(f"\n🚀 Topics to process in this run: {remaining_count}")
    print(f"   (Skipping {len(topics) - len(topics_needing_reprocess)} topics with existing valid data)")
    
    if remaining_count == 0:
        print("\n✅ All topics already have valid data! No processing needed.")
        return
    
    print(f"\n🚀 Starting parallel processing with {MAX_WORKERS} workers...\n")
    
    # Process topics in parallel
    completed_count = len(completed_subfields)
    
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        # Submit all tasks
        future_to_topic = {
            executor.submit(
                process_single_topic,
                topic,
                idx,
                total_topics,
                completed_subfields,
                progress
            ): (idx, topic)
            for idx, topic in topics_to_process
        }
        
        # Process completed tasks
        for future in as_completed(future_to_topic):
            idx, topic = future_to_topic[future]
            try:
                result = future.result()
                if result:
                    completed_count += 1
                    print(f"\n📊 Progress: {completed_count}/{total_topics} topics completed ({completed_count/total_topics*100:.1f}%)")
            except Exception as e:
                print(f"\n❌ Unexpected error for topic {topic['display_name']}: {e}")
    
    print("\n" + "=" * 80)
    if budget_exhausted.is_set():
        print("STEP 2 STOPPED (Budget Exhausted)")
    else:
        print("STEP 2 COMPLETED!")
    print("=" * 80)
    print(f"Processed {completed_count} topics in this run")
    if budget_exhausted.is_set():
        print(f"⚠️  Processing stopped early due to OpenAlex budget exhaustion")
        print(f"📊 Remaining topics: {remaining_count - completed_count + len(completed_subfields)}")
        print(f"⏰ Budget resets at midnight UTC - resume processing after that")
    print(f"New data saved to: {OUTPUT_FILE}")
    print(f"Expected rows: {completed_count} topics × {END_YEAR - START_YEAR + 1} years = {completed_count * (END_YEAR - START_YEAR + 1)}")
    
    # Merge new results with existing CSV
    if completed_count > 0:
        newly_processed_ids = set([topic['id'] for _, topic in topics_to_process])
        merge_and_save_results(EXISTING_CSV, OUTPUT_FILE, newly_processed_ids)
    
    # Calculate and display execution time
    end_time = time.time()
    end_datetime = datetime.now()
    elapsed_seconds = end_time - start_time
    elapsed_minutes = elapsed_seconds / 60
    elapsed_hours = elapsed_minutes / 60
    
    print()
    print("=" * 80)
    print("EXECUTION TIME")
    print("=" * 80)
    print(f"Start time:    {start_datetime.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"End time:      {end_datetime.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Total duration: {int(elapsed_hours)}h {int(elapsed_minutes % 60)}m {int(elapsed_seconds % 60)}s ({elapsed_seconds:.1f} seconds)")
    print(f"Avg time per topic: {elapsed_seconds/completed_count:.1f} seconds" if completed_count > 0 else "")
    print(f"Estimated time for 1,543 topics: {(elapsed_seconds/completed_count)*1543/3600:.1f} hours" if completed_count > 0 else "")
    print()
    
    # Clean up progress file
    if os.path.exists(PROGRESS_FILE):
        os.remove(PROGRESS_FILE)
        print("Progress file removed (all topics completed)")

if __name__ == "__main__":
    main()
