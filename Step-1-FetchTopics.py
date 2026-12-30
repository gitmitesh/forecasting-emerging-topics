"""
STEP 1: Fetch Topics from OpenAlex (Topics taxonomy)

This script fetches research topics from OpenAlex's Topics taxonomy.
Topics are more granular than Subfields (~4500 topics vs ~300 subfields).

Each topic includes references to its parent Subfield, Field, and Domain for context.

Configuration:
- Set DOMAIN_FILTER to filter topics by domain (more focused, better for training)
- Set to None to get all domains
"""

import requests
import json
import csv
import os
import urllib3

# Suppress SSL warnings
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

OPENALEX_BASE_URL = "https://api.openalex.org"

# OpenAlex now requires a free API key to page past the first page of results (cursor paging).
# Set it as an environment variable (never store it in the code). It is sent in a request header, not in the URL.
OPENALEX_API_KEY = os.environ.get("OPENALEX_API_KEY")
HEADERS = {"Authorization": f"Bearer {OPENALEX_API_KEY}"} if OPENALEX_API_KEY else {}
OUTPUT_DIR = "output"

# Minimum works threshold to filter topics
MIN_WORKS = 5000

# ============================================
# DOMAIN FILTER CONFIGURATION
# ============================================
# Set to None for all domains, or choose one:
# - "https://openalex.org/domains/3" = Physical Sciences (1,571 topics)
# - "https://openalex.org/domains/2" = Social Sciences (1,487 topics)
# - "https://openalex.org/domains/4" = Health Sciences (844 topics)
# - "https://openalex.org/domains/1" = Life Sciences (614 topics)
# Topic counts are as retrieved in April 2026. OpenAlex revises its taxonomy over time,
# so a fresh run may return different counts (and a different list of topics).

DOMAIN_FILTER = "https://openalex.org/domains/3"  # Physical Sciences
# DOMAIN_FILTER = None  # Uncomment for all domains

# Domain name mapping
DOMAIN_NAMES = {
    "https://openalex.org/domains/1": "Life_Sciences",
    "https://openalex.org/domains/2": "Social_Sciences",
    "https://openalex.org/domains/3": "Physical_Sciences",
    "https://openalex.org/domains/4": "Health_Sciences"
}

def openalex_get(endpoint, params=None):
    """Fetch data from OpenAlex API"""
    url = f"{OPENALEX_BASE_URL}{endpoint}"
    response = requests.get(url, params=params, headers=HEADERS, verify=False)
    if response.status_code != 200:
        print(f"Error {response.status_code}: {response.text}")
    response.raise_for_status()
    return response.json()

def write_json(filename, data):
    """Write data to JSON file"""
    with open(filename, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)

def write_csv(filename, data):
    """Write list of dicts to CSV file"""
    if not data:
        return
    with open(filename, 'w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=data[0].keys())
        writer.writeheader()
        writer.writerows(data)

def main():
    print("=" * 80)
    print("STEP 1: Fetch Topics from OpenAlex (Topics taxonomy)")
    print("=" * 80)
    print(f"Minimum works threshold: {MIN_WORKS:,}")
    
    if DOMAIN_FILTER:
        domain_name = DOMAIN_NAMES.get(DOMAIN_FILTER, "Unknown")
        print(f"Domain filter: {domain_name}")
        print(f"Domain ID: {DOMAIN_FILTER}")
    else:
        print("Domain filter: None (fetching all domains)")
    print()
    
    all_topics = []
    page_cursor = "*"
    page = 1
    
    print("Fetching topics...")
    
    while page_cursor:
        print(f"  Page {page}...", end=" ")
        
        # Build API params (Note: domain filter must be applied after fetching)
        params = {
            "sort": "works_count:desc",
            "cursor": page_cursor,
            "per-page": 200
        }
        
        response = openalex_get(endpoint="/topics", params=params)
        
        results = response.get('results', [])
        if not results:
            break
        
        for item in results:
            works_count = item.get('works_count', 0)
            
            # Skip topics below threshold
            if works_count < MIN_WORKS:
                print(f"\n  Reached threshold at {works_count:,} works. Stopping.")
                page_cursor = None
                break
            
            # Extract hierarchical structure
            subfield = item.get('subfield', {})
            field = item.get('field', {})
            domain = item.get('domain', {})
            domain_id = domain.get('id') if domain else None
            
            # Apply domain filter if specified
            if DOMAIN_FILTER and domain_id != DOMAIN_FILTER:
                continue  # Skip topics not in the filtered domain
            
            topic_data = {
                "id": item.get('id'),
                "display_name": item.get('display_name'),
                "description": item.get('description'),
                "works_count": works_count,
                "cited_by_count": item.get('cited_by_count', 0),
                "subfield_id": subfield.get('id') if subfield else None,
                "subfield_name": subfield.get('display_name') if subfield else None,
                "field_id": field.get('id') if field else None,
                "field_name": field.get('display_name') if field else None,
                "domain_id": domain_id,
                "domain_name": domain.get('display_name') if domain else None
            }
            
            all_topics.append(topic_data)
        
        print(f"{len(results)} topics")
        
        # Check if we should continue
        if not page_cursor:
            break
        
        # Get next cursor
        meta = response.get('meta', {})
        next_cursor = meta.get('next_cursor')
        if not next_cursor or next_cursor == page_cursor:
            break
        
        page_cursor = next_cursor
        page += 1
    
    print()
    print(f"✅ Fetched {len(all_topics)} topics with >= {MIN_WORKS:,} works")
    print()
    
    # Statistics by domain
    by_domain = {}
    for topic in all_topics:
        domain = topic['domain_name'] or 'Unknown'
        by_domain[domain] = by_domain.get(domain, 0) + 1
    
    print("Topics by Domain:")
    for domain, count in sorted(by_domain.items(), key=lambda x: x[1], reverse=True):
        print(f"  {domain}: {count}")
    print()
    
    # Determine output filename suffix based on domain filter
    if DOMAIN_FILTER:
        domain_suffix = "_" + DOMAIN_NAMES.get(DOMAIN_FILTER, "filtered")
    else:
        domain_suffix = ""
    
    # Save output
    json_file = f"{OUTPUT_DIR}/topics{domain_suffix}.json"
    csv_file = f"{OUTPUT_DIR}/topics{domain_suffix}.csv"
    test_file = f"{OUTPUT_DIR}/topics{domain_suffix}_test.json"
    
    write_json(json_file, all_topics)
    write_csv(csv_file, all_topics)
    
    print(f"✅ Saved to {json_file} and {csv_file}")
    print()
    
    # Create a small test file (first 3 topics)
    test_topics = all_topics[:3]
    write_json(test_file, test_topics)
    print(f"✅ Test file created: {test_file} (3 topics)")

if __name__ == "__main__":
    main()
