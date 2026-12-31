import argparse
import os
import re
import sys
from typing import Any, Dict, List

import pandas as pd
import httplib2
import google_auth_httplib2
import google_auth_oauthlib.flow
import googleapiclient.discovery
from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from googleapiclient.errors import HttpError

# Adjust path to import local modules
script_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(script_dir, "../"))

from data_processing import DataProcessing

# Use YouTube readonly scope
scopes = ["https://www.googleapis.com/auth/youtube.readonly"]

queries = {
    'Sports': [
        "2024 NBA Finals predictions",
        "2024 March Madness bracket picks",
        "Super Bowl 2024 winner predictions"
    ],
    'Politics': [
        "2024 presidential election predictions electoral map",
    ],
    'Finance': [
        "Tesla stock price prediction 2024",
        "Nvidia stock forecast buy or sell",
    ]
}


# ----------------------------------------------------------------------
# 1. API Helper & Normalizer Functions
# ----------------------------------------------------------------------
def get_youtube_client(timeout: int = 15):
    """Authenticate with OAuth and build the YouTube client."""
    # Allow HTTP for local testing
    os.environ["OAUTHLIB_INSECURE_TRANSPORT"] = "1"

    client_secrets_file = os.path.join(script_dir, "../hide/client_secret.json")
    token_file = os.path.join(script_dir, "../hide/token.json")
    creds = None

    # Try to load existing token
    if os.path.exists(token_file):
        print("Found existing token.json, loading credentials...")
        creds = Credentials.from_authorized_user_file(token_file, scopes)

    # If token doesn't exist or is invalid, run the login flow
    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            print("Token expired, refreshing...")
            creds.refresh(Request())
        else:
            print("No valid token found. Starting browser login flow...")
            flow = google_auth_oauthlib.flow.InstalledAppFlow.from_client_secrets_file(
                client_secrets_file, scopes)
            creds = flow.run_local_server(host='127.0.0.1', port=8080)

            # Save the credentials so you don't have to log in next time
            with open(token_file, 'w') as token:
                token.write(creds.to_json())
                print("Successfully created and saved token.json!")

    http = google_auth_httplib2.AuthorizedHttp(creds, http=httplib2.Http(timeout=timeout))
    return googleapiclient.discovery.build("youtube", "v3", http=http)


def _normalize_youtube_video(raw: dict, query: str) -> dict:
    """Normalize a YouTube video record for the unified DataFrame layout."""
    snippet = raw.get("snippet", {})
    return {
        "video_id": raw.get("id"),
        "query": query,
        "published_at": snippet.get("publishedAt"),
        "channel_title": snippet.get("channelTitle"),
        "title": snippet.get("title"),
        "description": snippet.get("description"),
        "source": "youtube",
    }


def fetch_youtube(youtube: Any, query: str, limit: int = 50) -> pd.DataFrame:
    """Search videos for a query via the YouTube Data API."""
    try:
        video_ids = []
        page_token = None

        # search.list returns at most 50 results per call
        while len(video_ids) < limit:
            data = youtube.search().list(
                part="id",
                q=query,
                type="video",
                maxResults=min(50, limit - len(video_ids)),
                pageToken=page_token,
            ).execute()
            video_ids.extend(item["id"]["videoId"] for item in data.get("items", []))
            page_token = data.get("nextPageToken")
            if not page_token:
                break

        # search.list truncates descriptions, so get the full snippet from videos.list
        rows = []
        for start in range(0, len(video_ids), 50):
            data = youtube.videos().list(
                part="snippet",
                id=",".join(video_ids[start:start + 50]),
            ).execute()
            rows.extend(_normalize_youtube_video(item, query) for item in data.get("items", []))

        return pd.DataFrame(rows)
    except (HttpError, OSError) as e:
        print(f"Error querying YouTube: {e}")
        return pd.DataFrame()


# ----------------------------------------------------------------------
# 2. Pipeline Execution Steps
# ----------------------------------------------------------------------
def collect_data(
    search_queries: List[str],
    query_limit: int = 50,
    query_timeout: int = 15
) -> Dict[str, pd.DataFrame]:
    """Run each search query and return raw DataFrames."""
    youtube = get_youtube_client(timeout=query_timeout)
    results = {}

    for query in search_queries:
        print(f"Fetching from YouTube: '{query}' (limit={query_limit})...")
        df = fetch_youtube(youtube, query, limit=query_limit)
        if not df.empty:
            results[query] = df

    return results


# ----------------------------------------------------------------------
# 3. CLI Entry Point
# ----------------------------------------------------------------------
if __name__ == "__main__":
    """
    # one query of your own
    python youtube_search.py \
        --save_path ../data/yt/video_metadata/ \
        --query "2025 NBA Finals predictions"
        --query_limit 50

    # all default queries for a domain
    python youtube_search.py \
        --save_path ../data/yt/video_metadata/ \
        --domain Sports


    """
    parser = argparse.ArgumentParser(
        description="Acquire video data from YouTube."
    )

    parser.add_argument(
        "--save_path",
        type=str,
        required=True,
        help="Directory to save output CSV files."
    )
    search_group = parser.add_mutually_exclusive_group(required=True)
    search_group.add_argument(
        "--query",
        type=str,
        help="Search query to run."
    )
    search_group.add_argument(
        "--domain",
        type=str,
        choices=list(queries),
        help="Run the default queries for this domain."
    )
    parser.add_argument(
        "--query_limit",
        type=int,
        default=50,
        help="Number of records to fetch per query."
    )
    parser.add_argument(
        "--query_timeout",
        type=int,
        default=15,
        help="API request timeout in seconds."
    )

    args = parser.parse_args()

    # 1. Collect Data
    raw_data = collect_data(
        search_queries=[args.query] if args.query else queries[args.domain],
        query_limit=args.query_limit,
        query_timeout=args.query_timeout,
    )

    if not raw_data:
        print("No video data returned. Exiting.")
        sys.exit(1)

    # 2. Save Output DataFrames
    print("\nSaving results...")
    for query, df in raw_data.items():
        query_string = re.sub(r"[^a-z0-9]+", "_", query.lower()).strip("_")
        DataProcessing.save_to_file(
            df,
            path=args.save_path,
            prefix=f"youtube-{query_string}",
            save_file_type="csv",
        )
    print("Pipeline Complete.")