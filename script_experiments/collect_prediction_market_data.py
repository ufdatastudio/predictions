import argparse
import json
import math
import os
import sys
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import requests

# Adjust path to import local modules
script_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(script_dir, "../"))

from data_processing import DataProcessing


# ----------------------------------------------------------------------
# 1. API Helper & Normalizer Functions
# ----------------------------------------------------------------------
def _safe_json_list(value: Any, default: Any = None) -> Any:
    """Parse JSON strings into lists/dicts safely."""
    if value is None:
        return default or []
    if isinstance(value, list):
        return value
    try:
        return json.loads(value)
    except (json.JSONDecodeError, TypeError):
        return default or []


def _normalize_kalshi_contract(raw: dict) -> dict:
    """Normalize a Kalshi market record for the unified DataFrame layout."""
    def number(key: str):
        try:
            val = float(raw.get(key))
            return val if math.isfinite(val) else None
        except (TypeError, ValueError, OverflowError):
            return None

    def quantity(key: str):
        val = number(f"{key}_fp")
        return val if val is not None else number(key)

    def dollars(key: str):
        val = number(f"{key}_dollars")
        if val is not None:
            return val
        cents = number(key)
        return cents / 100 if cents is not None else None

    result = str(raw.get("result") or "").strip().lower() or None
    has_binary_result = result in {"yes", "no"}

    return {
        "contract_id": raw.get("ticker"),
        "event_id": raw.get("event_ticker"),
        "series_id": raw.get("series_ticker"),
        "question": raw.get("title"),
        "subtitle": raw.get("subtitle"),
        "category": raw.get("category"),
        "status": raw.get("status"),
        "resolution": result,
        "outcome_yes": int(result == "yes") if has_binary_result else None,
        "outcome_no": int(result == "no") if has_binary_result else None,
        "price_yes_bid": dollars("yes_bid"),
        "price_yes_ask": dollars("yes_ask"),
        "price_no_bid": dollars("no_bid"),
        "price_no_ask": dollars("no_ask"),
        "last_price": dollars("last_price"),
        "previous_price": dollars("previous_price"),
        "volume": quantity("volume"),
        "volume_24h": quantity("volume_24h"),
        "open_interest": quantity("open_interest"),
        "liquidity": dollars("liquidity"),
        "open_time": raw.get("open_time"),
        "close_time": raw.get("close_time"),
        "expiration_time": raw.get("expiration_time"),
        "latest_expiration_time": raw.get("latest_expiration_time"),
        "rules_primary": raw.get("rules_primary"),
        "rules_secondary": raw.get("rules_secondary"),
        "source": "kalshi",
    }


def fetch_polymarket(limit: int = 50, timeout: int = 15) -> pd.DataFrame:
    """Discover markets via Polymarket's Gamma API."""
    url = "https://gamma-api.polymarket.com/markets"
    params = {"limit": limit, "offset": 0, "closed": "false"}

    try:
        resp = requests.get(url, params=params, timeout=timeout)
        resp.raise_for_status()
        markets = resp.json()

        rows = []
        for m in markets:
            prices = _safe_json_list(m.get("outcomePrices"), [None, None])
            outcomes = _safe_json_list(m.get("outcomes"), ["Yes", "No"])
            clob_token_ids = _safe_json_list(m.get("clobTokenIds"), [])
            price_map = dict(zip(outcomes, prices))

            rows.append({
                "contract_id": m.get("conditionId"),
                "market_id": m.get("id"),
                "slug": m.get("slug"),
                "clob_token_ids": clob_token_ids,
                "question": m.get("question"),
                "description": m.get("description"),
                "category": m.get("category"),
                "outcomes": outcomes,
                "price_yes": price_map.get("Yes"),
                "price_no": price_map.get("No"),
                "last_trade_price": m.get("lastTradePrice"),
                "best_bid": m.get("bestBid"),
                "best_ask": m.get("bestAsk"),
                "volume": m.get("volume"),
                "volume_24hr": m.get("volume24hr"),
                "liquidity": m.get("liquidity"),
                "liquidity_clob": m.get("liquidityClob"),
                "start_date": m.get("startDate"),
                "end_date": m.get("endDate"),
                "created_at": m.get("createdAt"),
                "updated_at": m.get("updatedAt"),
                "active": m.get("active"),
                "closed": m.get("closed"),
                "restricted": m.get("restricted"),
                "new": m.get("new"),
                "featured": m.get("featured"),
                "enable_order_book": m.get("enableOrderBook"),
                "resolution": m.get("umaResolutionStatus"),
                "source": "polymarket",
            })
        return pd.DataFrame(rows)
    except requests.exceptions.RequestException as e:
        print(f"Error querying Polymarket: {e}")
        return pd.DataFrame()


def fetch_kalshi(limit: int = 100, timeout: int = 15) -> pd.DataFrame:
    """Retrieve markets from Kalshi's public Trade API v2."""
    url = "https://api.elections.kalshi.com/trade-api/v2/markets"
    params = {"limit": limit}

    try:
        resp = requests.get(url, params=params, timeout=timeout)
        resp.raise_for_status()
        data = resp.json()
        contracts = [_normalize_kalshi_contract(item) for item in data.get("markets", [])]
        return pd.DataFrame(contracts)
    except requests.exceptions.RequestException as e:
        print(f"Error querying Kalshi: {e}")
        return pd.DataFrame()


# ----------------------------------------------------------------------
# 2. Pipeline Execution Steps
# ----------------------------------------------------------------------
def collect_data(
    markets: List[str],
    query_limit: int = 50,
    query_timeout: int = 15
) -> Dict[str, pd.DataFrame]:
    """Query selected prediction market APIs and return raw DataFrames."""
    results = {}
    market_set = set(markets)

    if "all" in market_set or "polymarket" in market_set:
        print(f"Fetching from Polymarket (limit={query_limit})...")
        poly_df = fetch_polymarket(limit=query_limit, timeout=query_timeout)
        if not poly_df.empty:
            results["polymarket"] = poly_df

    if "all" in market_set or "kalshi" in market_set:
        print(f"Fetching from Kalshi (limit={query_limit})...")
        kalshi_df = fetch_kalshi(limit=query_limit, timeout=query_timeout)
        if not kalshi_df.empty:
            results["kalshi"] = kalshi_df

    return results


def label_contracts(
    df: pd.DataFrame,
    feature: str = "volume",
    method: str = "median",
    percentile: float = 80.0,
) -> pd.DataFrame:
    """Add a single 'good_contract' (1/0) label based on a quality/volume threshold."""
    df = df.copy()

    if feature == "yes_no_ratio":
        if {"price_yes", "price_no"}.issubset(df.columns):
            price_yes = pd.to_numeric(df["price_yes"], errors="coerce")
            price_no = pd.to_numeric(df["price_no"], errors="coerce")
            df["_score"] = 1 - (price_yes - price_no).abs()
        elif {"volume_yes", "volume_no"}.issubset(df.columns):
            vol_yes = pd.to_numeric(df["volume_yes"], errors="coerce").fillna(0)
            vol_no = pd.to_numeric(df["volume_no"], errors="coerce").fillna(0)
            total = vol_yes + vol_no
            ratio = vol_yes / total.replace(0, np.nan)
            df["_score"] = 1 - (ratio - 0.5).abs() * 2
        else:
            raise ValueError(
                "Need 'price_yes'/'price_no' or 'volume_yes'/'volume_no' "
                "columns to compute yes_no_ratio."
            )
        score_col = "_score"
    else:
        if feature not in df.columns:
            raise ValueError(
                f"Feature '{feature}' not found in DataFrame columns: {list(df.columns)}"
            )
        df[feature] = pd.to_numeric(df[feature], errors="coerce")
        score_col = feature

    valid_scores = df[score_col].dropna()
    if valid_scores.empty:
        df["good_contract"] = pd.NA
        return df

    if method == "median":
        threshold = valid_scores.median()
    elif method == "percentile":
        threshold = np.percentile(valid_scores, percentile)
    else:
        raise ValueError("method must be 'median' or 'percentile'.")

    good = (df[score_col] >= threshold).astype("Int8")
    df["good_contract"] = good.where(df[score_col].notna(), pd.NA)

    if score_col == "_score":
        df = df.drop(columns=["_score"])

    return df


def save_df(dataframes: Dict[str, pd.DataFrame], save_path: str):
    """Save separate platform datasets and the combined joint dataset."""
    os.makedirs(save_path, exist_ok=True)

    labeled_dfs = []
    for platform, df in dataframes.items():
        # output_csv = os.path.join(save_path, f"{platform}_labeled.csv")
        # df.to_csv(output_csv, index=False)
        DataProcessing.save_to_file(df, path=save_path, prefix=f"{platform}.csv", save_file_type="csv")
        print(f"[{platform}] Dataset saved to: {save_path} (Shape: {df.shape})")
        labeled_dfs.append(df)

    if len(labeled_dfs) > 1:
        joint_df = pd.concat(labeled_dfs, ignore_index=True)
        joint_csv = os.path.join(save_path, "prediction_markets_joint.csv")
        joint_df.to_csv(joint_csv, index=False)
        print(f"[Joint] Combined dataset saved to: {joint_csv} (Shape: {joint_df.shape})")


# ----------------------------------------------------------------------
# 3. CLI Entry Point
# ----------------------------------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Acquire and label contract data from prediction markets."
    )

    parser.add_argument(
        "--save_path",
        type=str,
        required=True,
        help="Directory to save output CSV files."
    )
    parser.add_argument(
        "--prediction_market",
        nargs="+",
        default=["all"],
        choices=["polymarket", "kalshi", "all"],
        help="Prediction market(s) to scrape."
    )
    parser.add_argument(
        "--query_limit",
        type=int,
        default=50,
        help="Number of records to fetch per platform."
    )
    parser.add_argument(
        "--query_timeout",
        type=int,
        default=15,
        help="API request timeout in seconds."
    )
    parser.add_argument(
        "--feature",
        type=str,
        default="volume",
        help="Feature column to threshold on for good_contract labeling."
    )
    parser.add_argument(
        "--method",
        type=str,
        default="median",
        choices=["median", "percentile"],
        help="Thresholding strategy: median or percentile."
    )
    parser.add_argument(
        "--percentile",
        type=float,
        default=80.0,
        help="Percentile cutoff if method='percentile'."
    )

    args = parser.parse_args()

    # 1. Collect Data
    raw_data = collect_data(
        markets=args.prediction_market,
        query_limit=args.query_limit,
        query_timeout=args.query_timeout,
    )

    if not raw_data:
        print("No market data returned. Exiting.")
        sys.exit(1)

    # 2. Label Contracts per Platform
    processed_data = {}
    for platform, df in raw_data.items():
        # Handle feature name compatibility across platforms
        feat = args.feature
        if platform == "kalshi" and feat == "volume_24hr":
            feat = "volume_24h"

        print(f"\nLabeling {platform} using feature='{feat}', method='{args.method}'...")
        labeled_df = label_contracts(
            df,
            feature=feat,
            method=args.method,
            percentile=args.percentile,
        )

        print(f"[{platform}] Label Distribution:")
        print(labeled_df["good_contract"].value_counts(dropna=False))

        processed_data[platform] = labeled_df

    # 3. Save Output DataFrames
    print("\nSaving results...")
    save_df(processed_data, args.save_path)
    print("Pipeline Complete.")