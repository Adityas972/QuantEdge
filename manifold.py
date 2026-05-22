import requests
import pandas as pd
from datetime import datetime

MANIFOLD_BASE = "https://api.manifold.markets/v0"

FOMC_KEYWORDS = [
    "fed rate", "federal reserve", "fomc", "rate cut", "rate hike",
    "basis points", "interest rate", "fed funds", "powell"
]


def _is_fomc(text):
    text = text.lower()
    return any(kw in text for kw in FOMC_KEYWORDS)


def get_resolved_fomc_markets(limit=500):
    try:
        resp = requests.get(
            f"{MANIFOLD_BASE}/markets",
            params={"limit": limit, "sort": "resolve-date", "order": "desc"},
            timeout=15
        )
        resp.raise_for_status()
        markets = resp.json()
    except Exception as e:
        print(f"Manifold API error: {e}")
        return pd.DataFrame()

    rows = []
    for m in markets:
        if m.get("outcomeType") != "BINARY":
            continue
        if m.get("isResolved") != True:
            continue

        question = m.get("question", "")
        if not _is_fomc(question):
            continue

        resolution    = m.get("resolution")
        close_prob    = m.get("resolutionProbability") or m.get("probability")
        resolved_at   = m.get("resolutionTime")
        created_at    = m.get("createdTime")

        if resolution not in ("YES", "NO"):
            continue

        rows.append({
            "market_id"      : m.get("id"),
            "question"       : question,
            "resolution"     : 1 if resolution == "YES" else 0,
            "close_prob"     : float(close_prob) if close_prob else None,
            "resolved_at"    : pd.to_datetime(resolved_at, unit="ms", errors="coerce"),
            "created_at"     : pd.to_datetime(created_at,  unit="ms", errors="coerce"),
            "total_traders"  : m.get("uniqueBettorCount", 0),
            "volume"         : m.get("volume", 0),
        })

    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.dropna(subset=["close_prob"]).reset_index(drop=True)
    return df


def get_active_fomc_markets(limit=100):
    try:
        resp = requests.get(
            f"{MANIFOLD_BASE}/markets",
            params={"limit": limit, "sort": "liquidity", "order": "desc"},
            timeout=15
        )
        resp.raise_for_status()
        markets = resp.json()
    except Exception as e:
        print(f"Manifold API error: {e}")
        return pd.DataFrame()

    rows = []
    for m in markets:
        if m.get("outcomeType") != "BINARY":
            continue
        if m.get("isResolved"):
            continue

        question = m.get("question", "")
        if not _is_fomc(question):
            continue

        rows.append({
            "market_id"   : m.get("id"),
            "question"    : question,
            "probability" : m.get("probability"),
            "close_time"  : pd.to_datetime(m.get("closeTime"), unit="ms", errors="coerce"),
            "volume"      : m.get("volume", 0),
        })

    return pd.DataFrame(rows)


if __name__ == "__main__":
    print("Fetching resolved FOMC markets from Manifold...")
    df = get_resolved_fomc_markets()
    if df.empty:
        print("No resolved markets found.")
    else:
        print(f"Found {len(df)} resolved FOMC markets\n")
        print(df[["question", "resolution", "close_prob"]].head(10).to_string(index=False))
