import requests
import pandas as pd
from datetime import datetime, timedelta
from urllib.parse import quote

GDELT_BASE = "https://api.gdeltproject.org/api/v2/doc/doc"

QUERY_TERMS = [
    "Federal Reserve interest rate",
    "FOMC rate decision",
    "Fed rate cut hike",
    "Powell monetary policy",
    "federal funds rate inflation",
]


def _fetch_gdelt(query, mode="artlist", max_records=250, timespan="2weeks"):
    params = {
        "query"      : query,
        "mode"       : mode,
        "maxrecords" : max_records,
        "timespan"   : timespan,
        "format"     : "json",
        "sort"       : "datedesc",
    }
    try:
        resp = requests.get(GDELT_BASE, params=params, timeout=20)
        resp.raise_for_status()
        return resp.json()
    except Exception as e:
        print(f"GDELT error for '{query}': {e}")
        return {}


def get_fed_sentiment(timespan="2weeks"):
    all_articles = []

    for query in QUERY_TERMS:
        data = _fetch_gdelt(query, timespan=timespan)
        articles = data.get("articles", [])
        all_articles.extend(articles)

    if not all_articles:
        return pd.DataFrame(), {}

    df = pd.DataFrame(all_articles)

    keep = ["title", "url", "seendate", "socialimage", "domain", "language", "sourcecountry"]
    df   = df[[c for c in keep if c in df.columns]].copy()

    if "seendate" in df.columns:
        df["seendate"] = pd.to_datetime(df["seendate"], format="%Y%m%dT%H%M%SZ", errors="coerce")

    df = df.drop_duplicates(subset=["url"]).dropna(subset=["title"])

    hawkish_terms = ["hike", "raise", "hawkish", "tighten", "above target", "persistent inflation",
                     "higher for longer", "not cutting", "no cut"]
    dovish_terms  = ["cut", "reduce", "dovish", "ease", "easing", "below target", "slowdown",
                     "recession", "unemployment rising", "pause"]

    def _score(title):
        t = title.lower()
        h = sum(1 for w in hawkish_terms if w in t)
        d = sum(1 for w in dovish_terms  if w in t)
        return h - d

    df["sentiment_score"] = df["title"].apply(_score)

    summary = {
        "article_count"      : len(df),
        "mean_sentiment"     : df["sentiment_score"].mean(),
        "hawkish_count"      : (df["sentiment_score"] > 0).sum(),
        "dovish_count"       : (df["sentiment_score"] < 0).sum(),
        "neutral_count"      : (df["sentiment_score"] == 0).sum(),
        "hawk_dove_ratio"    : (
            (df["sentiment_score"] > 0).sum() /
            max((df["sentiment_score"] < 0).sum(), 1)
        ),
        "fetched_at"         : datetime.utcnow().isoformat(),
    }

    return df, summary


def get_sentiment_features(timespan="2weeks"):
    _, summary = get_fed_sentiment(timespan=timespan)
    return summary


def get_sentiment_timeseries(days=30):
    df, _ = get_fed_sentiment(timespan=f"{days}days")
    if df.empty or "seendate" not in df.columns:
        return pd.DataFrame()

    df["date"] = df["seendate"].dt.date
    ts = df.groupby("date").agg(
        article_count   = ("title",           "count"),
        mean_sentiment  = ("sentiment_score",  "mean"),
        hawkish_count   = ("sentiment_score",  lambda x: (x > 0).sum()),
        dovish_count    = ("sentiment_score",  lambda x: (x < 0).sum()),
    ).reset_index()
    ts["date"] = pd.to_datetime(ts["date"])
    return ts.sort_values("date")


if __name__ == "__main__":
    print("Fetching Fed sentiment from GDELT...")
    _, summary = get_fed_sentiment(timespan="1week")
    print(f"\nSentiment summary (last 1 week):")
    for k, v in summary.items():
        if k != "fetched_at":
            print(f"  {k:<22} {v}")
