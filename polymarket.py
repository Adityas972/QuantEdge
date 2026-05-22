import requests
import pandas as pd
from datetime import datetime

CLOB_BASE = "https://clob.polymarket.com"
GAMMA_BASE = "https://gamma-api.polymarket.com"

MACRO_KEYWORDS = [
    "federal reserve", "fed rate", "fomc", "interest rate",
    "rate cut", "rate hike", "basis points", "inflation",
    "cpi", "pce", "unemployment", "powell", "fed funds"
]


def _is_macro(text):
    text = text.lower()
    return any(kw in text for kw in MACRO_KEYWORDS)


def get_macro_markets(limit=100):
    try:
        resp = requests.get(
            f"{GAMMA_BASE}/markets",
            params={"limit": limit, "active": "true", "closed": "false"},
            timeout=10
        )
        resp.raise_for_status()
        markets = resp.json()
    except Exception as e:
        print(f"Gamma API error: {e}")
        return pd.DataFrame()

    rows = []
    for m in markets:
        question = m.get("question", "") or m.get("title", "")
        if not _is_macro(question):
            continue

        outcomes = m.get("outcomes", [])
        prices   = m.get("outcomePrices", [])

        if len(outcomes) == 2 and len(prices) == 2:
            try:
                yes_price = float(prices[0])
                no_price  = float(prices[1])
            except (ValueError, TypeError):
                continue

            rows.append({
                "market_id"       : m.get("id"),
                "question"        : question,
                "yes_price"       : yes_price,
                "no_price"        : no_price,
                "implied_prob"    : yes_price,
                "volume"          : float(m.get("volume", 0) or 0),
                "end_date"        : m.get("endDate"),
                "fetched_at"      : datetime.utcnow().isoformat(),
            })

    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values("volume", ascending=False).reset_index(drop=True)
    return df


def get_orderbook(market_id):
    try:
        resp = requests.get(f"{CLOB_BASE}/book", params={"token_id": market_id}, timeout=10)
        resp.raise_for_status()
        return resp.json()
    except Exception as e:
        print(f"Orderbook fetch error for {market_id}: {e}")
        return None


def get_market_history(market_id, interval="1d", fidelity=60):
    try:
        resp = requests.get(
            f"{CLOB_BASE}/prices-history",
            params={"market": market_id, "interval": interval, "fidelity": fidelity},
            timeout=10
        )
        resp.raise_for_status()
        data = resp.json().get("history", [])
        df = pd.DataFrame(data)
        if not df.empty:
            df["t"] = pd.to_datetime(df["t"], unit="s")
            df = df.rename(columns={"t": "timestamp", "p": "price"})
        return df
    except Exception as e:
        print(f"History fetch error for {market_id}: {e}")
        return pd.DataFrame()


if __name__ == "__main__":
    print("Fetching macro markets from Polymarket...")
    df = get_macro_markets()
    if df.empty:
        print("No markets found.")
    else:
        print(f"Found {len(df)} macro markets\n")
        print(df[["question", "implied_prob", "volume"]].to_string(index=False))
