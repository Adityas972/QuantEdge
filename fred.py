import os
import requests
import pandas as pd
from datetime import datetime, timedelta

FRED_BASE = "https://api.stlouisfed.org/fred"
API_KEY   = os.getenv("FRED_API_KEY", "")

SERIES = {
    "FEDFUNDS"  : "fed_funds_rate",
    "CPIAUCSL"  : "cpi",
    "PCEPILFE"  : "core_pce",
    "UNRATE"    : "unemployment",
    "DGS2"      : "yield_2y",
    "DGS10"     : "yield_10y",
    "T10Y2Y"    : "yield_spread",
    "DFII10"    : "real_yield_10y",
}


def _fetch_series(series_id, start_date=None, end_date=None):
    if not API_KEY:
        raise ValueError("FRED_API_KEY environment variable not set. Get a free key at https://fred.stlouisfed.org/docs/api/api_key.html")

    if start_date is None:
        start_date = (datetime.today() - timedelta(days=365 * 5)).strftime("%Y-%m-%d")
    if end_date is None:
        end_date = datetime.today().strftime("%Y-%m-%d")

    resp = requests.get(
        f"{FRED_BASE}/series/observations",
        params={
            "series_id"     : series_id,
            "api_key"       : API_KEY,
            "file_type"     : "json",
            "observation_start" : start_date,
            "observation_end"   : end_date,
        },
        timeout=15
    )
    resp.raise_for_status()
    obs = resp.json().get("observations", [])
    df  = pd.DataFrame(obs)[["date", "value"]]
    df["date"]  = pd.to_datetime(df["date"])
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    return df.dropna().set_index("date")


def get_macro_features(lookback_days=365 * 3):
    start = (datetime.today() - timedelta(days=lookback_days)).strftime("%Y-%m-%d")
    frames = {}

    for series_id, name in SERIES.items():
        try:
            frames[name] = _fetch_series(series_id, start_date=start)["value"]
        except Exception as e:
            print(f"Could not fetch {series_id}: {e}")

    if not frames:
        return pd.DataFrame()

    df = pd.DataFrame(frames).sort_index().ffill()

    if "cpi" in df.columns:
        df["cpi_yoy"] = df["cpi"].pct_change(12) * 100

    if "yield_2y" in df.columns and "yield_10y" in df.columns:
        df["yield_curve"] = df["yield_10y"] - df["yield_2y"]

    if "fed_funds_rate" in df.columns:
        df["rate_change_1m"] = df["fed_funds_rate"].diff(1)
        df["rate_change_3m"] = df["fed_funds_rate"].diff(3)

    return df.dropna()


def get_latest_snapshot():
    df = get_macro_features(lookback_days=60)
    if df.empty:
        return {}
    return df.iloc[-1].to_dict()


if __name__ == "__main__":
    if not API_KEY:
        print("Set FRED_API_KEY environment variable to use this module.")
        print("Free key: https://fred.stlouisfed.org/docs/api/api_key.html")
    else:
        print("Fetching macro features from FRED...")
        snapshot = get_latest_snapshot()
        for k, v in snapshot.items():
            print(f"  {k:<25} {v:.4f}")
