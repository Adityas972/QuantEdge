import numpy as np
import pandas as pd
from datetime import datetime, timedelta

FOMC_2024_2025 = [
    "2024-01-31", "2024-03-20", "2024-05-01", "2024-06-12",
    "2024-07-31", "2024-09-18", "2024-11-07", "2024-12-18",
    "2025-01-29", "2025-03-19", "2025-05-07", "2025-06-18",
    "2025-07-30", "2025-09-17", "2025-10-29", "2025-12-10",
]


def days_to_next_fomc(reference_date=None):
    if reference_date is None:
        reference_date = datetime.today()
    if isinstance(reference_date, str):
        reference_date = pd.to_datetime(reference_date)

    fomc_dates = pd.to_datetime(FOMC_2024_2025)
    future = fomc_dates[fomc_dates > reference_date]
    if len(future) == 0:
        return np.nan
    return (future[0] - reference_date).days


def build_macro_feature_vector(macro_snapshot, sentiment_summary, reference_date=None):
    features = {}

    macro_cols = [
        "fed_funds_rate", "cpi_yoy", "core_pce", "unemployment",
        "yield_2y", "yield_10y", "yield_curve", "real_yield_10y",
        "rate_change_1m", "rate_change_3m",
    ]
    for col in macro_cols:
        features[col] = macro_snapshot.get(col, np.nan)

    features["article_count"]   = sentiment_summary.get("article_count",   np.nan)
    features["mean_sentiment"]  = sentiment_summary.get("mean_sentiment",  np.nan)
    features["hawk_dove_ratio"] = sentiment_summary.get("hawk_dove_ratio", np.nan)
    features["hawkish_count"]   = sentiment_summary.get("hawkish_count",   np.nan)
    features["dovish_count"]    = sentiment_summary.get("dovish_count",    np.nan)

    features["days_to_fomc"] = days_to_next_fomc(reference_date)

    if not np.isnan(features.get("fed_funds_rate", np.nan)) and not np.isnan(features.get("cpi_yoy", np.nan)):
        features["real_rate"] = features["fed_funds_rate"] - features["cpi_yoy"]

    if not np.isnan(features.get("yield_curve", np.nan)):
        features["inverted_curve"] = int(features["yield_curve"] < 0)

    return features


def build_training_features(macro_df, resolved_markets_df):
    rows = []

    for _, market in resolved_markets_df.iterrows():
        if pd.isna(market["resolved_at"]):
            continue

        ref_date   = market["resolved_at"] - timedelta(days=7)
        macro_snap = macro_df[macro_df.index <= ref_date]
        if macro_snap.empty:
            continue

        snap = macro_snap.iloc[-1].to_dict()
        snap["days_to_fomc"] = days_to_next_fomc(ref_date)

        if not np.isnan(snap.get("fed_funds_rate", np.nan)) and not np.isnan(snap.get("cpi_yoy", np.nan)):
            snap["real_rate"] = snap["fed_funds_rate"] - snap["cpi_yoy"]

        if not np.isnan(snap.get("yield_curve", np.nan)):
            snap["inverted_curve"] = int(snap["yield_curve"] < 0)

        snap["market_prob"] = market["close_prob"]
        snap["resolution"]  = market["resolution"]
        snap["question"]    = market["question"]
        snap["resolved_at"] = market["resolved_at"]

        rows.append(snap)

    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame(rows)
    return df.dropna(subset=["resolution"]).reset_index(drop=True)


FEATURE_COLS = [
    "fed_funds_rate", "cpi_yoy", "core_pce", "unemployment",
    "yield_2y", "yield_10y", "yield_curve", "real_yield_10y",
    "rate_change_1m", "rate_change_3m", "real_rate", "inverted_curve",
    "days_to_fomc",
]
