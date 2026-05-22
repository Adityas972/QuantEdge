import numpy as np
import pandas as pd
from datetime import datetime


MIN_EDGE       = 0.04
MIN_VOLUME     = 1000
KELLY_FRACTION = 0.25
MAX_BET_FRAC   = 0.10


def compute_edge(model_prob, market_prob):
    return model_prob - market_prob


def kelly_fraction(model_prob, market_prob, odds=1.0):
    edge = compute_edge(model_prob, market_prob)
    if edge <= 0:
        return 0.0
    b    = odds
    p    = model_prob
    q    = 1 - model_prob
    full = (b * p - q) / b
    return max(0.0, min(full * KELLY_FRACTION, MAX_BET_FRAC))


def expected_value(model_prob, market_prob):
    return model_prob * (1 - market_prob) / market_prob - (1 - model_prob)


def generate_signals(markets_df, model_prob_col="model_prob", market_prob_col="implied_prob"):
    if markets_df.empty:
        return pd.DataFrame()

    df = markets_df.copy()

    df["edge"]      = df[model_prob_col] - df[market_prob_col]
    df["abs_edge"]  = df["edge"].abs()
    df["ev"]        = df.apply(
        lambda r: expected_value(r[model_prob_col], r[market_prob_col]), axis=1
    )
    df["kelly"]     = df.apply(
        lambda r: kelly_fraction(r[model_prob_col], r[market_prob_col]), axis=1
    )
    df["direction"] = df["edge"].apply(lambda e: "BUY YES" if e > 0 else "BUY NO")

    signals = df[df["abs_edge"] >= MIN_EDGE].copy()

    if "volume" in signals.columns:
        signals = signals[signals["volume"] >= MIN_VOLUME]

    signals = signals.sort_values("abs_edge", ascending=False).reset_index(drop=True)
    signals["generated_at"] = datetime.utcnow().isoformat()

    return signals


def format_signal_report(signals_df):
    if signals_df.empty:
        return "No signals found above threshold."

    lines = [
        f"EDGE — Signal Report  ({datetime.utcnow().strftime('%Y-%m-%d %H:%M')} UTC)",
        f"{'─'*70}",
        f"{'Question':<45} {'Market':>7} {'Model':>7} {'Edge':>7} {'Dir':<10} {'Kelly':>6}",
        f"{'─'*70}",
    ]

    for _, row in signals_df.iterrows():
        q     = str(row.get("question", ""))[:44]
        mkt   = f"{row['implied_prob']:.2f}"
        model = f"{row['model_prob']:.2f}"
        edge  = f"{row['edge']:+.2f}"
        dirn  = str(row.get("direction", ""))
        kelly = f"{row['kelly']:.2%}"
        lines.append(f"{q:<45} {mkt:>7} {model:>7} {edge:>7} {dirn:<10} {kelly:>6}")

    lines.append(f"{'─'*70}")
    lines.append(f"Total signals: {len(signals_df)}")
    return "\n".join(lines)
