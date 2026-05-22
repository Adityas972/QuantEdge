import os
import argparse
import pandas as pd
from pathlib import Path

from feeds.polymarket import get_macro_markets
from feeds.manifold   import get_resolved_fomc_markets
from feeds.gdelt      import get_sentiment_features
from feeds.fred       import get_macro_features, get_latest_snapshot
from model.features   import build_macro_feature_vector, build_training_features
from model.forecaster import Forecaster
from model.calibration import Calibrator, plot_reliability_diagram
from signals          import generate_signals, format_signal_report
from backtest         import run_backtest, plot_backtest


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--mode",       choices=["train", "signal", "backtest", "full"], default="full")
    p.add_argument("--ckpt_dir",   default="checkpoints")
    p.add_argument("--results_dir",default="results")
    p.add_argument("--min_edge",   type=float, default=0.04)
    return p.parse_args()


def train_pipeline(ckpt_dir):
    print("\n── TRAINING ──────────────────────────────")

    print("Fetching resolved FOMC markets from Manifold...")
    resolved = get_resolved_fomc_markets(limit=500)
    if resolved.empty:
        print("No resolved markets found. Cannot train.")
        return None, None

    print(f"Found {len(resolved)} resolved markets")

    print("Fetching macro features from FRED...")
    macro_df = get_macro_features(lookback_days=365 * 5)
    if macro_df.empty:
        print("Could not fetch macro features. Check FRED_API_KEY.")
        return None, None

    training_df = build_training_features(macro_df, resolved)
    if len(training_df) < 10:
        print(f"Only {len(training_df)} training samples — not enough to train reliably.")
        return None, None

    print(f"Built {len(training_df)} training samples")

    forecaster = Forecaster()
    forecaster.fit(training_df)

    probs_raw = forecaster.predict_proba_batch(training_df)
    labels    = training_df["resolution"].values

    calibrator = Calibrator()
    calibrator.fit(probs_raw, labels)
    probs_cal = calibrator.calibrate(probs_raw)

    print("\nTop features:")
    for feat, imp in forecaster.top_features(5).items():
        print(f"  {feat:<25} {imp:.4f}")

    forecaster.save(f"{ckpt_dir}/forecaster.pkl")
    calibrator.save(f"{ckpt_dir}/calibrator.pkl")

    plot_reliability_diagram(probs_raw, probs_cal, labels)

    return forecaster, calibrator


def signal_pipeline(ckpt_dir, min_edge):
    print("\n── SIGNALS ───────────────────────────────")

    forecaster = Forecaster.load(f"{ckpt_dir}/forecaster.pkl")
    calibrator = Calibrator.load(f"{ckpt_dir}/calibrator.pkl")

    print("Fetching live macro snapshot from FRED...")
    macro_snapshot = get_latest_snapshot()

    print("Fetching sentiment from GDELT...")
    sentiment = get_sentiment_features(timespan="2weeks")

    features = build_macro_feature_vector(macro_snapshot, sentiment)
    prob_raw  = forecaster.predict_proba(features)
    prob_cal  = calibrator.calibrate(prob_raw)

    print(f"\nModel probability (raw):       {prob_raw:.3f}")
    print(f"Model probability (calibrated): {prob_cal:.3f}")

    print("\nFetching live Polymarket markets...")
    markets_df = get_macro_markets()

    if markets_df.empty:
        print("No active markets found.")
        return

    markets_df["model_prob"] = prob_cal
    signals = generate_signals(markets_df, min_edge=min_edge if hasattr(min_edge, "__float__") else 0.04)

    print("\n" + format_signal_report(signals))
    return signals


def backtest_pipeline(ckpt_dir, results_dir):
    print("\n── BACKTEST ──────────────────────────────")

    forecaster = Forecaster.load(f"{ckpt_dir}/forecaster.pkl")
    calibrator = Calibrator.load(f"{ckpt_dir}/calibrator.pkl")

    resolved   = get_resolved_fomc_markets(limit=500)
    macro_df   = get_macro_features(lookback_days=365 * 5)

    if resolved.empty or macro_df.empty:
        print("Cannot run backtest without data.")
        return

    training_df  = build_training_features(macro_df, resolved)
    probs_raw    = forecaster.predict_proba_batch(training_df)
    probs_cal    = calibrator.calibrate(probs_raw)

    results, df, cumulative = run_backtest(training_df, probs_cal)
    plot_backtest(results, df, cumulative, save_dir=results_dir)


def main():
    args = parse_args()
    Path(args.ckpt_dir).mkdir(parents=True, exist_ok=True)
    Path(args.results_dir).mkdir(parents=True, exist_ok=True)

    if not os.getenv("FRED_API_KEY"):
        print("WARNING: FRED_API_KEY not set. Macro features will be unavailable.")
        print("Get a free key at: https://fred.stlouisfed.org/docs/api/api_key.html\n")

    if args.mode in ("train", "full"):
        train_pipeline(args.ckpt_dir)

    if args.mode in ("signal", "full"):
        signal_pipeline(args.ckpt_dir, args.min_edge)

    if args.mode in ("backtest", "full"):
        backtest_pipeline(args.ckpt_dir, args.results_dir)


if __name__ == "__main__":
    main()
