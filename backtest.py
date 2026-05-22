import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from pathlib import Path
from sklearn.metrics import brier_score_loss

from model.calibration import compute_calibration_error


def run_backtest(resolved_df, model_probs, market_probs_col="close_prob"):
    df = resolved_df.copy()
    df["model_prob"]  = model_probs
    df["market_prob"] = df[market_probs_col]
    df["resolution"]  = df["resolution"].astype(float)

    df["edge"]       = df["model_prob"] - df["market_prob"]
    df["abs_edge"]   = df["edge"].abs()
    df["direction"]  = df["edge"].apply(lambda e: "yes" if e > 0 else "no")

    df["bet_prob"]   = df.apply(
        lambda r: r["model_prob"] if r["direction"] == "yes" else 1 - r["model_prob"],
        axis=1
    )
    df["bet_result"] = df.apply(
        lambda r: r["resolution"] if r["direction"] == "yes" else 1 - r["resolution"],
        axis=1
    )

    df["kelly"] = df.apply(
        lambda r: max(0.0, (r["bet_prob"] - (1 - r["bet_prob"])) * 0.25),
        axis=1
    )
    df["pnl"]  = df["kelly"] * (df["bet_result"] - (1 - df["bet_result"]))

    model_brier  = brier_score_loss(df["resolution"], df["model_prob"])
    market_brier = brier_score_loss(df["resolution"], df["market_prob"])
    model_ece    = compute_calibration_error(df["model_prob"].values, df["resolution"].values)
    market_ece   = compute_calibration_error(df["market_prob"].values, df["resolution"].values)

    filtered     = df[df["abs_edge"] >= 0.04]
    win_rate     = filtered["bet_result"].mean() if len(filtered) else np.nan
    total_pnl    = filtered["pnl"].sum()         if len(filtered) else 0.0
    cumulative   = filtered["pnl"].cumsum()

    results = {
        "n_markets"       : len(df),
        "n_signals"       : len(filtered),
        "model_brier"     : model_brier,
        "market_brier"    : market_brier,
        "brier_improvement": market_brier - model_brier,
        "model_ece"       : model_ece,
        "market_ece"      : market_ece,
        "win_rate"        : win_rate,
        "total_pnl"       : total_pnl,
        "sharpe"          : filtered["pnl"].mean() / (filtered["pnl"].std() + 1e-8) if len(filtered) > 1 else np.nan,
    }

    print(f"\nBACKTEST RESULTS")
    print(f"{'─'*40}")
    print(f"  Markets evaluated  : {results['n_markets']}")
    print(f"  Signals (edge>4%)  : {results['n_signals']}")
    print(f"  Model Brier        : {results['model_brier']:.4f}")
    print(f"  Market Brier       : {results['market_brier']:.4f}")
    print(f"  Brier improvement  : {results['brier_improvement']:+.4f}")
    print(f"  Model ECE          : {results['model_ece']:.4f}")
    print(f"  Win rate           : {results['win_rate']:.2%}" if not np.isnan(results["win_rate"]) else "  Win rate           : N/A")
    print(f"  Total PnL (Kelly)  : {results['total_pnl']:+.4f}")
    print(f"  Sharpe             : {results['sharpe']:.2f}" if not np.isnan(results["sharpe"]) else "  Sharpe             : N/A")

    return results, df, cumulative


def plot_backtest(results, df, cumulative, save_dir="results"):
    Path(save_dir).mkdir(parents=True, exist_ok=True)
    plt.style.use("seaborn-v0_8-whitegrid")

    fig = plt.figure(figsize=(16, 12))
    gs  = gridspec.GridSpec(2, 3, figure=fig, hspace=0.4, wspace=0.35)

    ax1 = fig.add_subplot(gs[0, :2])
    ax1.scatter(df["market_prob"], df["model_prob"],
                c=df["resolution"], cmap="RdYlGn", s=40, alpha=0.7, edgecolors="white", linewidth=0.3)
    ax1.plot([0, 1], [0, 1], "k--", lw=1.5, label="No edge")
    ax1.axhline(0.5, color="grey", lw=0.8, linestyle=":")
    ax1.axvline(0.5, color="grey", lw=0.8, linestyle=":")
    ax1.set_xlabel("Market probability")
    ax1.set_ylabel("Model probability")
    ax1.set_title("Model vs Market  (green=YES resolved, red=NO resolved)")

    ax2 = fig.add_subplot(gs[0, 2])
    ax2.hist(df["edge"], bins=30, color="#4C72B0", edgecolor="white", linewidth=0.3)
    ax2.axvline(0,    color="black", lw=1.5, linestyle="--")
    ax2.axvline(0.04, color="green", lw=1.2, linestyle="--", label="Signal threshold")
    ax2.axvline(-0.04,color="green", lw=1.2, linestyle="--")
    ax2.set_xlabel("Edge (model - market)")
    ax2.set_ylabel("Count")
    ax2.set_title("Edge Distribution")
    ax2.legend()

    ax3 = fig.add_subplot(gs[1, :2])
    if len(cumulative) > 0:
        ax3.plot(range(len(cumulative)), cumulative.values, lw=2, color="#55A868")
        ax3.axhline(0, color="black", lw=1, linestyle="--")
        ax3.fill_between(range(len(cumulative)), cumulative.values, 0,
                         where=cumulative.values >= 0, alpha=0.2, color="#55A868")
        ax3.fill_between(range(len(cumulative)), cumulative.values, 0,
                         where=cumulative.values < 0, alpha=0.2, color="#E07B54")
    ax3.set_xlabel("Trade number")
    ax3.set_ylabel("Cumulative PnL (Kelly units)")
    ax3.set_title("Cumulative PnL on Signals")

    ax4 = fig.add_subplot(gs[1, 2])
    metrics = ["Model Brier", "Market Brier", "Model ECE", "Market ECE"]
    values  = [results["model_brier"], results["market_brier"],
               results["model_ece"],   results["market_ece"]]
    colors  = ["#4C72B0", "#E07B54", "#4C72B0", "#E07B54"]
    bars    = ax4.bar(metrics, values, color=colors, edgecolor="white")
    ax4.set_ylabel("Score (lower is better)")
    ax4.set_title("Model vs Market Calibration")
    for bar, val in zip(bars, values):
        ax4.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.002,
                 f"{val:.3f}", ha="center", fontsize=9)
    plt.xticks(rotation=15)

    plt.suptitle("Edge — Backtest Dashboard", fontsize=14, fontweight="bold")
    out = Path(save_dir) / "backtest_dashboard.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    print(f"Saved to {out}")
    plt.show()
