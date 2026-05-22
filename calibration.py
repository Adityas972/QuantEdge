import numpy as np
import pandas as pd
import pickle
from pathlib import Path
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.isotonic import IsotonicRegression
import matplotlib.pyplot as plt


class Calibrator:
    def __init__(self):
        self.iso = IsotonicRegression(out_of_bounds="clip")
        self.is_fitted = False

    def fit(self, probs, labels):
        self.iso.fit(probs, labels)
        self.is_fitted = True
        return self

    def calibrate(self, probs):
        if not self.is_fitted:
            raise RuntimeError("Calibrator not fitted.")
        if isinstance(probs, float):
            return float(self.iso.predict([probs])[0])
        return self.iso.predict(np.array(probs))

    def save(self, path="checkpoints/calibrator.pkl"):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @classmethod
    def load(cls, path="checkpoints/calibrator.pkl"):
        with open(path, "rb") as f:
            return pickle.load(f)


def plot_reliability_diagram(probs_raw, probs_cal, labels, save_path="results/reliability.png"):
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.style.use("seaborn-v0_8-whitegrid")

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    for ax, probs, title in [
        (axes[0], probs_raw, "Before calibration"),
        (axes[1], probs_cal, "After calibration"),
    ]:
        fraction_pos, mean_pred = calibration_curve(labels, probs, n_bins=10, strategy="uniform")
        ax.plot([0, 1], [0, 1], "k--", lw=1.5, label="Perfect")
        ax.plot(mean_pred, fraction_pos, "o-", lw=2, color="#4C72B0", label="Model")
        ax.fill_between(mean_pred, fraction_pos, mean_pred, alpha=0.15, color="#4C72B0")

        from sklearn.metrics import brier_score_loss
        bs = brier_score_loss(labels, probs)
        ax.set_title(f"{title}\nBrier score: {bs:.4f}")
        ax.set_xlabel("Mean predicted probability")
        ax.set_ylabel("Fraction of positives")
        ax.legend()
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)

    plt.suptitle("Reliability Diagram — FOMC Outcome Forecaster", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"Reliability diagram saved to {save_path}")
    plt.show()


def compute_calibration_error(probs, labels, n_bins=10):
    bins   = np.linspace(0, 1, n_bins + 1)
    ece    = 0.0
    n      = len(labels)

    for i in range(n_bins):
        mask = (probs >= bins[i]) & (probs < bins[i + 1])
        if mask.sum() == 0:
            continue
        acc  = labels[mask].mean()
        conf = probs[mask].mean()
        ece += (mask.sum() / n) * abs(acc - conf)

    return ece
