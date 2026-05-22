import numpy as np
import pandas as pd
import pickle
from pathlib import Path
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import brier_score_loss, log_loss
from xgboost import XGBClassifier

from model.features import FEATURE_COLS


class Forecaster:
    def __init__(self):
        self.model = XGBClassifier(
            n_estimators=200,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_weight=5,
            reg_alpha=0.1,
            reg_lambda=1.0,
            use_label_encoder=False,
            eval_metric="logloss",
            random_state=42,
        )
        self.feature_cols   = FEATURE_COLS
        self.is_fitted      = False
        self.feature_importances_ = None

    def _prepare(self, df):
        available = [c for c in self.feature_cols if c in df.columns]
        X = df[available].copy()
        for col in self.feature_cols:
            if col not in X.columns:
                X[col] = np.nan
        X = X[self.feature_cols]
        X = X.fillna(X.median())
        return X

    def fit(self, df):
        X = self._prepare(df)
        y = df["resolution"].values

        tscv   = TimeSeriesSplit(n_splits=5)
        scores = []

        for train_idx, val_idx in tscv.split(X):
            X_tr, X_val = X.iloc[train_idx], X.iloc[val_idx]
            y_tr, y_val = y[train_idx],       y[val_idx]

            self.model.fit(
                X_tr, y_tr,
                eval_set=[(X_val, y_val)],
                verbose=False,
            )
            preds  = self.model.predict_proba(X_val)[:, 1]
            scores.append(brier_score_loss(y_val, preds))

        self.model.fit(X, y, verbose=False)
        self.is_fitted = True
        self.feature_importances_ = dict(zip(self.feature_cols, self.model.feature_importances_))

        print(f"Fitted on {len(df)} samples")
        print(f"CV Brier score: {np.mean(scores):.4f} ± {np.std(scores):.4f}")
        return self

    def predict_proba(self, features_dict):
        if not self.is_fitted:
            raise RuntimeError("Model not fitted. Call fit() first.")

        df = pd.DataFrame([features_dict])
        X  = self._prepare(df)
        return float(self.model.predict_proba(X)[0, 1])

    def predict_proba_batch(self, df):
        if not self.is_fitted:
            raise RuntimeError("Model not fitted. Call fit() first.")
        X = self._prepare(df)
        return self.model.predict_proba(X)[:, 1]

    def evaluate(self, df):
        X     = self._prepare(df)
        y     = df["resolution"].values
        probs = self.model.predict_proba(X)[:, 1]

        results = {
            "brier_score" : brier_score_loss(y, probs),
            "log_loss"    : log_loss(y, probs),
            "n_samples"   : len(y),
            "base_rate"   : y.mean(),
        }

        print(f"\nEvaluation ({len(y)} samples)")
        print(f"  Brier score : {results['brier_score']:.4f}  (lower is better; naive = {y.mean()*(1-y.mean()):.4f})")
        print(f"  Log loss    : {results['log_loss']:.4f}")
        return results, probs

    def top_features(self, n=10):
        if self.feature_importances_ is None:
            return {}
        return dict(sorted(self.feature_importances_.items(), key=lambda x: x[1], reverse=True)[:n])

    def save(self, path="checkpoints/forecaster.pkl"):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self, f)
        print(f"Saved to {path}")

    @classmethod
    def load(cls, path="checkpoints/forecaster.pkl"):
        with open(path, "rb") as f:
            return pickle.load(f)
