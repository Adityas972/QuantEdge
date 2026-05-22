# Edge

Macro prediction market arbitrage engine. Identifies mispricings between model-implied and market-implied probabilities on FOMC rate decision markets.

## Setup

```bash
pip install -r requirements.txt
export FRED_API_KEY=your_key_here   # free at https://fred.stlouisfed.org/docs/api/api_key.html
```

## Usage

```bash
python main.py --mode full        # train + generate signals + backtest
python main.py --mode train       # train and save model
python main.py --mode signal      # load model, generate live signals
python main.py --mode backtest    # evaluate on resolved historical markets
```

## How it works

```
Polymarket  ──┐
FRED        ──┼──► Feature engineering ──► XGBoost ──► Isotonic calibration ──► Signal
GDELT       ──┤                                                                   (edge > 4%)
Manifold    ──┘ (training labels)
```

1. **Data** — FRED provides macro indicators (CPI, yield curve, FF rate). GDELT provides news sentiment around Fed keywords. Polymarket provides live market prices. Manifold resolved markets provide training labels.

2. **Features** — yield curve spread, CPI YoY, real rate (FF rate minus CPI), unemployment, vol-of-vol, GDELT hawk/dove ratio, days to next FOMC.

3. **Model** — XGBoost binary classifier trained on historical FOMC outcomes with time-series cross-validation. Probabilities calibrated via isotonic regression.

4. **Signal** — when |model_prob − market_prob| > 4%, flag as a trade. Size using fractional Kelly criterion (25% Kelly, max 10% of bankroll per bet).

## File structure

```
edge/
├── feeds/
│   ├── polymarket.py     Live market prices (no API key needed)
│   ├── fred.py           Macro indicators (free API key required)
│   ├── gdelt.py          News sentiment (no API key needed)
│   └── manifold.py       Resolved markets for training labels
├── model/
│   ├── features.py       Feature engineering
│   ├── forecaster.py     XGBoost model + time-series CV
│   └── calibration.py    Isotonic regression + reliability diagram
├── signals.py            Edge calculation + Kelly sizing
├── backtest.py           Historical backtest + dashboard plots
├── main.py               Full pipeline
└── requirements.txt
```

## Evaluation metrics

| Metric | Description |
|---|---|
| Brier score | Proper scoring rule for probabilistic forecasts. Lower is better. Naive baseline = p*(1-p). |
| ECE | Expected calibration error. Measures how well predicted probabilities match actual frequencies. |
| Sharpe | PnL / std(PnL) on Kelly-sized bets across signal trades. |

## Args

| Flag | Default | Description |
|---|---|---|
| `--mode` | full | train / signal / backtest / full |
| `--min_edge` | 0.04 | Minimum edge to generate a signal |
| `--ckpt_dir` | checkpoints | Where to save model weights |
| `--results_dir` | results | Where to save plots |
