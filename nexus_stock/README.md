# NEXUS: test-based updating of a neural network, on stock volatility

Forecasts next-day S&P 500 volatility with a 90% interval, detects when the forecasts stop working,
and deploys the cheapest fix that passes two statistical tests: recalibrate, fine-tune, then retrain.

    pip install torch numpy pandas scipy matplotlib arch yfinance pytest
    python -m pytest -q           # 7 checks, under a minute
    python choose_model.py        # network choice, uses data before 2006 only
    python run_stock.py           # bundled S&P 500 data, about 10 minutes
    python run_stock.py yahoo:SPY # newer data, needs internet
    python plot.py

| File | Contents |
|---|---|
| `nexus/data.py` | prices to features and target |
| `nexus/model.py` | linear path + residual MLP, 5-member ensemble, fine-tuning |
| `nexus/stats.py` | conformal width, CUSUM, error and coverage tests |
| `nexus/controller.py` | the NEXUS loop and every baseline policy |

## Design decisions
- Target: log Parkinson variance (high and low only). The index "open" is a copy of the previous close until about 2007.
- Trained to 2004, calibration 2005, reference 2006, online 2007-2018. The design was chosen on 2004-2005.
- After an alarm: 80 days to build fixes, a 5-day gap, 100 days to test them. After deploying, the test
  days become the new reference. A retrained model is calibrated on those days and is not itself tested.

## Known weaknesses
- Waiting 185 trading days after an alarm is slow; the old model stays in use meanwhile.
- With 100 test days the tests have limited power, and the block bootstrap is approximate.
- One market, three training seeds. The full simulation study has not been run.
- Research code. Not a trading system or investment advice.
