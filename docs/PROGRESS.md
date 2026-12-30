# Progress

All nine phases are complete. See `docs/FINAL_REPORT.md` for the outcome.

| Phase | What was done | Checked by |
|---|---|---|
| 1 Simulator | S0-S6, normal and GARCH noise | mean, variance, autocorrelation against theory |
| 2 Network, intervals | plain MLP and residual ensemble, split conformal | exact conformal coverage, RMSE near the noise level |
| 3 Monitoring | three CUSUMs, bootstrap threshold | run length on fresh data; block length changed (D12) |
| 4 Tests | error and coverage test, iid and block | level at the edge of H0; second direction added (D14) |
| 5 Controller, baselines | nine policies, decision log | look-ahead test for every policy |
| 6 Simulation | pilot, freeze (tag `freeze-simulation`), 5,000 series, rolling-window check on 2,000 | Monte Carlo errors; claims checked against raw data (D23) |
| 7 Stocks | development to 2018, freeze (tag `freeze-stock`), one run with 2019 onwards, two labelled sensitivity runs | look-ahead test from prices to decisions |
| 8 Write-up | README, theory, paper (6 pages) | `check_numbers.py`; references looked up |
| 9 Documentation | manual, guide, private PDF | `check_manual.py`, `check_examples.py`, every page viewed |

## Ambiguities in the brief (resolved in DECISIONS.md)
Network shape (D2), features (D3), coverage bound (D4), reference block after deployment (D6), baseline waiting time (D7), truth in S6 (D9, D25).
