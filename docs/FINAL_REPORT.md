# Final report

## What was built
A controller around a small neural network (monitor, test, update), eight competing policies, a simulation study with known truth, a stock volatility study, and documentation. The first version in `nexus_stock/` is unchanged.

## What was found
1. **Are the tests trustworthy under dependence? Often not.** At the edge of the null hypothesis with 400 points, the nominal 5% coverage test accepts in 26.1%<!--level/percentile/coverage/0.85/garch/400/iid/1/rate|pct--> (iid) and 23.1%<!--level/percentile/coverage/0.85/garch/400/block/1/rate|pct--> (block) of cases under GARCH noise. For independent data they are close to nominal.
2. **The error test fails in one direction only.** A short exact calculation explains it (`docs/THEORY.md`, section 3).
3. **In the full loop few bad cheap models are deployed:** 0.5%<!--overall/all alarms/gaussian/nexus_block/inadequate_deployed|pct--> (Gaussian) and 3.6%<!--overall/all alarms/garch/nexus_block/inadequate_deployed|pct--> (GARCH) of alarms, 8.2%<!--quality/alarm after change/S1/garch/nexus_block/inadequate_deployed|pct--> in the hardest setting. This is not proof that the tests are valid.
4. **NEXUS does not win on accuracy.** It is best in none of ten simulated settings. On stocks from 2019 on, always retraining is better (p = 0.0001<!--dm/2019 onwards/retrain/interval score/p-->) and adaptive conformal inference is equal (p = 0.98<!--dm/2019 onwards/aci/interval score/p-->).
5. **It trains less:** on stocks from 2019 on 220<!--stockevents/2019 onwards/nexus_block/cost|k--> instead of 973<!--stockevents/2019 onwards/retrain/cost|k--> thousand sample-steps.
6. **Its main practical weakness is waiting.** After a false alarm it is blind for a long time.

## What failed or stayed weak
- The block bootstrap was expected to repair the tests. It helps little, and with small validation sets it can be worse than the iid version.
- 45.6%<!--sim/S0/gaussian/nexus_block/false_alarms|pct--> of simulated runs have a false alarm before the change, more than the pilot suggested.
- "Block against iid" on stocks changes sign with the coverage margin. No conclusion.
- The network is hardly better than a yearly refitted linear regression on stocks (RMSE 0.862<!--stock/2019 onwards/nexus_block/rmse--> and 0.863<!--linear/2019 onwards/har_yearly/rmse-->).
- Windows and Linux commands in the guide are untested.

## Choices a reader should know about
- **Changed after development results, before the final runs:** the block length for the alarm threshold (a tenth of the reference block, because short blocks gave too many false alarms under GARCH noise) and the type of bootstrap bound (percentile instead of basic, because it was closer to the nominal level in most cases).
- **Added after the final runs:** some summary tables (detection split by earlier false alarms, paired differences, acceptance by stage) and two stock sensitivity runs. The frozen settings and raw results did not change.
- **Set by judgement:** the margins, 10% on error and 5 points on coverage (10 for stocks).
- **Baselines:** "always recalibrate" and "always fine-tune" act as soon as the update data are complete, because they do no testing. Davis-style selection may also answer "no update" and is scored on that menu.
- **Gradual change (S6):** a model is judged against the process as it is when the model is put into use.
