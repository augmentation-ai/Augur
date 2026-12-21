# ADR 0003 Adaptive computation and criticality

**Accepted design**

Bound the number of recurrent steps by `T_max`. Stop early when the prediction error falls below the settling threshold. Limit graph expansion to three hops and cap each hub's degree. Suppress repeated briefings over a 14-day window while retaining source records.

A product of consecutive activity ratios can collapse to a ratio of endpoints. Estimate branching from several lags and check the estimator against known subcritical and supercritical inputs. Record observed idle writes before comparing them with the budget.

See the [module contracts](../../spec/MODULE-CONTRACTS.md) and [evaluation gates](../../spec/FALSIFICATION-GATES.md).
