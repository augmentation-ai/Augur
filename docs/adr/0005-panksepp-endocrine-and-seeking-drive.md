# ADR 0005 Event-driven control signals

**Accepted design**

Use seven bounded channels named `SEEKING`, `FEAR`, `PANIC`, `CARE`, `RAGE`, `LUST` and `PLAY`. The labels identify modeled responses to novelty, risk, loss, user needs, blocked actions, engagement and exploration. They make no claim about subjective experience.

Track six additional numerical signals named `cortisol`, `dopamine`, `serotonin`, `norepinephrine`, `melatonin` and `ghrelin`. Test whether controlled inputs change the expected channels, tick budget, exploration and abstention decisions. Reject constant signals and reversed responses.

See the [module contracts](../../spec/MODULE-CONTRACTS.md) and [evaluation gates](../../spec/FALSIFICATION-GATES.md).
