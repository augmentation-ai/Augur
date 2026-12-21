# ADR 0001 Staged development and isolation

**Accepted design**

Use a small routing model to establish a baseline before evaluating retrieved weight blocks. Record the model and configuration for every comparison. Evaluate replacement routing components separately so a change in routing cannot be mistaken for a gain from retrieval.

Use isolated state for calibration. External state may be read only through an authorized, read-only interface. Require reproducible evaluations before advancing a stage.

See the [module contracts](../../spec/MODULE-CONTRACTS.md) and [evaluation gates](../../spec/FALSIFICATION-GATES.md).
