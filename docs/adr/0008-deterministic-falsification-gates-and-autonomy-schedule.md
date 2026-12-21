# ADR 0008 Evaluation gates

**Accepted design**

Compare changes against the same baseline on paired examples. Assess retrieval accuracy, CPU speed and memory, control signals, spatial reasoning and state integrity. Preserve the inputs and results for each gate.

Stage 0 calibrates the test harness with positive and negative controls. Later stages require measurements from the actual implementation and hardware. Report each gate separately and reject inconsistent overall results.

See the [module contracts](../../spec/MODULE-CONTRACTS.md) and [evaluation gates](../../spec/FALSIFICATION-GATES.md).
