# ADR 0006 Learning channels and regression checks

**Accepted design**

Record provenance separately for direct corrections (`tier_0_owner`), budgeted teacher examples (`tier_1_teacher`), quarantined web inputs (`tier_2_sandbox_web`) and outputs from scripted tools (`tier_0_verifier`). Keep unverified web inputs inactive.

Evaluate retrieval, kernel cost, reusable procedures and regression checks separately. A proposed block must pass held-out checks before activation. Preserve the parent digest for rollback.

See the [module contracts](../../spec/MODULE-CONTRACTS.md) and [evaluation gates](../../spec/FALSIFICATION-GATES.md).
