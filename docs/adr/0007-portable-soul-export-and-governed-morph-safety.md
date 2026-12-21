# ADR 0007 State export and change approval

**Accepted design**

Export a versioned bundle with component digests, authenticated encryption and a signed manifest. Keep key material outside the bundle. Verify the destination allowlist and explicit approval before importing state.

Build proposed architecture changes in isolation. Require the evaluation receipt, integrity checks and human authorization before promotion. Reject missing or inconsistent evidence.

See the [module contracts](../../spec/MODULE-CONTRACTS.md) and [evaluation gates](../../spec/FALSIFICATION-GATES.md).
