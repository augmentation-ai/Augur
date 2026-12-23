# ADR 0002 Retrieved matrices and CPU kernels

**Accepted design**

Compare three representations under a common block format. Track A adds low-rank updates `W_eff = W_spine + sum_k alpha_k * (A_k * B_k)`. Track B retrieves values by product keys. Track C uses ternary weights and lookup tables for frequently reused blocks.

Use normalized prediction error `rho_t = ||prediction_error_t||_2 / (sigma_baseline + eps)` to select updates. Compare local layer alignment and full-model baselines. Verify draft tokens against the target model and measure the cost of scripted tools separately. Evaluate the same serialized block on x86_64 and ARM64.

See the [module contracts](../../spec/MODULE-CONTRACTS.md) and [evaluation gates](../../spec/FALSIFICATION-GATES.md).
