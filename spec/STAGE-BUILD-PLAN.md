# Proposed evaluation stages

The [evaluation criteria](FALSIFICATION-GATES.md) define targets. A stage requires evidence for its own workload and hardware.

## 0. Calibrate the evaluation code

Use positive and negative controls for each gate. Validate the output against the [receipt schema](schemas/falsification-receipt.schema.json). Synthetic fixtures carry `receipt_kind: "oracle_calibration"`. Subsequent stages require measurements with `receipt_kind: "stage_gate"`.

## 1. Measure inference

Measure memory use, decode throughput, retrieval, spatial reasoning and policy responses on x86-64 and ARM64. The memory limits are 8 GiB and 3 GiB respectively.

## 2. Evaluate updates

Keep unverified input in quarantine. Compare proposed updates with a frozen baseline and a shuffled control. Check retention before activating any new block.

## 3. Evaluate an independent inference model

Test a model without third-party static weights. Import prior context through a read-only interface and check for regressions on held-out tasks.

## 4. Test portability

Require a signed manifest and explicit owner approval for each destination. Reject modified transfers before writing state. Check restored hashes and repeat the hardware measurements.

## 5. Isolate proposed changes

Run candidates in a sandbox, retain rollback data and require explicit approval before applying a change.
