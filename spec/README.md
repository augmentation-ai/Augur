# Design specifications

The documents here describe proposed interfaces, invariants and evaluation targets. Check the [release notes](../RELEASE-NOTES-v0.4.0.md) for implemented features.

- [Module contracts](MODULE-CONTRACTS.md) define responsibilities and data flows.
- [Liquid FFN design](LIQUID-FFN-IMPRINTER.md) describes weight formats and alignment.
- [Stage plan](STAGE-BUILD-PLAN.md) separates calibration from hardware evaluation.
- [Evaluation gates](FALSIFICATION-GATES.md) define pass criteria and negative controls.
- [JSON schemas](schemas/) specify the serialized formats. Validate them with [the Stage 0 validator](../stage0/schema_validate.mjs).

## Calibration compatibility

Stage 0 stores the receipt digest from scripted tools in `scripted_tool_receipt_sha256`. Consolidation records the independent evaluation result in `anticircularity_passed`. Consumers of earlier field names need to update their parsers and regenerate calibration receipts. The Python helpers are in [scripted_stats.py](../stage0/scripted_stats.py).
