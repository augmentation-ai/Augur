# Augur roadmap

The [release notes](RELEASE-NOTES-v0.4.0.md) describe the available executables. The stages below are research goals. A passing calibration run alone cannot establish that a stage meets its hardware or quality targets.

| Stage | Evaluation goal |
| --- | --- |
| 0 | Check that the evaluation harness accepts positive controls and rejects negative controls. |
| 1 | Compare CPU kernels, retrieval and spatial reasoning against fixed baselines. |
| 2 | Test whether verified updates improve the next turn on held-out tasks. |
| 3 | Evaluate replacement routing components and read-only state import. |
| 4 | Verify signed, encrypted state transfers and test CPU and memory targets on both architectures. |
| 5 | Evaluate proposed changes in isolation and require explicit approval before activation. |

See the [stage plan](spec/STAGE-BUILD-PLAN.md) and [evaluation criteria](spec/FALSIFICATION-GATES.md).
