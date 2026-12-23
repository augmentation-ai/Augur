# Augur design goals

Augur aims to run inference and task automation on local CPUs within a predictable memory budget. The project explores how to reuse verified corrections, reduce unnecessary computation and test whether a change helps on unseen tasks.

- Keep data local by default. Require authorization for exports or external actions.
- Compare proposed optimizations with a reproducible baseline. Report memory, speed and output quality separately.
- Separate synthetic calibration from hardware measurements. Record the input, settings and outcome for each evaluation.
- Make changes reversible. Keep unverified inputs out of active model state.

See the [roadmap](ROADMAP.md) and [architecture decisions](docs/adr/README.md).
