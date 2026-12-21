# Changelog

## [0.4.0] - 2026-12-21

- Added `augur-neuron-index` and the `neuron_refresh` workflow for building sparse indexes from routing traces.
- Added a router turn planner that checks a replacement heatmap before switching to it. The old file descriptor stays open during replacement.
- Added optional lossy Q8 KV storage, SIMD kernels for sparse feed-forward layers and shortlist-based early exits to the dense Gemma 4 engine.
- Added coalesced page prefetch hints and trace export for mixture-of-experts inference.
- Updated the preship script to check directory access and NOTICE attribution.

## [0.3.0] - 2026-12-21

- Added multi-weight routing, mid-turn steering, progress records, outreach controls and HTTP status endpoints to the agent.
- Added four-tier HTTP and SSE routing with failover.
- Updated the inference engines to stop work on client disconnect.
- Added release checks, Stage 0 schema validation and a benchmark for streaming and steering.
- Included the Apache 2.0 license and company attribution.
