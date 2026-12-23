# Augur glossary

- **KV cache** stores attention keys and values so a model can reuse a prefix without recomputing it.
- **Liquid block** is a versioned set of weights or factors selected by a retrieval key.
- **Liquid matrix** is the proposed combination of a base transformation and retrieved blocks.
- **SEEKING** is a control signal for exploring novel or uncertain inputs. The affect labels in the schemas describe numerical signals.
- **Mind's Eye** is the design name for a visual scratchpad combining a scene graph and a rendered view.
- **Spine** denotes the shared model components that route inputs and combine retrieved blocks.
- **Recursive self-improvement (RSI)** groups proposals into four areas. Layer 1 addresses retrieval, layer 2 addresses execution cost, layer 3 covers reusable procedures and layer 4 checks for regressions before promotion.

The [specification](spec/README.md) distinguishes proposed behavior from calibration fixtures.
