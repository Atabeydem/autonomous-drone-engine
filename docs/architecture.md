# Architecture

This document describes planned boundaries, not implemented features.

The simulation owns the ground-truth environment. Virtual sensors produce observations, which are consumed by localization and mapping. Exploration and planning use estimated state and maps, not hidden ground-truth geometry. The controller applies simulated commands. Visualization reads state without altering simulation logic.

Use SI units, explicit coordinate frames and deterministic seeds where appropriate. Document interfaces and numerical tolerances alongside their tests.
