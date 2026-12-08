# Autonomous Drone Engine (ADE)

**Built from scratch. Designed for autonomy.**

ADE is an educational and research-oriented project for building an independent robotics simulation and exploration engine. The long-term goal is to study autonomous navigation and 3D mapping in simulated indoor environments without relying on existing robotics or physics engines.

## Project status

**v0.0.1 — Initialization.** The package structure, command-line entry point and smoke tests are available. Simulation, sensors, mapping, localization, exploration and flight dynamics are not yet implemented. This is not a flight-ready system.

## Design principles

- Implement core robotics algorithms independently from published mathematical methods.
- Use NumPy for numerical computation, PyOpenGL for rendering and GLFW for window management; use pytest for testing.
- Do not depend on AirSim, PyBullet, ROS, Gazebo, ExynAI SDK, or prebuilt SLAM and mapping engines.
- Separate the simulated ground truth from observations available to the agent. Ground truth is reserved for testing and explicit baseline experiments.
- Validate components in simulation with reproducible tests before considering any hardware integration.

## Getting started

Python 3.11 is required. From the repository root:

```bash
conda create -n ade python=3.11 -y
conda activate ade
python -m pip install -e ".[dev]"
python -m ade
python -m pytest
```

If the `ade` environment already exists, skip the creation command.

## Repository structure

```text
src/ade/         Python package
  core/          Mathematical foundations
  simulation/    Simulation environment
  physics/       Physics models
  sensors/       Virtual sensors
  localization/  Pose estimation
  mapping/       Spatial mapping
  slam/          SLAM
  exploration/   Exploration
  planning/      Path planning
  control/       Simulated control
  visualization/ Rendering
tests/          Automated tests
docs/           Technical documentation
examples/       Example programs
environments/   Environment definitions
benchmarks/     Performance measurements
experiments/    Reproducible experiments
```

## Roadmap

| Milestone | Scope | Status |
| --- | --- | --- |
| v0.0 | Project initialization | In progress |
| v0.1 | Mathematical foundations | Planned |
| v0.2 | 2D simulation | Planned |
| v0.3 | Virtual LiDAR | Planned |
| v0.4 | 2D occupancy mapping | Planned |
| v0.5 | 2D exploration and planning | Planned |
| v0.6 | 3D simulation and rendering | Planned |
| v0.7 | Simulated quadrotor dynamics | Planned |
| v0.8 | 3D mapping | Planned |
| v0.9 | Localization and SLAM | Planned |
| v1.0 | Integrated simulation research prototype | Planned |

## Development workflow

Work on feature branches, run tests locally, and open pull requests into `develop`. Stable releases are integrated into `main` after review.

## Scope

ADE is an independent project. It is not affiliated with Exyn Technologies and does not use its proprietary implementation. All current development is simulation-only.
