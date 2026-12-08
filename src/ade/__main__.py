"""Command-line entry point for the engine."""

import argparse

from ade import __version__


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Autonomous Drone Engine")
    parser.add_argument("--version", action="version", version=__version__)
    parser.parse_args(argv)
    print(f"Autonomous Drone Engine v{__version__}")
    print("Project initialized. Simulation engine is not implemented yet.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
