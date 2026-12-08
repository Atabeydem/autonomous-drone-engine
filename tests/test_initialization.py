"""Smoke tests for the project scaffold."""

import importlib

import pytest

from ade import __version__
from ade.__main__ import main


@pytest.mark.parametrize("module", [
    "core", "simulation", "physics", "sensors", "localization", "mapping",
    "slam", "exploration", "planning", "control", "visualization",
])
def test_module_import(module):
    assert importlib.import_module(f"ade.{module}") is not None


def test_version():
    assert __version__ == "0.0.1"


def test_cli_startup(capsys):
    assert main([]) == 0
    assert f"Autonomous Drone Engine v{__version__}" in capsys.readouterr().out


def test_cli_version(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["--version"])
    assert exc.value.code == 0
    assert capsys.readouterr().out.strip() == __version__
