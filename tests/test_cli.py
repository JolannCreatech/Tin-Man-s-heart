"""The public CLI exposes only run/dev/rec."""

from __future__ import annotations

import pytest
from click.testing import CliRunner

from diastole.interface.cli import main


def test_cli_commands() -> None:
    assert set(main.commands) == {"run", "dev", "rec"}


@pytest.mark.parametrize("command", ["run", "dev", "rec"])
def test_command_help(command: str) -> None:
    result = CliRunner().invoke(main, [command, "--help"])
    assert result.exit_code == 0
    assert "Usage:" in result.output
