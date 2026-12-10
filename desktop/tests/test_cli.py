"""The public CLI exposes only run/dev/rec."""

from __future__ import annotations

import pytest
from click.testing import CliRunner

from diastole_desktop.interface.cli import main


def test_cli_commands() -> None:
    assert set(main.commands) == {"run", "dev", "rec"}


@pytest.mark.parametrize("command", ["run", "dev", "rec"])
def test_command_help(command: str) -> None:
    result = CliRunner().invoke(main, [command, "--help"])
    assert result.exit_code == 0
    assert "Usage:" in result.output


def test_run_style_option(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, object] = {}

    def fake_execute(config: object, **kwargs: object) -> dict:
        captured["config"] = config
        return {}

    monkeypatch.setattr("diastole_desktop.interface.cli._execute", fake_execute)
    result = CliRunner().invoke(main, ["run", "--style", "rock", "--mock"])
    assert result.exit_code == 0
    assert captured["config"].reference.text_style == "rock"  # type: ignore[attr-defined]


def test_run_gui_flag_opens_qt_console(monkeypatch: pytest.MonkeyPatch) -> None:
    from diastole_desktop import ui

    seen: dict[str, object] = {}

    def fake_run_gui(config: object, **kwargs: object) -> int:
        seen.update(kwargs)
        return 0

    monkeypatch.setattr(ui, "run_gui", fake_run_gui)
    result = CliRunner().invoke(main, ["run", "--gui", "--mock"])
    assert result.exit_code == 0
    assert seen["mock"] is True
    assert seen["connection"] == "simulated"


def test_run_without_style_keeps_the_default() -> None:
    from diastole.config import ReferenceConfig
    from diastole_desktop.interface.cli import _build_config

    kwargs = dict(
        model="mrt2_small",
        scenario="rest",
        duration=1.0,
        out=None,
        mock=True,
        audio=False,
        prefill=False,
        buffer_seconds=0.4,
        seed=7,
        temperature=1.1,
        top_k=50,
        cfg_notes=2.0,
        cfg_musiccoca=3.0,
        cfg_drums=1.0,
    )
    default = _build_config(**kwargs)
    custom = _build_config(**kwargs, text_style="acoustic guitar ballad")
    assert default.reference.text_style == ReferenceConfig().text_style
    assert custom.reference.text_style == "acoustic guitar ballad"
