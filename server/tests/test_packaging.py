"""Resource resolution shared by development runs and the packaged app."""

from __future__ import annotations

import sys

from diastole import config


def test_resource_root_defaults_to_the_source_repo(monkeypatch) -> None:
    monkeypatch.delenv("DIASTOLE_RESOURCE_ROOT", raising=False)
    monkeypatch.delattr(sys, "frozen", raising=False)
    assert config.resolve_resource_root() == config.DEV_REPO_ROOT


def test_resource_root_honours_an_explicit_override(monkeypatch, tmp_path) -> None:
    root = tmp_path / "portable-resources"
    monkeypatch.setenv("DIASTOLE_RESOURCE_ROOT", str(root))
    assert config.resolve_resource_root() == root.resolve()


def test_resource_root_finds_resources_beside_a_packaged_app(monkeypatch, tmp_path) -> None:
    executable = tmp_path / "Diastole.app" / "Contents" / "MacOS" / "Diastole"
    monkeypatch.delenv("DIASTOLE_RESOURCE_ROOT", raising=False)
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", str(executable))
    assert config.resolve_resource_root() == tmp_path
