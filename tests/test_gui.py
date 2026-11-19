"""Headless checks for the PyQt5 live console (no model, no audio device)."""

from __future__ import annotations

import dataclasses
import os
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest  # noqa: E402
from PyQt5.QtWidgets import QApplication  # noqa: E402

from diastole.config import ArrangementConfig, AudioConfig, RuntimeConfig  # noqa: E402
from diastole.runtime.pipeline import Pipeline  # noqa: E402
from diastole.sensors.base import StaticSensor  # noqa: E402
from diastole.ui import MainWindow, ScopeWidget  # noqa: E402


@pytest.fixture(scope="module")
def qt_app() -> QApplication:
    return QApplication.instance() or QApplication([])


def _config(duration: float = 1.0) -> RuntimeConfig:
    return RuntimeConfig(
        arrangement=ArrangementConfig(mode="legacy"),
        audio=AudioConfig(enabled=False, buffer_seconds=0.4, start_threshold_seconds=0.2),
        duration=duration,
        seed=3,
    )


def _pump(app: QApplication, seconds: float) -> None:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        app.processEvents()
        time.sleep(0.01)


def test_pipeline_live_controls(tmp_path) -> None:
    pipeline = Pipeline(
        _config(),
        mock=True,
        use_reference=False,
        sensor=StaticSensor(70),
        output_dir=tmp_path,
    )
    pipeline.set_temperature(1.7)
    pipeline.set_master_gain(0.42)
    snap = pipeline.snapshot()
    assert snap["temperature"] == pytest.approx(1.7)
    assert snap["master_gain"] == pytest.approx(0.42)
    assert pipeline.layers is not None
    assert pipeline.layers.mixer.gain_master.target == pytest.approx(0.42)
    with pytest.raises(ValueError, match="Temperature"):
        pipeline.set_temperature(9.0)


def test_window_builds_fullscreen(qt_app: QApplication) -> None:
    window = MainWindow(_config(), sensor=StaticSensor(70), mock=True, use_reference=False)
    window.showFullScreen()
    _pump(qt_app, 0.05)
    assert window.isFullScreen()
    assert window.bpm_slider.minimum() == 30
    assert window.temp_slider.maximum() == 250
    assert window.scope is not None
    window.close()


def test_scope_accepts_empty_and_real_frames(qt_app: QApplication) -> None:
    scope = ScopeWidget()
    scope.push({})
    assert scope._has_data is False
    scope.push(
        {
            "audio_viz": {
                "wave_left": [0.2] * 256,
                "wave_right": [-0.1] * 256,
                "spectrum": [0.5] * 64,
                "xy": [[0.2, -0.1]] * 256,
                "rms": 0.12,
                "peak": 0.4,
            }
        }
    )
    _pump(qt_app, 0.02)
    assert scope._has_data is True
    assert scope._viz["rms"] == pytest.approx(0.12)
    for mode in ("WAVE", "SPECTRUM", "PHASE", "ALL"):
        scope.set_mode(mode)
        assert scope._mode == mode


def test_scope_does_not_paint_a_solid_brush_over_traces(qt_app: QApplication) -> None:
    """The legend dots must not leave a brush that fills the whole widget."""

    scope = ScopeWidget()
    scope.resize(900, 300)
    scope.show()
    scope.push(
        {
            "audio_viz": {
                "wave_left": [0.2] * 256,
                "wave_right": [-0.1] * 256,
                "spectrum": [0.5] * 64,
                "xy": [[0.2, -0.1]] * 256,
                "rms": 0.12,
                "peak": 0.4,
            }
        }
    )
    _pump(qt_app, 0.05)
    image = scope.grab().toImage()
    solid_violet = sum(
        1
        for y in range(0, image.height(), 3)
        for x in range(0, image.width(), 3)
        if image.pixelColor(x, y).getRgb()[:3] == (140, 124, 255)
    )
    assert solid_violet < 20, "a leftover legend brush is filling the scope"


def test_run_gui_enters_qt_event_loop(
    qt_app: QApplication, monkeypatch: pytest.MonkeyPatch
) -> None:
    from diastole.ui import app as app_module

    calls: list[bool] = []
    monkeypatch.setattr(
        app_module.QApplication, "exec_", lambda self: calls.append(True) or 0
    )
    # Capture the deferred auto-start instead of leaving a stray timer behind.
    scheduled: list[object] = []
    monkeypatch.setattr(
        app_module.QTimer, "singleShot", lambda delay, fn: scheduled.append(fn)
    )
    code = app_module.run_gui(
        _config(), sensor=StaticSensor(70), mock=True, use_reference=False
    )
    assert code == 0
    assert calls
    assert len(scheduled) == 1, "the session must auto-start so the scope is alive on launch"


def test_gui_session_streams_snapshots_and_controls(
    qt_app: QApplication, tmp_path
) -> None:
    config = dataclasses.replace(_config(duration=0.8), output_dir=tmp_path)
    window = MainWindow(config, sensor=StaticSensor(70), mock=True, use_reference=False)
    reports: list[dict] = []
    window.controller.sessionFinished.connect(lambda report: reports.append(report))

    window.controller.start()
    _pump(qt_app, 3.0)

    assert reports, "the GUI session should finish and emit its report"
    assert window.bpm_big.text().strip() != "--.-"
    assert window._values["sensor"].text() == "CONNECTED"
    assert window.controller.running is False
    assert len(window.scope._viz.get("wave_left", [])) == 256
    assert len(window.scope._viz.get("spectrum", [])) == 64

    # Live controls keep working after the run: they act on the same pipeline.
    window.auto_bpm.setChecked(False)
    window.bpm_slider.setValue(140)
    window.temp_slider.setValue(165)
    window.volume_slider.setValue(37)
    _pump(qt_app, 0.05)
    pipeline = window.controller.pipeline
    assert pipeline is not None
    assert pipeline.sensor.manual_bpm == pytest.approx(140.0)
    assert pipeline.config.engine.temperature == pytest.approx(1.65)
    assert pipeline.config.mix.master_gain == pytest.approx(0.37)
    window.close()
