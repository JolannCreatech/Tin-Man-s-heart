"""Headless checks for the PyQt5 live console (no model, no audio device)."""

from __future__ import annotations

import dataclasses
import os
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np  # noqa: E402
import pytest  # noqa: E402
from PyQt5.QtCore import QPoint, QRectF  # noqa: E402
from PyQt5.QtWidgets import QApplication, QPushButton  # noqa: E402

from diastole.config import (  # noqa: E402
    ArrangementConfig,
    AudioConfig,
    ReferenceConfig,
    RuntimeConfig,
)
from diastole.connection import GarminHeartRateSensor  # noqa: E402
from diastole.music.styles import DEFAULT_STYLE_LABEL, STYLE_BY_KEY  # noqa: E402
from diastole.runtime.pipeline import Pipeline  # noqa: E402
from diastole.sensors.base import SensorStatus, StaticSensor  # noqa: E402
from diastole.sensors.simulated import SimulatedHeartRateSensor  # noqa: E402
from diastole_desktop.ui import (  # noqa: E402
    DanceWidget,
    MainWindow,
    MusicTiming,
    dance_fbx,
)
from diastole_desktop.ui.controller import SessionController  # noqa: E402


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


def _wait_for(predicate, timeout: float = 3.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return False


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
    pipeline.set_heartbeat_gain(1.8)
    snap = pipeline.snapshot()
    assert snap["temperature"] == pytest.approx(1.7)
    assert snap["master_gain"] == pytest.approx(0.42)
    assert snap["heartbeat_gain"] == pytest.approx(1.8)
    assert pipeline.layers is not None
    assert pipeline.layers.mixer.gain_master.target == pytest.approx(0.42)
    assert pipeline.layers.mixer.gain_heart.target == pytest.approx(1.8)
    pipeline.set_heartbeat_gain(0.0)
    assert pipeline.config.mix.heartbeat_gain == pytest.approx(0.0)
    with pytest.raises(ValueError, match="Temperature"):
        pipeline.set_temperature(9.0)


def test_pipeline_pause_resume_keeps_session_state(tmp_path) -> None:
    """PAUSE must suspend the same session, not restart or reset it."""

    config = dataclasses.replace(_config(duration=None), output_dir=tmp_path)
    pipeline = Pipeline(
        config,
        mock=True,
        use_reference=False,
        sensor=StaticSensor(70),
        output_dir=tmp_path,
    )
    pipeline.start()
    try:
        assert _wait_for(lambda: pipeline.snapshot()["frames"] > 2)
        pipeline.set_paused(True)
        time.sleep(0.08)  # let any in-flight playback block settle
        frozen = pipeline.snapshot()
        frozen_frames_played = pipeline.player.frames_played
        frozen_ring = pipeline.ring.available
        assert pipeline.paused is True
        assert frozen["paused"] is True

        time.sleep(0.25)
        during = pipeline.snapshot()
        assert during["frames"] == frozen["frames"]
        assert during["notes_total"] == frozen["notes_total"]
        assert during["latest"]["t"] == frozen["latest"]["t"]
        assert pipeline.player.frames_played == frozen_frames_played
        assert pipeline.ring.available == frozen_ring

        pipeline.set_paused(False)
        assert pipeline.paused is False
        assert _wait_for(lambda: pipeline.snapshot()["frames"] > frozen["frames"])
        assert _wait_for(
            lambda: pipeline.player.frames_played > frozen_frames_played
        )
    finally:
        pipeline.stop()

    report = pipeline.load_report()
    assert report["session"]["frames"] > 2
    assert pipeline.paths.wav.exists()
    assert pipeline.paused is False


def test_pipeline_set_sensor_swaps_live_source(tmp_path) -> None:
    config = dataclasses.replace(_config(duration=None), output_dir=tmp_path)
    old = StaticSensor(60)
    pipeline = Pipeline(
        config,
        mock=True,
        use_reference=False,
        sensor=old,
        output_dir=tmp_path,
    )
    pipeline.start()
    try:
        assert _wait_for(lambda: pipeline.snapshot()["frames"] > 2)
        new = StaticSensor(150)
        pipeline.set_sensor(new)
        assert pipeline.sensor is new
        assert old.status is SensorStatus.DISCONNECTED
        assert new.status is SensorStatus.CONNECTED
        assert _wait_for(
            lambda: pipeline.snapshot()["latest"].get("bpm_raw", 0.0) > 100.0,
            timeout=4.0,
        )
    finally:
        pipeline.stop()


def test_pipeline_set_sensor_failure_keeps_old_source(tmp_path) -> None:
    config = dataclasses.replace(_config(duration=None), output_dir=tmp_path)
    old = StaticSensor(60)
    pipeline = Pipeline(
        config,
        mock=True,
        use_reference=False,
        sensor=old,
        output_dir=tmp_path,
    )
    pipeline.start()
    try:
        assert _wait_for(lambda: pipeline.snapshot()["frames"] > 2)

        class BrokenSensor(StaticSensor):
            def start(self) -> None:
                raise RuntimeError("sensor refused to start")

        broken = BrokenSensor(150)
        with pytest.raises(RuntimeError, match="refused"):
            pipeline.set_sensor(broken)
        assert pipeline.sensor is old
        assert old.status is SensorStatus.CONNECTED
    finally:
        pipeline.stop()


def test_pipeline_live_style_switch(tmp_path) -> None:
    pipeline = Pipeline(
        _config(),
        mock=True,
        use_reference=False,
        sensor=StaticSensor(70),
        output_dir=tmp_path,
    )
    pipeline.set_heartbeat_gain(1.6)
    pipeline.set_master_gain(0.55)
    before_mix = pipeline.config.mix
    preset = STYLE_BY_KEY["metal"]
    pipeline.set_style("metal")
    snap = pipeline.snapshot()
    assert snap["style"] == "Metal"
    assert snap["style_prompt"] == preset.prompt
    assert pipeline.config.reference.text_style == preset.prompt
    # A style pad must not touch the heartbeat or any mixer gain.
    assert pipeline.config.mix == before_mix
    assert snap["heartbeat_gain"] == pytest.approx(1.6)
    assert snap["master_gain"] == pytest.approx(0.55)
    assert pipeline.layers is not None
    assert pipeline.layers.style is preset
    assert pipeline.layers.mixer.gain_heart.target == pytest.approx(1.6)

    pipeline.reset_style()
    snap = pipeline.snapshot()
    assert snap["style"] == ReferenceConfig().text_style
    assert snap["style_prompt"] == ReferenceConfig().text_style
    assert pipeline.config.reference.text_style == ReferenceConfig().text_style
    assert pipeline._active_style is None
    assert pipeline.layers.style is None
    assert pipeline.config.mix == before_mix
    assert snap["heartbeat_gain"] == pytest.approx(1.6)
    assert snap["master_gain"] == pytest.approx(0.55)
    with pytest.raises(ValueError, match="Unknown style"):
        pipeline.set_style("disco")


def test_style_switch_replaces_generation_tokens(tmp_path) -> None:
    """The next generated frame must see the newly activated style tokens."""

    from diastole import config as cfg

    pipeline = Pipeline(
        _config(),
        mock=True,
        use_reference=False,
        sensor=StaticSensor(70),
        output_dir=tmp_path,
    )
    pipeline._style_prepared = True
    seen: list[str] = []

    def fake_activate(text: str, progress: object = None) -> np.ndarray:
        seen.append(text)
        pipeline.reference._style_tokens = np.full(
            (2, cfg.STYLE_TOKEN_COUNT), len(seen), dtype=np.int32
        )
        pipeline.reference._style_starts = np.array([0.0, 5.0])
        return pipeline.reference._style_tokens

    pipeline.reference.activate_style = fake_activate  # type: ignore[assignment]
    pipeline.set_style("techno")
    assert pipeline._style_tokens(0.0) == [1] * cfg.STYLE_TOKEN_COUNT
    pipeline.set_style("jazz")
    assert pipeline._style_tokens(0.0) == [2] * cfg.STYLE_TOKEN_COUNT
    assert seen == [STYLE_BY_KEY["techno"].prompt, STYLE_BY_KEY["jazz"].prompt]
    pipeline.reset_style()
    assert pipeline._style_tokens(0.0) == [3] * cfg.STYLE_TOKEN_COUNT
    assert seen[-1] == ReferenceConfig().text_style


def test_style_pads_are_left_of_the_visualizer_and_switch_the_pipeline(
    qt_app: QApplication,
) -> None:
    window = MainWindow(
        _config(), sensor=StaticSensor(70), mock=True, use_reference=False
    )
    labels = [button.text() for button in window.style_buttons.values()]
    assert labels == [
        "Techno",
        "Acoustic",
        "Rock",
        "RnB",
        "Pop",
        "Hip hop",
        "Jazz",
        "Metal",
    ]
    window.resize(1600, 950)
    window.show()
    _pump(qt_app, 0.05)
    pad_x = window.style_buttons["techno"].mapTo(window, QPoint(0, 0)).x()
    scope_x = window.scope.mapTo(window, QPoint(0, 0)).x()
    assert pad_x < scope_x, "the pads must sit to the left of the dance visualizer"

    window.style_buttons["jazz"].click()
    assert window.controller._style == "jazz"
    assert window._values["style"].text() == "Jazz"
    assert [key for key, b in window.style_buttons.items() if b.isChecked()] == ["jazz"]

    # Clicking the active pad again clears it back to the built-in default.
    window.style_buttons["jazz"].click()
    assert window.controller._style is None
    assert window.controller._style_default_requested is True
    assert window._active_style_key is None
    assert [key for key, b in window.style_buttons.items() if b.isChecked()] == []
    assert window._values["style"].text() == DEFAULT_STYLE_LABEL
    assert window.style_status.text() == f"ACTIVE  //  {DEFAULT_STYLE_LABEL.upper()}"
    window.close()


def test_controller_reset_before_start_uses_builtin_style(
    qt_app: QApplication, tmp_path
) -> None:
    base = _config(duration=0.4)
    reference = dataclasses.replace(base.reference, text_style="custom launch prompt")
    config = dataclasses.replace(base, reference=reference, output_dir=tmp_path)
    controller = SessionController(
        config, sensor=StaticSensor(70), mock=True, use_reference=False
    )

    controller.reset_style()
    controller.start()
    pipeline = controller.pipeline
    assert pipeline is not None
    assert pipeline.config.reference.text_style == ReferenceConfig().text_style
    controller.shutdown()


def test_window_builds_fullscreen(qt_app: QApplication) -> None:
    window = MainWindow(_config(), sensor=StaticSensor(70), mock=True, use_reference=False)
    window.showFullScreen()
    _pump(qt_app, 0.05)
    assert window.isFullScreen()
    assert window.bpm_slider.minimum() == 30
    assert window.temp_slider.maximum() == 250
    assert window.heartbeat_slider.maximum() == 200
    assert window.scope is not None
    assert window.play_pause_button.text() == "PLAY"
    assert not hasattr(window, "start_button")
    assert not hasattr(window, "stop_button")
    assert not hasattr(window, "status_label")
    assert "connection" not in window._values
    window.close()


def test_gui_uses_one_play_pause_control(
    qt_app: QApplication, tmp_path
) -> None:
    config = dataclasses.replace(_config(duration=None), output_dir=tmp_path)
    window = MainWindow(config, sensor=StaticSensor(70), mock=True, use_reference=False)

    window.play_pause_button.click()
    _pump(qt_app, 0.15)
    assert window.controller.running is True
    assert window.play_pause_button.text() == "PAUSE"

    window.play_pause_button.click()
    _pump(qt_app, 0.1)
    assert window.controller.paused is True
    assert window.play_pause_button.text() == "PLAY"

    window.play_pause_button.click()
    _pump(qt_app, 0.1)
    assert window.controller.paused is False
    assert window.play_pause_button.text() == "PAUSE"
    window.close()


def test_gui_input_selector_switches_manual_and_garmin(
    qt_app: QApplication, tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import diastole_desktop.ui.controller as controller_module

    class FakeGarmin(GarminHeartRateSensor):
        def start(self) -> None:
            self._set_status(SensorStatus.CONNECTED)
            self._ready.set()

        def wait_until_ready(self, timeout: float | None = None) -> bool:
            return True

        def stop(self) -> None:
            self._set_status(SensorStatus.DISCONNECTED)

    garmin = FakeGarmin(address="AA:BB")

    def fake_create(name: str, **kwargs: object) -> object:
        if name == "garmin":
            return garmin
        return SimulatedHeartRateSensor(
            scenario=str(kwargs.get("scenario", "rest")),
            seed=int(kwargs.get("seed", 0)),  # type: ignore[arg-type]
        )

    monkeypatch.setattr(controller_module, "create_connection", fake_create)
    config = dataclasses.replace(_config(duration=None), output_dir=tmp_path)
    window = MainWindow(config, sensor=StaticSensor(70), mock=True, use_reference=False)
    window.show()
    _pump(qt_app, 0.05)

    assert [window.source_combo.itemText(i) for i in range(window.source_combo.count())] == [
        "Manual",
        "Garmin",
    ]
    fullscreen = next(
        button
        for button in window.findChildren(QPushButton)
        if "FULLSCREEN" in button.text()
    )
    assert (
        window.source_combo.mapTo(window, QPoint(0, 0)).x()
        < fullscreen.mapTo(window, QPoint(0, 0)).x()
    ), "INPUT must sit just left of FULLSCREEN"

    window.play_pause_button.click()
    _pump(qt_app, 0.2)
    window.source_combo.setCurrentIndex(1)  # Garmin
    _pump(qt_app, 0.3)
    assert window.controller.source == "garmin"
    assert window.source_combo.currentData() == "garmin"
    assert window.controller.pipeline is not None
    assert window.controller.pipeline.sensor is garmin
    assert garmin.status is SensorStatus.CONNECTED

    window.source_combo.setCurrentIndex(0)  # Manual
    _pump(qt_app, 0.2)
    assert window.controller.source == "manual"
    assert window.source_combo.currentData() == "manual"
    assert window.scenario_combo.currentText() == "manual"
    assert window.auto_bpm.isChecked() is False
    assert garmin.status is SensorStatus.DISCONNECTED
    assert isinstance(window.controller.pipeline.sensor, SimulatedHeartRateSensor)
    assert window.controller.pipeline.sensor.manual_bpm == pytest.approx(
        float(window.bpm_slider.value())
    )
    window.close()


def test_gui_garmin_failure_reverts_to_manual(
    qt_app: QApplication, tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import diastole_desktop.ui.controller as controller_module

    class BrokenGarmin(GarminHeartRateSensor):
        def start(self) -> None:
            self._set_status(SensorStatus.CONNECTING)

        def wait_until_ready(self, timeout: float | None = None) -> bool:
            self._error = "BleakError: device not found"
            return False

        def stop(self) -> None:
            self._set_status(SensorStatus.DISCONNECTED)

    broken = BrokenGarmin()

    def fake_create(name: str, **kwargs: object) -> object:
        if name == "garmin":
            return broken
        return SimulatedHeartRateSensor(
            scenario=str(kwargs.get("scenario", "rest")),
            seed=int(kwargs.get("seed", 0)),  # type: ignore[arg-type]
        )

    monkeypatch.setattr(controller_module, "create_connection", fake_create)
    config = dataclasses.replace(_config(duration=None), output_dir=tmp_path)
    current = StaticSensor(70)
    window = MainWindow(config, sensor=current, mock=True, use_reference=False)
    window.show()
    window.play_pause_button.click()
    _pump(qt_app, 0.2)

    window.source_combo.setCurrentIndex(1)  # Garmin
    _pump(qt_app, 0.3)

    assert window.controller.source == "manual"
    assert window.source_combo.currentData() == "manual"
    assert "device not found" in window.error_label.text()
    assert window.controller.pipeline is not None
    assert window.controller.pipeline.sensor is current
    assert broken.status is SensorStatus.DISCONNECTED
    assert window.auto_bpm.isChecked() is False
    assert window.scenario_combo.currentText() == "manual"
    window.close()


def test_dance_widget_accepts_snapshots_without_audio(qt_app: QApplication) -> None:
    dance = DanceWidget()
    assert dance.clip is not None
    assert dance.clip.duration_ticks > 0
    assert dance.clip.ticks_per_second == 46_186_158_000
    assert dance.clip.duration_seconds == pytest.approx(15.27, abs=0.01)
    assert len(dance.clip.mesh.vertices) == 42_152, "the HMI character is the Tin Man"
    assert len(dance.clip.mesh.polygons) == 41_200
    assert dance.clip.bone_names[0] == "mixamorig:Hips"
    channels = next(iter(dance.clip.channels.values()))
    curve = next(iter(next(iter(channels.values())).values()))
    assert int(curve.times[1]) - int(curve.times[0]) == pytest.approx(
        46_186_158_000 / 30.0
    )
    names = dance.animation_names()
    assert len(names) == 2 and len(set(names)) == 2
    assert "Samba Dancing" in names
    assert dance.clip.name == names[0]
    assert np.allclose(
        dance.clip.pose(dance.clip.start_tick),
        dance.clip.pose(dance.clip.end_tick),
        atol=1e-3,
    ), "the imported clip must loop without a pose jump"

    dance.push({})
    assert dance.snapshot == {}
    dance.push(
        {
            "audio_viz": {
                "spectrum": [0.5] * 64,
                "rms": 0.12,
                "peak": 0.4,
            }
        }
    )
    _pump(qt_app, 0.02)
    assert dance.snapshot["audio_viz"]["rms"] == pytest.approx(0.12)
    assert not hasattr(dance, "set_mode"), "dance view should expose no mode options"
    dance.pause()


def test_dance_widget_advances_at_imported_fps(qt_app: QApplication) -> None:
    """Half a real second must consume half a second of FBX time."""

    dance = DanceWidget()
    clip = dance.clip
    assert clip is not None
    dance.pause()
    start = dance._tick

    class FakeElapsed:
        def nsecsElapsed(self) -> int:
            return 500_000_000

        def restart(self) -> None:
            pass

    dance._elapsed = FakeElapsed()  # type: ignore[assignment]
    dance._playing = True
    dance._advance()
    expected = clip.loop_tick(start + clip.ticks_per_second / 2)
    assert dance._tick == pytest.approx(expected)
    dance.pause()


def test_dance_widget_speed_follows_musical_tempo(qt_app: QApplication) -> None:
    """One loop spans the clip's configured beats at any mapped BPM."""

    for bpm in (50.0, 75.0, 180.0):
        dance = DanceWidget()
        dance.pause()
        clip = dance.clip
        assert clip is not None
        beats = dance.beats_per_loop()

        dance.push(
            {"music_clock": {"tempo_bpm": bpm, "beat": None, "paused": False}}
        )
        expected = clip.duration_seconds * bpm / (60.0 * beats)
        assert dance.speed() == pytest.approx(expected)
        assert dance.snapshot["music_clock"]["tempo_bpm"] == bpm
        dance.close()


def test_dance_widget_beat_clock_drives_motion_without_drift(
    qt_app: QApplication,
) -> None:
    """Absolute beat increments move the pose, even across tempo changes."""

    dance = DanceWidget()
    dance.pause()
    clip = dance.clip
    assert clip is not None
    beats = dance.beats_per_loop()

    dance.set_music_timing(MusicTiming(tempo_bpm=120.0, beat=10.0))
    start = dance._tick
    assert dance._tick == pytest.approx(start), "first sync must not jump"

    dance.set_music_timing(MusicTiming(tempo_bpm=120.0, beat=14.0))
    expected = start + 4.0 / beats * clip.duration_ticks
    assert dance._tick == pytest.approx(expected)

    before = dance._tick
    dance.set_music_timing(MusicTiming(tempo_bpm=180.0, beat=19.0))
    assert dance._tick == pytest.approx(before + 5.0 / beats * clip.duration_ticks)
    assert dance.speed() > 0

    synced_tick = dance._tick
    dance._playing = True
    dance._advance()
    assert dance._tick == pytest.approx(synced_tick), "the timer must not double-count"
    dance.close()


def test_dance_widget_smooths_tempo_changes(qt_app: QApplication) -> None:
    """A BPM jump eases in rather than snapping the playback rate."""

    dance = DanceWidget()
    dance.pause()
    clip = dance.clip
    assert clip is not None

    dance.set_music_timing(MusicTiming(tempo_bpm=60.0))
    before = dance.speed()
    target = clip.duration_seconds * 180.0 / (60.0 * dance.beats_per_loop())

    dance._last_tempo_update = time.monotonic() - 0.2
    dance.set_music_timing(MusicTiming(tempo_bpm=180.0))
    assert before < dance.speed() < target
    assert dance.speed() < before + 0.3 * (target - before)
    dance.close()


def test_dance_widget_holds_tempo_when_timing_is_missing_or_paused(
    qt_app: QApplication,
) -> None:
    """Missing BPM, pauses and clock restarts must not freeze or jump."""

    dance = DanceWidget()
    dance.pause()
    clip = dance.clip
    assert clip is not None
    beats = dance.beats_per_loop()

    dance.set_music_timing(MusicTiming(tempo_bpm=120.0, beat=1.0))
    start = dance._tick
    dance.set_music_timing(MusicTiming(tempo_bpm=None, beat=None))
    assert dance.speed() > 0, "the last good tempo must be held"

    dance.set_music_timing(MusicTiming(tempo_bpm=None, beat=1.0, paused=True))
    assert dance._tick == pytest.approx(start)

    class FakeElapsed:
        def nsecsElapsed(self) -> int:
            return 500_000_000

        def restart(self) -> None:
            pass

    dance._elapsed = FakeElapsed()  # type: ignore[assignment]
    dance._playing = True
    dance._advance()
    assert dance._tick == pytest.approx(start), "pause must hold the pose"

    dance.set_music_timing(MusicTiming(tempo_bpm=120.0, beat=1.0, paused=False))
    assert dance._tick == pytest.approx(start)
    dance.set_music_timing(MusicTiming(tempo_bpm=120.0, beat=3.0, paused=False))
    assert dance._tick == pytest.approx(start + 2.0 / beats * clip.duration_ticks)

    dance.set_music_timing(MusicTiming(tempo_bpm=120.0, beat=120.0))
    restarted = dance._tick
    dance.set_music_timing(MusicTiming(tempo_bpm=120.0, beat=2.0))
    assert dance._tick == pytest.approx(restarted), "a reset beat clock re-anchors"
    dance.close()


def test_dance_widget_throttles_when_audio_is_under_pressure(
    qt_app: QApplication,
) -> None:
    """The visualizer yields frame budget to the audio path when needed."""

    dance = DanceWidget()
    dance.pause()
    assert dance.frame_interval == 40

    dance.set_music_timing(MusicTiming(underruns=1))
    assert dance.frame_interval == 100

    # A low buffer keeps the visualizer throttled even without new underruns.
    dance._audio_pressure_until = 0.0
    dance._set_frame_interval(40)
    dance.set_music_timing(MusicTiming(buffer_fraction=0.1))
    assert dance.frame_interval == 100
    dance.close()


def test_dance_widget_adapts_interval_to_paint_cost(qt_app: QApplication) -> None:
    """Expensive frames lower visual FPS; cheap frames let it recover."""

    dance = DanceWidget()
    dance.pause()
    for _ in range(4):
        dance._adapt_frame_rate(30.0)
    assert dance.frame_interval > 40

    dance._audio_pressure_until = 0.0
    throttled = dance.frame_interval
    for _ in range(30):
        dance._adapt_frame_rate(3.0)
    assert dance.frame_interval < throttled
    assert dance.frame_interval >= 33
    dance.close()


def test_dance_widget_beat_sync_alternates_on_loop_boundary(
    qt_app: QApplication,
) -> None:
    """Beat-driven wraps use each clip's own beat relationship."""

    dance = DanceWidget()
    dance.pause()
    names = dance.animation_names()
    first = dance.clip
    assert first is not None
    beats = dance.beats_per_loop()

    dance.set_music_timing(MusicTiming(tempo_bpm=120.0, beat=0.0))
    dance.set_music_timing(MusicTiming(tempo_bpm=120.0, beat=beats))
    assert dance.clip is not None
    assert dance.clip.name == names[1]
    assert dance.beats_per_loop() == pytest.approx(31.0)

    dance.set_beats_per_loop(12.0)
    assert dance.beats_per_loop() == pytest.approx(12.0)
    assert dance.speed() == pytest.approx(
        dance.clip.duration_seconds * 120.0 / (60.0 * 12.0)
    )
    dance.close()


def test_dance_widget_alternates_between_clips(qt_app: QApplication) -> None:
    """A completed loop switches to the other dance and cycles back."""

    dance = DanceWidget()
    dance.pause()
    names = dance.animation_names()
    assert len(names) == 2
    assert dance.clip is not None

    seen = [dance.clip.name]
    for _ in range(4):
        assert dance.clip is not None
        dance._advance_by_ticks(dance.clip.duration_ticks)
        seen.append(dance.clip.name)
    assert seen == [names[0], names[1], names[0], names[1], names[0]]
    assert dance._tick == pytest.approx(dance.clip.start_tick)

    dance.set_animation(names[1])
    assert dance.clip.name == names[1]
    with pytest.raises(ValueError):
        dance.set_animation("unknown")


def test_dance_widget_with_one_clip_still_loops(qt_app: QApplication) -> None:
    """An explicitly supplied single clip must not freeze at its loop point."""

    snake = dance_fbx.load_default_clip()
    dance = DanceWidget(clip=snake)
    dance.pause()
    assert dance.animation_names() == (snake.name,)

    dance._advance_by_ticks(snake.duration_ticks + 10)
    assert dance.clip is snake
    assert dance._tick == pytest.approx(snake.start_tick + 10)


def test_dance_widget_uses_one_scale_for_every_clip(qt_app: QApplication) -> None:
    """Switching dances must not zoom the shared 3D model."""

    dance = DanceWidget()
    dance.pause()
    rect = QRectF(0.0, 0.0, 554.0, 540.0)

    scales = []
    for name in dance.animation_names():
        dance.set_animation(name)
        scales.append(dance._scale_for(rect))
    assert len(set(scales)) == 1

    bounds = [clip.bounds for clip in dance._clips]
    span_x = max(item[2] for item in bounds) - min(item[0] for item in bounds)
    span_y = max(item[3] for item in bounds) - min(item[1] for item in bounds)
    margin = max(18.0, min(rect.width(), rect.height()) * 0.09)
    expected = min(
        (rect.width() - 2 * margin) / span_x,
        (rect.height() - margin) / span_y,
    )
    assert scales[0] == pytest.approx(expected)


def test_dance_widget_paints_black_silhouette_on_coloured_background(
    qt_app: QApplication,
) -> None:
    """Every clip is a black silhouette over a light magenta/cyan/yellow wash."""

    dance = DanceWidget()
    dance.resize(640, 420)
    dance.show()
    for name in dance.animation_names():
        dance.set_animation(name)
        _pump(qt_app, 0.08)
        image = dance.grab().toImage()

        black = bottom_black = 0
        magenta = cyan = yellow = 0
        colours: set[tuple[int, int, int]] = set()
        for y in range(0, image.height(), 4):
            for x in range(0, image.width(), 4):
                red, green, blue = image.pixelColor(x, y).getRgb()[:3]
                colours.add((red, green, blue))
                if red < 20 and green < 20 and blue < 20:
                    black += 1
                    if y >= image.height() - 12:
                        bottom_black += 1
                elif red + green + blue > 90:
                    magenta += red > green + 12 and blue > green + 8
                    cyan += green > red + 8 and blue > red + 8
                    yellow += red > blue + 12 and green > blue + 12
        assert black > 40, f"{name}: the FBX character should be a solid silhouette"
        assert bottom_black > 0, f"{name}: feet should rest on the bottom edge"
        assert len(colours) > 8, f"{name}: the animated palette should be visible"
        assert magenta > 0 and cyan > 0 and yellow > 0, f"{name}: all three hues"
        corner = image.pixelColor(2, 2)
        assert sum(corner.getRgb()[:3]) / 3 > 150, f"{name}: panel must stay bright"
    dance.pause()
    dance.close()


def test_run_gui_enters_qt_event_loop(
    qt_app: QApplication, monkeypatch: pytest.MonkeyPatch
) -> None:
    from diastole_desktop.ui import app as app_module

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
    assert window.controller.running is False
    assert window.play_pause_button.text() == "PLAY"
    assert window.scope.clip is not None
    assert window.scope.clip.duration_ticks > 0

    # Live controls keep working after the run: they act on the same pipeline.
    window.auto_bpm.setChecked(False)
    window.bpm_slider.setValue(140)
    window.temp_slider.setValue(165)
    window.volume_slider.setValue(37)
    window.heartbeat_slider.setValue(180)
    _pump(qt_app, 0.05)
    pipeline = window.controller.pipeline
    assert pipeline is not None
    assert pipeline.sensor.manual_bpm == pytest.approx(140.0)
    assert pipeline.config.engine.temperature == pytest.approx(1.65)
    assert pipeline.config.mix.master_gain == pytest.approx(0.37)
    assert pipeline.config.mix.heartbeat_gain == pytest.approx(1.8)
    assert pipeline.layers is not None
    assert pipeline.layers.mixer.gain_heart.target == pytest.approx(1.8)

    clock = pipeline.snapshot()["music_clock"]
    assert clock["tempo_bpm"] > 0
    assert clock["beat"] is not None
    assert clock["paused"] is False

    window.style_buttons["rock"].click()
    _pump(qt_app, 0.05)
    assert pipeline.config.reference.text_style == STYLE_BY_KEY["rock"].prompt
    assert window._values["style"].text() == "Rock"
    # The heartbeat stays where the user put it and follows BPM, not the style.
    assert pipeline.config.mix.heartbeat_gain == pytest.approx(1.8)
    assert pipeline.config.mix.master_gain == pytest.approx(0.37)

    # Clicking Rock again returns the live session to the built-in style.
    window.style_buttons["rock"].click()
    _pump(qt_app, 0.05)
    assert pipeline.config.reference.text_style == ReferenceConfig().text_style
    assert pipeline._active_style is None
    assert pipeline.layers is not None
    assert pipeline.layers.style is None
    assert window._values["style"].text() == DEFAULT_STYLE_LABEL
    assert pipeline.config.mix.heartbeat_gain == pytest.approx(1.8)
    assert pipeline.config.mix.master_gain == pytest.approx(0.37)
    window.close()
