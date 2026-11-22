"""Qt bridge between the desktop console and the DIASTOLE pipeline.

The pipeline keeps running in its own threads; Qt only receives immutable
snapshots through signals.  Every control slot is safe to call from the GUI
thread and never performs inference itself.
"""

from __future__ import annotations

import threading
from typing import Any

from PyQt5.QtCore import QObject, QTimer, pyqtSignal, pyqtSlot

from diastole.config import RuntimeConfig
from diastole.connection import create_connection
from diastole.runtime.pipeline import Pipeline
from diastole.sensors.base import HeartRateSensor


class SessionController(QObject):
    """Owns one pipeline session and streams snapshots to the UI."""

    snapshotReady = pyqtSignal(dict)
    sessionFinished = pyqtSignal(dict)
    sessionFailed = pyqtSignal(str)
    sourceReady = pyqtSignal(str)
    sourceFailed = pyqtSignal(str)
    sourceBusy = pyqtSignal(bool)

    def __init__(
        self,
        config: RuntimeConfig,
        *,
        sensor: HeartRateSensor | None = None,
        mock: bool = False,
        use_reference: bool = True,
        style: str | None = None,
        source: str = "manual",
        garmin_address: str | None = None,
    ) -> None:
        super().__init__()
        self.config = config
        self._sensor = sensor
        self._mock = bool(mock)
        self._use_reference = bool(use_reference)
        self._style: str | None = style
        self._style_default_requested = False
        self._source = "garmin" if str(source).lower() == "garmin" else "manual"
        self._garmin_address = garmin_address
        self._scenario = config.scenario
        self._manual_bpm: float | None = None
        self._source_token = 0
        self._source_thread: threading.Thread | None = None
        self._pipeline: Pipeline | None = None
        self._thread: threading.Thread | None = None
        self._messages: list[str] = []
        self._timer = QTimer(self)
        self._timer.setInterval(100)
        self._timer.timeout.connect(self._emit_snapshot)

    # -- state -------------------------------------------------------------
    @property
    def pipeline(self) -> Pipeline | None:
        return self._pipeline

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    @property
    def paused(self) -> bool:
        return self._pipeline is not None and self._pipeline.paused

    @property
    def source(self) -> str:
        return self._source

    @property
    def messages(self) -> tuple[str, ...]:
        return tuple(self._messages)

    def log(self, message: Any) -> None:
        self._messages.append(str(message))
        del self._messages[:-60]

    # -- lifecycle ---------------------------------------------------------
    @pyqtSlot()
    def start(self) -> None:
        if self.running:
            return
        # remembered BPM/scenario survive a source change before the session exists
        if self._sensor is not None:
            if self._source == "manual" and hasattr(self._sensor, "set_scenario"):
                self._sensor.set_scenario(self._scenario)  # type: ignore[attr-defined]
            self._sensor.set_manual_bpm(
                self._manual_bpm if self._source == "manual" else None
            )
        try:
            self._pipeline = Pipeline(
                self.config,
                sensor=self._sensor,
                mock=self._mock,
                use_reference=self._use_reference,
                progress=self.log,
            )
        except Exception as exc:  # surfaced to the UI, not to the terminal
            self.sessionFailed.emit(f"{type(exc).__name__}: {exc}")
            return
        try:
            if self._style is not None:
                self._pipeline.set_style(self._style)
            elif self._style_default_requested:
                self._pipeline.reset_style()
        except Exception as exc:
            self.log(f"Style not applied: {exc}")
        self._thread = threading.Thread(
            target=self._run, name="diastole-gui-session", daemon=True
        )
        self._thread.start()
        self._timer.start()

    @pyqtSlot()
    def toggle_play_pause(self) -> None:
        """One transport control: start, then pause/resume the same session."""

        if not self.running:
            self.start()
            return
        pipeline = self._pipeline
        if pipeline is not None:
            pipeline.toggle_pause()

    # -- BPM input source --------------------------------------------------
    def set_source(self, source: str) -> None:
        """Switch the BPM input between the manual simulator and Garmin BLE."""

        key = "garmin" if str(source).strip().lower() in ("garmin", "bluetooth") else "manual"
        if key == "garmin":
            self._connect_garmin()
        else:
            self._use_manual()

    def _apply_sensor(self, sensor: HeartRateSensor, source: str) -> None:
        old = self._sensor
        previous_source = self._source
        self._sensor = sensor
        self._source = source
        pipeline = self._pipeline
        try:
            if pipeline is not None:
                pipeline.set_sensor(sensor)
            elif old is not None and old is not sensor:
                old.stop()
        except Exception:
            self._sensor = old
            self._source = previous_source
            raise

    def _use_manual(self) -> None:
        self._source_token += 1
        self.sourceBusy.emit(False)
        try:
            sensor = create_connection(
                "simulated", scenario=self._scenario, seed=int(self.config.seed or 0)
            )
            if self._manual_bpm is not None:
                sensor.set_manual_bpm(self._manual_bpm)
            self._apply_sensor(sensor, "manual")
        except Exception as exc:
            self.sourceFailed.emit(f"{type(exc).__name__}: {exc}")
            return
        self.sourceReady.emit("manual")

    def _connect_garmin(self) -> None:
        self._source_token += 1
        token = self._source_token
        try:
            sensor = create_connection("garmin", address=self._garmin_address)
        except Exception as exc:
            self.sourceFailed.emit(f"{type(exc).__name__}: {exc}")
            return
        self.sourceBusy.emit(True)
        thread = threading.Thread(
            target=self._connect_garmin_worker,
            args=(sensor, token),
            name="diastole-garmin-connect",
            daemon=True,
        )
        self._source_thread = thread
        thread.start()

    def _connect_garmin_worker(self, sensor: HeartRateSensor, token: int) -> None:
        message: str | None = None
        try:
            sensor.start()
            if not sensor.wait_until_ready(timeout=10.0):  # type: ignore[attr-defined]
                detail = getattr(sensor, "error", None)
                message = (
                    f"{detail} Check that the strap is on/nearby and that the "
                    "BLE address is correct."
                    if detail
                    else "Garmin heart-rate sensor did not connect. Check that the "
                    "strap is on/nearby and that the BLE address is correct."
                )
        except Exception as exc:
            message = f"{type(exc).__name__}: {exc}"

        if token != self._source_token:  # a newer choice won; discard this result
            sensor.stop()
            return
        if message is not None:
            sensor.stop()
            self.sourceBusy.emit(False)
            self.sourceFailed.emit(message)
            return
        try:
            self._apply_sensor(sensor, "garmin")
        except Exception as exc:
            sensor.stop()
            self.sourceBusy.emit(False)
            self.sourceFailed.emit(f"{type(exc).__name__}: {exc}")
            return
        self.sourceBusy.emit(False)
        self.sourceReady.emit("garmin")

    def _run(self) -> None:
        assert self._pipeline is not None
        try:
            report = self._pipeline.run(duration=self.config.duration, dashboard=None)
        except Exception as exc:
            self.sessionFailed.emit(f"{type(exc).__name__}: {exc}")
        else:
            self.sessionFinished.emit(report)

    @pyqtSlot()
    def stop(self) -> None:
        """Ask the session to stop without blocking the GUI thread."""

        pipeline = self._pipeline
        if pipeline is None:
            return
        threading.Thread(
            target=pipeline.stop, name="diastole-gui-stop", daemon=True
        ).start()

    @pyqtSlot()
    def stop_polling(self) -> None:
        self._timer.stop()

    def shutdown(self, timeout: float = 5.0) -> None:
        """Called when the window closes: stop acquisition and join the worker."""

        self._timer.stop()
        self._source_token += 1  # discard an in-flight connection result
        if self._pipeline is not None:
            self._pipeline.stop()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=timeout)

    @pyqtSlot()
    def _emit_snapshot(self) -> None:
        if self._pipeline is None:
            return
        try:
            self.snapshotReady.emit(self._pipeline.snapshot())
        except Exception:  # a snapshot must never take the UI down
            return

    # -- live controls -----------------------------------------------------
    @pyqtSlot(float)
    def set_bpm(self, bpm: float) -> None:
        self._manual_bpm = float(bpm)
        if self._pipeline is not None:
            self._pipeline.set_manual_bpm(self._manual_bpm)

    @pyqtSlot()
    def release_bpm(self) -> None:
        self._manual_bpm = None
        if self._pipeline is not None:
            self._pipeline.set_manual_bpm(None)

    @pyqtSlot(str)
    def set_scenario(self, scenario: str) -> None:
        self._scenario = str(scenario)
        if self._pipeline is not None:
            self._pipeline.set_scenario(self._scenario)

    @pyqtSlot(str)
    def set_style(self, style: str) -> None:
        """Remember the pad choice and apply it to the current/next session."""

        self._style = str(style)
        self._style_default_requested = False
        if self._pipeline is not None:
            self._pipeline.set_style(self._style)

    @pyqtSlot()
    def reset_style(self) -> None:
        """Leave every pad and return to the built-in style, live if running."""

        self._style = None
        self._style_default_requested = True
        if self._pipeline is not None:
            self._pipeline.reset_style()

    @pyqtSlot(float)
    def set_temperature(self, temperature: float) -> None:
        if self._pipeline is not None:
            self._pipeline.set_temperature(float(temperature))

    @pyqtSlot(float)
    def set_master_gain(self, gain: float) -> None:
        if self._pipeline is not None:
            self._pipeline.set_master_gain(float(gain))

    @pyqtSlot(float)
    def set_heartbeat_gain(self, gain: float) -> None:
        if self._pipeline is not None:
            self._pipeline.set_heartbeat_gain(float(gain))
