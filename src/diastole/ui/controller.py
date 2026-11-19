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
from diastole.runtime.pipeline import Pipeline
from diastole.sensors.base import HeartRateSensor


class SessionController(QObject):
    """Owns one pipeline session and streams snapshots to the UI."""

    snapshotReady = pyqtSignal(dict)
    sessionFinished = pyqtSignal(dict)
    sessionFailed = pyqtSignal(str)

    def __init__(
        self,
        config: RuntimeConfig,
        *,
        sensor: HeartRateSensor | None = None,
        mock: bool = False,
        use_reference: bool = True,
        style: str | None = None,
    ) -> None:
        super().__init__()
        self.config = config
        self._sensor = sensor
        self._mock = bool(mock)
        self._use_reference = bool(use_reference)
        self._style: str | None = style
        self._pipeline: Pipeline | None = None
        self._thread: threading.Thread | None = None
        self._messages: list[str] = []
        self._timer = QTimer(self)
        self._timer.setInterval(60)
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
        if self._style is not None:
            try:
                self._pipeline.set_style(self._style)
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
        if self._pipeline is not None:
            self._pipeline.set_manual_bpm(float(bpm))

    @pyqtSlot()
    def release_bpm(self) -> None:
        if self._pipeline is not None:
            self._pipeline.set_manual_bpm(None)

    @pyqtSlot(str)
    def set_scenario(self, scenario: str) -> None:
        if self._pipeline is not None:
            self._pipeline.set_scenario(str(scenario))

    @pyqtSlot(str)
    def set_style(self, style: str) -> None:
        """Remember the pad choice and apply it to the current/next session."""

        self._style = str(style)
        if self._pipeline is not None:
            self._pipeline.set_style(self._style)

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
