"""Garmin heart-rate connection over Bluetooth Low Energy.

Adapted from the standalone ``src/hr/garmin_connection.py`` script.  The BLE
notification callback now feeds a thread-safe :class:`HeartRateSensor`, so the
generation loop consumes Garmin BPM through the exact same interface as the
simulated source.
"""

from __future__ import annotations

import asyncio
import os
import threading
import time
from typing import Any

from diastole.sensors.base import HeartRateSensor, PhysiologicalSample, SensorStatus

HEART_RATE_CHARACTERISTIC = "00002a37-0000-1000-8000-00805f9b34fb"
DEFAULT_GARMIN_ADDRESS = os.environ.get(
    "GARMIN_HEART_RATE_ADDRESS", "2D99C5CC-5633-6D36-47AF-EB7149B08322"
)
BPM_MIN = 30.0
BPM_MAX = 220.0


def parse_heart_rate(data: bytes | bytearray) -> float | None:
    """Decode one BLE Heart Rate Measurement payload into a BPM value."""

    if not data:
        return None
    flags = data[0]
    try:
        if flags & 0x01:
            bpm = int.from_bytes(data[1:3], byteorder="little")
        else:
            bpm = data[1]
    except (IndexError, TypeError):
        return None
    if BPM_MIN <= bpm <= BPM_MAX:
        return float(bpm)
    return None


def _bleak_client_class() -> Any:
    try:
        from bleak import BleakClient
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise RuntimeError(
            "bleak is required for '--connection garmin'; run 'uv sync' first"
        ) from exc
    return BleakClient


class GarminHeartRateSensor(HeartRateSensor):
    """A BLE Garmin chest strap exposed as a DIASTOLE heart-rate source."""

    def __init__(self, address: str = DEFAULT_GARMIN_ADDRESS, timeout: float = 10.0) -> None:
        super().__init__()
        self.address = address
        self.timeout = float(timeout)
        self._latest: PhysiologicalSample | None = None
        self._manual_bpm: float | None = None
        self._lock = threading.Lock()
        self._ready = threading.Event()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._error: str | None = None

    # -- HeartRateSensor interface ---------------------------------------
    def start(self) -> None:
        """Start the BLE acquisition thread (idempotent)."""

        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._ready.clear()
        self._error = None
        self._set_status(SensorStatus.CONNECTING)
        self._thread = threading.Thread(
            target=self._run_loop, name="diastole-garmin", daemon=True
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=5.0)
        self._thread = None
        self._ready.set()  # unblock a caller waiting for connection
        self._set_status(SensorStatus.DISCONNECTED)

    def read(self) -> PhysiologicalSample | None:
        with self._lock:
            if self._manual_bpm is not None:
                return PhysiologicalSample(
                    bpm=self._manual_bpm,
                    timestamp=time.monotonic(),
                    source="manual",
                    note="manual override",
                )
            return self._latest

    def set_manual_bpm(self, bpm: float | None) -> None:
        with self._lock:
            if bpm is not None:
                bpm = float(bpm)
                if not (BPM_MIN <= bpm <= BPM_MAX):
                    raise ValueError("Manual BPM must be between 30 and 220")
            self._manual_bpm = bpm

    # -- connection helpers ----------------------------------------------
    @property
    def error(self) -> str | None:
        return self._error

    @property
    def manual_bpm(self) -> float | None:
        with self._lock:
            return self._manual_bpm

    def wait_until_ready(self, timeout: float | None = None) -> bool:
        """Wait for the first notification subscription or a connection error."""

        self._ready.wait(self.timeout if timeout is None else timeout)
        return self.status is SensorStatus.CONNECTED

    def _on_notification(self, _sender: Any, data: bytes | bytearray) -> None:
        bpm = parse_heart_rate(data)
        if bpm is None:
            return
        with self._lock:
            self._latest = PhysiologicalSample(
                bpm=bpm,
                timestamp=time.monotonic(),
                valid=True,
                source="garmin",
                note=self.address,
            )

    async def _acquire(self) -> None:
        client_class = _bleak_client_class()
        async with client_class(self.address, timeout=self.timeout) as client:
            await client.start_notify(
                HEART_RATE_CHARACTERISTIC, self._on_notification
            )
            self._set_status(SensorStatus.CONNECTED)
            self._ready.set()
            while not self._stop_event.is_set():
                await asyncio.sleep(0.1)
            await client.stop_notify(HEART_RATE_CHARACTERISTIC)

    def _run_loop(self) -> None:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            loop.run_until_complete(self._acquire())
        except Exception as exc:  # surfaced by wait_until_ready() in the CLI
            self._error = f"{type(exc).__name__}: {exc}"
            self._set_status(SensorStatus.ERROR)
            self._ready.set()
        finally:
            try:
                loop.run_until_complete(loop.shutdown_asyncgens())
            finally:
                asyncio.set_event_loop(None)
                loop.close()
