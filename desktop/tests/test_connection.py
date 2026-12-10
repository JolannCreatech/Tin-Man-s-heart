"""External heart-rate connections (no Bluetooth hardware needed)."""

from __future__ import annotations

import pytest
from click.testing import CliRunner

from diastole.config import ArrangementConfig, AudioConfig, RuntimeConfig
from diastole.connection import (
    GarminHeartRateSensor,
    create_connection,
    parse_heart_rate,
)
from diastole_desktop.interface.cli import main
from diastole.runtime.pipeline import Pipeline
from diastole.sensors.base import SensorStatus
from diastole.sensors.simulated import SimulatedHeartRateSensor


def test_parse_heart_rate_payloads() -> None:
    assert parse_heart_rate(bytes([0, 75])) == 75.0  # 8-bit
    assert parse_heart_rate(bytes([1, 0xB4, 0x00])) == 180.0  # 16-bit little-endian
    assert parse_heart_rate(bytes([0])) is None
    assert parse_heart_rate(bytes([0, 5])) is None  # outside 30..220
    assert parse_heart_rate(b"") is None


def test_create_connection() -> None:
    assert isinstance(create_connection("simulated"), SimulatedHeartRateSensor)
    garmin = create_connection("garmin", address="AA:BB", timeout=3.0)
    assert isinstance(garmin, GarminHeartRateSensor)
    assert garmin.address == "AA:BB"
    assert garmin.timeout == 3.0
    with pytest.raises(ValueError, match="Unknown connection"):
        create_connection("unknown")


def test_garmin_connection_lifecycle_with_fake_bleak(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from diastole.connection import garmin as garmin_module

    class FakeBleakClient:
        instances: list["FakeBleakClient"] = []

        def __init__(self, address: str, timeout: float | None = None) -> None:
            self.address = address
            self.timeout = timeout
            self.stopped = False
            self.disconnected = False
            self.instances.append(self)

        async def __aenter__(self) -> "FakeBleakClient":
            return self

        async def __aexit__(self, *_exc: object) -> bool:
            self.disconnected = True
            return False

        async def start_notify(self, characteristic: str, callback: object) -> None:
            assert characteristic == garmin_module.HEART_RATE_CHARACTERISTIC
            callback(None, bytes([0, 92]))  # type: ignore[operator]

        async def stop_notify(self, characteristic: str) -> None:
            self.stopped = True

    monkeypatch.setattr(garmin_module, "_bleak_client_class", lambda: FakeBleakClient)
    sensor = GarminHeartRateSensor(address="AA:BB")
    sensor.start()
    assert sensor.wait_until_ready(timeout=2.0) is True
    assert sensor.status is SensorStatus.CONNECTED
    sample = sensor.read()
    assert sample is not None and sample.bpm == 92.0

    sensor.stop()
    assert sensor.status is SensorStatus.DISCONNECTED
    assert FakeBleakClient.instances
    assert FakeBleakClient.instances[0].stopped
    assert FakeBleakClient.instances[0].disconnected


def test_garmin_sample_and_manual_override() -> None:
    sensor = GarminHeartRateSensor()
    sensor._on_notification(None, bytes([0, 88]))
    sample = sensor.read()
    assert sample is not None
    assert sample.bpm == 88.0
    assert sample.source == "garmin"

    sensor.set_manual_bpm(140)
    assert sensor.read() is not None and sensor.read().bpm == 140.0
    sensor.set_manual_bpm(None)
    assert sensor.read() is not None and sensor.read().bpm == 88.0


def test_cli_garmin_connection_is_passed_to_pipeline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: dict[str, object] = {}

    class FakeGarmin(GarminHeartRateSensor):
        def start(self) -> None:
            seen["started"] = True
            self._set_status(SensorStatus.CONNECTED)
            self._ready.set()

        def wait_until_ready(self, timeout: float | None = None) -> bool:
            return True

        def stop(self) -> None:
            seen["stopped"] = True

    connected = FakeGarmin()
    monkeypatch.setattr(
        "diastole_desktop.interface.cli.create_connection", lambda name, **kw: connected
    )

    def fake_execute(config: object, **kwargs: object) -> dict:
        seen["sensor"] = kwargs["sensor"]
        return {}

    monkeypatch.setattr("diastole_desktop.interface.cli._execute", fake_execute)
    result = CliRunner().invoke(main, ["run", "--connection", "garmin"])
    assert result.exit_code == 0
    assert seen["sensor"] is connected
    assert seen["started"] is True

    # Without the option the simulated source is used, as before.
    seen.clear()
    monkeypatch.setattr(
        "diastole_desktop.interface.cli.create_connection",
        lambda name, **kw: SimulatedHeartRateSensor(),
    )
    result = CliRunner().invoke(main, ["run", "--mock"])
    assert result.exit_code == 0
    assert isinstance(seen["sensor"], SimulatedHeartRateSensor)


def test_cli_garmin_connection_failure_is_reported(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class BrokenGarmin(GarminHeartRateSensor):
        def start(self) -> None:
            return

        def wait_until_ready(self, timeout: float | None = None) -> bool:
            self._error = "BleakError: device not found"
            return False

        def stop(self) -> None:
            return

    monkeypatch.setattr(
        "diastole_desktop.interface.cli.create_connection", lambda name, **kw: BrokenGarmin()
    )
    result = CliRunner().invoke(main, ["run", "--connection", "garmin"])
    assert result.exit_code != 0
    assert "device not found" in result.output


def test_pipeline_driven_by_garmin_bpm(tmp_path) -> None:
    """A BLE-style reading reaches the processor and therefore the music."""

    sensor = GarminHeartRateSensor()
    sensor._on_notification(None, bytes([0, 150]))
    config = RuntimeConfig(
        arrangement=ArrangementConfig(mode="legacy"),
        audio=AudioConfig(enabled=False, buffer_seconds=0.4, start_threshold_seconds=0.2),
        duration=1.0,
        seed=3,
    )
    pipeline = Pipeline(
        config,
        mock=True,
        use_reference=False,
        sensor=sensor,
        session_name="garmin_test",
        output_dir=tmp_path,
    )
    report = pipeline.run(duration=1.0)
    assert report["bpm"]["min"] >= 145.0
    assert report["bpm"]["max"] <= 155.0
