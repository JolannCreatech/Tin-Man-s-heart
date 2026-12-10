"""Fullscreen desktop console for a live DIASTOLE session."""

from __future__ import annotations

from PyQt5.QtCore import Qt, pyqtSlot
from PyQt5.QtGui import QKeySequence
from PyQt5.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QProgressBar,
    QPushButton,
    QShortcut,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from diastole.config import RuntimeConfig
from diastole.music.styles import (
    DEFAULT_STYLE_LABEL,
    STYLE_BY_KEY,
    STYLE_PRESETS,
    style_for_prompt,
)
from diastole.sensors.base import HeartRateSensor
from diastole.sensors.simulated import SCENARIOS

from .controller import SessionController
from .dance import DanceWidget

CYAN = "#38E8FF"
LIME = "#B6FF3C"
PINK = "#FF4FD8"
AMBER = "#FFB84D"
VIOLET = "#8C7CFF"
RED = "#FF5E7E"
MINT = "#5FD0A0"
ORANGE = "#FF9E64"
MUTED = "#7E9BB8"
PAD_ACCENTS = (CYAN, LIME, PINK, AMBER, VIOLET, MINT, ORANGE, RED)


def _panel(title: str, accent: str) -> QGroupBox:
    box = QGroupBox(title)
    box.setObjectName("panel")
    box.setStyleSheet(
        f"QGroupBox#panel {{ border: 1px solid {accent}66; border-radius: 10px; "
        f"margin-top: 12px; padding: 12px 10px 8px 10px; }}"
        f"QGroupBox#panel::title {{ color: {accent}; font-size: 12px; "
        f"font-weight: bold; letter-spacing: 1px; }}"
    )
    return box


def _card(title: str, accent: str = CYAN, big: bool = False) -> tuple[QFrame, QLabel]:
    frame = QFrame()
    frame.setObjectName("card")
    frame.setStyleSheet(
        "QFrame#card { background: #0D1728; border: 1px solid #1D3552; "
        "border-radius: 8px; }"
    )
    layout = QVBoxLayout(frame)
    layout.setContentsMargins(10, 8, 10, 8)
    layout.setSpacing(2)
    caption = QLabel(title)
    caption.setStyleSheet(f"color: {MUTED}; font-size: 10px; letter-spacing: 1px;")
    value = QLabel("--")
    value.setStyleSheet(
        f"color: {accent}; font-size: {'34px' if big else '18px'}; font-weight: bold;"
    )
    layout.addWidget(caption)
    layout.addWidget(value)
    return frame, value


def _bar(accent: str) -> QProgressBar:
    bar = QProgressBar()
    bar.setRange(0, 1000)
    bar.setValue(0)
    bar.setTextVisible(False)
    bar.setFixedHeight(10)
    bar.setStyleSheet(
        f"QProgressBar {{ background: #122038; border-radius: 5px; }}"
        f"QProgressBar::chunk {{ background: {accent}; border-radius: 5px; }}"
    )
    return bar


def _bar_row(label: str, accent: str) -> tuple[QWidget, QProgressBar, QLabel]:
    row = QWidget()
    layout = QHBoxLayout(row)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(8)
    caption = QLabel(label)
    caption.setFixedWidth(95)
    caption.setStyleSheet(f"color: {MUTED}; font-size: 11px;")
    bar = _bar(accent)
    value = QLabel("0.00")
    value.setFixedWidth(44)
    value.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
    value.setStyleSheet(f"color: {accent}; font-size: 11px;")
    layout.addWidget(caption)
    layout.addWidget(bar, 1)
    layout.addWidget(value)
    return row, bar, value


def _transport_style(accent: str) -> str:
    return (
        f"QPushButton#play_pause {{ background: {accent}; color: #07101C; "
        "font-weight: bold; font-size: 14px; letter-spacing: 2px; "
        "border: none; border-radius: 6px; padding: 11px 12px; }"
    )


class MainWindow(QMainWindow):
    """One window, one session, every dashboard metric visible at a glance."""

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
        self.setWindowTitle("DIASTOLE — Live Console")
        self._config = config
        self._values: dict[str, QLabel] = {}
        self._bars: dict[str, QProgressBar] = {}
        self._bar_values: dict[str, QLabel] = {}
        self._updating_sliders = False
        self._active_source = "garmin" if str(source).lower() == "garmin" else "manual"
        self._source_error = ""
        initial_style = style_for_prompt(style)
        self._active_style_key = initial_style.key if initial_style else None
        self._style_label = (
            initial_style.label
            if initial_style
            else (DEFAULT_STYLE_LABEL if not style else style)
        )
        self.controller = SessionController(
            config,
            sensor=sensor,
            mock=mock,
            use_reference=use_reference,
            style=self._active_style_key,
            source=self._active_source,
            garmin_address=garmin_address,
        )

        self._build_ui()
        self._wire()

    # -- construction ------------------------------------------------------
    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(14, 10, 14, 12)
        root.setSpacing(10)

        root.addLayout(self._build_header())

        grid = QGridLayout()
        grid.setColumnStretch(0, 4)
        grid.setColumnStretch(1, 5)
        grid.setColumnStretch(2, 4)
        grid.setRowStretch(0, 3)
        grid.setRowStretch(1, 2)

        # Performance pads on the left, the dance silhouette in the centre.
        grid.addWidget(self._build_style_pad(), 0, 0)
        self.dance = DanceWidget()
        self.scope = self.dance  # keep the existing snapshot wiring intact
        scope_panel = _panel("DANCE // LOOPING MOTION", CYAN)
        scope_layout = QVBoxLayout(scope_panel)
        scope_layout.setContentsMargins(6, 6, 6, 4)
        scope_layout.addLayout(self._build_scope_status())
        scope_layout.addWidget(self.scope, 1)
        grid.addWidget(scope_panel, 0, 1)
        grid.addWidget(self._build_controls(), 0, 2)
        grid.addWidget(self._build_heart_panel(), 1, 0)
        grid.addWidget(self._build_music_panel(), 1, 1)
        grid.addWidget(self._build_engine_panel(), 1, 2)
        root.addLayout(grid, 1)

    def _build_style_pad(self) -> QGroupBox:
        """Eight checkable pads; clicking the active pad clears it."""

        panel = _panel("PERFORMANCE PAD // STYLE", VIOLET)
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(6, 6, 6, 4)
        layout.setSpacing(6)

        self.style_status = QLabel(f"ACTIVE  //  {self._style_label.upper()}")
        self.style_status.setStyleSheet(
            f"color: {VIOLET}; font-size: 11px; font-weight: bold; letter-spacing: 1px;"
        )
        layout.addWidget(self.style_status)

        pads = QGridLayout()
        pads.setSpacing(6)
        self.style_buttons: dict[str, QPushButton] = {}
        for index, (preset, accent) in enumerate(zip(STYLE_PRESETS, PAD_ACCENTS)):
            button = QPushButton(preset.label)
            button.setObjectName("style_pad")
            button.setCheckable(True)
            button.setChecked(preset.key == self._active_style_key)
            button.setMinimumHeight(74)
            button.setStyleSheet(
                f"QPushButton#style_pad {{ background: #101F34; color: #D9E8F7; "
                f"border: 1px solid {accent}66; border-radius: 8px; "
                "font-size: 15px; font-weight: bold; }"
                f"QPushButton#style_pad:hover {{ border: 2px solid {accent}; }}"
                f"QPushButton#style_pad:checked {{ background: {accent}; "
                f"color: #07101C; border: 1px solid {accent}; }}"
            )
            button.clicked.connect(
                lambda _checked, key=preset.key: self._on_style_pad(key)
            )
            self.style_buttons[preset.key] = button
            pads.addWidget(button, index // 2, index % 2)
        layout.addLayout(pads, 1)
        return panel

    def _on_style_pad(self, key: str) -> None:
        """Select a pad, or clear it when the active pad is clicked again."""

        if key == self._active_style_key:
            self._clear_style_pad()
            return

        for name, button in self.style_buttons.items():
            button.setChecked(name == key)
        preset = STYLE_BY_KEY[key]
        self._active_style_key = key
        self._style_label = preset.label
        self.style_status.setText(f"ACTIVE  //  {preset.label.upper()}")
        self._values["style"].setText(preset.label)
        self.controller.set_style(key)

    def _clear_style_pad(self) -> None:
        """Return the performance pad to the built-in default style."""

        for button in self.style_buttons.values():
            button.setChecked(False)
        self._active_style_key = None
        self._style_label = DEFAULT_STYLE_LABEL
        self.style_status.setText(f"ACTIVE  //  {DEFAULT_STYLE_LABEL.upper()}")
        self._values["style"].setText(DEFAULT_STYLE_LABEL)
        self.controller.reset_style()

    def _build_scope_status(self) -> QHBoxLayout:
        row = QHBoxLayout()
        row.setSpacing(5)
        self.viz_label = QLabel(f"CLIP // {self.dance.clip_name.upper()}")
        self.viz_label.setStyleSheet(f"color: {MUTED}; font-size: 10px;")
        self.dance.clipChanged.connect(
            lambda name: self.viz_label.setText(f"CLIP // {name.upper()}")
        )
        row.addStretch(1)
        row.addWidget(self.viz_label)
        return row

    def _build_header(self) -> QHBoxLayout:
        header = QHBoxLayout()
        header.setSpacing(12)
        title = QLabel("DIASTOLE")
        title.setStyleSheet(
            f"color: {CYAN}; font-size: 28px; font-weight: bold; letter-spacing: 6px;"
        )
        subtitle = QLabel("HEART-CONDITIONED MUSIC  //  MAGENTA REALTIME 2")
        subtitle.setStyleSheet(f"color: {MUTED}; font-size: 11px; letter-spacing: 2px;")
        self.clock_label = QLabel("00:00")
        self.clock_label.setStyleSheet(f"color: {MUTED}; font-size: 12px;")

        input_label = QLabel("INPUT")
        input_label.setStyleSheet(
            f"color: {MUTED}; font-size: 10px; letter-spacing: 2px;"
        )
        self.source_combo = QComboBox()
        self.source_combo.setObjectName("source")
        self.source_combo.addItem("Manual", "manual")
        self.source_combo.addItem("Garmin", "garmin")
        self.source_combo.setCurrentIndex(
            1 if self._active_source == "garmin" else 0
        )
        self.source_combo.setToolTip("Heart-rate input: manual BPM or Garmin BLE")

        fullscreen = QPushButton("FULLSCREEN  F")
        fullscreen.clicked.connect(self._toggle_fullscreen)
        quit_button = QPushButton("QUIT  Q")
        quit_button.clicked.connect(self.close)

        header.addWidget(title)
        header.addWidget(subtitle)
        header.addStretch(1)
        header.addWidget(self.clock_label)
        header.addWidget(input_label)
        header.addWidget(self.source_combo)
        header.addWidget(fullscreen)
        header.addWidget(quit_button)
        return header

    def _build_controls(self) -> QGroupBox:
        panel = _panel("CONTROL DECK // LIVE PATCH", PINK)
        layout = QVBoxLayout(panel)
        layout.setSpacing(9)

        bpm_title = QLabel("HEART DRIVE  (BPM)")
        bpm_title.setStyleSheet(f"color: {MUTED}; font-size: 10px; letter-spacing: 2px;")
        self.bpm_big = QLabel("--.-")
        self.bpm_big.setAlignment(Qt.AlignCenter)
        self.bpm_big.setStyleSheet(
            f"color: {LIME}; font-size: 58px; font-weight: bold; letter-spacing: -2px;"
        )
        layout.addWidget(bpm_title)
        layout.addWidget(self.bpm_big)

        self.bpm_slider = QSlider(Qt.Horizontal)
        self.bpm_slider.setRange(30, 220)
        self.bpm_slider.setValue(70)
        self.bpm_slider.setSingleStep(1)
        self.bpm_slider.setPageStep(10)
        self._add_slider(layout, "MANUAL BPM", self.bpm_slider, LIME, "bpm_manual")

        self.auto_bpm = QCheckBox("AUTO — follow the sensor")
        self.auto_bpm.setChecked(True)
        self.auto_bpm.setStyleSheet(f"color: {MUTED}; font-size: 11px;")
        layout.addWidget(self.auto_bpm)

        self.temp_slider = QSlider(Qt.Horizontal)
        self.temp_slider.setRange(5, 250)
        self.temp_slider.setValue(round(self._config.engine.temperature * 100))
        self._add_slider(
            layout, "MODEL TEMPERATURE", self.temp_slider, PINK, "temperature"
        )

        self.volume_slider = QSlider(Qt.Horizontal)
        self.volume_slider.setRange(0, 100)
        self.volume_slider.setValue(
            round(self._config.mix.master_gain * 100)
        )
        self._add_slider(layout, "MASTER GAIN", self.volume_slider, AMBER, "volume")

        self.heartbeat_slider = QSlider(Qt.Horizontal)
        self.heartbeat_slider.setRange(0, 200)
        self.heartbeat_slider.setValue(
            round(self._config.mix.heartbeat_gain * 100)
        )
        self.heartbeat_slider.setToolTip("Heartbeat thump level (boum boum boum)")
        self._add_slider(
            layout, "BOUM // HEART", self.heartbeat_slider, RED, "heartbeat_gain"
        )

        scenario_row = QHBoxLayout()
        scenario_label = QLabel("SCENARIO")
        scenario_label.setFixedWidth(95)
        scenario_label.setStyleSheet(f"color: {MUTED}; font-size: 11px;")
        self.scenario_combo = QComboBox()
        self.scenario_combo.addItems(list(SCENARIOS))
        self.scenario_combo.setCurrentText(self._config.scenario)
        scenario_row.addWidget(scenario_label)
        scenario_row.addWidget(self.scenario_combo, 1)
        layout.addLayout(scenario_row)

        buttons = QHBoxLayout()
        self.play_pause_button = QPushButton("PLAY")
        self.play_pause_button.setObjectName("play_pause")
        self.play_pause_button.setStyleSheet(_transport_style(AMBER))
        self.play_pause_button.setToolTip("Play / pause the live session (Space)")
        buttons.addWidget(self.play_pause_button)
        layout.addLayout(buttons)
        return panel

    def _add_slider(
        self,
        parent: QVBoxLayout,
        label: str,
        slider: QSlider,
        accent: str,
        key: str,
    ) -> None:
        row = QHBoxLayout()
        caption = QLabel(label)
        caption.setFixedWidth(95)
        caption.setStyleSheet(f"color: {MUTED}; font-size: 11px;")
        readout = QLabel("--")
        readout.setFixedWidth(52)
        readout.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        readout.setStyleSheet(f"color: {accent}; font-size: 12px; font-weight: bold;")
        self._values[key] = readout
        row.addWidget(caption)
        row.addWidget(slider, 1)
        row.addWidget(readout)
        parent.addLayout(row)

    def _build_heart_panel(self) -> QGroupBox:
        panel = _panel("VITAL SIGNS // SENSOR", LIME)
        layout = QVBoxLayout(panel)
        layout.setSpacing(6)

        cards = QGridLayout()
        for index, (key, title, accent) in enumerate(
            (
                ("bpm_raw", "RAW BPM", MUTED),
                ("bpm", "SMOOTH BPM", LIME),
                ("tempo", "MAPPED TEMPO", CYAN),
                ("arousal", "AROUSAL", PINK),
            )
        ):
            card, value = _card(title, accent, big=(key == "bpm"))
            self._values[key] = value
            cards.addWidget(card, index // 2, index % 2)
        layout.addLayout(cards, 1)

        row, bar, value = _bar_row("AROUSAL", PINK)
        self._bars["arousal"], self._bar_values["arousal"] = bar, value
        layout.addWidget(row)
        self._add_info_rows(
            layout,
            (
                ("trend", "TREND", "bpm/s"),
                ("sensor", "SENSOR", ""),
                ("heartbeat", "HEARTBEAT PHASE", ""),
            ),
        )
        return panel

    def _build_music_panel(self) -> QGroupBox:
        panel = _panel("MUSIC // GENERATION", PINK)
        layout = QVBoxLayout(panel)
        layout.setSpacing(6)
        for key, label, accent in (
            ("density", "DENSITY", PINK),
            ("note_activity", "NOTE ACTIVITY", AMBER),
            ("drums", "DRUM ENERGY", VIOLET),
            ("dynamics", "DYNAMICS", CYAN),
        ):
            row, bar, value = _bar_row(label, accent)
            self._bars[key], self._bar_values[key] = bar, value
            layout.addWidget(row)
        self._add_info_rows(
            layout,
            (
                ("notes", "NOTES", "total"),
                ("drums_total", "DRUMS", "total"),
                ("active", "ACTIVE", "voices"),
                ("onsets", "ONSETS", "frame"),
                ("grid", "GRID", "division"),
                ("position", "POSITION", "t"),
            ),
        )
        return panel

    def _build_engine_panel(self) -> QGroupBox:
        panel = _panel("ENGINE // PERFORMANCE", AMBER)
        layout = QVBoxLayout(panel)
        layout.setSpacing(5)

        row, bar, value = _bar_row("BUFFER", CYAN)
        self._bars["buffer"], self._bar_values["buffer"] = bar, value
        layout.addWidget(row)

        row, bar, value = _bar_row("INFERENCE", AMBER)
        self._bars["inference"], self._bar_values["inference"] = bar, value
        layout.addWidget(row)

        self._add_info_rows(
            layout,
            (
                ("latency", "INFERENCE", "mean / p95"),
                ("audio", "AUDIO", "mode"),
                ("prefill", "PREFILL", ""),
                ("underruns", "UNDERRUNS", "dropped"),
                ("frames", "FRAMES", "rendered"),
                ("style", "STYLE", "prompt"),
                ("output", "OUTPUT", "directory"),
            ),
        )
        self.error_label = QLabel("")
        self.error_label.setStyleSheet(f"color: {RED}; font-size: 11px;")
        self.error_label.setWordWrap(True)
        layout.addWidget(self.error_label)
        self.log_label = QLabel("")
        self.log_label.setStyleSheet(f"color: {MUTED}; font-size: 10px;")
        self.log_label.setWordWrap(True)
        layout.addWidget(self.log_label)
        return panel

    def _add_info_rows(
        self, parent: QVBoxLayout, rows: tuple[tuple[str, str, str], ...]
    ) -> None:
        grid = QGridLayout()
        grid.setHorizontalSpacing(8)
        for index, (key, label, suffix) in enumerate(rows):
            caption = QLabel(label)
            caption.setStyleSheet(f"color: {MUTED}; font-size: 10px; letter-spacing: 1px;")
            caption.setFixedWidth(105)
            value = QLabel("--")
            value.setStyleSheet("color: #D9E8F7; font-size: 11px; font-weight: bold;")
            value.setWordWrap(True)
            self._values[key] = value
            grid.addWidget(caption, index, 0)
            grid.addWidget(value, index, 1)
            grid.setColumnStretch(1, 1)
        parent.addLayout(grid)

    # -- signals -----------------------------------------------------------
    def _wire(self) -> None:
        self.controller.snapshotReady.connect(self._on_snapshot)
        self.controller.sessionFinished.connect(self._on_finished)
        self.controller.sessionFailed.connect(self._on_failed)
        self.controller.sourceReady.connect(self._on_source_ready)
        self.controller.sourceFailed.connect(self._on_source_failed)
        self.controller.sourceBusy.connect(self._on_source_busy)
        self.source_combo.currentIndexChanged.connect(self._on_source_changed)
        self.play_pause_button.clicked.connect(self._on_play_pause)
        self.bpm_slider.valueChanged.connect(self._on_bpm_slider)
        self.auto_bpm.toggled.connect(self._on_auto_toggled)
        self.temp_slider.valueChanged.connect(
            lambda value: self.controller.set_temperature(value / 100.0)
        )
        self.volume_slider.valueChanged.connect(
            lambda value: self.controller.set_master_gain(value / 100.0)
        )
        self.heartbeat_slider.valueChanged.connect(
            lambda value: self.controller.set_heartbeat_gain(value / 100.0)
        )
        self.scenario_combo.currentTextChanged.connect(self.controller.set_scenario)

        self.play_pause_shortcut = QShortcut(QKeySequence("Space"), self)
        self.play_pause_shortcut.activated.connect(self._on_play_pause)
        self.fullscreen_shortcut = QShortcut(QKeySequence("F"), self)
        self.fullscreen_shortcut.activated.connect(self._toggle_fullscreen)
        self.quit_shortcut = QShortcut(QKeySequence("Q"), self)
        self.quit_shortcut.activated.connect(self.close)
        # 1-8 fire the pads like a small performance controller.
        self._style_shortcuts: list[QShortcut] = []
        for number, key in enumerate(STYLE_BY_KEY, start=1):
            shortcut = QShortcut(QKeySequence(str(number)), self)
            shortcut.activated.connect(
                lambda _checked=False, pad=key: self._on_style_pad(pad)
            )
            self._style_shortcuts.append(shortcut)
        self._refresh_static()

    def _refresh_static(self) -> None:
        self.scenario_combo.setEnabled(self._active_source == "manual")
        self._values["style"].setText(self._style_label)
        self._values["output"].setText(str(self._config.output_dir))
        self._values["bpm_manual"].setText(f"{self.bpm_slider.value()}")
        self._values["temperature"].setText(f"{self.temp_slider.value() / 100:.2f}")
        self._values["volume"].setText(f"{self.volume_slider.value()}%")
        self._values["heartbeat_gain"].setText(
            f"{self.heartbeat_slider.value()}%"
        )

    def _on_source_changed(self, _index: int) -> None:
        source = self.source_combo.currentData()
        self._source_error = ""
        self.error_label.setText("")
        if source == "garmin":
            self.scenario_combo.setEnabled(False)
            # A real strap drives the BPM; drop any manual override first.
            self.auto_bpm.setChecked(True)
            self.controller.set_source("garmin")
            return
        self._apply_manual_source()

    def _apply_manual_source(self) -> None:
        """Manual input = the BPM slider, through the simulated sensor."""

        self._updating_sliders = True
        self.auto_bpm.setChecked(False)
        self._updating_sliders = False
        self.scenario_combo.setCurrentText("manual")
        self.controller.set_scenario("manual")
        self.controller.set_bpm(float(self.bpm_slider.value()))
        self.controller.set_source("manual")

    @pyqtSlot(str)
    def _on_source_ready(self, source: str) -> None:
        self._active_source = source
        self._source_error = ""
        self.error_label.setText("")
        index = self.source_combo.findData(source)
        if index >= 0:
            self.source_combo.blockSignals(True)
            self.source_combo.setCurrentIndex(index)
            self.source_combo.blockSignals(False)
        self.source_combo.setEnabled(True)
        self.scenario_combo.setEnabled(source == "manual")

    @pyqtSlot(bool)
    def _on_source_busy(self, busy: bool) -> None:
        self.source_combo.setEnabled(not busy)

    @pyqtSlot(str)
    def _on_source_failed(self, message: str) -> None:
        self._source_error = message
        self.error_label.setText(message)
        self.source_combo.setEnabled(True)
        self.scenario_combo.setEnabled(self._active_source == "manual")
        index = self.source_combo.findData(self._active_source)
        if index >= 0:
            self.source_combo.blockSignals(True)
            self.source_combo.setCurrentIndex(index)
            self.source_combo.blockSignals(False)
        if self._active_source == "manual":
            # Garmin selection dropped AUTO before failing; restore manual drive.
            self._updating_sliders = True
            self.auto_bpm.setChecked(False)
            self._updating_sliders = False
            self.controller.set_bpm(float(self.bpm_slider.value()))
            self.scenario_combo.setCurrentText("manual")
            self.controller.set_scenario("manual")

    def _on_bpm_slider(self, value: int) -> None:
        if self._updating_sliders:
            return
        if self.auto_bpm.isChecked():
            self._updating_sliders = True
            self.auto_bpm.setChecked(False)
            self._updating_sliders = False
        self._values["bpm_manual"].setText(f"{value}")
        self.controller.set_bpm(float(value))

    def _on_auto_toggled(self, checked: bool) -> None:
        if self._updating_sliders:
            return
        if checked:
            self.controller.release_bpm()
        else:
            self.controller.set_bpm(float(self.bpm_slider.value()))

    @pyqtSlot()
    def _on_play_pause(self) -> None:
        self.controller.toggle_play_pause()
        self._sync_transport()

    def _sync_transport(self) -> None:
        """Show the action, not the plumbing: PLAY when stopped/paused, else PAUSE."""

        playing = self.controller.running and not self.controller.paused
        text = "PAUSE" if playing else "PLAY"
        if self.play_pause_button.text() == text:
            return
        self.play_pause_button.setText(text)
        self.play_pause_button.setStyleSheet(
            _transport_style(LIME if playing else AMBER)
        )

    def _toggle_fullscreen(self) -> None:
        if self.isFullScreen():
            self.showNormal()
        else:
            self.showFullScreen()

    @pyqtSlot(dict)
    def _on_snapshot(self, snap: dict) -> None:
        latest = snap.get("latest", {}) or {}
        self.scope.push(snap)

        self._values["bpm_raw"].setText(f"{latest.get('bpm_raw', 0.0):5.1f}")
        self._values["bpm"].setText(f"{latest.get('bpm', 0.0):5.1f}")
        self.bpm_big.setText(f"{latest.get('bpm', 0.0):5.1f}")
        self._values["tempo"].setText(f"{latest.get('tempo', 0.0):5.1f}")
        self._values["arousal"].setText(f"{latest.get('arousal', 0.0):0.2f}")
        self._values["trend"].setText(f"{latest.get('trend', 0.0):+.2f}")
        self._values["sensor"].setText(str(snap.get("sensor_status", "?")).upper())
        self._values["heartbeat"].setText(str(snap.get("heartbeat_beat", "--")))
        self._values["notes"].setText(
            f"{snap.get('notes_total', 0)}  (sched {snap.get('notes_scheduled', 0)})"
        )
        self._values["drums_total"].setText(str(snap.get("drums_total", 0)))
        self._values["active"].setText(str(latest.get("active_notes", 0)))
        self._values["onsets"].setText(str(latest.get("onsets", 0)))
        self._values["grid"].setText(f"1/{latest.get('subdivision', 0)}")
        self._values["position"].setText(f"{latest.get('t', 0.0):0.1f} s")
        self._values["latency"].setText(
            f"{snap.get('latency_mean_ms', 0.0):.1f} / {snap.get('latency_p95_ms', 0.0):.1f} ms"
        )
        self._values["audio"].setText(str(snap.get("audio_mode", "?")))
        self._values["prefill"].setText("ON" if snap.get("prefill") else "OFF")
        self._values["underruns"].setText(
            f"{snap.get('underruns', 0)}  /  {snap.get('dropped_frames', 0)}"
        )
        self._values["frames"].setText(
            f"{snap.get('frames', 0)}  (pre-roll {snap.get('pre_roll_frames', 0)})"
        )
        self._values["temperature"].setText(
            f"{snap.get('temperature', self.temp_slider.value() / 100):.2f}"
        )
        self._values["volume"].setText(
            f"{round(snap.get('master_gain', self.volume_slider.value() / 100) * 100)}%"
        )
        self._values["heartbeat_gain"].setText(
            f"{round(snap.get('heartbeat_gain', self.heartbeat_slider.value() / 100) * 100)}%"
        )
        if self._active_style_key is not None:
            self._values["style"].setText(str(snap.get("style", self._style_label)))

        self._set_bar("arousal", latest.get("arousal", 0.0))
        self._set_bar("density", latest.get("density", 0.0))
        self._set_bar("note_activity", latest.get("note_activity", 0.0))
        self._set_bar("drums", latest.get("drum", 0.0))
        self._set_bar("dynamics", latest.get("dynamics", 0.0))
        self._set_bar("buffer", snap.get("buffer_fraction", 0.0))
        self._set_bar(
            "inference", min(1.0, snap.get("latency_mean_ms", 0.0) / 40.0)
        )

        elapsed = float(snap.get("elapsed", 0.0))
        self.clock_label.setText(f"{int(elapsed // 60):02d}:{int(elapsed % 60):02d}")
        self._sync_transport()
        error = self._source_error or snap.get("reference_error")
        self.error_label.setText(str(error) if error else "")
        self.log_label.setText("\n".join(self.controller.messages[-3:]))

    def _set_bar(self, key: str, fraction: float) -> None:
        try:
            value = max(0.0, min(1.0, float(fraction)))
        except (TypeError, ValueError):
            value = 0.0
        bar = self._bars.get(key)
        if bar is not None:
            bar.setValue(round(value * 1000))
        readout = self._bar_values.get(key)
        if readout is not None:
            readout.setText(f"{value:.2f}")

    @pyqtSlot(dict)
    def _on_finished(self, report: dict) -> None:
        self.controller.stop_polling()
        self._sync_transport()
        self.log_label.setText(
            f"Wrote {report.get('session', {}).get('name', 'session')} "
            f"— {report.get('session', {}).get('frames', 0)} frames"
        )

    @pyqtSlot(str)
    def _on_failed(self, message: str) -> None:
        self.controller.stop_polling()
        self._sync_transport()
        self.error_label.setText(message)

    def closeEvent(self, event: object) -> None:
        self.controller.shutdown()
        event.accept()  # type: ignore[attr-defined]
