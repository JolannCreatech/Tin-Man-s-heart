"""Integrated dance visualizer widget for the DIASTOLE desktop console.

The widget keeps the existing single-window PyQt5 layout: it is an ordinary
``QWidget`` that paints with ``QPainter``.  The FBX reader in
:mod:`diastole.ui.dance_fbx` supplies world-space vertices for the current
animation tick; this module only projects them, fills them with solid black over
a light animated magenta/cyan/yellow wash.

The loaded clips alternate automatically at each loop boundary.  There is
deliberately no music sync or BPM control here yet: ``push()``, ``set_phase()``,
``set_speed()`` and ``set_animation()`` are the small API future iterations can
use without changing the widget or the main window again.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

from PyQt5.QtCore import QElapsedTimer, QPointF, QRectF, Qt, QTimer, pyqtSignal
from PyQt5.QtGui import (
    QBrush,
    QColor,
    QFont,
    QLinearGradient,
    QPainter,
    QPen,
    QPolygonF,
    QRadialGradient,
)
from PyQt5.QtWidgets import QWidget

from .dance_fbx import DanceClip, load_default_clips

# Dance panel palette: edit these values to retheme the background.
_PALETTE = {
    "top": QColor("#F3C4EE"),
    "bottom": QColor("#FFE79A"),
    "magenta": QColor("#FF2FD0"),
    "yellow": QColor("#FFD21F"),
    "cyan": QColor("#20E5FF"),
    "glow": 215,
}
_GRID = QColor(28, 54, 82, 28)
_MUTED = QColor(28, 52, 76, 190)
# Fixed anchors keep all three hues present in every frame; only their centres
# breathe slowly.  Positions are fractions of the panel.
_GLOWS = (
    (_PALETTE["yellow"], 0.50, 0.82),
    (_PALETTE["magenta"], 0.20, 0.24),
    (_PALETTE["cyan"], 0.80, 0.24),
)


def _faded(color: QColor, alpha: int) -> QColor:
    faded = QColor(color)
    faded.setAlpha(alpha)
    return faded


class DanceWidget(QWidget):
    """A self-contained, looping black-silhouette dance panel."""

    clipChanged = pyqtSignal(str)

    def __init__(
        self,
        parent: QWidget | None = None,
        clip: DanceClip | None = None,
        clips: Sequence[DanceClip] | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("dance_visualizer")
        self.setAttribute(Qt.WA_OpaquePaintEvent, True)
        self.setAutoFillBackground(False)

        self._load_error: str | None = None
        if clips is None:
            clips = (clip,) if clip is not None else ()
            if not clips:
                try:
                    clips = load_default_clips()
                except (FileNotFoundError, ValueError, OSError) as exc:
                    self._load_error = str(exc)
        self._clips = tuple(clips)
        self._clip_index = 0
        self._clip: DanceClip | None = self._clips[0] if self._clips else None
        self._framing_span = self._common_span()

        self._snapshot: dict = {}
        self._speed = 1.0
        self._playing = True
        self._tick = float(self._clip.start_tick) if self._clip else 0.0
        self._elapsed = QElapsedTimer()
        self._elapsed.start()

        self._timer = QTimer(self)
        self._timer.setObjectName("dance_timer")
        self._timer.setTimerType(Qt.CoarseTimer)
        self._timer.setInterval(40)
        self._timer.timeout.connect(self._advance)
        if self._clip is not None:
            self._timer.start()

    # -- public control surface -------------------------------------------
    @property
    def clip(self) -> DanceClip | None:
        """The loaded clip, or ``None`` when the asset is unavailable."""

        return self._clip

    @property
    def clip_name(self) -> str:
        return self._clip.name if self._clip else "NO CLIP"

    @property
    def snapshot(self) -> dict:
        """Last snapshot handed over by the session (future sync hook)."""

        return self._snapshot

    @property
    def phase(self) -> float:
        """Normalised loop position, 0..1 (future beat-sync hook)."""

        if self._clip is None or self._clip.duration_ticks <= 0:
            return 0.0
        return (self._tick - self._clip.start_tick) / self._clip.duration_ticks

    def push(self, snapshot: dict) -> None:
        """Accept a session snapshot without coupling motion to audio yet."""

        self._snapshot = snapshot or {}

    def play(self) -> None:
        self._playing = True
        self._elapsed.restart()
        if self._clip is not None and not self._timer.isActive():
            self._timer.start()

    def pause(self) -> None:
        self._playing = False
        self._timer.stop()

    def is_playing(self) -> bool:
        return self._playing

    def speed(self) -> float:
        return self._speed

    def set_speed(self, speed: float) -> None:
        """Playback multiplier (future BPM hook); 1.0 is the imported tempo."""

        self._speed = max(0.0, float(speed))

    def set_phase(self, phase: float) -> None:
        """Jump to a normalised point in the loop (future beat-sync hook)."""

        if self._clip is None:
            return
        self._tick = self._clip.loop_tick(
            self._clip.start_tick + self._clip.duration_ticks * float(phase)
        )
        self._elapsed.restart()
        self.update()

    def animation_names(self) -> tuple[str, ...]:
        """Names of every loaded clip, in automatic alternation order."""

        return tuple(clip.name for clip in self._clips)

    def set_animation(self, name: str) -> None:
        """Manually select one of the loaded dance clips by name."""

        for index, clip in enumerate(self._clips):
            if clip.name != name:
                continue
            self._clip_index = index
            self._clip = clip
            self._tick = float(clip.start_tick)
            self.clipChanged.emit(clip.name)
            self.update()
            return
        raise ValueError(f"unknown dance animation {name!r}")

    # -- Qt events ---------------------------------------------------------
    def _select_next_clip(self) -> None:
        if len(self._clips) < 2:
            return
        self._clip_index = (self._clip_index + 1) % len(self._clips)
        self._clip = self._clips[self._clip_index]
        self._tick = float(self._clip.start_tick)
        self.clipChanged.emit(self._clip.name)

    def _advance_by_ticks(self, ticks: float) -> None:
        """Advance time, switching clip when the current loop wraps."""

        clip = self._clip
        if clip is None or ticks <= 0 or clip.duration_ticks <= 0:
            return
        unwrapped = self._tick + ticks
        if unwrapped >= clip.end_tick and len(self._clips) > 1:
            self._select_next_clip()
        else:
            self._tick = clip.loop_tick(unwrapped)

    def _advance(self) -> None:
        if self._clip is None or not self._playing:
            return
        seconds = self._elapsed.nsecsElapsed() / 1_000_000_000
        self._elapsed.restart()
        advance = seconds * self._clip.ticks_per_second * self._speed
        self._advance_by_ticks(advance)
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802 - Qt naming
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, True)
        rect = QRectF(self.rect())
        self._paint_background(painter, rect)
        if self._clip is None:
            self._paint_error(painter, rect)
        else:
            self._paint_character(painter, rect)

    def closeEvent(self, event) -> None:  # noqa: N802 - Qt naming
        self._timer.stop()
        super().closeEvent(event)

    # -- painting ----------------------------------------------------------
    def _common_span(self) -> tuple[float, float]:
        """One framing envelope for every clip, so the model never zooms."""

        if not self._clips:
            return (1.0, 1.0)
        min_x = min(clip.bounds[0] for clip in self._clips)
        min_y = min(clip.bounds[1] for clip in self._clips)
        max_x = max(clip.bounds[2] for clip in self._clips)
        max_y = max(clip.bounds[3] for clip in self._clips)
        return (max(max_x - min_x, 1.0), max(max_y - min_y, 1.0))

    def _scale_for(self, rect: QRectF) -> float:
        span_x, span_y = self._framing_span
        margin = max(18.0, min(rect.width(), rect.height()) * 0.09)
        return min(
            max(rect.width() - 2 * margin, 1.0) / span_x,
            # No bottom margin: the feet are pinned to the panel edge.
            max(rect.height() - margin, 1.0) / span_y,
        )

    def _paint_background(self, painter: QPainter, rect: QRectF) -> None:
        base = QLinearGradient(rect.left(), rect.top(), rect.left(), rect.bottom())
        base.setColorAt(0.0, _PALETTE["top"])
        base.setColorAt(1.0, _PALETTE["bottom"])
        painter.fillRect(rect, base)

        phase = self.phase
        width, height = rect.width(), rect.height()
        diagonal = max(width, height) * 0.62
        alpha = _PALETTE["glow"]
        for index, (color, anchor_x, anchor_y) in enumerate(_GLOWS):
            angle = phase * 2 * math.pi + index * 2 * math.pi / len(_GLOWS)
            center_x = rect.left() + width * (anchor_x + 0.05 * math.sin(angle))
            center_y = rect.top() + height * (anchor_y + 0.04 * math.cos(angle))
            glow = QRadialGradient(center_x, center_y, diagonal)
            glow.setColorAt(0.0, _faded(color, alpha))
            glow.setColorAt(0.55, _faded(color, alpha // 2))
            glow.setColorAt(1.0, _faded(color, 0))
            painter.fillRect(rect, glow)

        painter.setPen(QPen(_GRID, 1))
        spacing = 28
        y = rect.top() + spacing
        while y < rect.bottom():
            painter.drawLine(int(rect.left()), int(y), int(rect.right()), int(y))
            y += spacing

    def _paint_character(self, painter: QPainter, rect: QRectF) -> None:
        assert self._clip is not None
        clip = self._clip
        points = clip.pose(self._tick)
        min_x, min_y, max_x, _ = clip.bounds
        scale = self._scale_for(rect)
        center_x = (min_x + max_x) * 0.5
        # The clip's lowest point is the floor: pin it to the bottom edge so
        # the panel itself acts as the ground plane.
        ground_y = rect.bottom()

        screen_x = rect.center().x() + (points[:, 0] - center_x) * scale
        screen_y = ground_y - (points[:, 1] - min_y) * scale

        painter.setPen(Qt.NoPen)
        painter.setBrush(QBrush(QColor("#000000")))
        for polygon in clip.mesh.polygons:
            painter.drawPolygon(
                QPolygonF(
                    [QPointF(float(screen_x[index]), float(screen_y[index])) for index in polygon]
                )
            )

    def _paint_error(self, painter: QPainter, rect: QRectF) -> None:
        painter.setPen(QPen(_MUTED))
        font = QFont()
        font.setPointSize(11)
        font.setBold(True)
        painter.setFont(font)
        message = self._load_error or "Dance asset is unavailable"
        painter.drawText(rect, Qt.AlignCenter, f"DANCE ASSET NOT FOUND\n{message}")
