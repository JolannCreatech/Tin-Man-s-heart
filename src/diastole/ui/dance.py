"""Integrated dance visualizer widget for the DIASTOLE desktop console.

The widget keeps the existing single-window PyQt5 layout: it is an ordinary
``QWidget`` that paints with ``QPainter``.  The FBX reader in
:mod:`diastole.ui.dance_fbx` supplies world-space vertices for the current
animation tick; this module only projects them, fills them with solid black over
a light animated magenta/cyan/yellow wash.

There is deliberately no music sync or BPM control here yet.  ``push()``,
``set_phase()``, ``set_speed()`` and ``set_animation()`` are the small API the
next iterations can use without changing the widget or the main window again.
"""

from __future__ import annotations

import math

from PyQt5.QtCore import QElapsedTimer, QPointF, QRectF, Qt, QTimer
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

from .dance_fbx import DanceClip, load_default_clip

# Light magenta/cyan/yellow wash from the existing palette: bright enough to
# read the silhouette at a glance without leaving the console's neon family.
_CYAN = QColor("#38E8FF")
_MAGENTA = QColor("#FF4FD8")
_YELLOW = QColor("#FFD84D")
_BASE_STOPS = (
    (0.0, QColor("#F8FBFF")),
    (1.0, QColor("#FFFDF5")),
)
_GRID = QColor(28, 54, 82, 24)
_MUTED = QColor(28, 52, 76, 190)
# Colour, anchor (fraction of the panel) and peak alpha.  Fixed anchors keep
# all three hues present in every frame; only their centres breathe slowly.
_GLOWS = (
    (_MAGENTA, 0.20, 0.24, 120),
    (_YELLOW, 0.50, 0.82, 110),
    (_CYAN, 0.80, 0.24, 120),
)


def _faded(color: QColor, alpha: int) -> QColor:
    faded = QColor(color)
    faded.setAlpha(alpha)
    return faded


class DanceWidget(QWidget):
    """A self-contained, looping black-silhouette dance panel."""

    def __init__(self, parent: QWidget | None = None, clip: DanceClip | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("dance_visualizer")
        self.setAttribute(Qt.WA_OpaquePaintEvent, True)
        self.setAutoFillBackground(False)

        self._clip: DanceClip | None = clip
        self._load_error: str | None = None
        if self._clip is None:
            try:
                self._clip = load_default_clip()
            except (FileNotFoundError, ValueError, OSError) as exc:
                self._load_error = str(exc)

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
        return self._clip.animation_names if self._clip else ()

    def set_animation(self, name: str) -> None:
        """Select an animation by name; Phase 1 ships exactly one clip."""

        if self._clip is None:
            raise RuntimeError("no dance clip is loaded")
        if name not in self._clip.animation_names:
            raise ValueError(f"unknown dance animation {name!r}")
        self._tick = float(self._clip.start_tick)

    # -- Qt events ---------------------------------------------------------
    def _advance(self) -> None:
        if self._clip is None or not self._playing:
            return
        seconds = self._elapsed.nsecsElapsed() / 1_000_000_000
        self._elapsed.restart()
        advance = seconds * self._clip.ticks_per_second * self._speed
        self._tick = self._clip.loop_tick(self._tick + advance)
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
    def _paint_background(self, painter: QPainter, rect: QRectF) -> None:
        base = QLinearGradient(rect.left(), rect.top(), rect.left(), rect.bottom())
        for stop, color in _BASE_STOPS:
            base.setColorAt(stop, color)
        painter.fillRect(rect, base)

        phase = self.phase
        width, height = rect.width(), rect.height()
        diagonal = max(width, height) * 0.82
        for index, (color, anchor_x, anchor_y, alpha) in enumerate(_GLOWS):
            angle = phase * 2 * math.pi + index * 2 * math.pi / len(_GLOWS)
            center_x = rect.left() + width * (anchor_x + 0.05 * math.sin(angle))
            center_y = rect.top() + height * (anchor_y + 0.04 * math.cos(angle))
            glow = QRadialGradient(center_x, center_y, diagonal)
            glow.setColorAt(0.0, _faded(color, alpha))
            glow.setColorAt(0.55, _faded(color, alpha // 3))
            glow.setColorAt(1.0, _faded(color, 0))
            painter.fillRect(rect, glow)

        # Keep a soft light centre behind the figure while the edges stay tinted.
        halo = QRadialGradient(
            rect.center().x(), rect.center().y(), diagonal * 0.55,
        )
        halo.setColorAt(0.0, QColor(255, 255, 255, 52))
        halo.setColorAt(1.0, QColor(255, 255, 255, 0))
        painter.fillRect(rect, halo)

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
        min_x, min_y, max_x, max_y = clip.bounds
        span_x = max(max_x - min_x, 1.0)
        span_y = max(max_y - min_y, 1.0)
        margin = max(18.0, min(rect.width(), rect.height()) * 0.09)
        scale = min(
            max(rect.width() - 2 * margin, 1.0) / span_x,
            max(rect.height() - 2 * margin, 1.0) / span_y,
        )
        center_x = (min_x + max_x) * 0.5
        center_y = (min_y + max_y) * 0.5

        screen_x = rect.center().x() + (points[:, 0] - center_x) * scale
        screen_y = rect.center().y() - (points[:, 1] - center_y) * scale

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
