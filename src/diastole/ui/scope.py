"""Real-time spectrum analyser for the live console.

The FFT data comes from :class:`diastole.audio.monitor.AudioMonitor`, which taps
the final mixed block in the playback thread. The bars therefore show the
music the listener actually hears, not a canned animation.
"""

from __future__ import annotations

import math

from PyQt5.QtCore import QPointF, QRectF, Qt, QTimer
from PyQt5.QtGui import (
    QColor,
    QFont,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPen,
)
from PyQt5.QtWidgets import QWidget

CYAN = QColor("#38E8FF")
PINK = QColor("#FF4FD8")
LIME = QColor("#B6FF3C")


def _with_alpha(color: QColor, alpha: int) -> QColor:
    faded = QColor(color)
    faded.setAlpha(alpha)
    return faded


class ScopeWidget(QWidget):
    """A 64-band logarithmic-looking FFT display with a CRT grid."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._viz: dict = {}
        self._has_data = False
        self._idle_phase = 0.0
        self.setMinimumHeight(220)
        # An idle sweep keeps the panel visibly alive while the model loads.
        self._idle_timer = QTimer(self)
        self._idle_timer.setInterval(40)
        self._idle_timer.timeout.connect(self._tick_idle)
        self._idle_timer.start()

    def push(self, snapshot: dict) -> None:
        """Accept a pipeline snapshot (or a bare ``audio_viz`` dict)."""

        viz = snapshot.get("audio_viz", snapshot)
        if isinstance(viz, dict) and viz:
            self._viz = viz
            self._has_data = True
        self.update()

    # -- painting ----------------------------------------------------------
    def paintEvent(self, _event: object) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, True)
        rect = self.rect().adjusted(1, 1, -1, -1)

        background = QLinearGradient(0, 0, 0, rect.height())
        background.setColorAt(0.0, QColor("#080D18"))
        background.setColorAt(1.0, QColor("#0E1B2E"))
        painter.fillRect(rect, background)
        # Never leave a brush behind: drawRect would otherwise fill the widget.
        painter.setBrush(Qt.NoBrush)

        area = QRectF(rect.left() + 4, rect.top() + 4, rect.width() - 8, rect.height() - 30)
        self._draw_grid(painter, area)

        if self._has_data:
            self._draw_spectrum(painter, area)
        else:
            self._draw_standby(painter, area)

        self._draw_hud(painter, area)
        painter.setBrush(Qt.NoBrush)
        painter.setPen(QPen(QColor("#2E5F86"), 1))
        painter.drawRect(rect)

    def _draw_grid(self, painter: QPainter, rect: QRectF) -> None:
        painter.setPen(QPen(QColor(38, 78, 112, 80), 1))
        for i in range(1, 12):
            x = rect.left() + rect.width() * i / 12.0
            painter.drawLine(int(x), int(rect.top()), int(x), int(rect.bottom()))
        for i in range(1, 7):
            y = rect.top() + rect.height() * i / 7.0
            painter.drawLine(int(rect.left()), int(y), int(rect.right()), int(y))
        painter.setPen(QPen(QColor(56, 232, 255, 55), 1))
        painter.drawLine(
            int(rect.left()),
            int(rect.top() + rect.height() / 2),
            int(rect.right()),
            int(rect.top() + rect.height() / 2),
        )

    def _tick_idle(self) -> None:
        if not self._has_data:
            self._idle_phase += 0.12
            self.update()
        elif self._idle_timer.isActive():
            self._idle_timer.stop()

    def _draw_standby(self, painter: QPainter, rect: QRectF) -> None:
        """Idle bars that move gently until the first real FFT block arrives."""

        count = 64
        slot = rect.width() / count
        gradient = QLinearGradient(rect.left(), rect.bottom(), rect.left(), rect.top())
        gradient.setColorAt(0.0, QColor("#1E6E8C"))
        gradient.setColorAt(0.45, CYAN)
        gradient.setColorAt(1.0, LIME)
        for index in range(count):
            level = 0.12 + 0.10 * (
                1.0 + math.sin(index * 0.22 + self._idle_phase)
            ) + 0.06 * math.sin(index * 0.07 - self._idle_phase * 0.6)
            height = max(2.0, min(1.0, level) * rect.height() * 0.8)
            x = rect.left() + index * slot
            painter.fillRect(
                QRectF(x + 1, rect.bottom() - height, max(1.0, slot - 2), height),
                gradient,
            )

        painter.setFont(QFont("Menlo", 12))
        painter.setPen(QColor("#8FB2D0"))
        painter.drawText(
            rect,
            Qt.AlignCenter,
            "AWAITING AUDIO // SESSION STARTS AUTOMATICALLY",
        )

    def _draw_spectrum(self, painter: QPainter, rect: QRectF) -> None:
        values = self._viz.get("spectrum", []) or [0.0] * 64
        count = max(1, len(values))
        slot = rect.width() / count
        gradient = QLinearGradient(rect.left(), rect.bottom(), rect.left(), rect.top())
        gradient.setColorAt(0.0, QColor("#1E6E8C"))
        gradient.setColorAt(0.45, CYAN)
        gradient.setColorAt(0.75, PINK)
        gradient.setColorAt(1.0, LIME)

        outline = QPainterPath()
        for index, value in enumerate(values):
            height = max(2.0, min(1.0, float(value)) * rect.height() * 0.95)
            x = rect.left() + index * slot
            painter.fillRect(
                QRectF(x + 1, rect.bottom() - height, max(1.0, slot - 2), height),
                gradient,
            )
            # Faint reflection under the baseline, like a real analyser.
            painter.fillRect(
                QRectF(x + 1, rect.bottom() + 2, max(1.0, slot - 2), height * 0.18),
                _with_alpha(CYAN, 40),
            )
            point = QPointF(x + slot / 2.0, rect.bottom() - height)
            if index == 0:
                outline.moveTo(point)
            else:
                outline.lineTo(point)
        painter.setPen(QPen(_with_alpha(LIME, 90), 1.2))
        painter.drawPath(outline)

    def _draw_hud(self, painter: QPainter, rect: QRectF) -> None:
        rms = float(self._viz.get("rms", 0.0) or 0.0)
        peak = float(self._viz.get("peak", 0.0) or 0.0)
        painter.setFont(QFont("Menlo", 10))
        painter.setPen(QColor("#8FB2D0"))
        painter.drawText(
            int(rect.left() + 4),
            int(rect.top() + 14),
            f"SPECTRUM  //  RMS {rms:.3f}  PEAK {peak:.3f}",
        )
