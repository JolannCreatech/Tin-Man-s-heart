"""A small CRT-inspired multitrace scope for the live console."""

from __future__ import annotations

from collections import deque

from PyQt5.QtCore import QPointF, QRectF, Qt
from PyQt5.QtGui import QColor, QFont, QLinearGradient, QPainter, QPainterPath, QPen
from PyQt5.QtWidgets import QWidget

# (snapshot key, colour, minimum, maximum, legend)
TRACES: tuple[tuple[str, str, float, float, str], ...] = (
    ("bpm", "#B6FF3C", 40.0, 200.0, "BPM"),
    ("tempo", "#38E8FF", 40.0, 200.0, "TEMPO"),
    ("arousal", "#FF5E7E", 0.0, 1.0, "AROUSAL"),
    ("density", "#FF4FD8", 0.0, 1.0, "DENSITY"),
    ("note_activity", "#FFB84D", 0.0, 1.0, "NOTES"),
    ("intensity", "#8C7CFF", 0.0, 1.0, "DRUMS"),
)


class ScopeWidget(QWidget):
    """Rolling, glowy line plot fed by ``latest`` frames from the snapshot."""

    def __init__(self, parent: QWidget | None = None, capacity: int = 180) -> None:
        super().__init__(parent)
        self._capacity = int(capacity)
        self._history: dict[str, deque[float]] = {
            key: deque(maxlen=self._capacity) for key, *_ in TRACES
        }
        self._frames = 0
        self.setMinimumHeight(220)
        self.setAttribute(Qt.WA_OpaquePaintEvent, True)

    def push(self, latest: dict) -> None:
        for key, *_ in TRACES:
            value = latest.get(key, 0.0)
            try:
                self._history[key].append(float(value))
            except (TypeError, ValueError):
                self._history[key].append(0.0)
        self._frames = int(latest.get("frames", self._frames + 1))
        self.update()

    def paintEvent(self, _event: object) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, True)
        rect = self.rect().adjusted(1, 1, -1, -1)

        background = QLinearGradient(0, 0, 0, rect.height())
        background.setColorAt(0.0, QColor("#090F1C"))
        background.setColorAt(1.0, QColor("#0D1B2E"))
        painter.fillRect(rect, background)

        self._draw_grid(painter, rect)
        self._draw_traces(painter, rect)
        self._draw_legend(painter, rect)
        painter.setPen(QPen(QColor("#2E5F86"), 1))
        painter.drawRect(rect)

    def _draw_grid(self, painter: QPainter, rect: QRectF) -> None:
        painter.setPen(QPen(QColor(38, 78, 112, 90), 1))
        for i in range(1, 12):
            x = rect.left() + rect.width() * i / 12.0
            painter.drawLine(int(x), rect.top(), int(x), rect.bottom())
        for i in range(1, 7):
            y = rect.top() + rect.height() * i / 7.0
            painter.drawLine(rect.left(), int(y), rect.right(), int(y))
        painter.setPen(QPen(QColor(56, 232, 255, 70), 1))
        painter.drawLine(
            rect.left(),
            int(rect.top() + rect.height() / 2.0),
            rect.right(),
            int(rect.top() + rect.height() / 2.0),
        )

    def _draw_traces(self, painter: QPainter, rect: QRectF) -> None:
        pad = 18
        usable = rect.adjusted(pad, pad, -pad, -34)
        step = usable.width() / max(1, self._capacity - 1)

        for key, hex_color, low, high, _label in TRACES:
            values = self._history[key]
            if len(values) < 2:
                continue
            span = max(1e-6, high - low)
            path = QPainterPath()
            for index, value in enumerate(values):
                x = usable.right() - (len(values) - 1 - index) * step
                clamped = min(high, max(low, value))
                y = usable.bottom() - (clamped - low) / span * usable.height()
                point = QPointF(x, y)
                if index == 0:
                    path.moveTo(point)
                else:
                    path.lineTo(point)

            color = QColor(hex_color)
            glow = QColor(color)
            glow.setAlpha(38)
            painter.setPen(QPen(glow, 9, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
            painter.drawPath(path)
            painter.setPen(QPen(color, 2, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
            painter.drawPath(path)

            # Bright head marker makes the "now" edge obvious.
            if values:
                head_y = usable.bottom() - (
                    min(high, max(low, values[-1])) - low
                ) / span * usable.height()
                painter.setBrush(color)
                painter.setPen(Qt.NoPen)
                painter.drawEllipse(QPointF(usable.right(), head_y), 3.5, 3.5)

    def _draw_legend(self, painter: QPainter, rect: QRectF) -> None:
        painter.setFont(QFont("Menlo", 10))
        x = rect.left() + 16.0
        y = rect.bottom() - 12.0
        for _key, hex_color, _low, _high, label in TRACES:
            painter.setBrush(QColor(hex_color))
            painter.setPen(Qt.NoPen)
            painter.drawEllipse(QPointF(x, y - 3), 4, 4)
            painter.setPen(QColor("#9FB6CE"))
            painter.drawText(int(x + 10), int(y), label)
            x += 78.0

        painter.setPen(QColor("#547A9E"))
        label = f"FRAME {self._frames:06d}  //  LIVE"
        painter.drawText(int(rect.right() - 190), int(y), label)
