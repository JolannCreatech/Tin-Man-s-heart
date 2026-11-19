"""Music-driven oscilloscope / spectrum / phase visualizer.

The data comes from :class:`diastole.audio.monitor.AudioMonitor`, which taps the
final mixed block in the playback thread.  Nothing here is a fake animation:
the lines move with the audio actually being played and recorded.
"""

from __future__ import annotations

from PyQt5.QtCore import QPointF, QRectF, Qt, QTimer
from PyQt5.QtGui import (
    QBrush,
    QColor,
    QFont,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPen,
    QPolygonF,
)
from PyQt5.QtWidgets import QWidget

MODES = ("WAVE", "SPECTRUM", "PHASE", "ALL")
CYAN = QColor("#38E8FF")
PINK = QColor("#FF4FD8")
LIME = QColor("#B6FF3C")
AMBER = QColor("#FFB84D")
VIOLET = QColor("#8C7CFF")


def _with_alpha(color: QColor, alpha: int) -> QColor:
    faded = QColor(color)
    faded.setAlpha(alpha)
    return faded


class ScopeWidget(QWidget):
    """Rolling stereo waveform, spectrum bars and Lissajous phase display."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._mode = "ALL"
        self._gain = 1.0
        self._viz: dict = {}
        self._has_data = False
        self._idle_phase = 0.0
        self.setMinimumHeight(220)
        # An idle sweep keeps the panel visibly alive from the very first frame,
        # even while the model is still loading. Real audio replaces it as soon
        # as the first block arrives.
        self._idle_timer = QTimer(self)
        self._idle_timer.setInterval(40)
        self._idle_timer.timeout.connect(self._tick_idle)
        self._idle_timer.start()

    def set_mode(self, mode: str) -> None:
        if mode not in MODES:
            raise ValueError(f"Unknown scope mode {mode!r}")
        self._mode = mode
        self.update()

    def push(self, snapshot: dict) -> None:
        """Accept a pipeline snapshot (or a bare ``audio_viz`` dict)."""

        viz = snapshot.get("audio_viz", snapshot)
        if isinstance(viz, dict) and viz:
            self._viz = viz
            self._has_data = True
        peak = float(self._viz.get("peak", 0.0) or 0.0)
        target = min(9.0, max(1.0, 0.85 / max(peak, 0.08)))
        self._gain += 0.18 * (target - self._gain)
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
        # Never leave a brush behind: drawRect/drawEllipse would otherwise fill
        # huge areas with whatever colour the last helper happened to set.
        painter.setBrush(Qt.NoBrush)

        area = QRectF(rect.left() + 4, rect.top() + 4, rect.width() - 8, rect.height() - 30)
        self._draw_grid(painter, area)
        if not self._has_data:
            # No analysis yet (session not started / model still loading).
            # Show an explicit standby screen instead of a deceptively empty grid.
            self._draw_standby(painter, area)
            self._draw_hud(painter, area)
            self._draw_legend(painter, rect)
            painter.setBrush(Qt.NoBrush)
            painter.setPen(QPen(QColor("#2E5F86"), 1))
            painter.drawRect(rect)
            return
        if self._mode == "WAVE":
            self._draw_wave(painter, area)
        elif self._mode == "SPECTRUM":
            self._draw_spectrum(painter, area)
        elif self._mode == "PHASE":
            self._draw_phase(painter, area)
        else:
            wave_rect = QRectF(area.left(), area.top(), area.width(), area.height() * 0.56)
            spec_rect = QRectF(
                area.left(),
                area.top() + area.height() * 0.60,
                area.width(),
                area.height() * 0.40,
            )
            self._draw_wave(painter, wave_rect)
            self._draw_spectrum(painter, spec_rect)
            size = min(area.width(), area.height()) * 0.42
            inset = QRectF(area.right() - size - 6, area.top() + 6, size, size)
            self._draw_phase(painter, inset, compact=True)

        self._draw_hud(painter, area)
        self._draw_legend(painter, rect)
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
        """A moving demo sweep so the panel is never mistaken for a dead scope."""

        import math

        center = rect.top() + rect.height() / 2.0
        amplitude = rect.height() * 0.18
        for color, freq, phase in (
            (CYAN, 0.045, 0.0),
            (PINK, 0.031, 1.7),
        ):
            path = QPainterPath()
            for index, x in enumerate(range(int(rect.left() + 4), int(rect.right() - 4), 3)):
                y = center - math.sin((x * freq) + self._idle_phase + phase) * amplitude
                point = QPointF(x, y)
                if index == 0:
                    path.moveTo(point)
                else:
                    path.lineTo(point)
            painter.setPen(QPen(_with_alpha(color, 55), 8, Qt.SolidLine, Qt.RoundCap))
            painter.drawPath(path)
            painter.setPen(QPen(_with_alpha(color, 160), 2, Qt.SolidLine, Qt.RoundCap))
            painter.drawPath(path)

        painter.setFont(QFont("Menlo", 12))
        painter.setPen(QColor("#7E9BB8"))
        painter.drawText(
            rect.adjusted(0, int(rect.height() * 0.30), 0, 0),
            Qt.AlignHCenter | Qt.AlignTop,
            "AWAITING AUDIO // SESSION STARTS AUTOMATICALLY",
        )

    def _trace(
        self,
        painter: QPainter,
        rect: QRectF,
        values: list[float],
        color: QColor,
        *,
        fill: bool = False,
    ) -> None:
        if len(values) < 2:
            values = [0.0, 0.0]
        center = rect.top() + rect.height() / 2.0
        amplitude = rect.height() * 0.44
        path = QPainterPath()
        polygon = QPolygonF()
        for index, value in enumerate(values):
            x = rect.left() + rect.width() * index / (len(values) - 1)
            y = center - max(-1.6, min(1.6, float(value) * self._gain)) * amplitude
            if index == 0:
                path.moveTo(QPointF(x, y))
            else:
                path.lineTo(QPointF(x, y))
            polygon.append(QPointF(x, y))

        if fill:
            polygon.append(QPointF(rect.right(), center))
            polygon.append(QPointF(rect.left(), center))
            painter.setPen(Qt.NoPen)
            painter.setBrush(QBrush(_with_alpha(color, 55)))
            painter.drawPolygon(polygon)
            painter.setBrush(Qt.NoBrush)

        painter.setPen(QPen(_with_alpha(color, 70), 12, Qt.SolidLine, Qt.RoundCap))
        painter.drawPath(path)
        painter.setPen(QPen(color, 2.6, Qt.SolidLine, Qt.RoundCap))
        painter.drawPath(path)

    def _draw_wave(self, painter: QPainter, rect: QRectF) -> None:
        self._trace(painter, rect, self._viz.get("wave_left", []), CYAN, fill=True)
        self._trace(painter, rect, self._viz.get("wave_right", []), PINK)
        painter.setPen(QPen(_with_alpha(LIME, 90), 1))
        painter.drawLine(
            int(rect.left()),
            int(rect.top() + rect.height() / 2),
            int(rect.right()),
            int(rect.top() + rect.height() / 2),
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
            painter.fillRect(QRectF(x + 1, rect.bottom() - height, max(1.0, slot - 2), height), gradient)
            painter.fillRect(
                QRectF(x + 1, rect.bottom() + 2, max(1.0, slot - 2), height * 0.18),
                _with_alpha(CYAN, 40),
            )
            point = QPointF(x + slot / 2.0, rect.bottom() - height)
            if index == 0:
                outline.moveTo(point)
            else:
                outline.lineTo(point)
        painter.setPen(QPen(_with_alpha(LIME, 70), 1))
        painter.drawPath(outline)

    def _draw_phase(self, painter: QPainter, rect: QRectF, *, compact: bool = False) -> None:
        cx = rect.left() + rect.width() / 2.0
        cy = rect.top() + rect.height() / 2.0
        radius = min(rect.width(), rect.height()) * 0.42
        if radius <= 0:
            return
        painter.setPen(QPen(QColor(38, 78, 112, 110), 1))
        for scale in (0.4, 0.7, 1.0):
            painter.drawEllipse(QPointF(cx, cy), radius * scale, radius * scale)
        painter.drawLine(int(cx - radius), int(cy), int(cx + radius), int(cy))
        painter.drawLine(int(cx), int(cy - radius), int(cx), int(cy + radius))

        points = self._viz.get("xy", []) or []
        if len(points) < 2:
            return
        path = QPainterPath()
        for index, point in enumerate(points):
            x = cx + max(-1.6, min(1.6, float(point[0]) * self._gain)) * radius
            y = cy - max(-1.6, min(1.6, float(point[1]) * self._gain)) * radius
            if index == 0:
                path.moveTo(QPointF(x, y))
            else:
                path.lineTo(QPointF(x, y))
        painter.setPen(QPen(_with_alpha(VIOLET, 70), 10, Qt.SolidLine, Qt.RoundCap))
        painter.drawPath(path)
        painter.setPen(QPen(LIME if compact else CYAN, 2.4, Qt.SolidLine, Qt.RoundCap))
        painter.drawPath(path)

        if not compact:
            painter.setPen(QColor("#6E8CAA"))
            painter.drawText(int(rect.left()), int(rect.bottom() + 14), "L / R PHASE")

    def _draw_hud(self, painter: QPainter, rect: QRectF) -> None:
        rms = float(self._viz.get("rms", 0.0) or 0.0)
        peak = float(self._viz.get("peak", 0.0) or 0.0)
        painter.setFont(QFont("Menlo", 10))
        painter.setPen(QColor("#8FB2D0"))
        painter.drawText(
            int(rect.left() + 4),
            int(rect.top() + 14),
            f"{self._mode}  //  RMS {rms:.3f}  PEAK {peak:.3f}  GAIN x{self._gain:.1f}",
        )

    def _draw_legend(self, painter: QPainter, rect: QRectF) -> None:
        painter.setFont(QFont("Menlo", 9))
        x = rect.left() + 14.0
        y = rect.bottom() - 8.0
        for label, color in (("LEFT", CYAN), ("RIGHT", PINK), ("SPECTRUM", LIME), ("PHASE", VIOLET)):
            painter.setBrush(color)
            painter.setPen(Qt.NoPen)
            painter.drawEllipse(QPointF(x, y - 3), 3.5, 3.5)
            painter.setPen(QColor("#8FB2D0"))
            painter.drawText(int(x + 8), int(y), label)
            x += 92.0
        painter.setBrush(Qt.NoBrush)
