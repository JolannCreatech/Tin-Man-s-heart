"""Integrated dance visualizer widget for the DIASTOLE desktop console.

The widget keeps the existing single-window PyQt5 layout: it is an ordinary
``QWidget`` that paints with ``QPainter``.  The FBX reader in
:mod:`diastole_desktop.ui.dance_fbx` supplies world-space vertices for the current
animation tick; this module only projects them, fills them with solid black over
a light animated magenta/cyan/yellow wash.

The loaded clips alternate automatically at each loop boundary.  Musical timing
arrives through the small :class:`MusicTiming` interface carried by session
snapshots; the widget never reaches into the generation engine.  When the
pipeline exposes an absolute beat clock, animation time is driven from its
increments so tempo changes cannot accumulate drift.  BPM alone is used as a
smoothed fallback, and the last good speed is held if timing goes missing.

``set_phase()``, ``set_speed()`` and ``set_animation()`` remain extension points
for future features; the beat relationship itself is animation metadata.
"""

from __future__ import annotations

import math
import time
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from PyQt5.QtCore import QElapsedTimer, QRectF, Qt, QTimer, pyqtSignal
from PyQt5.QtGui import (
    QBrush,
    QColor,
    QFont,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPen,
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

# Tempo smoothing for BPM-only fallback.  Beat-driven motion needs no smoothing:
# it follows the arrangement's integrated beat clock directly.
_TEMPO_TAU_SECONDS = 0.8
_MAX_TEMPO_STEP_SECONDS = 0.4
_BEAT_SYNC_TIMEOUT_SECONDS = 0.5
_MAX_BEAT_STEP = 64.0

# Adaptive visualizer budget: never starve the audio generation thread.
_MIN_FRAME_INTERVAL_MS = 33
_MAX_FRAME_INTERVAL_MS = 100
_SLOW_PAINT_MS = 14.0
_FAST_PAINT_MS = 8.0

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


def _finite(value: object) -> float | None:
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


@dataclass(frozen=True)
class MusicTiming:
    """Timing the dance panel needs, with no engine types attached.

    ``tempo_bpm`` is the mapped *musical* tempo (not the raw heart rate).
    ``beat`` is an absolute, monotonically increasing musical beat position when
    the engine exposes one.  ``paused`` freezes the pose without losing sync.
    """

    tempo_bpm: float | None = None
    beat: float | None = None
    paused: bool = False
    underruns: int = 0
    buffer_fraction: float | None = None

    @classmethod
    def from_snapshot(cls, snapshot: dict) -> "MusicTiming":
        """Extract timing from a pipeline snapshot without importing pipeline."""

        snapshot = snapshot or {}
        clock = snapshot.get("music_clock") or {}
        latest = snapshot.get("latest") or {}
        tempo = _finite(clock.get("tempo_bpm"))
        if tempo is None:
            tempo = _finite(latest.get("tempo"))
        underruns = _finite(snapshot.get("underruns"))
        return cls(
            tempo_bpm=tempo,
            beat=_finite(clock.get("beat")),
            paused=bool(clock.get("paused", snapshot.get("paused", False))),
            underruns=int(underruns or 0),
            buffer_fraction=_finite(snapshot.get("buffer_fraction")),
        )


@dataclass(frozen=True)
class _RenderMesh:
    """Polygon indices split by vertex count for fast projected-area math."""

    quads: np.ndarray
    quad_rows: np.ndarray
    other_rows: tuple[int, ...]

    @classmethod
    def from_polygons(cls, polygons: Sequence[Sequence[int]]) -> "_RenderMesh":
        quad_rows: list[int] = []
        quads: list[Sequence[int]] = []
        other_rows: list[int] = []
        for row, polygon in enumerate(polygons):
            if len(polygon) == 4:
                quad_rows.append(row)
                quads.append(polygon)
            else:
                other_rows.append(row)
        return cls(
            quads=np.asarray(quads, dtype=np.int32).reshape(-1, 4),
            quad_rows=np.asarray(quad_rows, dtype=np.int32),
            other_rows=tuple(other_rows),
        )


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
        self._render_meshes: dict[int, tuple[object, _RenderMesh]] = {}
        self._framing_span = self._common_span()
        self._beats_per_loop = {
            clip.name: max(1.0, float(clip.beats_per_loop)) for clip in self._clips
        }

        self._snapshot: dict = {}
        self._speed = 1.0
        self._sync_speed = 1.0
        self._speed_scale = 1.0
        self._music_tempo: float | None = None
        self._smoothed_tempo: float | None = None
        self._last_tempo_update = 0.0
        self._last_music_beat: float | None = None
        self._last_music_update = 0.0
        self._music_paused = False
        self._beat_synced = False
        self._frame_interval_ms = 40
        self._paint_cost_ms = 10.0
        self._slow_frames = 0
        self._fast_frames = 0
        self._audio_pressure_until = 0.0
        self._last_underruns = 0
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
        """Last session snapshot handed over to the visualizer."""

        return self._snapshot

    @property
    def phase(self) -> float:
        """Normalised loop position, 0..1."""

        if self._clip is None or self._clip.duration_ticks <= 0:
            return 0.0
        return (self._tick - self._clip.start_tick) / self._clip.duration_ticks

    def push(self, snapshot: dict) -> None:
        """Accept a session snapshot and apply its musical timing."""

        self._snapshot = snapshot or {}
        self.set_music_timing(MusicTiming.from_snapshot(self._snapshot))

    def set_music_timing(self, timing: MusicTiming) -> None:
        """Feed musical timing into the dance clock.

        This is the visualizer's clean interface to the transport: no pipeline,
        engine, timeline or mixer object is needed.  A missing tempo keeps the
        last smoothed speed; a missing beat falls back to that smoothed speed.
        """

        self._apply_music_timing(timing)

    def play(self) -> None:
        self._playing = True
        self._music_paused = False
        self._elapsed.restart()
        if self._clip is not None and not self._timer.isActive():
            self._timer.start()

    def pause(self) -> None:
        self._playing = False
        self._timer.stop()

    def is_playing(self) -> bool:
        return self._playing

    @property
    def frame_interval(self) -> int:
        """Current adaptive repaint interval in milliseconds."""

        return self._frame_interval_ms

    def speed(self) -> float:
        """Effective playback multiplier, including BPM sync and user scale."""

        return self._speed

    def set_speed(self, speed: float) -> None:
        """User playback multiplier; BPM sync scales this value."""

        value = _finite(speed)
        self._speed_scale = max(0.0, value or 0.0)
        self._refresh_sync_speed()

    def beats_per_loop(self, name: str | None = None) -> float:
        """Musical beats occupied by one animation cycle."""

        clip = self._clip if name is None else next(
            (item for item in self._clips if item.name == name), None
        )
        if clip is None:
            raise ValueError(f"unknown dance animation {name!r}")
        return self._beats_per_loop.get(clip.name, clip.beats_per_loop)

    def set_beats_per_loop(self, beats: float, name: str | None = None) -> None:
        """Adjust the beat relationship for one (or the current) animation."""

        value = _finite(beats)
        if value is None or value <= 0:
            raise ValueError("beats_per_loop must be a positive number")
        clip = self._clip if name is None else next(
            (item for item in self._clips if item.name == name), None
        )
        if clip is None:
            raise ValueError(f"unknown dance animation {name!r}")
        self._beats_per_loop[clip.name] = value
        self._refresh_sync_speed()

    def set_phase(self, phase: float) -> None:
        """Jump to a normalised point in the loop and re-anchor beat sync."""

        if self._clip is None:
            return
        self._tick = self._clip.loop_tick(
            self._clip.start_tick + self._clip.duration_ticks * float(phase)
        )
        self._last_music_beat = None
        self._elapsed.restart()
        self._request_update()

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
            self._refresh_sync_speed()
            self.clipChanged.emit(clip.name)
            self._request_update()
            return
        raise ValueError(f"unknown dance animation {name!r}")

    # -- sync / adaptation --------------------------------------------------
    def _set_frame_interval(self, milliseconds: int) -> None:
        value = int(
            max(_MIN_FRAME_INTERVAL_MS, min(_MAX_FRAME_INTERVAL_MS, milliseconds))
        )
        if value == self._frame_interval_ms:
            return
        self._frame_interval_ms = value
        if self._timer.isActive():
            self._timer.setInterval(value)

    def _adapt_frame_rate(self, paint_ms: float) -> None:
        """Trade visual FPS for headroom when painting gets expensive."""

        self._paint_cost_ms += 0.15 * (paint_ms - self._paint_cost_ms)
        if time.monotonic() < self._audio_pressure_until:
            self._set_frame_interval(_MAX_FRAME_INTERVAL_MS)
            self._slow_frames = self._fast_frames = 0
            return
        if self._paint_cost_ms > _SLOW_PAINT_MS:
            self._slow_frames += 1
            self._fast_frames = 0
            if self._slow_frames >= 3:
                self._set_frame_interval(self._frame_interval_ms + 10)
                self._slow_frames = 0
        elif self._paint_cost_ms < _FAST_PAINT_MS:
            self._fast_frames += 1
            self._slow_frames = 0
            if self._fast_frames >= 20:
                self._set_frame_interval(self._frame_interval_ms - 5)
                self._fast_frames = 0
        else:
            self._slow_frames = self._fast_frames = 0

    def _request_update(self) -> None:
        if self.isVisible() and not self.isMinimized():
            self.update()

    def _refresh_sync_speed(self) -> None:
        clip = self._clip
        if clip is not None and self._smoothed_tempo is not None:
            beats = self._beats_per_loop.get(clip.name, clip.beats_per_loop)
            if beats > 0 and clip.duration_seconds > 0:
                self._sync_speed = (
                    clip.duration_seconds * self._smoothed_tempo / (60.0 * beats)
                )
        self._speed = self._sync_speed * self._speed_scale

    def _apply_music_timing(self, timing: MusicTiming) -> None:
        now = time.monotonic()
        self._last_music_update = now
        self._music_paused = timing.paused

        # Audio health is part of the timing snapshot; use it only to throttle
        # the secondary visualizer, never to change the music itself.
        if timing.underruns > self._last_underruns:
            self._audio_pressure_until = now + 3.0
        if timing.underruns < self._last_underruns:
            self._audio_pressure_until = 0.0  # a new session reset the counter
        self._last_underruns = timing.underruns
        if timing.buffer_fraction is not None and timing.buffer_fraction < 0.25:
            self._audio_pressure_until = max(self._audio_pressure_until, now + 1.0)
        if now < self._audio_pressure_until:
            self._set_frame_interval(_MAX_FRAME_INTERVAL_MS)

        tempo = timing.tempo_bpm
        if tempo is not None and tempo > 0:
            self._music_tempo = tempo
            if self._smoothed_tempo is None:
                self._smoothed_tempo = tempo
                self._last_tempo_update = now
            else:
                elapsed = min(
                    _MAX_TEMPO_STEP_SECONDS, max(0.0, now - self._last_tempo_update)
                )
                alpha = 1.0 - math.exp(-elapsed / _TEMPO_TAU_SECONDS)
                self._smoothed_tempo += alpha * (tempo - self._smoothed_tempo)
                self._last_tempo_update = now
        self._refresh_sync_speed()

        beat = timing.beat
        if beat is None or self._clip is None or timing.paused:
            self._beat_synced = False
            return

        # A backwards jump means a new session restarted the beat clock.  Anchor
        # to the current pose instead of jumping the character.
        if self._last_music_beat is None or beat < self._last_music_beat:
            self._last_music_beat = beat
            self._beat_synced = True
            return

        delta_beats = beat - self._last_music_beat
        self._last_music_beat = beat
        self._beat_synced = True
        clip = self._clip
        if delta_beats <= 0 or delta_beats >= _MAX_BEAT_STEP:
            return
        beats = self._beats_per_loop.get(clip.name, clip.beats_per_loop)
        if beats <= 0 or clip.duration_ticks <= 0:
            return
        ticks = delta_beats / beats * clip.duration_ticks
        self._advance_by_ticks(ticks)
        self._request_update()

    # -- Qt events ---------------------------------------------------------
    def _select_next_clip(self) -> None:
        if len(self._clips) < 2:
            return
        self._clip_index = (self._clip_index + 1) % len(self._clips)
        self._clip = self._clips[self._clip_index]
        self._tick = float(self._clip.start_tick)
        self._refresh_sync_speed()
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

        # Fresh beat snapshots already moved the pose; doing timer work here as
        # well would double-count.  If snapshots stop, fall back to the smoothed
        # tempo so the dance keeps moving instead of freezing.
        timing_age = time.monotonic() - self._last_music_update
        beat_is_fresh = self._beat_synced and timing_age < _BEAT_SYNC_TIMEOUT_SECONDS
        timing_stale = timing_age >= _BEAT_SYNC_TIMEOUT_SECONDS
        if beat_is_fresh or (self._music_paused and not timing_stale):
            return
        self._beat_synced = False
        if timing_stale:
            self._music_paused = False
        advance = seconds * self._clip.ticks_per_second * self._speed
        self._advance_by_ticks(advance)
        self._request_update()

    def paintEvent(self, event) -> None:  # noqa: N802 - Qt naming
        started = time.perf_counter()
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, True)
        rect = QRectF(self.rect())
        self._paint_background(painter, rect)
        if self._clip is None:
            self._paint_error(painter, rect)
        else:
            self._paint_character(painter, rect)
        painter.end()
        self._adapt_frame_rate((time.perf_counter() - started) * 1_000.0)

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

    def _render_mesh(self, clip: DanceClip) -> _RenderMesh:
        """Return the cached polygon split for a clip's shared mesh."""

        key = id(clip.mesh)
        cached = self._render_meshes.get(key)
        if cached is None or cached[0] is not clip.mesh:
            data = _RenderMesh.from_polygons(clip.mesh.polygons)
            self._render_meshes[key] = (clip.mesh, data)
            return data
        return cached[1]

    @staticmethod
    def _projected_areas(
        clip: DanceClip,
        render: _RenderMesh,
        xs: np.ndarray,
        ys: np.ndarray,
    ) -> np.ndarray:
        """Shoelace area of every polygon in screen space.

        Most of the character is quads, so those are evaluated in one NumPy
        batch; the few triangles and high-sided caps stay in a small loop.
        """

        areas = np.empty(len(clip.mesh.polygons), dtype=np.float64)
        if render.quad_rows.size:
            quad = render.quads
            x = xs[quad]
            y = ys[quad]
            areas[render.quad_rows] = 0.5 * (
                x[:, 0] * y[:, 1]
                - x[:, 1] * y[:, 0]
                + x[:, 1] * y[:, 2]
                - x[:, 2] * y[:, 1]
                + x[:, 2] * y[:, 3]
                - x[:, 3] * y[:, 2]
                + x[:, 3] * y[:, 0]
                - x[:, 0] * y[:, 3]
            )

        polygons = clip.mesh.polygons
        for row in render.other_rows:
            polygon = polygons[row]
            area = 0.0
            last_x, last_y = xs[polygon[-1]], ys[polygon[-1]]
            for index in polygon:
                x, y = xs[index], ys[index]
                area += last_x * y - x * last_y
                last_x, last_y = x, y
            areas[row] = 0.5 * area
        return areas

    def _paint_character(self, painter: QPainter, rect: QRectF) -> None:
        assert self._clip is not None
        clip = self._clip
        points = clip.pose(self._tick)
        min_x, _, max_x, _ = clip.bounds
        scale = self._scale_for(rect)
        center_x = (min_x + max_x) * 0.5
        # The current pose's lowest point is the floor: pin it to the bottom
        # edge so the panel acts as the ground plane and foot contacts stay
        # grounded even when the two rigs have different leg proportions.
        ground_y = rect.bottom()
        floor_y = float(points[:, 1].min())

        screen_x = rect.center().x() + (points[:, 0] - center_x) * scale
        screen_y = ground_y - (points[:, 1] - floor_y) * scale

        render = self._render_mesh(clip)
        areas = self._projected_areas(clip, render, screen_x, screen_y)

        # A closed mesh projects both its front and back faces onto the same
        # silhouette.  Drawing one winding half therefore removes half the
        # subpaths without changing a pixel; the Tin Man has ~41k polygons.
        # Keep the larger half so open or one-sided details stay covered.
        positive = areas > 0.0
        negative = areas < 0.0
        if int(positive.sum()) >= int(negative.sum()):
            selected = positive
            reverse = False
        else:
            selected = negative
            reverse = True

        # One path instead of ~20k QPolygonF/QPointF objects per frame.  The
        # selected half already shares one winding direction; only the negative
        # half needs reversing before a winding-fill union.
        xs = screen_x.tolist()
        ys = screen_y.tolist()
        polygons = clip.mesh.polygons
        path = QPainterPath()
        path.setFillRule(Qt.WindingFill)
        move_to = path.moveTo
        line_to = path.lineTo
        close = path.closeSubpath
        for row in np.flatnonzero(selected).tolist():
            polygon = polygons[row]
            if reverse:
                polygon = polygon[::-1]
            first = polygon[0]
            move_to(xs[first], ys[first])
            for index in polygon[1:]:
                line_to(xs[index], ys[index])
            close()

        # Antialiasing a large subpath fill costs ~40 ms offscreen.  A crisp
        # silhouette is visually sufficient here and keeps the UI off the
        # audio thread's CPU budget.
        painter.setRenderHint(QPainter.Antialiasing, False)
        painter.setPen(Qt.NoPen)
        painter.setBrush(QBrush(QColor("#000000")))
        painter.drawPath(path)

    def _paint_error(self, painter: QPainter, rect: QRectF) -> None:
        painter.setPen(QPen(_MUTED))
        font = QFont()
        font.setPointSize(11)
        font.setBold(True)
        painter.setFont(font)
        message = self._load_error or "Dance asset is unavailable"
        painter.drawText(rect, Qt.AlignCenter, f"DANCE ASSET NOT FOUND\n{message}")
