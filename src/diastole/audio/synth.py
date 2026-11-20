"""Real-time deterministic synthesis.

Two layers live here:

* :class:`AccompanimentSynth` - pre-rendered bass/pad/lead voices pushed by the
  generation thread; the playback thread only adds scheduled slices.
* :class:`HeartbeatSynth` - a BPM-locked lub-dub heartbeat generated *inside*
  the playback thread.  It never depends on inference, so it stays stable even
  when MRT2 stalls.

Both are mono; the mixer handles stereo placement and gains.
"""

from __future__ import annotations

import bisect
import math
import threading

import numpy as np

from diastole.config import ArrangementConfig
from diastole.music.midi_render import render_voice

# The sweet spot is specified in *raw* BPM (60-90).  These are the corresponding
# mapped heartbeat tempos with the default mapping (69 and 88.5).  The small
# margin keeps the whole 60-90 range at factor 0, while the full-strength edges
# are reached by raw 40 (mapped 56) and raw 180 (mapped 147).
_SWEET_TEMPO_LOW = 66.0
_SWEET_TEMPO_HIGH = 92.0
_FULL_TEMPO_LOW = 56.0
_FULL_TEMPO_HIGH = 130.0
# The extreme heartbeat decays to 66% of the configured decay, i.e. 1.35 *
# 0.66 ~= 0.90 with the defaults.  That is enough to stop tails piling up at
# mapped tempo 147 without making the pulse dry.
_EXTREME_DECAY_RATIO = 0.66
# Fraction of a short voice that receives a soft raised-cosine end fade when the
# extreme factor is active.  Zero in the sweet spot, so those voices are bit-for-
# bit identical to the previous renderer.
_VOICE_END_FADE = 0.20


def extreme_tempo_factor(tempo_bpm: float) -> float:
    """Return a smooth 0..1 stabilisation amount for a *mapped* tempo.

    The default 60-90 BPM sweet spot maps to 69-88.5; that interval has a dead
    zone where this function returns exactly 0. Below raw 40 / above roughly raw
    155 the factor reaches 1, with a smoothstep ramp in between so moving the
    live BPM never produces an audible step.
    """

    value = float(tempo_bpm)
    if not math.isfinite(value) or value <= 0.0:
        return 0.0
    if value <= _FULL_TEMPO_LOW or value >= _FULL_TEMPO_HIGH:
        return 1.0
    if value < _SWEET_TEMPO_LOW:
        x = (_SWEET_TEMPO_LOW - value) / (_SWEET_TEMPO_LOW - _FULL_TEMPO_LOW)
    elif value <= _SWEET_TEMPO_HIGH:
        return 0.0
    else:
        x = (value - _SWEET_TEMPO_HIGH) / (_FULL_TEMPO_HIGH - _SWEET_TEMPO_HIGH)
    return float(x * x * (3.0 - 2.0 * x))


def voice_end_fade(factor: float) -> float:
    """End-fade fraction for short voices at the given extreme factor."""

    return _VOICE_END_FADE * min(1.0, max(0.0, float(factor)))


class AccompanimentSynth:
    """Pending deterministic voices, rendered by the generation thread."""

    def __init__(self, sample_rate: int = 48_000, max_pending: int = 512) -> None:
        self.sample_rate = int(sample_rate)
        self.max_pending = int(max_pending)
        self._voices: list[tuple[int, np.ndarray]] = []
        self._starts: list[int] = []
        self._lock = threading.Lock()
        self.dropped = 0

    def add(
        self,
        start_sample: int,
        kind: str,
        pitch: int,
        duration: float,
        velocity: float,
        *,
        timbre: object | None = None,
        fit_release: float = 0.0,
    ) -> None:
        wave = render_voice(
            kind,
            pitch,
            duration,
            velocity,
            self.sample_rate,
            timbre=timbre,
            fit_release=fit_release,
        )
        start = int(start_sample)
        with self._lock:
            index = bisect.bisect_left(self._starts, start)
            self._starts.insert(index, start)
            self._voices.insert(index, (start, wave))
            if len(self._voices) > self.max_pending:
                # Drop the oldest pending voice rather than growing without
                # bound if the playback thread is not consuming.
                self._starts.pop(0)
                self._voices.pop(0)
                self.dropped += 1

    def render(self, start_sample: int, frames: int) -> np.ndarray:
        frames = max(0, int(frames))
        out = np.zeros(frames, dtype=np.float32)
        if frames == 0:
            return out
        end = start_sample + frames
        with self._lock:
            keep: list[tuple[int, np.ndarray]] = []
            keep_starts: list[int] = []
            for start, wave in self._voices:
                voice_end = start + wave.shape[0]
                if voice_end <= start_sample:
                    continue
                if start < end:
                    lo = max(start_sample, start)
                    hi = min(end, voice_end)
                    if hi > lo:
                        out[lo - start_sample : hi - start_sample] += wave[
                            lo - start : hi - start
                        ]
                if voice_end > end:
                    keep.append((start, wave))
                    keep_starts.append(start)
            self._voices = keep
            self._starts = keep_starts
        return out

    @property
    def pending(self) -> int:
        with self._lock:
            return len(self._voices)

    def clear(self) -> None:
        with self._lock:
            self._voices.clear()
            self._starts.clear()


def _lowpassed_noise(
    rng: np.random.Generator, n: int, sample_rate: int, cutoff_hz: float
) -> np.ndarray:
    """Cheap one-pole low-passed noise for a tactile, non-metallic attack."""

    alpha = math.exp(-2.0 * math.pi * min(0.45 * sample_rate, cutoff_hz) / sample_rate)
    raw = rng.standard_normal(n).astype(np.float64)
    out = np.empty(n, dtype=np.float32)
    state = 0.0
    for i, value in enumerate(raw):
        state = (1.0 - alpha) * value + alpha * state
        out[i] = state
    return out


def _thump(
    sample_rate: int,
    *,
    f_start: float,
    f_end: float,
    decay: float,
    amplitude: float,
    seed: int = 0,
    organic_noise: float = 0.05,
    body: float = 0.24,
) -> np.ndarray:
    length = max(1, int(round(decay * 5.0 * sample_rate)))
    t = np.arange(length, dtype=np.float64) / sample_rate
    freq = f_end + (f_start - f_end) * np.exp(-t / 0.025)
    phase = 2.0 * math.pi * np.cumsum(freq) / sample_rate
    # A slightly slower attack removes the synthetic click without softening
    # the low body.  The second harmonic adds audible weight without lowering
    # the fundamental: that is what makes the thump read as a heartbeat rather
    # than as another sub-bass note.
    env = np.exp(-t / decay) * (1.0 - np.exp(-t / 0.0045))
    second = body * np.sin(2.0 * phase)
    thump = (np.sin(phase) + second) * env
    if organic_noise > 0:
        rng = np.random.default_rng(int(seed))
        noise = _lowpassed_noise(rng, length, sample_rate, 190.0)
        thump += organic_noise * noise * np.exp(-t / 0.045) * (
            1.0 - np.exp(-t / 0.001)
        )
    return (amplitude * thump).astype(np.float32)


def _tick(sample_rate: int, amplitude: float) -> np.ndarray:
    decay = 0.010
    length = max(1, int(round(decay * 5.0 * sample_rate)))
    t = np.arange(length, dtype=np.float64) / sample_rate
    env = np.exp(-t / decay)
    # A low tick is only used when explicitly requested; the old 620 Hz click
    # was the main source of the metallic edge in iteration 3.
    return (amplitude * np.sin(2.0 * math.pi * 320.0 * t) * env).astype(np.float32)


class _OnePoleLowpass:
    """Stateful one-pole low-pass so filtering is continuous across blocks."""

    def __init__(self, cutoff_hz: float, sample_rate: int) -> None:
        cutoff = min(0.45 * sample_rate, max(10.0, float(cutoff_hz)))
        self.alpha = math.exp(-2.0 * math.pi * cutoff / int(sample_rate))
        self.state = 0.0

    def process(self, x: np.ndarray) -> np.ndarray:
        if x.size == 0:
            return x
        alpha = self.alpha
        # One-pole IIR written as a cumulative recursion; the loop is over a
        # 20 ms block (960 samples), cheap next to inference.
        out = np.empty_like(x, dtype=np.float32)
        state = self.state
        for i, value in enumerate(x):
            state = (1.0 - alpha) * float(value) + alpha * state
            out[i] = state
        self.state = state
        return out

    def reset(self) -> None:
        self.state = 0.0


class HeartbeatSynth:
    """Sample-accurate, BPM-locked heartbeat/percussion layer.

    The sound is deliberately a low, rounded body thump rather than a digital
    click: a pitch-dropping sine body, a gentle bus low-pass and soft saturation.
    Timing is still exactly derived from the mapped BPM, so the electronic
    groove and the physical pulse share one clock.
    """

    def __init__(
        self,
        sample_rate: int = 48_000,
        config: ArrangementConfig | None = None,
    ) -> None:
        self.sample_rate = int(sample_rate)
        self.config = config or ArrangementConfig()
        self._bpm = 60.0
        self._beat = 0.0  # absolute musical beat position
        self._lock = threading.Lock()
        scale = max(0.5, float(self.config.heartbeat_decay_scale))
        tight_scale = max(0.5, scale * _EXTREME_DECAY_RATIO)
        # Deterministic per-beat variation: a small bank of precomputed thumps
        # is selected by beat index.  This breaks the "same sample every beat"
        # machine-gun quality without adding any random state or latency to the
        # audio thread.  Organic amount is clamped to a musically safe range.
        self._organic = min(0.20, max(0.0, float(self.config.heartbeat_organic)))
        self._body = min(0.45, max(0.0, float(self.config.heartbeat_body)))
        variants = 4 if self._organic > 0 else 1

        def build(decay_scale: float) -> tuple[list[np.ndarray], list[np.ndarray]]:
            lub: list[np.ndarray] = []
            dub: list[np.ndarray] = []
            for index in range(variants):
                wobble = 1.0 + self._organic * math.sin(index * 2.1)
                noise = max(0.0, self._organic * 1.5)
                lub.append(
                    _thump(
                        self.sample_rate,
                        f_start=72.0 * wobble,
                        f_end=36.0 * wobble,
                        decay=0.155 * decay_scale * (1.0 + 0.03 * math.sin(index * 1.3)),
                        amplitude=1.00 * (1.0 - 0.5 * self._organic * (index % 2)),
                        seed=100 + index,
                        organic_noise=noise,
                        body=self._body,
                    )
                )
                dub.append(
                    _thump(
                        self.sample_rate,
                        f_start=60.0 * wobble,
                        f_end=32.0 * wobble,
                        decay=0.125 * decay_scale * (1.0 + 0.03 * math.cos(index * 1.7)),
                        amplitude=0.52 * (1.0 - 0.5 * self._organic * (index % 2)),
                        seed=200 + index,
                        organic_noise=noise,
                        body=self._body,
                    )
                )
            return lub, dub

        self._lub_variants, self._dub_variants = build(scale)
        # A second, tighter bank is used only outside the sweet spot.  Keeping
        # both banks immutable avoids rebuilding samples in the audio thread.
        self._lub_tight, self._dub_tight = build(tight_scale)
        self._lub = self._lub_variants[0]
        self._dub = self._dub_variants[0]
        self._factor = 0.0
        self._tick = _tick(self.sample_rate, 0.055)
        cutoff = float(self.config.heartbeat_lowpass_hz)
        self._lowpass = (
            _OnePoleLowpass(cutoff, self.sample_rate) if cutoff > 0 else None
        )
        self._drive = max(0.0, float(self.config.heartbeat_drive))
        self._beat_events = 0
        # Audio from thumps that started in an earlier block and are still
        # decaying.  Without this, each 20 ms block truncates the thump tail,
        # which is what made the live pulse sound thin and clicky compared with
        # an offline render.  It is stored pre-filter so the one-pole low-pass
        # stays continuous.
        self._tail = np.zeros(0, dtype=np.float32)

    def set_bpm(self, bpm: float) -> None:
        if math.isfinite(bpm) and bpm > 0:
            with self._lock:
                self._bpm = float(bpm)
                self._factor = (
                    extreme_tempo_factor(self._bpm)
                    if self.config.extreme_bpm_stabilization
                    else 0.0
                )

    @property
    def bpm(self) -> float:
        with self._lock:
            return self._bpm

    @property
    def extreme_factor(self) -> float:
        with self._lock:
            return self._factor

    @property
    def beat(self) -> float:
        with self._lock:
            return self._beat

    def reset(self) -> None:
        with self._lock:
            self._beat = 0.0
            self._tail = np.zeros(0, dtype=np.float32)
        if self._lowpass is not None:
            self._lowpass.reset()

    def _pattern_offsets(self) -> list[tuple[float, str]]:
        pattern = self.config.heartbeat_pattern
        offsets: list[tuple[float, str]] = []
        if pattern == "heartbeat":
            offsets.append((0.0, "lub"))
            offsets.append((0.28, "dub"))
        elif pattern == "kick":
            offsets.append((0.0, "lub"))
        else:  # pulse
            offsets.append((0.0, "lub"))
        if self.config.heartbeat_subdivision >= 2:
            for sub in range(1, self.config.heartbeat_subdivision):
                offsets.append((sub / self.config.heartbeat_subdivision, "tick"))
        return offsets

    def render(self, start_sample: int, frames: int) -> np.ndarray:
        frames = max(0, int(frames))
        out = np.zeros(frames, dtype=np.float32)
        if frames == 0 or not self.config.heartbeat:
            return out
        with self._lock:
            bpm = self._bpm
            factor = self._factor
            start = self._beat
            tail = self._tail
            self._tail = np.zeros(0, dtype=np.float32)
        spb_samples = 60.0 / max(1.0, bpm) * self.sample_rate
        end = start + frames / max(1e-9, spb_samples)
        offsets = self._pattern_offsets()

        # Continue thumps that began in an earlier block.  ``rest`` collects the
        # part of any signal that extends past this block so it is heard next
        # time instead of being cut off at the block boundary.
        if tail.size:
            head = min(frames, tail.size)
            out[:head] += tail[:head]
        rest = (
            tail[frames:].copy()
            if tail.size > frames
            else np.zeros(0, dtype=np.float32)
        )

        def variant(kind: str, index: int) -> np.ndarray:
            if kind == "lub":
                normal = self._lub_variants
                tight = self._lub_tight
            else:
                normal = self._dub_variants
                tight = self._dub_tight
            index %= len(normal)
            if factor <= 0.0:
                # Byte-for-byte the original bank in the sweet spot.
                return normal[index]
            if factor >= 1.0:
                return tight[index]
            length = max(normal[index].size, tight[index].size)
            blended = np.zeros(length, dtype=np.float32)
            blended[: normal[index].size] += normal[index] * (1.0 - factor)
            blended[: tight[index].size] += tight[index] * factor
            return blended

        def emit(signal: np.ndarray, sample: int) -> None:
            nonlocal rest
            if signal.size == 0:
                return
            sample = int(sample)
            dst = max(0, sample)
            src = max(0, -sample)
            count = min(frames - dst, signal.size - src)
            if count > 0:
                out[dst : dst + count] += signal[src : src + count]
            beyond = signal.size - (frames - sample)
            if beyond > 0:
                chunk = signal[signal.size - beyond :]
                if rest.size < chunk.size:
                    rest = np.pad(rest, (0, chunk.size - rest.size))
                rest[: chunk.size] += chunk

        for offset, kind in offsets:
            k = math.floor(start - offset)
            beat = k + offset
            while beat < start - 1e-9:
                beat += 1.0
            while beat < end - 1e-9:
                sample = int(round((beat - start) * spb_samples))
                accent = abs(beat - round(beat)) < 1e-6 and (
                    int(round(beat)) % max(1, self.config.accent_every) == 0
                )
                if kind == "lub":
                    amp = 1.15 if accent else 0.92
                    beat_index = int(round(beat))
                    lub = variant("lub", beat_index)
                    emit(lub * amp, sample)
                    self._beat_events += 1
                elif kind == "dub":
                    amp = 0.70 if accent else 0.50
                    # The dub follows the same beat as its lub, so it uses the
                    # same variant index for a coherent per-beat timbre.
                    beat_index = int(round(beat))
                    dub = variant("dub", beat_index)
                    emit(dub * amp, sample)
                else:
                    emit(self._tick * (1.1 if accent else 0.7), sample)
                beat += 1.0

        with self._lock:
            self._beat = end
            self._tail = rest

        # Warm, rounded bus: low-pass, then a gentle tanh drive.  Both are
        # applied after all thumps are summed, so overlapping lub/dub events
        # saturate together instead of independently.
        filtered = self._lowpass.process(out) if self._lowpass is not None else out
        if self._drive > 1.0:
            driven = np.tanh(self._drive * filtered) / math.tanh(self._drive)
        else:
            driven = filtered
        return (0.92 * driven).astype(np.float32)

    @property
    def beat_events(self) -> int:
        return self._beat_events
