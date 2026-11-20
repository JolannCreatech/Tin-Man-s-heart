"""Multi-layer mixer and real-time layer controller.

The playback thread calls :meth:`RealtimeLayers.process` once per block.  It
renders the deterministic heartbeat, harmony/bass and percussion buses at the
current sample position, then mixes:

    master * (heartbeat*gain + harmony*gain + percussion*gain + MRT2*gain
              + optional reference*gain)
    -> limiter -> clip

The percussion bus is intentionally *not* sidechained: the snare/clap groove
must stay punchy.  MRT2 is ducked by both heartbeat and percussion transients so
the atmosphere never fights the rhythm.  Gains are smoothed and the limiter
uses instantaneous attack with a smooth release so the output cannot clip.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from scipy.signal import butter, lfilter

from diastole.config import ArrangementConfig, MixConfig, SAMPLE_RATE
from diastole.audio.synth import AccompanimentSynth, HeartbeatSynth, voice_end_fade


class LayerFilter:
    """Stateful high-pass + low-pass pair for one stereo layer.

    MRT2 is used as atmosphere in the electronic mix, so its low end and the
    brittle top are removed before it reaches the bus.  Filter state persists
    across blocks, which keeps the response continuous (no per-block clicks).
    """

    def __init__(
        self,
        sample_rate: int,
        highpass_hz: float | None = None,
        lowpass_hz: float | None = None,
        order: int = 2,
    ) -> None:
        self.sample_rate = int(sample_rate)
        nyquist = 0.5 * self.sample_rate
        high = min(0.45 * self.sample_rate, max(10.0, float(highpass_hz or 0.0)))
        if highpass_hz and high >= nyquist:
            highpass_hz = None
        low = min(0.45 * self.sample_rate, max(10.0, float(lowpass_hz or 0.0)))

        self._hp: tuple[np.ndarray, np.ndarray] | None = None
        self._lp: tuple[np.ndarray, np.ndarray] | None = None
        if highpass_hz:
            b, a = butter(order, high, btype="highpass", fs=self.sample_rate)
            self._hp = (b, a)
        if lowpass_hz and low < nyquist:
            b, a = butter(order, low, btype="lowpass", fs=self.sample_rate)
            self._lp = (b, a)
        self._hp_state: np.ndarray | None = None
        self._lp_state: np.ndarray | None = None

    def process(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float32)
        if x.ndim == 1:
            x = x[:, None]
        if x.size == 0:
            return x
        channels = x.shape[1]
        if self._hp is not None:
            b, a = self._hp
            if self._hp_state is None or self._hp_state.shape[1] != channels:
                self._hp_state = np.zeros((max(len(a), len(b)) - 1, channels), dtype=np.float64)
            x, self._hp_state = lfilter(b, a, x, axis=0, zi=self._hp_state)
        if self._lp is not None:
            b, a = self._lp
            if self._lp_state is None or self._lp_state.shape[1] != channels:
                self._lp_state = np.zeros((max(len(a), len(b)) - 1, channels), dtype=np.float64)
            x, self._lp_state = lfilter(b, a, x, axis=0, zi=self._lp_state)
        return np.ascontiguousarray(x, dtype=np.float32)



class SmoothedGain:
    """One-pole gain smoother that can be read block by block."""

    def __init__(self, target: float, sample_rate: int, seconds: float) -> None:
        self.sample_rate = int(sample_rate)
        self.target = float(target)
        self.current = float(target)
        self.decay = (
            math.exp(-1.0 / max(1.0, float(seconds) * self.sample_rate))
            if seconds > 0
            else 0.0
        )

    def set(self, target: float) -> None:
        self.target = max(0.0, float(target))

    def process(self, frames: int) -> np.ndarray:
        frames = max(0, int(frames))
        if frames == 0:
            return np.zeros(0, dtype=np.float32)
        if self.decay <= 0.0:
            self.current = self.target
            return np.full(frames, self.target, dtype=np.float32)
        ramp = self.decay ** np.arange(frames, dtype=np.float64)
        values = self.target + (self.current - self.target) * ramp
        self.current = float(values[-1])
        return values.astype(np.float32)


class Limiter:
    """Instant-attack / smooth-release limiter with a hard safety clip."""

    def __init__(
        self, threshold: float, sample_rate: int, release_seconds: float
    ) -> None:
        self.threshold = float(min(0.999, max(0.05, threshold)))
        self.sample_rate = int(sample_rate)
        self.release = max(1e-4, float(release_seconds))
        self.gain = 1.0
        self.reductions = 0

    def process(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float32)
        if x.size == 0:
            return x
        frames = x.shape[0]
        env = np.max(np.abs(x), axis=1) if x.ndim == 2 else np.abs(x)
        desired = np.minimum(1.0, self.threshold / np.maximum(env, 1e-9))
        alpha = 1.0 - math.exp(-1.0 / (self.release * self.sample_rate))
        gain = np.empty(frames, dtype=np.float64)
        g = self.gain
        reduced = False
        for i in range(frames):
            d = float(desired[i])
            if d < g:
                g = d
                reduced = True
            else:
                g += (d - g) * alpha
            gain[i] = g
        self.gain = g
        if reduced:
            self.reductions += 1
        if x.ndim == 1:
            return (x * gain.astype(np.float32)).astype(np.float32)
        return (x * gain[:, None].astype(np.float32)).astype(np.float32)


class DownwardExpander:
    """Gentle noise-floor expander for a single layer.

    The MRT2 stream never goes truly silent: between musical events it emits a
    mid-range bed that reads as background noise.  Removing MRT2 from a
    diagnostic capture removed that bed, so the correction is applied to this
    bus only.  Above ``threshold_db`` the signal is untouched; below it the gain
    follows a soft expansion curve.  With a 4:1 ratio a bed 10 dB under the
    threshold is attenuated by about 30 dB, while active texture passes through.
    The gain is smoothed so the atmosphere breathes instead of gating abruptly.
    """

    def __init__(
        self,
        threshold_db: float,
        ratio: float,
        sample_rate: int,
        *,
        attack_seconds: float = 0.004,
        release_seconds: float = 0.20,
        smooth_seconds: float = 0.06,
    ) -> None:
        self.sample_rate = int(sample_rate)
        self.threshold = 10.0 ** (float(threshold_db) / 20.0)
        self.ratio = max(1.0, float(ratio))
        self.attack = 1.0 - math.exp(
            -1.0 / max(1.0, attack_seconds * self.sample_rate)
        )
        self.release = 1.0 - math.exp(
            -1.0 / max(1.0, release_seconds * self.sample_rate)
        )
        self.smooth = 1.0 - math.exp(
            -1.0 / max(1.0, smooth_seconds * self.sample_rate)
        )
        self.envelope = 0.0
        self.gain = 1.0

    def process(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float32)
        if x.size == 0:
            return x
        frames = x.shape[0]
        env = np.max(np.abs(x), axis=1) if x.ndim == 2 else np.abs(x)
        gain = np.empty(frames, dtype=np.float32)
        e = self.envelope
        g = self.gain
        for i in range(frames):
            sample = float(env[i])
            # Fast attack, slow release so a transient is not missed but the
            # expander does not chatter on the decay of a texture.
            coefficient = self.attack if sample > e else self.release
            e += (sample - e) * coefficient
            level = e / max(self.threshold, 1e-9)
            target = 1.0 if level >= 1.0 else max(1e-4, level) ** (self.ratio - 1.0)
            # Recover slowly, close quickly enough to catch the noise bed.
            coefficient = self.smooth if target > g else self.attack
            g += (target - g) * coefficient
            gain[i] = g
        self.envelope = e
        self.gain = g
        if x.ndim == 1:
            return (x * gain).astype(np.float32)
        return (x * gain[:, None]).astype(np.float32)


class LayerMixer:
    """Per-layer gains, optional ducking, limiter and reference playback."""

    def __init__(self, config: MixConfig | None = None, sample_rate: int = SAMPLE_RATE) -> None:
        self.config = config or MixConfig()
        self.sample_rate = int(sample_rate)
        smooth = self.config.smooth_gain_seconds
        self.gain_heart = SmoothedGain(self.config.heartbeat_gain, sample_rate, smooth)
        self.gain_accomp = SmoothedGain(
            self.config.accompaniment_gain, sample_rate, smooth
        )
        self.gain_percussion = SmoothedGain(
            self.config.percussion_gain, sample_rate, smooth
        )
        self.gain_mrt2 = SmoothedGain(self.config.mrt2_gain, sample_rate, smooth)
        self.gain_reference = SmoothedGain(
            self.config.reference_gain, sample_rate, smooth
        )
        self.gain_master = SmoothedGain(self.config.master_gain, sample_rate, smooth)
        self.limiter = Limiter(
            self.config.limiter_threshold,
            sample_rate,
            self.config.limiter_release_seconds,
        )
        self.mrt2_filter = (
            LayerFilter(
                sample_rate,
                highpass_hz=self.config.mrt2_highpass_hz,
                lowpass_hz=self.config.mrt2_lowpass_hz,
            )
            if self.config.mrt2_filter
            else None
        )
        self.mrt2_gate = (
            DownwardExpander(
                self.config.mrt2_gate_threshold_db,
                self.config.mrt2_gate_ratio,
                sample_rate,
                release_seconds=self.config.mrt2_gate_release_seconds,
            )
            if self.config.mrt2_noise_gate
            else None
        )
        self._duck_env = 0.0
        self._duck_decay = math.exp(
            -1.0 / max(1e-4, self.config.duck_release_seconds * sample_rate)
        )
        # Percussion transients duck MRT2 only, with a slightly faster release
        # so the atmosphere breathes between hits rather than pumping slowly.
        self._perc_env = 0.0
        self._perc_decay = math.exp(
            -1.0 / max(1e-4, 0.6 * self.config.duck_release_seconds * sample_rate)
        )
        self._reference: np.ndarray | None = None
        self.peak = 0.0
        self.clipped = 0

    def set_reference(self, audio: np.ndarray | None) -> None:
        if audio is None:
            self._reference = None
            return
        data = np.asarray(audio, dtype=np.float32)
        if data.ndim == 1:
            data = np.stack([data, data], axis=1)
        if data.shape[1] == 1:
            data = np.concatenate([data, data], axis=1)
        self._reference = np.ascontiguousarray(data[:, :2])

    def _reference_block(self, start_sample: int, frames: int) -> np.ndarray | None:
        if self._reference is None or self._reference.shape[0] == 0:
            return None
        length = self._reference.shape[0]
        idx = (start_sample + np.arange(frames)) % length
        return self._reference[idx]

    def process(
        self,
        mrt2: np.ndarray,
        heartbeat: np.ndarray,
        accompaniment: np.ndarray,
        start_sample: int = 0,
        percussion: np.ndarray | None = None,
    ) -> np.ndarray:
        mrt2 = np.asarray(mrt2, dtype=np.float32)
        if mrt2.ndim == 1:
            mrt2 = np.stack([mrt2, mrt2], axis=1)
        frames = mrt2.shape[0]
        if frames == 0:
            return mrt2

        heart = np.asarray(heartbeat, dtype=np.float32).reshape(-1, 1)
        accomp = np.asarray(accompaniment, dtype=np.float32).reshape(-1, 1)
        if percussion is None:
            perc = np.zeros((frames, 1), dtype=np.float32)
        else:
            perc = np.asarray(percussion, dtype=np.float32).reshape(-1, 1)
        if heart.shape[0] < frames:
            heart = np.pad(heart, ((0, frames - heart.shape[0]), (0, 0)))
        if accomp.shape[0] < frames:
            accomp = np.pad(accomp, ((0, frames - accomp.shape[0]), (0, 0)))
        if perc.shape[0] < frames:
            perc = np.pad(perc, ((0, frames - perc.shape[0]), (0, 0)))

        g_heart = self.gain_heart.process(frames)[:, None]
        g_accomp = self.gain_accomp.process(frames)[:, None]
        g_perc = self.gain_percussion.process(frames)[:, None]
        g_mrt2 = self.gain_mrt2.process(frames)[:, None]
        g_master = self.gain_master.process(frames)[:, None]

        if self.mrt2_filter is not None:
            mrt2 = self.mrt2_filter.process(mrt2)
        if self.mrt2_gate is not None:
            mrt2 = self.mrt2_gate.process(mrt2)

        # Heartbeat sidechain: ducks MRT2 and the harmony bus, never percussion.
        if self.config.ducking > 0:
            env = np.abs(heart[:, 0])
            duck = np.empty(frames, dtype=np.float32)
            e = self._duck_env
            for i in range(frames):
                e = max(float(env[i]), e * self._duck_decay)
                duck[i] = 1.0 - self.config.ducking * min(1.0, e / 0.5)
            self._duck_env = e
            duck = duck[:, None]
        else:
            duck = np.ones((frames, 1), dtype=np.float32)

        # Percussion sidechain: extra ducking of MRT2 only, so snare/clap hits
        # open a pocket in the atmosphere without dulling the groove itself.
        if self.config.duck_percussion > 0 and percussion is not None:
            env = np.abs(perc[:, 0])
            perc_duck = np.empty(frames, dtype=np.float32)
            e = self._perc_env
            for i in range(frames):
                e = max(float(env[i]), e * self._perc_decay)
                perc_duck[i] = 1.0 - self.config.duck_percussion * min(
                    1.0, e / 0.35
                )
            self._perc_env = e
            mrt2_duck = duck * perc_duck[:, None]
        else:
            mrt2_duck = duck

        mixed = (
            mrt2 * g_mrt2 * mrt2_duck
            + heart * g_heart
            + accomp * g_accomp * duck
            + perc * g_perc
        )
        ref = self._reference_block(start_sample, frames)
        if ref is not None:
            mixed = mixed + ref * self.gain_reference.process(frames)[:, None]

        mixed = mixed * g_master
        mixed = self.limiter.process(mixed)
        np.clip(mixed, -1.0, 1.0, out=mixed)
        if mixed.size:
            self.peak = max(self.peak, float(np.max(np.abs(mixed))))
        return np.ascontiguousarray(mixed, dtype=np.float32)


class RealtimeLayers:
    """Everything the playback thread needs to render the non-MRT2 layers."""

    # Voices that belong to the rhythm bus rather than the harmony/bass bus.
    PERCUSSION_KINDS = frozenset(
        {"snare", "clap", "hat", "openhat", "shaker", "tom", "kick"}
    )

    def __init__(
        self,
        mix_config: MixConfig | None = None,
        arrangement_config: ArrangementConfig | None = None,
        sample_rate: int = SAMPLE_RATE,
    ) -> None:
        self.mix_config = mix_config or MixConfig()
        self.arrangement_config = arrangement_config or ArrangementConfig()
        self.sample_rate = int(sample_rate)
        self.heartbeat = HeartbeatSynth(sample_rate, self.arrangement_config)
        self.accompaniment = AccompanimentSynth(sample_rate)
        self.percussion = AccompanimentSynth(sample_rate)
        self.mixer = LayerMixer(self.mix_config, sample_rate)
        # The active style swaps the instrument palette of these two buses.
        # The heartbeat synth and every mixer gain stay untouched.
        self.style: object | None = None
        self._extreme_factor = 0.0

    def set_style_preset(self, preset: object | None) -> None:
        """Use ``preset`` for newly scheduled accompaniment/percussion voices."""

        self.style = preset

    def set_bpm(self, bpm: float) -> None:
        self.heartbeat.set_bpm(bpm)
        self._extreme_factor = self.heartbeat.extreme_factor

    def add_accompaniment(
        self, start_sample: int, kind: str, pitch: int, duration: float, velocity: float
    ) -> None:
        """Queue one deterministic voice, routing percussion to its own bus."""

        target = (
            self.percussion if kind in self.PERCUSSION_KINDS else self.accompaniment
        )
        target.add(
            start_sample,
            kind,
            pitch,
            duration,
            velocity,
            timbre=self.style,
            fit_release=voice_end_fade(self._extreme_factor),
        )

    def clear(self) -> None:
        self.accompaniment.clear()
        self.percussion.clear()

    def process(self, block: np.ndarray, start_sample: int) -> np.ndarray:
        frames = int(np.asarray(block).shape[0])
        heart = self.heartbeat.render(start_sample, frames)
        accomp = self.accompaniment.render(start_sample, frames)
        perc = self.percussion.render(start_sample, frames)
        return self.mixer.process(
            block,
            heart,
            accomp,
            start_sample=start_sample,
            percussion=perc,
        )

    def stats(self) -> dict:
        return {
            "heartbeat_gain": round(self.mix_config.heartbeat_gain, 3),
            "accompaniment_gain": round(self.mix_config.accompaniment_gain, 3),
            "percussion_gain": round(self.mix_config.percussion_gain, 3),
            "mrt2_gain": round(self.mix_config.mrt2_gain, 3),
            "reference_gain": round(self.mix_config.reference_gain, 3),
            "master_gain": round(self.mix_config.master_gain, 3),
            "ducking": round(self.mix_config.ducking, 3),
            "duck_percussion": round(self.mix_config.duck_percussion, 3),
            "mrt2_filter": bool(self.mixer.mrt2_filter is not None),
            "mrt2_highpass_hz": round(self.mix_config.mrt2_highpass_hz, 1),
            "mrt2_lowpass_hz": round(self.mix_config.mrt2_lowpass_hz, 1),
            "mrt2_noise_gate": bool(self.mix_config.mrt2_noise_gate),
            "pending_voices": self.accompaniment.pending + self.percussion.pending,
            "pending_percussion_voices": self.percussion.pending,
            "dropped_voices": self.accompaniment.dropped + self.percussion.dropped,
            "limiter_reductions": self.mixer.limiter.reductions,
            "mix_peak": round(self.mixer.peak, 4),
            "clipped_samples": self.mixer.clipped,
            "heartbeat_bpm": round(self.heartbeat.bpm, 2),
            "extreme_tempo_factor": round(self.heartbeat.extreme_factor, 3),
            "heartbeat_beat": round(self.heartbeat.beat, 3),
            "heartbeat_beat_events": self.heartbeat.beat_events,
        }
