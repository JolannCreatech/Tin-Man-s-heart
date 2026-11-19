"""Tiny rolling FFT analyser used by the desktop spectrum display.

It sees the *final mixed block* (after heartbeat, accompaniment and limiting),
so the Qt spectrum shows the music the listener actually hears.  Analysis is
cheap enough to run at the UI poll rate: one rFFT over ~1 k samples.
"""

from __future__ import annotations

import threading

import numpy as np

SPECTRUM_BINS = 64


class AudioMonitor:
    """Thread-safe tap producing normalised spectrum bins and level meters."""

    def __init__(self, sample_rate: int = 48_000, history: int = 1024) -> None:
        self.sample_rate = int(sample_rate)
        self.history = int(history)
        self._buffer = np.zeros(self.history, dtype=np.float32)
        self._index = 0
        self._count = 0
        self._lock = threading.Lock()

    def push(self, block: np.ndarray) -> None:
        """Append one mixed playback block (called from the audio thread)."""

        data = np.asarray(block, dtype=np.float32)
        if data.ndim == 2:
            data = data.mean(axis=1)
        data = data.ravel()
        n = min(len(data), self.history)
        if n <= 0:
            return
        chunk = data[-n:]
        with self._lock:
            end = self._index + n
            if end <= self.history:
                self._buffer[self._index : end] = chunk
            else:
                first = self.history - self._index
                self._buffer[self._index:] = chunk[:first]
                self._buffer[: n - first] = chunk[first:]
            self._index = end % self.history
            self._count = min(self.history, self._count + n)

    def _ordered(self) -> np.ndarray:
        with self._lock:
            if self._count == 0:
                return np.zeros(0, dtype=np.float32)
            if self._count < self.history:
                return self._buffer[: self._count].copy()
            return np.concatenate(
                (self._buffer[self._index :], self._buffer[: self._index])
            )

    def snapshot(self) -> dict:
        data = self._ordered()
        if data.size == 0:
            return {
                "spectrum": [0.0] * SPECTRUM_BINS,
                "rms": 0.0,
                "peak": 0.0,
                "bands": [0.0, 0.0, 0.0],
            }

        peak = float(np.max(np.abs(data)))
        rms = float(np.sqrt(np.mean(data**2)))

        spectrum: list[float] = [0.0] * SPECTRUM_BINS
        bands = [0.0, 0.0, 0.0]
        segment = data[-min(1024, len(data)) :]
        if len(segment) >= 16:
            windowed = segment * np.hanning(len(segment))
            magnitudes = np.abs(np.fft.rfft(windowed))
            edges = np.linspace(0, len(magnitudes), SPECTRUM_BINS + 1).astype(int)
            values = []
            for i in range(SPECTRUM_BINS):
                lo = edges[i]
                hi = max(lo + 1, edges[i + 1])
                values.append(
                    float(np.max(magnitudes[lo:hi])) if lo < len(magnitudes) else 0.0
                )
            reference = max(values) or 1.0
            spectrum = [min(1.0, value / reference) for value in values]

            freqs = np.fft.rfftfreq(len(segment), 1.0 / self.sample_rate)
            for i, (low, high) in enumerate(
                ((0.0, 250.0), (250.0, 2000.0), (2000.0, 20000.0))
            ):
                mask = (freqs >= low) & (freqs < high)
                if np.any(mask):
                    bands[i] = min(1.0, float(np.max(magnitudes[mask])) / reference)

        return {
            "spectrum": spectrum,
            "rms": rms,
            "peak": peak,
            "bands": bands,
        }
