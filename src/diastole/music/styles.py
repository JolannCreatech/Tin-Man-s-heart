"""Live style presets for the fullscreen performance pad.

Each pad changes two things that are actually audible:

* the MusicCoCa text prompt fed to MRT2 (the same conditioning channel as
  ``run --style``), and
* the instrument palette/tint of the deterministic accompaniment voices
  (bass, pads, stabs, arpeggio and percussion).

The prompt never touches the heartbeat, the BPM mapping or any mixer gain, so a
pad cannot change the boum-boums or the layer balance.  Applying a preset never
stops the session: the generation thread reads the new tokens and instruments on
its next frame.
"""

from __future__ import annotations

import dataclasses
import math

import numpy as np


@dataclasses.dataclass(frozen=True)
class StylePreset:
    """One performance pad.

    ``voice_map`` swaps one deterministic voice for another (for example an
    electronic bass for an upright-style bass).  ``drive`` and ``tone_hz`` tint
    the rendered voice without changing its peak level, so the mixer balance is
    untouched.  ``tone_hz=0`` disables the extra low-pass.
    """

    key: str
    label: str
    prompt: str
    voice_map: tuple[tuple[str, str], ...] = ()
    drive: float = 1.0
    tone_hz: float = 0.0

    def voice_for(self, kind: str) -> str:
        """Return the instrument used for a scheduled voice kind."""

        for source, target in self.voice_map:
            if kind == source:
                return target
        return kind

    def colour(self, wave: np.ndarray, sample_rate: int) -> np.ndarray:
        """Tint a rendered voice while keeping it at the same peak level.

        The caller restores the original peak after this method returns, so a
        style can radically change the timbre without changing the mix.  The
        filter is a simple one-pole low-pass; the drive is a wet/dry blend of
        soft saturation (not a hard clipper).
        """

        x = np.asarray(wave, dtype=np.float32)
        if x.size == 0:
            return x

        if self.tone_hz > 0:
            cutoff = min(0.45 * int(sample_rate), max(20.0, float(self.tone_hz)))
            alpha = math.exp(-2.0 * math.pi * cutoff / int(sample_rate))
            filtered = np.empty_like(x)
            state = 0.0
            for i, value in enumerate(x):
                state = (1.0 - alpha) * float(value) + alpha * state
                filtered[i] = state
            x = filtered

        if self.drive > 1.0:
            amount = float(self.drive)
            saturated = np.tanh(amount * x) / math.tanh(amount)
            mix = min(1.0, (amount - 1.0) / 1.8)
            x = ((1.0 - mix) * x + mix * saturated).astype(np.float32)

        return x


DEFAULT_STYLE_LABEL = "Built-in dark-minor"

STYLE_PRESETS: tuple[StylePreset, ...] = (
    StylePreset(
        key="techno",
        label="Techno",
        prompt=(
            "peak-time techno, four-on-the-floor kick, rolling analog bassline, "
            "hypnotic minor arpeggio, dark warehouse, instrumental, no vocals"
        ),
        drive=1.22,
        tone_hz=7500.0,
    ),
    StylePreset(
        key="acoustic",
        label="Acoustic",
        prompt=(
            "solo fingerpicked acoustic guitar, upright bass, brushed drums, "
            "intimate folk, warm wooden room, instrumental, no vocals"
        ),
        voice_map=(
            ("ebass", "bass"),
            ("punchbass", "bass"),
            ("sub", "pad"),
            ("stab", "lead"),
            ("arp", "lead"),
            ("shimmer", "pad"),
            ("snare", "tom"),
            ("clap", "shaker"),
            ("hat", "shaker"),
            ("openhat", "shaker"),
        ),
        drive=0.95,
        tone_hz=5200.0,
    ),
    StylePreset(
        key="rock",
        label="Rock",
        prompt=(
            "garage rock band, distorted electric guitar riffs, live drum kit, "
            "overdriven bass, anthemic, instrumental, no vocals"
        ),
        voice_map=(
            ("sub", "pad"),
            ("stab", "lead"),
            ("arp", "lead"),
            ("shimmer", "stab"),
            ("clap", "snare"),
        ),
        drive=1.90,
        tone_hz=10500.0,
    ),
    StylePreset(
        key="rnb",
        label="RnB",
        prompt=(
            "smooth contemporary R&B, Rhodes electric piano, fretless bass, "
            "laid-back groove, lush extended chords, instrumental, no vocals"
        ),
        voice_map=(
            ("ebass", "bass"),
            ("punchbass", "bass"),
            ("sub", "pad"),
            ("stab", "pad"),
            ("arp", "lead"),
            ("shimmer", "pad"),
        ),
        drive=1.05,
        tone_hz=5000.0,
    ),
    StylePreset(
        key="pop",
        label="Pop",
        prompt=(
            "bright modern pop, catchy synth hook, punchy drums, clean electric "
            "guitar, uplifting major key, instrumental, no vocals"
        ),
        voice_map=(
            ("sub", "pad"),
            ("stab", "lead"),
            ("arp", "shimmer"),
            ("shimmer", "pad"),
            ("clap", "snare"),
        ),
        drive=1.10,
        tone_hz=0.0,
    ),
    StylePreset(
        key="hip_hop",
        label="Hip hop",
        prompt=(
            "boom bap hip hop, dusty vinyl drums, deep 808 bass, jazzy piano "
            "sample, laid-back swing, instrumental, no vocals"
        ),
        voice_map=(
            ("ebass", "bass"),
            ("sub", "sub"),
            ("stab", "pad"),
            ("arp", "shimmer"),
            ("shimmer", "pad"),
        ),
        drive=1.35,
        tone_hz=3200.0,
    ),
    StylePreset(
        key="jazz",
        label="Jazz",
        prompt=(
            "intimate jazz quartet, upright bass, brushed ride cymbal, Rhodes "
            "piano, tenor saxophone, smoky room, instrumental, no vocals"
        ),
        voice_map=(
            ("ebass", "bass"),
            ("punchbass", "bass"),
            ("sub", "pad"),
            ("stab", "lead"),
            ("arp", "lead"),
            ("shimmer", "pad"),
            ("snare", "tom"),
            ("clap", "shaker"),
            ("hat", "shaker"),
            ("openhat", "shaker"),
        ),
        drive=0.90,
        tone_hz=4600.0,
    ),
    StylePreset(
        key="metal",
        label="Metal",
        prompt=(
            "heavy metal, distorted electric guitar, double-kick drums, "
            "palm-muted power chords, aggressive, instrumental, no vocals"
        ),
        voice_map=(
            ("ebass", "punchbass"),
            ("sub", "stab"),
            ("stab", "lead"),
            ("arp", "lead"),
            ("shimmer", "stab"),
            ("clap", "snare"),
        ),
        drive=2.80,
        tone_hz=8500.0,
    ),
)

STYLE_BY_KEY: dict[str, StylePreset] = {preset.key: preset for preset in STYLE_PRESETS}


def style_for_prompt(prompt: str | None) -> StylePreset | None:
    """Return the preset matching ``--style rock`` / an exact prompt, if any."""

    if not prompt:
        return None
    needle = prompt.strip().lower()
    for preset in STYLE_PRESETS:
        if needle in (preset.key.lower(), preset.label.lower(), preset.prompt.lower()):
            return preset
    return None
