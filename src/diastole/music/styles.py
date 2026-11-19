"""Live style presets for the fullscreen performance pad.

Each pad maps to a free-form MusicCoCa prompt (the same conditioning channel as
``run --style``) plus a small mix flavour so the change is audible even when the
reference model is disabled.  Applying a preset never stops the session: the
generation thread reads the new style tokens on its next frame.
"""

from __future__ import annotations

import dataclasses


@dataclasses.dataclass(frozen=True)
class StylePreset:
    """One performance pad."""

    key: str
    label: str
    prompt: str
    percussion_gain: float = 0.95
    accompaniment_gain: float = 0.44
    mrt2_gain: float = 0.26


STYLE_PRESETS: tuple[StylePreset, ...] = (
    StylePreset(
        key="techno",
        label="Techno",
        prompt=(
            "driving peak-time techno, four-on-the-floor kick, hypnotic analog bass, "
            "minimal minor stabs, dark club atmosphere, mechanical groove, "
            "instrumental, no vocals, no acoustic guitar"
        ),
        percussion_gain=1.15,
        accompaniment_gain=0.30,
        mrt2_gain=0.42,
    ),
    StylePreset(
        key="acoustic",
        label="Acoustic",
        prompt=(
            "warm acoustic folk, fingerpicked steel and nylon guitar, soft upright bass, "
            "brushed drums, intimate natural room, gentle major-minor interplay, "
            "instrumental, no vocals, no distorted guitar, no drum machine"
        ),
        percussion_gain=0.12,
        accompaniment_gain=0.78,
        mrt2_gain=0.42,
    ),
    StylePreset(
        key="rock",
        label="Rock",
        prompt=(
            "energetic rock band, distorted electric guitars, driving bass, punchy drums, "
            "anthemic riffs, warm tube amp, instrumental, no vocals, no drum machine"
        ),
        percussion_gain=1.10,
        accompaniment_gain=0.60,
        mrt2_gain=0.42,
    ),
    StylePreset(
        key="rnb",
        label="RnB",
        prompt=(
            "smooth contemporary R&B, warm electric piano, deep groovy bass, laid-back "
            "swing drums, soulful extended chords, late-night feel, instrumental, "
            "no vocals, no heavy distortion"
        ),
        percussion_gain=0.68,
        accompaniment_gain=0.64,
        mrt2_gain=0.40,
    ),
    StylePreset(
        key="pop",
        label="Pop",
        prompt=(
            "bright modern pop, catchy synth hooks, upbeat tight groove, clean polished "
            "production, major-key melody, instrumental, no vocals, no mud, no noise"
        ),
        percussion_gain=0.85,
        accompaniment_gain=0.70,
        mrt2_gain=0.40,
    ),
    StylePreset(
        key="hip_hop",
        label="Hip hop",
        prompt=(
            "boom bap hip hop, dusty sampled drums, deep sub bass, jazzy chords, "
            "laid-back swagger, vinyl texture, instrumental, no vocals, no metal guitars"
        ),
        percussion_gain=0.98,
        accompaniment_gain=0.56,
        mrt2_gain=0.38,
    ),
    StylePreset(
        key="jazz",
        label="Jazz",
        prompt=(
            "intimate jazz quartet, upright bass, brushed drums, electric piano, "
            "warm improvisation, seventh and ninth chords, smoky late-night room, "
            "instrumental, no vocals, no electronic drums"
        ),
        percussion_gain=0.26,
        accompaniment_gain=0.82,
        mrt2_gain=0.44,
    ),
    StylePreset(
        key="metal",
        label="Metal",
        prompt=(
            "heavy metal, distorted power chords, double-kick drums, aggressive palm "
            "mutes, dark menacing atmosphere, instrumental, no vocals, no acoustic guitar"
        ),
        percussion_gain=1.25,
        accompaniment_gain=0.48,
        mrt2_gain=0.50,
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
