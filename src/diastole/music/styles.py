"""Live style presets for the fullscreen performance pad.

Each pad maps to a free-form MusicCoCa prompt (the same conditioning channel as
``run --style``).  The prompt only changes the style tokens fed to MRT2: it never
touches the heartbeat, the BPM mapping or any mixer gain.  Applying a preset
never stops the session: the generation thread reads the new tokens on its next
frame.
"""

from __future__ import annotations

import dataclasses


@dataclasses.dataclass(frozen=True)
class StylePreset:
    """One performance pad."""

    key: str
    label: str
    prompt: str


STYLE_PRESETS: tuple[StylePreset, ...] = (
    StylePreset(
        key="techno",
        label="Techno",
        prompt=(
            "driving peak-time techno, four-on-the-floor kick, hypnotic analog bass, "
            "minimal minor stabs, dark club atmosphere, mechanical groove, "
            "instrumental, no vocals, no acoustic guitar"
        ),
    ),
    StylePreset(
        key="acoustic",
        label="Acoustic",
        prompt=(
            "warm acoustic folk, fingerpicked steel and nylon guitar, soft upright bass, "
            "brushed drums, intimate natural room, gentle major-minor interplay, "
            "instrumental, no vocals, no distorted guitar, no drum machine"
        ),
    ),
    StylePreset(
        key="rock",
        label="Rock",
        prompt=(
            "energetic rock band, distorted electric guitars, driving bass, punchy drums, "
            "anthemic riffs, warm tube amp, instrumental, no vocals, no drum machine"
        ),
    ),
    StylePreset(
        key="rnb",
        label="RnB",
        prompt=(
            "smooth contemporary R&B, warm electric piano, deep groovy bass, laid-back "
            "swing drums, soulful extended chords, late-night feel, instrumental, "
            "no vocals, no heavy distortion"
        ),
    ),
    StylePreset(
        key="pop",
        label="Pop",
        prompt=(
            "bright modern pop, catchy synth hooks, upbeat tight groove, clean polished "
            "production, major-key melody, instrumental, no vocals, no mud, no noise"
        ),
    ),
    StylePreset(
        key="hip_hop",
        label="Hip hop",
        prompt=(
            "boom bap hip hop, dusty sampled drums, deep sub bass, jazzy chords, "
            "laid-back swagger, vinyl texture, instrumental, no vocals, no metal guitars"
        ),
    ),
    StylePreset(
        key="jazz",
        label="Jazz",
        prompt=(
            "intimate jazz quartet, upright bass, brushed drums, electric piano, "
            "warm improvisation, seventh and ninth chords, smoky late-night room, "
            "instrumental, no vocals, no electronic drums"
        ),
    ),
    StylePreset(
        key="metal",
        label="Metal",
        prompt=(
            "heavy metal, distorted power chords, double-kick drums, aggressive palm "
            "mutes, dark menacing atmosphere, instrumental, no vocals, no acoustic guitar"
        ),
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
