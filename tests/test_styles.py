"""The eight performance-pad style presets."""

from __future__ import annotations

import numpy as np

from diastole.config import ReferenceConfig
from diastole.music.styles import STYLE_BY_KEY, STYLE_PRESETS, style_for_prompt


def test_eight_pads_in_the_requested_order() -> None:
    assert [preset.label for preset in STYLE_PRESETS] == [
        "Techno",
        "Acoustic",
        "Rock",
        "RnB",
        "Pop",
        "Hip hop",
        "Jazz",
        "Metal",
    ]
    assert len(STYLE_BY_KEY) == 8
    assert list(STYLE_BY_KEY) == [preset.key for preset in STYLE_PRESETS]


def test_each_pad_has_a_distinct_musiccoca_prompt() -> None:
    prompts = [preset.prompt for preset in STYLE_PRESETS]
    assert len(set(prompts)) == 8
    assert ReferenceConfig().text_style not in prompts
    for preset in STYLE_PRESETS:
        assert preset.prompt.strip()


def test_each_pad_has_a_distinct_instrument_palette() -> None:
    # The prompt alone was too subtle: every pad also changes the instruments.
    assert len({preset.voice_map for preset in STYLE_PRESETS}) >= 6
    assert len({preset.drive for preset in STYLE_PRESETS}) >= 6
    assert len({preset.tone_hz for preset in STYLE_PRESETS}) >= 6
    assert STYLE_BY_KEY["acoustic"].voice_for("ebass") == "bass"
    assert STYLE_BY_KEY["jazz"].voice_for("snare") == "tom"
    assert STYLE_BY_KEY["metal"].voice_for("stab") == "lead"
    assert STYLE_BY_KEY["techno"].voice_for("snare") == "snare"


def test_style_colour_is_deterministic_and_bounded() -> None:
    rng = np.random.default_rng(0)
    wave = rng.normal(0.0, 0.2, 2048).astype(np.float32)
    for preset in STYLE_PRESETS:
        coloured = preset.colour(wave, 48000)
        assert coloured.shape == wave.shape
        assert coloured.dtype == np.float32
        assert np.max(np.abs(coloured)) < 1.5
        assert np.array_equal(coloured, preset.colour(wave, 48000))
    metal = STYLE_BY_KEY["metal"].colour(wave, 48000)
    jazz = STYLE_BY_KEY["jazz"].colour(wave, 48000)
    assert not np.allclose(metal, jazz)


def test_style_for_prompt_accepts_keys_labels_and_exact_prompts() -> None:
    assert style_for_prompt("rock") is STYLE_BY_KEY["rock"]
    assert style_for_prompt("Hip Hop") is STYLE_BY_KEY["hip_hop"]
    assert style_for_prompt(STYLE_PRESETS[3].prompt) is STYLE_BY_KEY["rnb"]
    assert style_for_prompt("something entirely new") is None
    assert style_for_prompt(None) is None
