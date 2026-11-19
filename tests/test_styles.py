"""The eight performance-pad style presets."""

from __future__ import annotations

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
        assert 0.0 <= preset.percussion_gain
        assert 0.0 <= preset.accompaniment_gain
        assert 0.0 <= preset.mrt2_gain


def test_style_for_prompt_accepts_keys_labels_and_exact_prompts() -> None:
    assert style_for_prompt("rock") is STYLE_BY_KEY["rock"]
    assert style_for_prompt("Hip Hop") is STYLE_BY_KEY["hip_hop"]
    assert style_for_prompt(STYLE_PRESETS[3].prompt) is STYLE_BY_KEY["rnb"]
    assert style_for_prompt("something entirely new") is None
    assert style_for_prompt(None) is None
