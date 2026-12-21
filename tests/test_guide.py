"""Model guide: every pick is real, every language lands in the right group."""

import pytest

from speaker_transcribe import guide
from speaker_transcribe.catalog import ENGINES, gigaam_languages
from speaker_transcribe.ui.i18n import RU


def all_picks():
    for group in (*guide.GROUPS, guide.OTHER):
        for profile in guide.PROFILES:
            for pick in group.for_profile(profile):
                yield group, profile, pick


def test_every_pick_names_an_existing_engine_and_model():
    for _, _, pick in all_picks():
        assert pick.model in ENGINES[pick.engine].models


def test_small_is_manual_only():
    assert "small" in ENGINES["whisper"].models
    for group, profile, pick in all_picks():
        assert (pick.engine, pick.model) != ("whisper", "small"), (group.name, profile)


def languages_of(pick):
    if pick.engine == "gigaam":
        return gigaam_languages(pick.model)
    return ENGINES[pick.engine].languages


def test_best_pick_supports_every_language_of_its_group():
    for group in guide.GROUPS:
        for profile in guide.PROFILES:
            best = group.for_profile(profile)[0]
            languages = languages_of(best)
            assert languages is None or set(group.codes) <= set(languages), (group.name, best)


def test_alternatives_support_the_group_except_known_gaps():
    gaps = {"ky"}  # Kyrgyz: GigaAM Multilingual-v2 only, Whisper lacks it
    for group, _, pick in all_picks():
        languages = languages_of(pick)
        if languages is None:  # detects the language itself
            continue
        assert set(group.codes) - gaps <= set(languages), (group.name, pick)


def test_no_language_is_in_two_groups():
    codes = [code for group in guide.GROUPS for code in group.codes]
    assert len(codes) == len(set(codes))


@pytest.mark.parametrize(
    "language,profile,engine",
    [
        ("ru", "cpu", "gigaam"),
        ("ru", "cuda", "gigaam"),
        ("en", "cpu", "parakeet"),
        ("en", "mlx", "cohere"),
        ("ja", "mlx", "cohere"),
        ("zh", "cpu", "sensevoice"),
        ("zh", "cuda", "qwen3-asr"),
        ("kk", "mlx", "gigaam"),
        ("uk", "cpu", "parakeet"),
        ("sw", "mlx", "whisper"),
        (None, "cpu", "whisper"),
    ],
)
def test_best_pick(language, profile, engine):
    assert guide.picks_for(language, profile)[0].engine == engine


def test_speed_is_shown_only_where_measured():
    assert guide.speed(guide.GIGAAM_V4, "cpu") == 130
    assert guide.speed(guide.COHERE, "cuda") is None
    assert guide.minutes_per_hour(30) == 2


def test_guide_text_is_translated():
    for group, _, pick in all_picks():
        assert group.name in RU
        assert pick.why in RU


def test_sources_are_translated():
    from speaker_transcribe.ui.guide import SOURCES

    assert all(line in RU for line in SOURCES)
