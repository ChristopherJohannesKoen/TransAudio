from transaudio.profiles import PROFILE_PRESETS, list_profiles, resolve_profile


def test_all_profiles_resolve() -> None:
    for key in PROFILE_PRESETS:
        resolved = resolve_profile(key)
        assert resolved.key == key


def test_profiles_are_sorted() -> None:
    keys = [profile.key for profile in list_profiles()]
    assert keys == sorted(keys)
