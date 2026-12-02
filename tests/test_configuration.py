from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError, replace
from pathlib import Path
from threading import Event

import pytest
from filelock import FileLock, Timeout

from configuration import manager, storage
from configuration.profiles import Profile
from errors import InvalidConfigurationError, ProfileAlreadyExistsError, ProfileNotFoundError


@pytest.fixture
def config_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    path = tmp_path / "config" / "profiles.toml"
    monkeypatch.setattr(storage, "CONFIG_FILE", path)
    return path


@pytest.fixture
def profile() -> Profile:
    return Profile("entrevista", "small", "cpu", "int8", 5, "es")


def test_profile_lifecycle(config_file: Path, profile: Profile) -> None:
    assert manager.list_profiles() == []
    assert manager.get_active_profile() is None
    assert not config_file.parent.exists()

    cuda = Profile("café.2", "medium", "cuda", "float16", 7)
    assert manager.create_profile(profile.name_profile, profile) == profile
    assert manager.create_profile(cuda.name_profile, cuda) == cuda
    assert manager.list_profiles() == [cuda.name_profile, profile.name_profile]
    assert manager.get_profile(cuda.name_profile) == cuda
    assert manager.get_active_profile() is None

    manager.set_active_profile(profile.name_profile)
    updated = manager.update_profile(profile.name_profile, beam_size=9, language=None)
    assert updated == replace(profile, beam_size=9, language=None)
    assert manager.get_active_profile() == updated
    with pytest.raises(FrozenInstanceError):
        updated.beam_size = 1

    manager.delete_profile(cuda.name_profile)
    assert manager.get_active_profile() == updated
    manager.delete_profile(profile.name_profile)
    assert manager.get_active_profile() is None
    assert manager.list_profiles() == []
    assert "active_profile" not in config_file.read_text(encoding="utf-8")


def test_duplicate_and_missing_profiles(config_file: Path, profile: Profile) -> None:
    manager.create_profile(profile.name_profile, profile)
    original = config_file.read_bytes()
    with pytest.raises(ProfileAlreadyExistsError):
        manager.create_profile(profile.name_profile, profile)
    with pytest.raises(InvalidConfigurationError, match="name_profile"):
        manager.create_profile("other", profile)
    for operation in (manager.get_profile, manager.update_profile, manager.set_active_profile, manager.delete_profile):
        with pytest.raises(ProfileNotFoundError, match="missing"):
            operation("missing")
    assert config_file.read_bytes() == original


def test_edit_preserves_comments_and_unrelated_settings(config_file: Path, profile: Profile) -> None:
    manager.create_profile(profile.name_profile, profile)
    config_file.write_text(
        "# Configuración local\n" + config_file.read_text(encoding="utf-8").replace(
            "beam_size = 5", "beam_size = 5 # Comentario sobre el valor",
        ) + "\n[metadata]\nowner = 'EchoBeak'\n",
        encoding="utf-8",
    )
    manager.update_profile(profile.name_profile, beam_size=7)
    manager.set_active_profile(profile.name_profile)

    contents = config_file.read_text(encoding="utf-8")
    assert "# Configuración local" in contents
    assert "beam_size = 7 # Comentario sobre el valor" in contents
    assert "[metadata]\nowner = 'EchoBeak'\n" in contents


@pytest.mark.parametrize("changes", [
    {"beam_size": True}, {"beam_size": 0}, {"device": "gpu"}, {"compute_type": "invalid"},
    {"model_size": " "}, {"language": "es-ES"}, {"unknown": 3}, {"name_profile": "other"},
])
def test_invalid_update_rolls_back(config_file: Path, profile: Profile, changes: dict) -> None:
    manager.create_profile(profile.name_profile, profile)
    original = config_file.read_bytes()

    with pytest.raises(InvalidConfigurationError):
        manager.update_profile(profile.name_profile, **changes)

    assert config_file.read_bytes() == original
    assert not any(path.is_dir() for path in config_file.parent.iterdir())


@pytest.mark.parametrize("contents", [
    b"profiles = [", b"\xff", b"profiles = []", b'active_profile = "missing"',
    b"[profiles.incomplete]\nbeam_size = 5\n",
])
def test_invalid_file_is_reported_without_replacing_it(
    config_file: Path, profile: Profile, contents: bytes,
) -> None:
    config_file.parent.mkdir()
    config_file.write_bytes(contents)

    with pytest.raises(InvalidConfigurationError):
        manager.get_active_profile()
    with pytest.raises(InvalidConfigurationError):
        manager.create_profile(profile.name_profile, profile)

    assert config_file.read_bytes() == contents


def test_invalid_serialized_draft_is_rejected(
    config_file: Path, profile: Profile, monkeypatch: pytest.MonkeyPatch,
) -> None:
    manager.create_profile(profile.name_profile, profile)
    original = config_file.read_bytes()
    monkeypatch.setattr(storage.tomlkit, "dumps", lambda document: 'active_profile = "missing"')

    with pytest.raises(InvalidConfigurationError, match="active_profile"):
        manager.update_profile(profile.name_profile, beam_size=7)

    assert config_file.read_bytes() == original
    assert not any(path.is_dir() for path in config_file.parent.iterdir())


def test_publication_failure_keeps_original_file(
    config_file: Path, profile: Profile, monkeypatch: pytest.MonkeyPatch,
) -> None:
    manager.create_profile(profile.name_profile, profile)
    original = config_file.read_bytes()

    def fail_replace(draft: Path, destination: Path) -> None:
        assert draft.parent.parent == destination.parent
        assert draft.is_file()
        raise OSError("publication failed")

    monkeypatch.setattr(storage.os, "replace", fail_replace)
    with pytest.raises(OSError, match="publication failed"):
        manager.update_profile(profile.name_profile, beam_size=7)

    assert config_file.read_bytes() == original
    assert not any(path.is_dir() for path in config_file.parent.iterdir())


def test_concurrent_updates_keep_both_changes(
    config_file: Path, profile: Profile, monkeypatch: pytest.MonkeyPatch,
) -> None:
    manager.create_profile(profile.name_profile, profile)
    original_save = storage.save
    first_ready = Event()
    publish = Event()

    def pause_first_save(document, draft: Path, destination: Path) -> None:
        if document["profiles"][profile.name_profile]["language"] == "es":
            first_ready.set()
            assert publish.wait(timeout=5)
        original_save(document, draft, destination)

    monkeypatch.setattr(storage, "save", pause_first_save)
    with ThreadPoolExecutor(max_workers=2) as writers:
        first = writers.submit(manager.update_profile, profile.name_profile, beam_size=7)
        try:
            assert first_ready.wait(timeout=5)
            second = writers.submit(manager.update_profile, profile.name_profile, language="en")
            with pytest.raises(Timeout):
                FileLock(config_file.with_suffix(".toml.lock")).acquire(timeout=0)
            assert manager.get_profile(profile.name_profile) == profile
        finally:
            publish.set()
        first.result(timeout=5)
        second.result(timeout=5)

    assert manager.get_profile(profile.name_profile) == replace(profile, beam_size=7, language="en")
