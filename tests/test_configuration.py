from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError, replace
from pathlib import Path
from threading import Event

import pytest
from filelock import FileLock, Timeout

import configuration
from configuration import manager, storage
from configuration.profiles import Profile
from configuration.validator import validate_file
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
    assert manager.create_profile(profile) == profile
    assert manager.create_profile(cuda) == cuda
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
    manager.create_profile(profile)
    original = config_file.read_bytes()
    with pytest.raises(ProfileAlreadyExistsError):
        manager.create_profile(profile)
    for operation in (manager.get_profile, manager.update_profile, manager.set_active_profile, manager.delete_profile):
        with pytest.raises(ProfileNotFoundError, match="missing"):
            operation("missing")
    assert config_file.read_bytes() == original


def test_edit_preserves_comments_and_unrelated_settings(config_file: Path, profile: Profile) -> None:
    manager.create_profile(profile)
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
    manager.create_profile(profile)
    original = config_file.read_bytes()

    with pytest.raises(InvalidConfigurationError):
        manager.update_profile(profile.name_profile, **changes)

    assert config_file.read_bytes() == original
    assert not any(path.is_dir() for path in config_file.parent.iterdir())


@pytest.mark.parametrize(
    "contents",
    [
        pytest.param(b"profiles = [", id="truncated-array"),
        pytest.param(b"[profiles.entrevista", id="truncated-table"),
        pytest.param(b'active_profile = "entrev', id="truncated-string"),
        pytest.param(b'[profiles."caf\xc3', id="truncated-utf8"),
        pytest.param(b"profiles = []", id="wrong-profiles-type"),
        pytest.param(b'active_profile = "missing"', id="missing-active-profile"),
        pytest.param(b"[profiles.incomplete]\nbeam_size = 5\n", id="missing-required-fields"),
    ],
)
def test_invalid_file_is_reported_without_replacing_it(
    config_file: Path, profile: Profile, contents: bytes, monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_file.parent.mkdir()
    config_file.write_bytes(contents)
    monkeypatch.setattr(
        storage.shutil, "copy", lambda *args, **kwargs: pytest.fail("should not copy invalid file")
    )

    with pytest.raises(InvalidConfigurationError):
        validate_file(config_file)

    name = profile.name_profile
    operations = [
        (configuration.get_profile, (name,), {}),
        (configuration.list_profiles, (), {}),
        (configuration.get_active_profile, (), {}),
        (configuration.create_profile, (profile,), {}),
        (configuration.update_profile, (name,), {}),
        (configuration.update_profile, (name,), {"beam_size": 7}),
        (configuration.delete_profile, (name,), {}),
        (configuration.set_active_profile, (name,), {}),
        (configuration.clear_active_profile, (), {}),
    ]
    for operation, args, kwargs in operations:
        with pytest.raises(InvalidConfigurationError):
            operation(*args, path=config_file, **kwargs)
        assert config_file.read_bytes() == contents
        assert not any(path.is_dir() for path in config_file.parent.iterdir())


@pytest.mark.parametrize(
    "serialized,expected_error",
    [
        pytest.param('active_profile = "missing"', "active_profile", id="missing-active-profile"),
        pytest.param('[profiles.entrevista]\nmodel_size = "sma', "TOML inválido", id="truncated-string"),
    ],
)
def test_invalid_serialized_draft_is_rejected(
    config_file: Path, profile: Profile, monkeypatch: pytest.MonkeyPatch,
    serialized: str, expected_error: str,
) -> None:
    manager.create_profile(profile)
    original = config_file.read_bytes()
    monkeypatch.setattr(storage.tomlkit, "dumps", lambda document: serialized)

    with pytest.raises(InvalidConfigurationError, match=expected_error):
        manager.update_profile(profile.name_profile, beam_size=7)

    assert config_file.read_bytes() == original
    assert not any(path.is_dir() for path in config_file.parent.iterdir())


@pytest.mark.parametrize(
    "last_bytes",
    [
        pytest.param(b"beam_size = 1", id="shorter-beam-size"),
        pytest.param(b"beam_size = 12", id="missing-language"),
        pytest.param(b"", id="empty-draft"),
    ],
)
def test_valid_truncated_draft_is_rejected(
    config_file: Path, profile: Profile, last_bytes: bytes, monkeypatch: pytest.MonkeyPatch,
) -> None:
    manager.create_profile(profile)
    manager.set_active_profile(profile.name_profile)
    original = config_file.read_bytes()
    write_bytes = Path.write_bytes

    def write_truncated_draft(draft: Path, contents: bytes) -> int:
        end = contents.index(last_bytes) + len(last_bytes) if last_bytes else 0
        return write_bytes(draft, contents[:end])

    monkeypatch.setattr(Path, "write_bytes", write_truncated_draft)

    with pytest.raises(InvalidConfigurationError, match="difiere de la configuración"):
        manager.update_profile(profile.name_profile, beam_size=12)

    assert config_file.read_bytes() == original
    assert not any(path.is_dir() for path in config_file.parent.iterdir())


def test_draft_missing_only_active_selection_is_rejected(
    config_file: Path, profile: Profile, monkeypatch: pytest.MonkeyPatch,
) -> None:
    manager.create_profile(profile)
    original = config_file.read_bytes()
    monkeypatch.setattr(storage.tomlkit, "dumps", lambda document: original.decode("utf-8"))

    with pytest.raises(InvalidConfigurationError, match="difiere de la configuración"):
        manager.set_active_profile(profile.name_profile)

    assert config_file.read_bytes() == original


def test_publication_failure_keeps_original_file(
    config_file: Path, profile: Profile, monkeypatch: pytest.MonkeyPatch,
) -> None:
    manager.create_profile(profile)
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
    manager.create_profile(profile)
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


def test_clear_active_profile_without_deleting_profile(config_file: Path, profile: Profile) -> None:
    manager.clear_active_profile()
    assert not config_file.exists()

    manager.create_profile(profile)
    manager.set_active_profile(profile.name_profile)
    manager.clear_active_profile()

    assert manager.get_active_profile() is None
    assert manager.get_profile(profile.name_profile) == profile


def test_update_profile_without_changes_does_not_rewrite_file(
    config_file: Path, profile: Profile, monkeypatch: pytest.MonkeyPatch,
) -> None:
    manager.create_profile(profile)
    monkeypatch.setattr(storage, "edit", lambda *args, **kwargs: pytest.fail("should not edit"))

    assert manager.update_profile(profile.name_profile) == profile


def test_explicit_path_overrides_default_config_file(
    config_file: Path, tmp_path: Path, profile: Profile,
) -> None:
    custom = tmp_path / "custom.toml"
    configuration.create_profile(profile, path=custom)
    configuration.set_active_profile(profile.name_profile, path=custom)

    assert configuration.get_active_profile(path=custom) == profile
    assert configuration.list_profiles(path=custom) == [profile.name_profile]
    assert not config_file.exists()

    configuration.clear_active_profile(path=custom)
    assert configuration.get_active_profile(path=custom) is None


def test_lock_timeout_raises_timeout(config_file: Path) -> None:
    config_file.parent.mkdir(parents=True)
    lock = FileLock(config_file.with_name(f"{config_file.name}.lock"))
    with lock:
        with pytest.raises(Timeout):
            with storage.edit(config_file, timeout=0):
                pass
