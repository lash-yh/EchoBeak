"""API pública de configuración."""

from dataclasses import asdict, replace
from pathlib import Path

import tomlkit

from configuration import storage
from configuration.profiles import Profile
from configuration.validator import validate_document, validate_profile, validate_profile_name
from errors import InvalidConfigurationError, ProfileAlreadyExistsError, ProfileNotFoundError


def _find_profile(profiles: dict[str, Profile], name: str) -> Profile:
    validate_profile_name(name)
    if name not in profiles:
        raise ProfileNotFoundError(f"No existe el perfil {name!r}")
    return profiles[name]


def get_profile(name: str, *, path: Path | None = None) -> Profile:
    """Obtener un perfil."""
    profiles, _ = validate_document(storage.load(path, missing_ok=True))
    return _find_profile(profiles, name)


def list_profiles(*, path: Path | None = None) -> list[str]:
    """Enumerar nombres de perfiles en orden."""
    profiles, _ = validate_document(storage.load(path, missing_ok=True))
    return sorted(profiles)


def create_profile(profile: Profile, *, path: Path | None = None) -> Profile:
    """Crear un perfil."""
    validate_profile(profile)
    name = profile.name_profile
    with storage.edit(path) as (document, profiles, _):
        if name in profiles:
            raise ProfileAlreadyExistsError(f"Ya existe el perfil {name!r}")
        if "profiles" not in document:
            document["profiles"] = tomlkit.table()
        settings = asdict(profile)
        del settings["name_profile"]
        document["profiles"][name] = {
            field: value for field, value in settings.items() if value is not None
        }
    return profile


def update_profile(
    name: str, *, path: Path | None = None, **kwargs: str | int | None,
) -> Profile:
    """Modificar un perfil."""
    if not kwargs:
        return get_profile(name, path=path)
    with storage.edit(path) as (document, profiles, _):
        profile = _find_profile(profiles, name)
        if "name_profile" in kwargs:
            raise InvalidConfigurationError("name_profile es inmutable")
        try:
            updated = replace(profile, **kwargs)
        except TypeError as error:
            raise InvalidConfigurationError(
                f"Campos inválidos en el perfil {name!r}: {error}"
            ) from error
        validate_profile(updated)
        settings = document["profiles"][name]
        for field, value in kwargs.items():
            if value is None:
                settings.pop(field, None)
            else:
                settings[field] = value
    return updated


def delete_profile(name: str, *, path: Path | None = None) -> None:
    """Eliminar un perfil."""
    with storage.edit(path) as (document, profiles, active):
        _find_profile(profiles, name)
        del document["profiles"][name]
        if active == name:
            del document["active_profile"]


def set_active_profile(name: str, *, path: Path | None = None) -> None:
    """Seleccionar un perfil."""
    with storage.edit(path) as (document, profiles, _):
        _find_profile(profiles, name)
        document["active_profile"] = name


def clear_active_profile(*, path: Path | None = None) -> None:
    """Desactivar el perfil seleccionado para volver al modo automático."""
    source = storage.resolve_path(path)
    if not source.exists():
        return
    with storage.edit(source) as (document, _, active):
        if active is not None:
            del document["active_profile"]


def get_active_profile(*, path: Path | None = None) -> Profile | None:
    """Obtener el perfil activo."""
    profiles, active = validate_document(storage.load(path, missing_ok=True))
    return profiles[active] if active is not None else None
