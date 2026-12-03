"""Validación estructural de perfiles y archivos TOML."""

from pathlib import Path
import re

import tomlkit
from tomlkit.exceptions import ParseError
from tomlkit.toml_document import TOMLDocument

from configuration.profiles import Profile
from errors import InvalidConfigurationError

_COMPUTE_TYPES = frozenset({
    "auto", "default", "float32", "float16", "bfloat16", "int16", "int8",
    "int8_float32", "int8_float16", "int8_bfloat16",
})


def validate_profile_name(name: str) -> None:
    """Validar un nombre que se usará como clave TOML."""
    if not isinstance(name, str) or not name or name != name.strip() or not name.isprintable():
        raise InvalidConfigurationError(f"Nombre de perfil inválido: {name!r}")


def validate_profile(profile: Profile) -> None:
    """Validar un perfil con independencia del hardware local."""
    validate_profile_name(profile.name_profile)
    label = f"Perfil {profile.name_profile!r}"
    if not isinstance(profile.model_size, str) or not profile.model_size.strip():
        raise InvalidConfigurationError(f"{label}: model_size debe ser texto no vacío")
    if profile.device not in ("cpu", "cuda"):
        raise InvalidConfigurationError(f"{label}: device debe ser cpu o cuda")
    if not isinstance(profile.compute_type, str) or profile.compute_type not in _COMPUTE_TYPES:
        choices = ", ".join(sorted(_COMPUTE_TYPES))
        raise InvalidConfigurationError(f"{label}: compute_type debe ser uno de {choices}")
    if (
        not isinstance(profile.beam_size, int)
        or isinstance(profile.beam_size, bool)
        or profile.beam_size <= 0
    ):
        raise InvalidConfigurationError(f"{label}: beam_size debe ser un entero positivo")
    if profile.language is not None and (
        not isinstance(profile.language, str) or not re.fullmatch(r"[a-z]{2,3}", profile.language)
    ):
        raise InvalidConfigurationError(f"{label}: language debe ser un código de idioma")


def validate_document(document: TOMLDocument) -> tuple[dict[str, Profile], str | None]:
    """Validar y leer los perfiles y la selección activa del documento."""
    data = document.unwrap()
    entries = data.get("profiles", {})
    if not isinstance(entries, dict):
        raise InvalidConfigurationError("profiles debe ser una tabla TOML")

    profiles = {}
    for name, settings in entries.items():
        if not isinstance(settings, dict):
            raise InvalidConfigurationError(f"El perfil {name!r} debe ser una tabla TOML")
        try:
            profile = Profile(name_profile=name, **settings)
        except TypeError as error:
            raise InvalidConfigurationError(
                f"Campos inválidos en el perfil {name!r}: {error}"
            ) from error
        validate_profile(profile)
        profiles[name] = profile

    active = data.get("active_profile")
    if active is not None and (not isinstance(active, str) or active not in profiles):
        raise InvalidConfigurationError(
            f"active_profile debe identificar un perfil existente: {active!r}"
        )
    return profiles, active


def validate_file(path: Path) -> tuple[TOMLDocument, dict[str, Profile], str | None]:
    """Leer y validar un archivo TOML de perfiles antes de editarlo o publicarlo."""
    try:
        document = tomlkit.parse(path.read_bytes().decode("utf-8"))
    except (UnicodeDecodeError, ParseError) as error:
        raise InvalidConfigurationError(f"TOML inválido en {path}: {error}") from error
    profiles, active = validate_document(document)
    return document, profiles, active
