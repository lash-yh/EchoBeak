"""Lectura y publicación atómica del archivo de configuración."""

import os
import shutil
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import tomlkit
from filelock import FileLock
from tomlkit.exceptions import ParseError
from tomlkit.toml_document import TOMLDocument

from configuration.profiles import Profile
from configuration.validator import validate_document, validate_file
from errors import InvalidConfigurationError

CONFIG_FILE = Path("~/.config/echobeak/profiles.toml")
LOCK_TIMEOUT_SECONDS = 10.0


def resolve_path(path: Path | None = None) -> Path:
    """Resolver la ruta del archivo de configuración."""
    return (CONFIG_FILE if path is None else path).expanduser()


def load(path: Path | None = None, *, missing_ok: bool | None = None) -> TOMLDocument:
    """Leer un documento TOML. Una configuración nueva empieza vacía."""
    source = resolve_path(path)
    allow_missing = path is None if missing_ok is None else missing_ok
    try:
        return tomlkit.parse(source.read_bytes().decode("utf-8"))
    except FileNotFoundError:
        if allow_missing:
            return tomlkit.document()
        raise
    except (UnicodeDecodeError, ParseError) as error:
        raise InvalidConfigurationError(f"TOML inválido en {source}: {error}") from error


def save(document: TOMLDocument, draft: Path, destination: Path) -> None:
    """Publicar el borrador si conserva los perfiles y la selección activa."""
    expected = validate_document(document)
    draft.write_bytes(tomlkit.dumps(document).encode("utf-8"))
    _, draft_profiles, draft_active = validate_file(draft)
    if (draft_profiles, draft_active) != expected:
        raise InvalidConfigurationError(
            f"El borrador TOML de {destination} difiere de la configuración que se intentó guardar"
        )
    os.replace(draft, destination)


@contextmanager
def edit(
    path: Path | None = None, *, timeout: float = LOCK_TIMEOUT_SECONDS,
) -> Iterator[tuple[TOMLDocument, dict[str, Profile], str | None]]:
    """Mantener el bloqueo desde la validación inicial hasta la publicación."""
    destination = resolve_path(path)
    destination.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    lock_path = destination.with_name(f"{destination.name}.lock")
    lock = FileLock(lock_path, mode=0o600, timeout=timeout)
    with lock:
        try:
            document, profiles, active = validate_file(destination)
        except FileNotFoundError:
            exists = False
            document = tomlkit.document()
            profiles, active = {}, None
        else:
            exists = True
        with TemporaryDirectory(dir=destination.parent) as temp_dir:
            draft = Path(temp_dir) / destination.name
            if exists:
                shutil.copy(destination, draft)
            else:
                draft.touch(mode=0o600, exist_ok=False)
            yield document, profiles, active
            save(document, draft, destination)
