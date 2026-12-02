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
from configuration.validator import validate_document
from errors import InvalidConfigurationError

CONFIG_FILE = Path("~/.config/echobeak/profiles.toml")


def load(path: Path | None = None) -> TOMLDocument:
    """Leer un documento TOML. Una configuración nueva empieza vacía."""
    source = CONFIG_FILE.expanduser() if path is None else path
    try:
        return tomlkit.parse(source.read_bytes().decode("utf-8"))
    except FileNotFoundError:
        if path is None:
            return tomlkit.document()
        raise
    except (UnicodeDecodeError, ParseError) as error:
        raise InvalidConfigurationError(f"TOML inválido en {source}: {error}") from error


def save(document: TOMLDocument, draft: Path, destination: Path) -> None:
    """Escribir y validar el borrador antes de publicar el resultado."""
    draft.write_bytes(tomlkit.dumps(document).encode("utf-8"))
    validate_document(load(draft))
    os.replace(draft, destination)


@contextmanager
def edit() -> Iterator[tuple[TOMLDocument, dict[str, Profile], str | None]]:
    """Mantener el bloqueo desde la copia inicial hasta la publicación."""
    destination = CONFIG_FILE.expanduser()
    destination.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    lock = FileLock(destination.with_suffix(".toml.lock"), mode=0o600)
    with lock, TemporaryDirectory(dir=destination.parent) as temp_dir:
        draft = Path(temp_dir) / destination.name
        try:
            shutil.copy(destination, draft)
        except FileNotFoundError:
            draft.touch(mode=0o600, exist_ok=False)
        document = load(draft)
        profiles, active = validate_document(document)
        yield document, profiles, active
        save(document, draft, destination)
