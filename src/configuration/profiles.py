"""Opciones de transcripción de un perfil."""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Profile:
    name_profile: str
    model_size: str
    device: str
    compute_type: str
    beam_size: int
    language: str | None = None
