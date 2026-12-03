"""API pública para la gestión de perfiles de EchoBeak."""

from configuration.manager import (
    clear_active_profile,
    create_profile,
    delete_profile,
    get_active_profile,
    get_profile,
    list_profiles,
    set_active_profile,
    update_profile,
)
from configuration.profiles import Profile

__all__ = [
    "Profile",
    "clear_active_profile",
    "create_profile",
    "delete_profile",
    "get_active_profile",
    "get_profile",
    "list_profiles",
    "set_active_profile",
    "update_profile",
]
