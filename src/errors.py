"""Errors reported by configuration and audio processing."""


class AudioConversionError(Exception):
    pass


class NoiseReductionError(Exception):
    pass


class TranscriptionError(Exception):
    pass


class UnsupportedLanguageError(TranscriptionError):
    pass


class InvalidConfigurationError(ValueError):
    pass


class ProfileAlreadyExistsError(ValueError):
    pass


class ProfileNotFoundError(LookupError):
    pass
