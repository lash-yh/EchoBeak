"""CUDA detection and CTranslate2 compute-type queries for the transcription runtime."""

import logging

import ctranslate2 as ct2


def is_cuda_available() -> bool:
    """Check CUDA through the inference backend, falling back to CPU on errors."""
    try:
        return ct2.get_cuda_device_count() > 0
    except Exception as error:
        logging.warning("CUDA device count check failed: %s", error)
        return False


def get_supported_compute_types(device: str, index: int = 0) -> dict[str, list[str]]:
    """Return CTranslate2 compute types supported by the requested device."""
    if device == "cuda":
        if not is_cuda_available():
            return {}
        try:
            supported = ct2.get_supported_compute_types(device="cuda", device_index=index)
        except Exception as error:
            logging.warning("CUDA compute type query failed: %s", error)
            return {}
        return {"cuda": sorted(supported)}
    if device == "cpu":
        return {"cpu": sorted(ct2.get_supported_compute_types("cpu"))}
    raise ValueError(f"Dispositivo no soportado: {device!r}")