"""Whisper model lifetime and GPU-to-CPU loading fallback."""

import ctypes
import gc
import logging
import sys
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager

from faster_whisper import WhisperModel

from configuration.profiles import Profile
from configuration.validator import get_supported_compute_types, validate_profile
from errors import TranscriptionError
from models.runtime import is_cuda_available


@contextmanager
def whisper_model(
    model_size: str, device: str, compute_type: str,
) -> Iterator[WhisperModel]:
    """Load a WhisperModel and unload CTranslate2 memory on exit."""
    model = None
    try:
        model = WhisperModel(model_size, device=device, compute_type=compute_type)
        logging.info("Model loaded successfully: %s (%s, %s)", model_size, device, compute_type)
        yield model
    finally:
        if model is not None:
            try:
                model.model.unload_model(to_cpu=False)
            except Exception as error:
                logging.error("Failed to unload CTranslate2 model: %s", error)
            del model
            gc.collect()
            logging.info("Model garbage collected")


@contextmanager
def autoload_whisper_model() -> Iterator[WhisperModel]:
    """Prefer medium CUDA/FP16, using small CPU/INT8 if loading is unavailable."""
    if is_cuda_available():
        with ExitStack() as stack:
            try:
                compute_type_available = "float16"
                cublas = ctypes.CDLL("libcublas.so.12", mode=ctypes.RTLD_GLOBAL)
                logging.info("Cuda is available: loading model in DGPU with FP16")
                if "int8_float16" in frozenset(get_supported_compute_types("cuda").get("cuda", ())):
                    compute_type_available = "int8_float16"
                model = stack.enter_context(
                    whisper_model("medium", "cuda", compute_type=compute_type_available)
                )
            except (RuntimeError, OSError, ValueError) as error:
                logging.warning("Failed to load model in DGPU with FP16: %s", error)
            else:
                yield model
                return

    logging.info("Loading model in CPU with INT8")
    with whisper_model("small", "cpu", compute_type="int8") as model:
        yield model


@contextmanager
def load_whisper_model(profile: Profile) -> Iterator[WhisperModel]:
    """Load the model requested by a profile and report compatibility failures."""
    validate_profile(profile)
    with ExitStack() as stack:
        try:
            supported_types = get_supported_compute_types(profile.device).get(profile.device)
            if not supported_types:
                raise RuntimeError(f"Dispositivo {profile.device!r} no disponible")
            if (
                profile.compute_type not in supported_types
                and profile.compute_type not in ("auto", "default")
            ):
                raise ValueError(
                    f"compute_type {profile.compute_type!r} incompatible con {profile.device}. "
                    f"Tipos admitidos: {', '.join(supported_types)}"
                )
            if profile.device == "cuda" and sys.platform == "linux":
                cublas = ctypes.CDLL("libcublas.so.12", mode=ctypes.RTLD_GLOBAL)
            model = stack.enter_context(
                whisper_model(profile.model_size, profile.device, profile.compute_type)
            )
        except Exception as error:
            raise TranscriptionError(
                f"No se pudo cargar el perfil {profile.name_profile!r}: {error}"
            ) from error
        yield model
