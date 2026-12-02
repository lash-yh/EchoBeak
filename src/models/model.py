"""Whisper model lifetime and GPU-to-CPU loading fallback."""

import gc
import logging
import ctypes
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from faster_whisper import WhisperModel
from configuration.validator import get_supported_compute_types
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
def load_whisper_model() -> Iterator[WhisperModel]:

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
