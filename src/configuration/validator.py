"""Validación estructural y de ejecución"""
import ctranslate2
import logging
from models.runtime import is_cuda_available
from typing import Dict, List


def get_supported_compute_types(device) -> Dict[str, List[str]]:
    """Consultar los tipos de cómputo compatibles en CTranslate2."""

    if "cuda" == device and  is_cuda_available():
        logging.info("Cuda available")
        for index in range(ctranslate2.get_cuda_device_count()):
            return {
                "cuda": sorted(ctranslate2.get_supported_compute_types(
                    device="cuda",
                    device_index=index
                )
                )
            }
    return {"cpu": sorted(ctranslate2.get_supported_compute_types("cpu"))}
